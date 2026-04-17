"""Stage 2 single-camera UV baking MVP."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .camera_utils import (
    build_disney_cameras,
    build_svoboda_cameras,
    parse_render_config_overrides,
    undistort_image,
)
from .io_utils import ensure_output_dir, load_image, load_yaml, resolve_path
from .main import apply_mesh_transform, apply_mesh_transform_to_vectors, build_image_lookup, load_calib_ball_mapping
from .mesh_utils import MeshData, load_mesh
from .projector import (
    compute_front_face_visibility,
    inside_image_mask,
    project_uv_positions_to_camera,
    sample_image_bilinear,
)
from .uv_rasterizer import rasterize_mesh_to_uv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2 single-camera UV baking MVP.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage2_single_camera.yaml"),
        help="Path to the Stage 2 YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))

    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))
    mesh = load_mesh(resolve_path(config["mesh_path"], root=project_root))
    transformed_mesh = _transform_mesh(mesh, config)

    uv_resolution = int(config.get("uv_resolution", 1024))
    mesh_scale_to_camera = float(config.get("mesh_scale_to_camera", 1.0))
    min_dot = float(config.get("front_face_min_dot", 0.15))
    use_front_face = bool(config.get("front_face_cull", True))
    raster = rasterize_mesh_to_uv(transformed_mesh, resolution=uv_resolution)
    cameras, warnings = _load_requested_cameras(config, project_root)
    use_undistort = bool(config.get("use_undistort", False))
    summary_lines: list[str] = []

    for camera in cameras:
        image = load_image(camera.image_path)
        if use_undistort and camera.k is not None and camera.distortion is not None:
            image = undistort_image(image, camera)

        projected_pixels, in_front = project_uv_positions_to_camera(
            positions=raster.positions,
            mask=raster.mask,
            camera=camera,
            mesh_scale_to_camera=mesh_scale_to_camera,
        )
        inside = inside_image_mask(projected_pixels, image.shape)
        front_face, view_dot = compute_front_face_visibility(
            positions=raster.positions,
            normals=raster.normals,
            mask=raster.mask,
            camera=camera,
            min_dot=min_dot,
        )

        valid = raster.mask & in_front & inside
        if use_front_face:
            valid = valid & front_face

        sampled_rgb = sample_image_bilinear(image, projected_pixels, valid)
        baked_uint8 = (np.clip(sampled_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        baked_uint16 = None
        if bool(config.get("output_16bit", True)):
            baked_uint16 = (np.clip(sampled_rgb, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
        baked_hdr = sampled_rgb.astype(np.float32).copy()
        camera_output_root = ensure_output_dir(output_root / camera.image_path.stem)
        _save_stage2_outputs(
            output_root=camera_output_root,
            camera_name=camera.image_path.stem,
            baked_hdr=baked_hdr,
            baked_uint8=baked_uint8,
            baked_uint16=baked_uint16,
            uv_mask=raster.mask,
            valid_mask=valid,
            projected_pixels=projected_pixels,
            view_dot=view_dot,
        )
        _write_log(
            output_root=camera_output_root,
            mesh=transformed_mesh,
            camera=camera,
            image=image,
            uv_resolution=uv_resolution,
            warnings=warnings,
            raster_mask=raster.mask,
            valid_mask=valid,
            active_assumptions=[
                f"camera_source={config.get('camera_source', 'disney_cam_res_mat')}",
                "camera_convention=world_to_camera",
                "uv_origin=image_rows_use_top_to_bottom_with_v_flipped_from_uv_space",
                f"use_undistort={use_undistort}",
                f"front_face_cull={use_front_face}",
                "visibility=single_camera_in_front_inside_image_front_face_only",
            ],
        )
        summary_lines.append(
            f"{camera.image_path.stem}: valid_texels={int(valid.sum())}/{int(raster.mask.sum())}"
        )

    summary_path = output_root / "stage2_single_camera_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"Saved summary to: {summary_path}")


def _transform_mesh(mesh: MeshData, config: dict[str, object]) -> MeshData:
    transformed_vertices = apply_mesh_transform(mesh.vertices, config)
    transformed_normals = None
    if mesh.vertex_normals is not None:
        transformed_normals = apply_mesh_transform_to_vectors(mesh.vertex_normals, config)
    return MeshData(
        path=mesh.path,
        vertices=transformed_vertices,
        faces=mesh.faces,
        uv=mesh.uv,
        vertex_normals=transformed_normals,
    )


def _load_requested_cameras(config: dict[str, object], project_root: Path):
    image_lookup = build_image_lookup(config, project_root=project_root)
    camera_source = str(config.get("camera_source", "disney_cam_res_mat"))
    camera_dir = resolve_path(config["camera_dir"], root=project_root)
    camera_mat_dir = resolve_path(config["camera_mat_dir"], root=project_root)
    render_config_dir = resolve_path(config["render_config_dir"], root=project_root)
    calibration_dir = resolve_path(config["calibration_dir"], root=project_root)
    warnings: list[str]

    if camera_source == "svoboda_pmat":
        svoboda_dir = resolve_path(config["svoboda_dir"], root=project_root)
        calib_ball_mapping = load_calib_ball_mapping(
            resolve_path(config["calib_ball_config_path"], root=project_root)
        )
        cameras, warnings = build_svoboda_cameras(
            svoboda_dir=svoboda_dir,
            image_lookup=image_lookup,
            image_to_camera_index=calib_ball_mapping,
        )
    else:
        render_overrides = parse_render_config_overrides(render_config_dir)
        cameras, warnings = build_disney_cameras(
            camera_dir=camera_dir,
            camera_mat_dir=camera_mat_dir,
            calibration_dir=calibration_dir,
            image_lookup=image_lookup,
            preferred_source=camera_source,
            render_overrides=render_overrides,
        )

    if not cameras:
        raise RuntimeError("No camera/image pairs were found for Stage 2.")

    requested_stems = config.get("camera_image_stems")
    if isinstance(requested_stems, list) and requested_stems:
        selected = [camera for camera in cameras if camera.image_path.stem in requested_stems]
        if len(selected) != len(requested_stems):
            available = ", ".join(camera.image_path.stem for camera in cameras)
            raise ValueError(
                f"Requested camera_image_stems={requested_stems!r} not all found. Available: {available}"
            )
        return selected, warnings

    requested_stem = str(config.get("single_camera_image_stem", "")).strip()
    if requested_stem:
        for camera in cameras:
            if camera.image_path.stem == requested_stem:
                return [camera], warnings
        available = ", ".join(camera.image_path.stem for camera in cameras)
        raise ValueError(
            f"Requested single_camera_image_stem={requested_stem!r} not found. Available: {available}"
        )
    return cameras, warnings


def _save_stage2_outputs(
    output_root: Path,
    camera_name: str,
    baked_hdr: np.ndarray,
    baked_uint8: np.ndarray,
    baked_uint16: np.ndarray | None,
    uv_mask: np.ndarray,
    valid_mask: np.ndarray,
    projected_pixels: np.ndarray,
    view_dot: np.ndarray,
) -> None:
    cv2.imwrite(
        str(output_root / "uv_spec_baked_single.png"),
        cv2.cvtColor(baked_uint8, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(output_root / "uv_spec_baked_single.hdr"),
        cv2.cvtColor(baked_hdr.astype(np.float32), cv2.COLOR_RGB2BGR),
    )
    if baked_uint16 is not None:
        cv2.imwrite(
            str(output_root / "uv_spec_baked_single_16bit.png"),
            cv2.cvtColor(baked_uint16, cv2.COLOR_RGB2BGR),
        )
    cv2.imwrite(
        str(output_root / "uv_valid_mask_single.png"),
        (valid_mask.astype(np.uint8) * 255),
    )
    cv2.imwrite(
        str(output_root / "uv_coverage_single.png"),
        (uv_mask.astype(np.uint8) * 255),
    )

    view_dot_img = np.clip((view_dot + 1.0) * 0.5, 0.0, 1.0)
    cv2.imwrite(
        str(output_root / "uv_viewdot_single.png"),
        (view_dot_img * 255.0).round().astype(np.uint8),
    )

    xy_debug = np.zeros((*uv_mask.shape, 3), dtype=np.uint8)
    if np.any(valid_mask):
        x = projected_pixels[:, :, 0]
        y = projected_pixels[:, :, 1]
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]
        x_norm = np.zeros_like(x, dtype=np.float32)
        y_norm = np.zeros_like(y, dtype=np.float32)
        x_range = max(float(x_valid.max() - x_valid.min()), 1.0)
        y_range = max(float(y_valid.max() - y_valid.min()), 1.0)
        x_norm[valid_mask] = ((x_valid - float(x_valid.min())) / x_range).astype(np.float32)
        y_norm[valid_mask] = ((y_valid - float(y_valid.min())) / y_range).astype(np.float32)
        xy_debug[:, :, 0] = (x_norm * 255.0).round().astype(np.uint8)
        xy_debug[:, :, 1] = (y_norm * 255.0).round().astype(np.uint8)
        xy_debug[:, :, 2] = valid_mask.astype(np.uint8) * 255
    cv2.imwrite(str(output_root / f"{camera_name}_uv_projected_xy_debug.png"), xy_debug)


def _write_log(
    output_root: Path,
    mesh: MeshData,
    camera,
    image: np.ndarray,
    uv_resolution: int,
    warnings: list[str],
    raster_mask: np.ndarray,
    valid_mask: np.ndarray,
    active_assumptions: list[str],
) -> None:
    lines = [
        "Stage: stage2_single_camera",
        f"Mesh: {mesh.path}",
        f"Vertices: {mesh.vertices.shape[0]}",
        f"Faces: {mesh.faces.shape[0]}",
        f"UV present: {mesh.uv is not None}",
        f"Camera: {camera.name}",
        f"Camera image: {camera.image_path}",
        f"Image size: {image.shape[1]}x{image.shape[0]}",
        f"UV resolution: {uv_resolution}",
        f"Covered texels: {int(raster_mask.sum())}",
        f"Valid texels: {int(valid_mask.sum())}",
        f"Valid ratio over covered texels: {float(valid_mask.sum()) / max(int(raster_mask.sum()), 1):.6f}",
        "Active assumptions:",
    ]
    lines.extend(f"- {item}" for item in active_assumptions)
    lines.extend(f"Warning: {message}" for message in warnings)
    log_path = output_root / "stage2_single_camera_log.txt"
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved log to: {log_path}")


if __name__ == "__main__":
    main()
