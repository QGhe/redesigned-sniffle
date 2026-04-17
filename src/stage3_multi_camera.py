"""Stage 3 multi-camera visibility and blending MVP."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .blender import best_view_blend, top2_blend, weighted_blend
from .camera_utils import Camera, build_disney_cameras, build_svoboda_cameras, camera_center_world, parse_render_config_overrides, project_points, undistort_image
from .io_utils import ensure_output_dir, load_image, load_yaml, resolve_path
from .main import apply_mesh_transform, apply_mesh_transform_to_vectors, build_image_lookup, load_calib_ball_mapping
from .mesh_utils import MeshData, load_mesh
from .projector import compute_front_face_visibility, inside_image_mask, project_uv_positions_to_camera, sample_image_bilinear
from .uv_rasterizer import rasterize_mesh_to_uv
from .visibility import (
    build_triangle_depth_buffer,
    build_vertex_depth_buffer,
    sample_depth_buffer,
    visibility_mask_from_depth,
)


@dataclass
class CameraBake:
    camera: Camera
    image: np.ndarray
    sampled_rgb_raw: np.ndarray
    sampled_rgb: np.ndarray
    base_mask: np.ndarray
    visibility_mask: np.ndarray
    front_face_mask: np.ndarray
    valid_mask: np.ndarray
    weight_map: np.ndarray
    edge_distance: np.ndarray
    spatial_prior: np.ndarray
    color_gain: np.ndarray
    depth_sampled: np.ndarray
    texel_depth: np.ndarray
    projected_pixels: np.ndarray
    image_mask: np.ndarray | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 3 multi-camera blending MVP.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage3_multi_camera.yaml"),
        help="Path to the Stage 3 YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))
    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))

    mesh = load_mesh(resolve_path(config["mesh_path"], root=project_root))
    transformed_mesh = _transform_mesh(mesh, config)
    cameras, warnings = _load_requested_cameras(config, project_root)
    uv_resolution = int(config.get("uv_resolution", 1024))
    mesh_scale_to_camera = float(config.get("mesh_scale_to_camera", 1.0))
    front_face_min_dot = float(config.get("front_face_min_dot", 0.15))
    front_face_cull = bool(config.get("front_face_cull", True))
    use_undistort = bool(config.get("use_undistort", False))
    normal_view_power = float(config.get("normal_view_power", 2.0))
    visibility_epsilon = float(config.get("visibility_epsilon", 8.0))
    visibility_max_dim = int(config.get("visibility_buffer_max_dim", 1536))
    visibility_mode = str(config.get("visibility_mode", "triangle_zbuffer"))
    blend_mode = str(config.get("blend_mode", "top2_blend"))
    weight_blur_sigma = float(config.get("weight_blur_sigma", 0.0))
    edge_weight_scale = float(config.get("edge_weight_scale", 24.0))
    edge_weight_power = float(config.get("edge_weight_power", 1.0))
    low_view_y_threshold = float(config.get("low_view_y_threshold", 200.0))
    lower_face_start = float(config.get("lower_face_start", 0.68))
    lower_face_end = float(config.get("lower_face_end", 0.9))
    low_view_boost = float(config.get("low_view_boost", 1.35))
    color_normalization_mode = str(config.get("color_normalization", "none"))
    reference_camera_stem = str(config.get("color_reference_camera", "auto"))
    color_gain_min = float(config.get("color_gain_min", 0.8))
    color_gain_max = float(config.get("color_gain_max", 1.25))
    hole_fill_mode = str(config.get("hole_fill_mode", "nearest_inpaint"))
    hole_fill_inpaint_radius = float(config.get("hole_fill_inpaint_radius", 3.0))
    preview_exposure_match = bool(config.get("preview_exposure_match", True))
    preview_stage2_dir = str(config.get("preview_stage2_dir", "output/stage2_single_camera"))
    preview_target_mean = float(config.get("preview_target_mean", 0.62))
    preview_gamma = float(config.get("preview_gamma", 0.85))
    preview_scale_min = float(config.get("preview_scale_min", 1.0))
    preview_scale_max = float(config.get("preview_scale_max", 1.8))
    diffuse_reference_path = str(config.get("diffuse_reference_path", "")).strip()
    diffuse_match_strength = float(config.get("diffuse_match_strength", 0.0))
    diffuse_match_blur_sigma = float(config.get("diffuse_match_blur_sigma", 9.0))
    uv_target_mask, uv_mask_debug = _load_uv_target_mask(config, project_root, uv_resolution)
    normal_reliability = _load_normal_reliability(config, project_root, uv_resolution)
    per_image_masks = _load_per_image_masks(config, project_root)

    raster = rasterize_mesh_to_uv(transformed_mesh, resolution=uv_resolution)
    raster_mask = raster.mask & uv_target_mask
    camera_bakes: list[CameraBake] = []

    for camera in cameras:
        image = load_image(camera.image_path)
        if use_undistort and camera.k is not None and camera.distortion is not None:
            image = undistort_image(image, camera)

        vertex_projected, vertex_in_front = project_points(
            transformed_mesh.vertices,
            camera=camera,
            mesh_scale_to_camera=mesh_scale_to_camera,
        )

        if visibility_mode == "triangle_zbuffer":
            depth_buffer = build_triangle_depth_buffer(
                vertices=transformed_mesh.vertices,
                faces=transformed_mesh.faces,
                camera=camera,
                projected_points=vertex_projected,
                in_front=vertex_in_front,
                image_shape=image.shape,
                image_max_dim=visibility_max_dim,
            )
        elif visibility_mode == "vertex_depth_buffer":
            depth_buffer = build_vertex_depth_buffer(
                vertices=transformed_mesh.vertices,
                camera=camera,
                projected_points=vertex_projected,
                in_front=vertex_in_front,
                image_shape=image.shape,
                image_max_dim=visibility_max_dim,
            )
        else:
            raise ValueError(f"Unsupported visibility_mode: {visibility_mode}")

        projected_pixels, in_front = project_uv_positions_to_camera(
            positions=raster.positions,
            mask=raster_mask,
            camera=camera,
            mesh_scale_to_camera=mesh_scale_to_camera,
        )
        inside = inside_image_mask(projected_pixels, image.shape)
        mask_allowed = _sample_image_mask(
            per_image_masks.get(camera.image_path.stem),
            projected_pixels,
            raster_mask,
            image.shape,
        )
        front_face, view_dot = compute_front_face_visibility(
            positions=raster.positions,
            normals=raster.normals,
            mask=raster_mask,
            camera=camera,
            min_dot=front_face_min_dot,
        )
        sampled_depth = sample_depth_buffer(depth_buffer, projected_pixels)
        texel_camera_depth = _camera_space_depth(raster.positions, camera, mesh_scale_to_camera)
        base_mask = raster_mask & in_front & inside & mask_allowed
        visibility = visibility_mask_from_depth(
            sampled_depth=sampled_depth,
            texel_depth=texel_camera_depth,
            base_mask=base_mask,
            epsilon=visibility_epsilon,
        )

        valid = base_mask & visibility
        if front_face_cull:
            valid = valid & front_face

        sampled_rgb = sample_image_bilinear(image, projected_pixels, valid)
        weight_map = np.zeros(raster.mask.shape, dtype=np.float32)
        positive_view = np.clip(view_dot, 0.0, 1.0)
        weight_map[valid] = np.power(positive_view[valid], normal_view_power, dtype=np.float32)
        weight_map[valid] *= normal_reliability[valid]
        edge_distance = _compute_edge_distance(valid)
        spatial_prior = _compute_spatial_prior(
            valid_mask=valid,
            camera=camera,
            low_view_y_threshold=low_view_y_threshold,
            lower_face_start=lower_face_start,
            lower_face_end=lower_face_end,
            low_view_boost=low_view_boost,
        )
        weight_map[valid] *= _edge_weight_from_distance(
            edge_distance=edge_distance,
            scale=edge_weight_scale,
            power=edge_weight_power,
        )[valid]
        weight_map[valid] *= spatial_prior[valid]
        camera_bakes.append(
            CameraBake(
                camera=camera,
                image=image,
                sampled_rgb_raw=sampled_rgb.copy(),
                sampled_rgb=sampled_rgb,
                base_mask=base_mask,
                visibility_mask=visibility,
                front_face_mask=front_face,
                valid_mask=valid,
                weight_map=weight_map,
                edge_distance=edge_distance,
                spatial_prior=spatial_prior,
                color_gain=np.ones(3, dtype=np.float32),
                depth_sampled=sampled_depth,
                texel_depth=texel_camera_depth,
                projected_pixels=projected_pixels,
                image_mask=per_image_masks.get(camera.image_path.stem),
            )
        )

    color_logs = _normalize_camera_samples(
        camera_bakes=camera_bakes,
        mode=color_normalization_mode,
        reference_camera_stem=reference_camera_stem,
        gain_min=color_gain_min,
        gain_max=color_gain_max,
    )

    samples = np.stack([item.sampled_rgb for item in camera_bakes], axis=0)
    weights = np.stack([item.weight_map for item in camera_bakes], axis=0)
    valid = np.stack([item.valid_mask for item in camera_bakes], axis=0)
    if weight_blur_sigma > 0.0:
        weights = _smooth_camera_weights(weights=weights, valid=valid, sigma=weight_blur_sigma)

    if blend_mode == "best_view":
        baked_rgb, best_index = best_view_blend(samples, weights, valid)
    elif blend_mode == "weighted":
        baked_rgb, best_index = weighted_blend(samples, weights, valid)
    elif blend_mode == "top2_blend":
        baked_rgb, best_index = top2_blend(samples, weights, valid)
    else:
        raise ValueError(f"Unsupported blend_mode: {blend_mode}")

    coverage = valid.sum(axis=0).astype(np.uint8)
    confidence = weights.sum(axis=0).astype(np.float32)
    confidence = confidence / max(float(confidence.max()), 1e-8)
    valid_any = np.any(valid, axis=0)
    baked_rgb = _align_bake_to_diffuse(
        baked_rgb=baked_rgb,
        valid_mask=valid_any,
        target_mask=raster_mask,
        project_root=project_root,
        diffuse_reference_path=diffuse_reference_path,
        strength=diffuse_match_strength,
        blur_sigma=diffuse_match_blur_sigma,
    )

    _save_outputs(
        output_root=output_root,
        baked_rgb=baked_rgb,
        coverage=coverage,
        confidence=confidence,
        best_index=best_index,
        camera_bakes=camera_bakes,
        camera_names=[item.camera.image_path.stem for item in camera_bakes],
        uv_mask=raster_mask,
        uv_mask_debug=uv_mask_debug,
        normal_reliability=normal_reliability,
        hole_fill_mode=hole_fill_mode,
        hole_fill_inpaint_radius=hole_fill_inpaint_radius,
        project_root=project_root,
        preview_exposure_match=preview_exposure_match,
        preview_stage2_dir=preview_stage2_dir,
        preview_target_mean=preview_target_mean,
        preview_gamma=preview_gamma,
        preview_scale_min=preview_scale_min,
        preview_scale_max=preview_scale_max,
    )
    _write_log(
        output_root=output_root,
        mesh=transformed_mesh,
        camera_bakes=camera_bakes,
        warnings=warnings,
        config=config,
        uv_resolution=uv_resolution,
        coverage=coverage,
        confidence=confidence,
        uv_mask_pixels=int(raster_mask.sum()),
        image_preference=str(config.get("image_preference", "reference_jpg")),
        per_image_mask_count=len(per_image_masks),
        visibility_mode=visibility_mode,
        color_logs=color_logs,
        weight_blur_sigma=weight_blur_sigma,
        preview_exposure_match=preview_exposure_match,
        preview_stage2_dir=preview_stage2_dir,
        preview_target_mean=preview_target_mean,
        preview_gamma=preview_gamma,
        diffuse_reference_path=diffuse_reference_path,
        diffuse_match_strength=diffuse_match_strength,
    )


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


def _load_requested_cameras(config: dict[str, object], project_root: Path) -> tuple[list[Camera], list[str]]:
    image_lookup = build_image_lookup(config, project_root=project_root)
    camera_source = str(config.get("camera_source", "disney_cam_res_mat"))
    camera_dir = resolve_path(config["camera_dir"], root=project_root)
    camera_mat_dir = resolve_path(config["camera_mat_dir"], root=project_root)
    render_config_dir = resolve_path(config["render_config_dir"], root=project_root)
    calibration_dir = resolve_path(config["calibration_dir"], root=project_root)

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

    requested_stems = config.get("camera_image_stems")
    if isinstance(requested_stems, list) and requested_stems:
        selected = [camera for camera in cameras if camera.image_path.stem in requested_stems]
        if len(selected) != len(requested_stems):
            available = ", ".join(camera.image_path.stem for camera in cameras)
            raise ValueError(
                f"Requested camera_image_stems={requested_stems!r} not all found. Available: {available}"
            )
        return selected, warnings
    return cameras, warnings


def _save_outputs(
    output_root: Path,
    baked_rgb: np.ndarray,
    coverage: np.ndarray,
    confidence: np.ndarray,
    best_index: np.ndarray,
    camera_bakes: list[CameraBake],
    camera_names: list[str],
    uv_mask: np.ndarray,
    uv_mask_debug: np.ndarray,
    normal_reliability: np.ndarray,
    hole_fill_mode: str,
    hole_fill_inpaint_radius: float,
    project_root: Path,
    preview_exposure_match: bool,
    preview_stage2_dir: str,
    preview_target_mean: float,
    preview_gamma: float,
    preview_scale_min: float,
    preview_scale_max: float,
) -> None:
    valid_any = np.any(np.stack([item.valid_mask for item in camera_bakes], axis=0), axis=0)
    raw_uint8 = (np.clip(baked_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    filled_rgb = _fill_rgb_holes(
        baked_rgb,
        known_mask=valid_any,
        target_mask=uv_mask,
        mode=hole_fill_mode,
        inpaint_radius=hole_fill_inpaint_radius,
    )
    filled_uint8 = (np.clip(filled_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    cv2.imwrite(str(output_root / "uv_spec_baked_raw.png"), cv2.cvtColor(raw_uint8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_spec_baked.png"), cv2.cvtColor(filled_uint8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_coverage.png"), _normalize_to_uint8(coverage.astype(np.float32)))
    cv2.imwrite(str(output_root / "uv_confidence.png"), _normalize_to_uint8(confidence))
    cv2.imwrite(str(output_root / "uv_target_mask.png"), uv_mask_debug)
    cv2.imwrite(str(output_root / "uv_geometry_mask.png"), (uv_mask.astype(np.uint8) * 255))
    cv2.imwrite(str(output_root / "uv_normal_reliability.png"), _normalize_to_uint8(normal_reliability))
    if preview_exposure_match:
        preview_outputs = _build_stage3_preview_outputs(
            project_root=project_root,
            filled_rgb=filled_rgb,
            raw_rgb=baked_rgb,
            geometry_mask=uv_mask,
            stage2_dir=preview_stage2_dir,
            fallback_target_mean=preview_target_mean,
            gamma=preview_gamma,
            scale_min=preview_scale_min,
            scale_max=preview_scale_max,
            camera_names=camera_names,
        )
        cv2.imwrite(
            str(output_root / "uv_spec_baked_preview_exposure_match.png"),
            cv2.cvtColor(preview_outputs["filled_exposure_match"], cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(output_root / "uv_spec_baked_preview_exposure_gamma.png"),
            cv2.cvtColor(preview_outputs["filled_exposure_gamma"], cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(output_root / "uv_spec_baked_raw_preview_exposure_gamma.png"),
            cv2.cvtColor(preview_outputs["raw_exposure_gamma"], cv2.COLOR_RGB2BGR),
        )

    seam_debug = np.zeros((*best_index.shape, 3), dtype=np.uint8)
    colors = np.array(
        [
            [255, 64, 64],
            [64, 255, 64],
            [64, 128, 255],
            [255, 192, 64],
            [255, 64, 192],
            [64, 255, 255],
        ],
        dtype=np.uint8,
    )
    for idx in range(len(camera_names)):
        seam_debug[best_index == idx] = colors[idx % len(colors)]
    seam_debug[~valid_any] = 0
    cv2.imwrite(str(output_root / "seam_debug.png"), cv2.cvtColor(seam_debug, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_seam_debug.png"), cv2.cvtColor(seam_debug, cv2.COLOR_RGB2BGR))

    labels = [f"{index}:{name}" for index, name in enumerate(camera_names)]
    (output_root / "camera_index_legend.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")

    per_camera_dir = ensure_output_dir(output_root / "per_camera")
    for item in camera_bakes:
        stem = item.camera.image_path.stem
        sampled_raw_uint8 = (np.clip(item.sampled_rgb_raw, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        sampled_uint8 = (np.clip(item.sampled_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_uv_bake_raw.png"),
            cv2.cvtColor(sampled_raw_uint8, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_uv_bake.png"),
            cv2.cvtColor(sampled_uint8, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_uv_coverage.png"),
            (item.base_mask.astype(np.uint8) * 255),
        )
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_visibility_mask.png"),
            (item.visibility_mask.astype(np.uint8) * 255),
        )
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_edge_weight.png"),
            _normalize_to_uint8(item.edge_distance),
        )
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_spatial_prior.png"),
            _normalize_to_uint8(item.spatial_prior),
        )
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_front_face_mask.png"),
            (item.front_face_mask.astype(np.uint8) * 255),
        )
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_valid_mask.png"),
            (item.valid_mask.astype(np.uint8) * 255),
        )
        depth_debug = np.abs(item.depth_sampled - item.texel_depth)
        depth_debug[~item.base_mask] = 0.0
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_depth_debug.png"),
            _normalize_to_uint8(depth_debug),
        )
        cv2.imwrite(
            str(per_camera_dir / f"{stem}_sampled.png"),
            cv2.cvtColor(sampled_uint8, cv2.COLOR_RGB2BGR),
        )
        if item.image_mask is not None:
            cv2.imwrite(
                str(per_camera_dir / f"{stem}_image_mask.png"),
                (item.image_mask.astype(np.uint8) * 255),
            )


def _write_log(
    output_root: Path,
    mesh: MeshData,
    camera_bakes: list[CameraBake],
    warnings: list[str],
    config: dict[str, object],
    uv_resolution: int,
    coverage: np.ndarray,
    confidence: np.ndarray,
    uv_mask_pixels: int,
    image_preference: str,
    per_image_mask_count: int,
    visibility_mode: str,
    color_logs: list[str],
    weight_blur_sigma: float,
    preview_exposure_match: bool,
    preview_stage2_dir: str,
    preview_target_mean: float,
    preview_gamma: float,
    diffuse_reference_path: str,
    diffuse_match_strength: float,
) -> None:
    lines = [
        "Stage: stage3_multi_camera",
        f"Mesh: {mesh.path}",
        f"Vertices: {mesh.vertices.shape[0]}",
        f"Faces: {mesh.faces.shape[0]}",
        f"UV present: {mesh.uv is not None}",
        f"UV resolution: {uv_resolution}",
        f"Camera source: {config.get('camera_source', 'disney_cam_res_mat')}",
        f"Image preference: {image_preference}",
        f"Blend mode: {config.get('blend_mode', 'top2_blend')}",
        f"Normal-view power: {config.get('normal_view_power', 2.0)}",
        f"Visibility epsilon: {config.get('visibility_epsilon', 8.0)}",
        f"Visibility mode: {visibility_mode}",
        f"Weight blur sigma: {weight_blur_sigma}",
        f"Preview exposure match: {preview_exposure_match}",
        f"Preview stage2 dir: {preview_stage2_dir}",
        f"Preview target mean: {preview_target_mean}",
        f"Preview gamma: {preview_gamma}",
        f"Edge weight scale: {config.get('edge_weight_scale', 24.0)}",
        f"Edge weight power: {config.get('edge_weight_power', 1.0)}",
        f"Low-view Y threshold: {config.get('low_view_y_threshold', 200.0)}",
        f"Low-view boost: {config.get('low_view_boost', 1.35)}",
        f"UV target mask texels: {uv_mask_pixels}",
        f"Per-image masks loaded: {per_image_mask_count}",
        f"Coverage max cameras: {int(coverage.max())}",
        f"Coverage nonzero texels: {int((coverage > 0).sum())}",
        f"Confidence nonzero texels: {int((confidence > 0).sum())}",
        f"Diffuse reference path: {diffuse_reference_path or 'disabled'}",
        f"Diffuse match strength: {diffuse_match_strength}",
        "Active assumptions:",
        "- camera_convention=world_to_camera",
        "- uv_origin=image_rows_use_top_to_bottom_with_v_flipped_from_uv_space",
        f"- visibility={visibility_mode}",
        "- weights=visibility*max(dot(n,v),0)^p",
        "- uv_target_mask=textureComplete masks resized into current UV resolution",
        "- medium_normal is used only as a UV-space reliability hint, not as a physically trusted world normal",
        "- per-image masks exclude known bad sampling regions in each source camera image",
    ]
    for item in camera_bakes:
        lines.append(
            f"{item.camera.image_path.stem}: base_texels={int(item.base_mask.sum())}, "
            f"visibility_texels={int((item.base_mask & item.visibility_mask).sum())}, "
            f"front_face_texels={int((item.base_mask & item.front_face_mask).sum())}, "
            f"valid_texels={int(item.valid_mask.sum())}, "
            f"color_gain={[round(float(v), 4) for v in item.color_gain]}, "
            f"edge_mean={round(float(item.edge_distance[item.valid_mask].mean()), 3) if np.any(item.valid_mask) else 0.0}, "
            f"prior_mean={round(float(item.spatial_prior[item.valid_mask].mean()), 3) if np.any(item.valid_mask) else 0.0}"
        )
    lines.extend(color_logs)
    lines.extend(f"Warning: {message}" for message in warnings)
    log_path = output_root / "stage3_log.txt"
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved log to: {log_path}")


def _normalize_camera_samples(
    camera_bakes: list[CameraBake],
    mode: str,
    reference_camera_stem: str,
    gain_min: float,
    gain_max: float,
) -> list[str]:
    if mode == "none" or not camera_bakes:
        return [f"Color normalization: disabled (mode={mode})"]

    if reference_camera_stem and reference_camera_stem != "auto":
        ref_index = next(
            (
                index
                for index, item in enumerate(camera_bakes)
                if item.camera.image_path.stem == reference_camera_stem
            ),
            None,
        )
        if ref_index is None:
            ref_index = int(np.argmax([item.valid_mask.sum() for item in camera_bakes]))
    else:
        ref_index = int(np.argmax([item.valid_mask.sum() for item in camera_bakes]))

    reference = camera_bakes[ref_index]
    logs = [
        f"Color normalization: mode={mode}, reference={reference.camera.image_path.stem}"
    ]
    reference_rgb = reference.sampled_rgb_raw

    for index, item in enumerate(camera_bakes):
        gain = np.ones(3, dtype=np.float32)
        if index != ref_index:
            overlap = reference.valid_mask & item.valid_mask
            if int(overlap.sum()) >= 2048:
                ref_vals = reference_rgb[overlap]
                cur_vals = item.sampled_rgb_raw[overlap]
                finite = np.all(np.isfinite(ref_vals), axis=1) & np.all(np.isfinite(cur_vals), axis=1)
                non_dark = (np.mean(cur_vals, axis=1) > 1e-3) & (np.mean(ref_vals, axis=1) > 1e-3)
                keep = finite & non_dark
                if int(keep.sum()) >= 1024:
                    ref_vals = ref_vals[keep]
                    cur_vals = cur_vals[keep]
                    ratios = ref_vals / np.maximum(cur_vals, 1e-4)
                    gain = np.median(ratios, axis=0).astype(np.float32)
                    gain = np.clip(gain, gain_min, gain_max)
                    item.sampled_rgb = np.clip(
                        item.sampled_rgb_raw * gain.reshape(1, 1, 3),
                        0.0,
                        None,
                    ).astype(np.float32)
                    logs.append(
                        f"Color normalization overlap {item.camera.image_path.stem}: "
                        f"overlap_texels={int(overlap.sum())}, gain={[round(float(v), 4) for v in gain]}"
                    )
                else:
                    logs.append(
                        f"Color normalization overlap {item.camera.image_path.stem}: insufficient_filtered_overlap={int(keep.sum())}"
                    )
            else:
                logs.append(
                    f"Color normalization overlap {item.camera.image_path.stem}: insufficient_overlap={int(overlap.sum())}"
                )
        item.color_gain = gain.astype(np.float32)
    return logs


def _smooth_camera_weights(weights: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    smoothed = weights.astype(np.float32).copy()
    for index in range(weights.shape[0]):
        weight_map = weights[index].astype(np.float32)
        valid_map = valid[index].astype(np.float32)
        blurred_weight = cv2.GaussianBlur(weight_map, (0, 0), sigmaX=sigma, sigmaY=sigma)
        blurred_valid = cv2.GaussianBlur(valid_map, (0, 0), sigmaX=sigma, sigmaY=sigma)
        normalized = np.zeros_like(weight_map, dtype=np.float32)
        can_use = blurred_valid > 1e-6
        normalized[can_use] = blurred_weight[can_use] / blurred_valid[can_use]
        smoothed[index] = normalized * valid[index].astype(np.float32)
    return smoothed


def _compute_edge_distance(valid_mask: np.ndarray) -> np.ndarray:
    if not np.any(valid_mask):
        return np.zeros(valid_mask.shape, dtype=np.float32)
    distance = cv2.distanceTransform(valid_mask.astype(np.uint8), cv2.DIST_L2, 5)
    return distance.astype(np.float32)


def _edge_weight_from_distance(edge_distance: np.ndarray, scale: float, power: float) -> np.ndarray:
    if scale <= 1e-6:
        return np.ones(edge_distance.shape, dtype=np.float32)
    normalized = edge_distance / (edge_distance + scale)
    normalized = np.clip(normalized, 0.0, 1.0)
    if power != 1.0:
        normalized = np.power(normalized, power, dtype=np.float32)
    return np.clip(normalized, 1e-3, 1.0).astype(np.float32)


def _compute_spatial_prior(
    valid_mask: np.ndarray,
    camera: Camera,
    low_view_y_threshold: float,
    lower_face_start: float,
    lower_face_end: float,
    low_view_boost: float,
) -> np.ndarray:
    prior = np.ones(valid_mask.shape, dtype=np.float32)
    center = camera_center_world(camera)
    if center is None or center[1] <= low_view_y_threshold:
        return prior

    h, w = valid_mask.shape
    y = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(h, 1)
    if lower_face_end <= lower_face_start:
        lower_face_end = lower_face_start + 1e-3
    t = np.clip((y - lower_face_start) / (lower_face_end - lower_face_start), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    prior = 1.0 + (low_view_boost - 1.0) * t
    prior = np.broadcast_to(prior, valid_mask.shape).astype(np.float32)
    return prior


def _align_bake_to_diffuse(
    baked_rgb: np.ndarray,
    valid_mask: np.ndarray,
    target_mask: np.ndarray,
    project_root: Path,
    diffuse_reference_path: str,
    strength: float,
    blur_sigma: float,
) -> np.ndarray:
    if strength <= 0.0 or not diffuse_reference_path:
        return baked_rgb
    reference_path = resolve_path(diffuse_reference_path, root=project_root)
    if not reference_path.exists():
        return baked_rgb

    reference_rgb = load_image(reference_path)
    reference_rgb = cv2.resize(
        reference_rgb.astype(np.float32),
        (baked_rgb.shape[1], baked_rgb.shape[0]),
        interpolation=cv2.INTER_AREA,
    )
    if reference_rgb.dtype.kind != "f":
        reference_rgb = reference_rgb.astype(np.float32) / 255.0
    else:
        reference_rgb = np.clip(reference_rgb.astype(np.float32), 0.0, 1.0)

    baked_blur = cv2.GaussianBlur(baked_rgb.astype(np.float32), (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    ref_blur = cv2.GaussianBlur(reference_rgb.astype(np.float32), (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    calibration_mask = valid_mask & target_mask
    if int(calibration_mask.sum()) < 2048:
        return baked_rgb

    corrected = baked_rgb.astype(np.float32).copy()
    for channel in range(3):
        source_values = baked_blur[:, :, channel][calibration_mask]
        target_values = ref_blur[:, :, channel][calibration_mask]
        source_mean = float(np.mean(source_values))
        source_std = float(np.std(source_values))
        target_mean = float(np.mean(target_values))
        target_std = float(np.std(target_values))
        gain = np.clip(target_std / max(source_std, 1e-4), 0.8, 1.25)
        bias = target_mean - gain * source_mean
        gain = 1.0 + (gain - 1.0) * strength
        bias = bias * strength
        corrected[:, :, channel] = corrected[:, :, channel] * gain + bias

    corrected = np.clip(corrected, 0.0, 1.0)
    corrected[~target_mask] = 0.0
    return corrected


def _build_stage3_preview_outputs(
    project_root: Path,
    filled_rgb: np.ndarray,
    raw_rgb: np.ndarray,
    geometry_mask: np.ndarray,
    stage2_dir: str,
    fallback_target_mean: float,
    gamma: float,
    scale_min: float,
    scale_max: float,
    camera_names: list[str],
) -> dict[str, np.ndarray]:
    target_mean = _estimate_stage2_target_mean(
        project_root=project_root,
        stage2_dir=stage2_dir,
        fallback_target_mean=fallback_target_mean,
        camera_names=camera_names,
    )
    current_mean = float(filled_rgb[geometry_mask].mean()) if np.any(geometry_mask) else fallback_target_mean
    scale = np.clip(target_mean / max(current_mean, 1e-6), scale_min, scale_max)

    filled_exposure = np.clip(filled_rgb * scale, 0.0, 1.0)
    filled_gamma = np.power(np.clip(filled_exposure, 0.0, 1.0), gamma)
    raw_gamma = np.power(np.clip(raw_rgb * scale, 0.0, 1.0), gamma)

    filled_exposure[~geometry_mask] = 0.0
    filled_gamma[~geometry_mask] = 0.0
    raw_gamma[~geometry_mask] = 0.0

    return {
        "filled_exposure_match": (filled_exposure * 255.0).round().astype(np.uint8),
        "filled_exposure_gamma": (filled_gamma * 255.0).round().astype(np.uint8),
        "raw_exposure_gamma": (raw_gamma * 255.0).round().astype(np.uint8),
    }


def _estimate_stage2_target_mean(
    project_root: Path,
    stage2_dir: str,
    fallback_target_mean: float,
    camera_names: list[str],
) -> float:
    stage2_root = resolve_path(stage2_dir, root=project_root)
    means: list[float] = []
    for stem in camera_names:
        image_path = stage2_root / stem / "uv_spec_baked_single.png"
        valid_path = stage2_root / stem / "uv_valid_mask_single.png"
        if not image_path.exists() or not valid_path.exists():
            continue
        image = cv2.cvtColor(cv2.imread(str(image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        valid = cv2.imread(str(valid_path), cv2.IMREAD_GRAYSCALE) > 0
        if np.any(valid):
            means.append(float(image[valid].mean()))
    if not means:
        return fallback_target_mean
    return float(np.mean(means))


def _normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    finite = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    max_value = float(finite.max())
    if max_value <= 1e-8:
        return np.zeros(finite.shape, dtype=np.uint8)
    return np.clip((finite / max_value) * 255.0, 0.0, 255.0).astype(np.uint8)


def _fill_rgb_holes(
    image: np.ndarray,
    known_mask: np.ndarray,
    target_mask: np.ndarray,
    mode: str,
    inpaint_radius: float,
) -> np.ndarray:
    filled = image.astype(np.float32).copy()
    holes = target_mask & ~known_mask
    if not np.any(holes) or not np.any(known_mask):
        filled[~target_mask] = 0.0
        return filled

    if mode in {"nearest", "nearest_inpaint"}:
        source = np.where(known_mask, 0, 255).astype(np.uint8)
        _, labels = cv2.distanceTransformWithLabels(
            source,
            distanceType=cv2.DIST_L2,
            maskSize=5,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        known_coords = np.column_stack(np.where(known_mask))
        hole_coords = np.column_stack(np.where(holes))
        label_ids = labels[holes].astype(np.int64) - 1
        valid_ids = (label_ids >= 0) & (label_ids < len(known_coords))
        if np.any(valid_ids):
            dest = hole_coords[valid_ids]
            nearest = known_coords[label_ids[valid_ids]]
            filled[dest[:, 0], dest[:, 1]] = image[nearest[:, 0], nearest[:, 1]]

    if mode in {"nearest_inpaint", "inpaint"}:
        inpaint_mask = (holes.astype(np.uint8) * 255)
        filled_u8 = (np.clip(filled, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        inpainted = cv2.inpaint(
            cv2.cvtColor(filled_u8, cv2.COLOR_RGB2BGR),
            inpaint_mask,
            inpaint_radius,
            cv2.INPAINT_TELEA,
        )
        filled = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        filled[known_mask] = image[known_mask]

    if mode == "box":
        known = known_mask.astype(np.float32).copy()
        kernel = (5, 5)
        for _ in range(48):
            missing = target_mask & (known < 0.5)
            if not np.any(missing):
                break
            count = cv2.boxFilter(known, ddepth=-1, ksize=kernel, normalize=False)
            can_fill = missing & (count > 0.0)
            if not np.any(can_fill):
                break
            for channel in range(3):
                channel_sum = cv2.boxFilter(filled[:, :, channel], ddepth=-1, ksize=kernel, normalize=False)
                filled[:, :, channel][can_fill] = channel_sum[can_fill] / count[can_fill]
            known[can_fill] = 1.0

    filled[~target_mask] = 0.0
    return filled


def _load_uv_target_mask(config: dict[str, object], project_root: Path, uv_resolution: int) -> tuple[np.ndarray, np.ndarray]:
    primary_path_value = config.get("uv_mask_path")
    if not primary_path_value:
        mask = np.ones((uv_resolution, uv_resolution), dtype=bool)
        return mask, np.full((uv_resolution, uv_resolution), 255, dtype=np.uint8)
    primary_path = resolve_path(primary_path_value, root=project_root)
    if not primary_path.exists():
        mask = np.ones((uv_resolution, uv_resolution), dtype=bool)
        return mask, np.full((uv_resolution, uv_resolution), 255, dtype=np.uint8)

    primary_image = cv2.imread(str(primary_path), cv2.IMREAD_GRAYSCALE)
    merged = cv2.resize(primary_image, (uv_resolution, uv_resolution), interpolation=cv2.INTER_NEAREST) > 127

    # The helper masks appear to be much stricter than the main UV face mask for
    # this dataset, so we currently keep them as future debug references rather
    # than hard-intersecting them into the target area.
    erode_radius = int(config.get("uv_mask_erode", 1))
    if erode_radius > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_radius * 2 + 1, erode_radius * 2 + 1))
        merged = cv2.erode(merged.astype(np.uint8) * 255, kernel, iterations=1) > 0
    return merged, (merged.astype(np.uint8) * 255)


def _load_normal_reliability(config: dict[str, object], project_root: Path, uv_resolution: int) -> np.ndarray:
    normal_path_value = config.get("medium_normal_path")
    if not normal_path_value:
        return np.ones((uv_resolution, uv_resolution), dtype=np.float32)
    normal_path = resolve_path(normal_path_value, root=project_root)
    if not normal_path.exists():
        return np.ones((uv_resolution, uv_resolution), dtype=np.float32)

    normal_image = cv2.imread(str(normal_path), cv2.IMREAD_COLOR)
    resized = cv2.resize(normal_image, (uv_resolution, uv_resolution), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    magnitude = np.linalg.norm(rgb, axis=2)
    non_black = np.clip((magnitude - 0.05) / 0.2, 0.0, 1.0)
    z_hint = np.clip(rgb[:, :, 2], 0.0, 1.0)
    reliability = np.clip(0.35 + 0.65 * non_black * z_hint, 0.0, 1.0)
    return reliability.astype(np.float32)


def _load_per_image_masks(config: dict[str, object], project_root: Path) -> dict[str, np.ndarray]:
    mask_dir_value = config.get("per_image_mask_dir")
    if not mask_dir_value:
        return {}
    mask_dir = resolve_path(mask_dir_value, root=project_root)
    if not mask_dir.exists():
        return {}

    masks: dict[str, np.ndarray] = {}
    for path in sorted(mask_dir.glob("*_mask.png")):
        stem = path.stem[:-5] if path.stem.endswith("_mask") else path.stem
        if not stem.endswith("_IMG"):
            candidate = f"{stem}_IMG"
            jpg_candidate = mask_dir / f"{candidate}.jpg"
            if jpg_candidate.exists():
                stem = candidate
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        masks[stem] = image > 127
    return masks


def _sample_image_mask(
    image_mask: np.ndarray | None,
    projected_pixels: np.ndarray,
    uv_mask: np.ndarray,
    image_shape: tuple[int, int, int],
) -> np.ndarray:
    if image_mask is None:
        return np.ones(uv_mask.shape, dtype=bool)
    mask_float = image_mask.astype(np.float32)
    sampled = cv2.remap(
        mask_float,
        projected_pixels[:, :, 0].astype(np.float32),
        projected_pixels[:, :, 1].astype(np.float32),
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    allowed = sampled > 0.5
    allowed[~uv_mask] = False
    return allowed


def _camera_space_depth(positions: np.ndarray, camera: Camera, mesh_scale_to_camera: float) -> np.ndarray:
    scaled = positions.astype(np.float64) * float(mesh_scale_to_camera)
    if camera.rotation is not None:
        rotation = camera.rotation
    elif camera.rvec is not None:
        rotation, _ = cv2.Rodrigues(camera.rvec)
    else:
        raise ValueError(f"Camera {camera.name} is missing rotation information.")
    if camera.tvec is None:
        raise ValueError(f"Camera {camera.name} is missing translation information.")
    camera_space = scaled @ rotation.T + camera.tvec.reshape(1, 1, 3)
    return camera_space[:, :, 2].astype(np.float32)


if __name__ == "__main__":
    main()
