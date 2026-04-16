"""Stage 1 CLI: load dataset assets and save reprojection overlays."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import yaml

from .camera_utils import (
    build_disney_cameras,
    build_svoboda_cameras,
    camera_center_world,
    parse_render_config_overrides,
    project_points,
    undistort_image,
)
from .debug_utils import make_overlay, save_comparison_strip, save_overlay
from .io_utils import ensure_output_dir, glob_paths, load_image, load_yaml, resolve_path
from .mesh_utils import load_mesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 1 reprojection debug.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sample_config.yaml"),
        help="Path to the Stage 1 YAML config.",
    )
    return parser.parse_args()


def build_image_lookup(config: dict[str, object], project_root: Path) -> dict[str, Path]:
    preference = str(config.get("image_preference", "reference_jpg"))
    hdr_dir = resolve_path(config["specular_hdr_dir"], root=project_root)
    jpg_dir = resolve_path(config["reference_jpg_dir"], root=project_root)

    lookup: dict[str, Path] = {}
    for hdr_path in sorted(hdr_dir.glob("*.hdr")):
        jpg_name = f"{hdr_path.stem}.jpg"
        jpg_path = jpg_dir / jpg_name
        if preference == "reference_jpg" and jpg_path.exists():
            lookup[jpg_name] = jpg_path
        elif preference == "specular_hdr":
            lookup[jpg_name] = hdr_path
        else:
            lookup[jpg_name] = jpg_path if jpg_path.exists() else hdr_path
    return lookup


def load_calib_ball_mapping(path: Path) -> dict[str, int]:
    raw_text = path.read_text(encoding="utf-8")
    if raw_text.startswith("%YAML:1.0"):
        raw_text = raw_text.split("\n", 1)[1]
    data = yaml.safe_load(raw_text)
    names = data.get("img_name", [])
    mapping: dict[str, int] = {}
    for index, item in enumerate(names):
        base = str(item)
        if base.endswith("_0"):
            image_name = f"{base[:-2]}_IMG.jpg"
        else:
            image_name = f"{base}_IMG.jpg"
        mapping[image_name] = index
    return mapping


def apply_mesh_transform(vertices: np.ndarray, config: dict[str, object]) -> np.ndarray:
    transformed = np.asarray(vertices, dtype=np.float64).copy()
    rotation_deg = np.asarray(config.get("mesh_rotation_xyz_deg", [0.0, 0.0, 0.0]), dtype=np.float64)
    translation = np.asarray(config.get("mesh_translation_xyz", [0.0, 0.0, 0.0]), dtype=np.float64)
    rx, ry, rz = np.deg2rad(rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    rotation = rot_z @ rot_y @ rot_x
    transformed = transformed @ rotation.T
    transformed = transformed + translation[None, :]
    return transformed


def apply_mesh_transform_to_vectors(vectors: np.ndarray, config: dict[str, object]) -> np.ndarray:
    transformed = np.asarray(vectors, dtype=np.float64).copy()
    rotation_deg = np.asarray(config.get("mesh_rotation_xyz_deg", [0.0, 0.0, 0.0]), dtype=np.float64)
    rx, ry, rz = np.deg2rad(rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    rotation = rot_z @ rot_y @ rot_x
    transformed = transformed @ rotation.T
    norms = np.linalg.norm(transformed, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return transformed / norms


def front_face_mask(
    vertices: np.ndarray,
    normals: np.ndarray | None,
    camera,
    min_dot: float,
) -> np.ndarray:
    if normals is None:
        return np.ones(vertices.shape[0], dtype=bool)
    center = camera_center_world(camera)
    if center is None:
        return np.ones(vertices.shape[0], dtype=bool)
    view_dirs = center[None, :] - vertices
    norms = np.linalg.norm(view_dirs, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    view_dirs = view_dirs / norms
    dots = np.sum(normals * view_dirs, axis=1)
    return dots >= float(min_dot)


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))

    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))
    mesh = load_mesh(resolve_path(config["mesh_path"], root=project_root))
    transformed_vertices = apply_mesh_transform(mesh.vertices, config)
    transformed_normals = None
    if hasattr(mesh, "vertices"):
        raw_mesh = load_mesh(resolve_path(config["mesh_path"], root=project_root))
        try:
            import trimesh as _trimesh

            mesh_obj = _trimesh.load(resolve_path(config["mesh_path"], root=project_root), process=False, force="mesh")
            transformed_normals = apply_mesh_transform_to_vectors(np.asarray(mesh_obj.vertex_normals, dtype=np.float64), config)
        except Exception:
            transformed_normals = None
    diffuse_tiles = glob_paths(str(config["diffuse_glob"]), root=project_root)
    image_lookup = build_image_lookup(config, project_root=project_root)
    camera_source = str(config.get("camera_source", "disney_cam_res"))
    reference_render_dir = resolve_path(config["reference_render_dir"], root=project_root)

    camera_dir = resolve_path(config["camera_dir"], root=project_root)
    camera_mat_dir = resolve_path(config["camera_mat_dir"], root=project_root)
    render_config_dir = resolve_path(config["render_config_dir"], root=project_root)
    calibration_dir = resolve_path(config["calibration_dir"], root=project_root)
    warnings: list[str] = []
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
        raise RuntimeError("No camera/image pairs were found in the working dataset.")

    max_vertices = int(config.get("max_debug_vertices", 15000))
    point_radius = int(config.get("overlay_point_radius", 2))
    point_color_bgr = tuple(int(v) for v in config.get("overlay_point_color_bgr", [0, 255, 0]))
    mesh_scale_to_camera = float(config.get("mesh_scale_to_camera", 1.0))
    use_undistort = bool(config.get("use_undistort", False))
    front_face_cull = bool(config.get("front_face_cull", True))
    front_face_min_dot = float(config.get("front_face_min_dot", 0.15))

    sampled_vertices = transformed_vertices
    sampled_normals = transformed_normals
    if sampled_vertices.shape[0] > max_vertices:
        indices = np.linspace(0, sampled_vertices.shape[0] - 1, max_vertices, dtype=np.int64)
        sampled_vertices = sampled_vertices[indices]
        if sampled_normals is not None:
            sampled_normals = sampled_normals[indices]

    log_lines = [
        f"Mesh: {mesh.path}",
        f"Vertices: {mesh.vertices.shape[0]}",
        f"Faces: {mesh.faces.shape[0]}",
        f"UV present: {mesh.uv is not None}",
        f"Diffuse tiles loaded: {len(diffuse_tiles)}",
        f"Camera source: {camera_source}",
        f"Cameras used: {len(cameras)}",
        f"Mesh scale to camera: {mesh_scale_to_camera}",
        f"Mesh rotation xyz deg: {config.get('mesh_rotation_xyz_deg', [0.0, 0.0, 0.0])}",
        f"Mesh translation xyz: {config.get('mesh_translation_xyz', [0.0, 0.0, 0.0])}",
        f"Use undistort: {use_undistort}",
        f"Front-face cull: {front_face_cull}",
        f"Front-face min dot: {front_face_min_dot}",
    ]
    if camera_source.startswith("disney_"):
        render_overrides = parse_render_config_overrides(render_config_dir)
        if render_overrides:
            log_lines.append(f"Render config overrides: {len(render_overrides)} camera-image mappings loaded")
    for diffuse_tile in diffuse_tiles:
        log_lines.append(f"Diffuse tile: {diffuse_tile}")
    log_lines.extend(f"Warning: {message}" for message in warnings)

    for camera in cameras:
        image = load_image(camera.image_path)
        if use_undistort and camera.k is not None and camera.distortion is not None:
            image = undistort_image(image, camera)

        projected_points, in_front = project_points(
            sampled_vertices,
            camera=camera,
            mesh_scale_to_camera=mesh_scale_to_camera,
        )
        height, width = image.shape[:2]
        inside = (
            (projected_points[:, 0] >= 0)
            & (projected_points[:, 0] < width)
            & (projected_points[:, 1] >= 0)
            & (projected_points[:, 1] < height)
        )
        valid = in_front & inside
        if front_face_cull:
            valid = valid & front_face_mask(
                vertices=sampled_vertices,
                normals=sampled_normals,
                camera=camera,
                min_dot=front_face_min_dot,
            )
        overlay = make_overlay(
            image_rgb=image,
            projected_points=projected_points,
            valid_mask=valid,
            point_radius=point_radius,
            point_color_bgr=point_color_bgr,
        )

        overlay_path = output_root / "reprojection" / f"{camera.image_path.stem}_overlay.png"
        save_overlay(overlay_path, overlay)
        render_reference = None
        render_reference_path = reference_render_dir / f"{camera.image_path.stem}_render_mesh.jpg"
        if render_reference_path.exists():
            render_reference = load_image(render_reference_path)
        save_comparison_strip(
            output_root / "comparison" / f"{camera.image_path.stem}_comparison.png",
            reference_rgb=image,
            overlay_bgr=overlay,
            render_reference_rgb=render_reference,
        )
        log_lines.append(
            f"{camera.name}: source={camera.source}, image={camera.image_path.name}, valid_points={int(valid.sum())}/{len(valid)}"
        )

    log_path = output_root / "stage1_log.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))
    print(f"Saved log to: {log_path}")


if __name__ == "__main__":
    main()
