"""Image projection and sampling helpers for Stage 2."""

from __future__ import annotations

import cv2
import numpy as np

from .camera_utils import Camera, camera_center_world, project_points


def project_uv_positions_to_camera(
    positions: np.ndarray,
    mask: np.ndarray,
    camera: Camera,
    mesh_scale_to_camera: float,
) -> tuple[np.ndarray, np.ndarray]:
    projected = np.full((*mask.shape, 2), -1.0, dtype=np.float32)
    in_front = np.zeros(mask.shape, dtype=bool)
    if not np.any(mask):
        return projected, in_front

    sampled_points = positions[mask].astype(np.float64)
    sampled_projected, sampled_front = project_points(
        sampled_points,
        camera=camera,
        mesh_scale_to_camera=mesh_scale_to_camera,
    )
    projected[mask] = sampled_projected.astype(np.float32)
    in_front[mask] = sampled_front
    return projected, in_front


def compute_front_face_visibility(
    positions: np.ndarray,
    normals: np.ndarray | None,
    mask: np.ndarray,
    camera: Camera,
    min_dot: float,
) -> tuple[np.ndarray, np.ndarray]:
    visibility = np.zeros(mask.shape, dtype=bool)
    dots = np.zeros(mask.shape, dtype=np.float32)
    if normals is None or not np.any(mask):
        visibility[mask] = True
        return visibility, dots

    camera_center = camera_center_world(camera)
    if camera_center is None:
        visibility[mask] = True
        return visibility, dots

    sampled_positions = positions[mask].astype(np.float64)
    sampled_normals = normals[mask].astype(np.float64)
    view_dirs = camera_center[None, :] - sampled_positions
    norms = np.linalg.norm(view_dirs, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    view_dirs = view_dirs / norms
    sampled_dots = np.sum(sampled_normals * view_dirs, axis=1)
    visibility[mask] = sampled_dots >= float(min_dot)
    dots[mask] = sampled_dots.astype(np.float32)
    return visibility, dots


def sample_image_bilinear(image: np.ndarray, projected_pixels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    sampled = np.zeros((*mask.shape, 3), dtype=np.float32)
    if not np.any(mask):
        return sampled

    image_float = _to_float32_rgb(image)
    map_x = projected_pixels[:, :, 0].astype(np.float32)
    map_y = projected_pixels[:, :, 1].astype(np.float32)
    for channel in range(3):
        sampled[:, :, channel] = cv2.remap(
            image_float[:, :, channel],
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
    sampled[~mask] = 0.0
    return sampled


def inside_image_mask(projected_pixels: np.ndarray, image_shape: tuple[int, int, int]) -> np.ndarray:
    height, width = image_shape[:2]
    x = projected_pixels[:, :, 0]
    y = projected_pixels[:, :, 1]
    return (x >= 0.0) & (x <= width - 1) & (y >= 0.0) & (y <= height - 1)


def _to_float32_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    finite = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    if finite.dtype.kind == "f":
        return finite.astype(np.float32)
    return (finite.astype(np.float32) / 255.0).clip(0.0, 1.0)
