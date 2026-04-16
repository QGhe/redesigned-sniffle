"""Multi-camera visibility helpers for Stage 3."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera_utils import Camera


@dataclass
class DepthBuffer:
    depth: np.ndarray
    scale: float
    width: int
    height: int


def build_vertex_depth_buffer(
    vertices: np.ndarray,
    camera: Camera,
    projected_points: np.ndarray,
    in_front: np.ndarray,
    image_shape: tuple[int, int, int],
    image_max_dim: int,
) -> DepthBuffer:
    """Build an approximate z-buffer from projected vertices.

    This is a Stage 3 MVP approximation. It uses projected mesh vertices instead of
    full triangle rasterization, which is cheap enough to run in pure NumPy/OpenCV
    and still provides useful occlusion rejection for the current head mesh.
    """

    if camera.rotation is not None:
        rotation = camera.rotation
    elif camera.rvec is not None:
        rotation, _ = cv2.Rodrigues(camera.rvec)
    else:
        raise ValueError(f"Camera {camera.name} is missing rotation information.")
    if camera.tvec is None:
        raise ValueError(f"Camera {camera.name} is missing translation information.")

    img_h, img_w = image_shape[:2]
    scale = min(float(image_max_dim) / max(img_w, img_h), 1.0)
    buf_w = max(int(round(img_w * scale)), 1)
    buf_h = max(int(round(img_h * scale)), 1)
    depth = np.full((buf_h, buf_w), np.inf, dtype=np.float32)
    valid_mask = np.zeros((buf_h, buf_w), dtype=np.uint8)

    camera_space = (rotation @ vertices.T) + camera.tvec
    vertex_depth = camera_space[2].astype(np.float32)
    px = np.round(projected_points[:, 0] * scale).astype(np.int32)
    py = np.round(projected_points[:, 1] * scale).astype(np.int32)
    valid = (
        in_front
        & (px >= 0)
        & (px < buf_w)
        & (py >= 0)
        & (py < buf_h)
        & np.isfinite(vertex_depth)
    )
    if np.any(valid):
        np.minimum.at(depth, (py[valid], px[valid]), vertex_depth[valid])
        valid_mask[py[valid], px[valid]] = 1

    finite = np.isfinite(depth)
    if np.any(finite):
        depth = _propagate_depth(depth, valid_mask, iterations=32)
    return DepthBuffer(depth=depth, scale=scale, width=buf_w, height=buf_h)


def build_triangle_depth_buffer(
    vertices: np.ndarray,
    faces: np.ndarray,
    camera: Camera,
    projected_points: np.ndarray,
    in_front: np.ndarray,
    image_shape: tuple[int, int, int],
    image_max_dim: int,
) -> DepthBuffer:
    """Build a triangle-rasterized z-buffer in camera image space.

    Unlike the Stage 3 MVP vertex propagation approximation, this path
    rasterizes every projected triangle into the camera buffer and writes the
    minimum interpolated camera-space depth per pixel.
    """

    rotation, tvec = _camera_pose(camera)
    img_h, img_w = image_shape[:2]
    scale = min(float(image_max_dim) / max(img_w, img_h), 1.0)
    buf_w = max(int(round(img_w * scale)), 1)
    buf_h = max(int(round(img_h * scale)), 1)
    depth = np.full((buf_h, buf_w), np.inf, dtype=np.float32)

    camera_space = (rotation @ vertices.T) + tvec
    vertex_depth = camera_space[2].astype(np.float32)
    raster_points = projected_points.astype(np.float64).copy()
    raster_points[:, 0] *= scale
    raster_points[:, 1] *= scale

    for face in faces:
        if not np.all(in_front[face]):
            continue

        tri_xy = raster_points[face]
        tri_depth = vertex_depth[face].astype(np.float64)
        if not np.all(np.isfinite(tri_xy)) or not np.all(np.isfinite(tri_depth)):
            continue

        min_x = max(int(np.floor(np.min(tri_xy[:, 0]))), 0)
        max_x = min(int(np.ceil(np.max(tri_xy[:, 0]))), buf_w - 1)
        min_y = max(int(np.floor(np.min(tri_xy[:, 1]))), 0)
        max_y = min(int(np.ceil(np.max(tri_xy[:, 1]))), buf_h - 1)
        if min_x > max_x or min_y > max_y:
            continue

        triangle_area = _edge_function(tri_xy[0], tri_xy[1], tri_xy[2])
        if abs(triangle_area) <= 1e-8:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
        grid_x, grid_y = np.meshgrid(xs, ys)
        samples = np.stack([grid_x, grid_y], axis=-1)

        w0 = _edge_function(tri_xy[1], tri_xy[2], samples) / triangle_area
        w1 = _edge_function(tri_xy[2], tri_xy[0], samples) / triangle_area
        w2 = _edge_function(tri_xy[0], tri_xy[1], samples) / triangle_area
        bary = np.stack([w0, w1, w2], axis=-1)
        inside = np.all(bary >= -1e-6, axis=-1) & np.all(bary <= 1.0 + 1e-6, axis=-1)
        if not np.any(inside):
            continue

        tri_depth_map = np.sum(bary * tri_depth.reshape(1, 1, 3), axis=-1).astype(np.float32)
        roi = depth[min_y : max_y + 1, min_x : max_x + 1]
        roi[inside] = np.minimum(roi[inside], tri_depth_map[inside])

    return DepthBuffer(depth=depth, scale=scale, width=buf_w, height=buf_h)


def sample_depth_buffer(depth_buffer: DepthBuffer, projected_pixels: np.ndarray) -> np.ndarray:
    x = np.clip(projected_pixels[:, :, 0] * depth_buffer.scale, 0.0, max(depth_buffer.width - 1, 0))
    y = np.clip(projected_pixels[:, :, 1] * depth_buffer.scale, 0.0, max(depth_buffer.height - 1, 0))
    map_x = x.astype(np.float32)
    map_y = y.astype(np.float32)
    sampled = cv2.remap(
        depth_buffer.depth,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=np.inf,
    )
    return sampled


def visibility_mask_from_depth(
    sampled_depth: np.ndarray,
    texel_depth: np.ndarray,
    base_mask: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    visible = np.zeros(base_mask.shape, dtype=bool)
    if not np.any(base_mask):
        return visible
    visible[base_mask] = np.abs(sampled_depth[base_mask] - texel_depth[base_mask]) <= float(epsilon)
    return visible


def _camera_pose(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    if camera.rotation is not None:
        rotation = camera.rotation
    elif camera.rvec is not None:
        rotation, _ = cv2.Rodrigues(camera.rvec)
    else:
        raise ValueError(f"Camera {camera.name} is missing rotation information.")
    if camera.tvec is None:
        raise ValueError(f"Camera {camera.name} is missing translation information.")
    return rotation, camera.tvec


def _edge_function(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (c[..., 0] - a[0]) * (b[1] - a[1]) - (c[..., 1] - a[1]) * (b[0] - a[0])


def _propagate_depth(depth: np.ndarray, valid_mask: np.ndarray, iterations: int) -> np.ndarray:
    filled = depth.copy()
    valid = valid_mask.astype(np.float32)
    filled[~np.isfinite(filled)] = 0.0
    kernel = (5, 5)
    for _ in range(iterations):
        missing = valid < 0.5
        if not np.any(missing):
            break
        depth_sum = cv2.boxFilter(filled, ddepth=-1, ksize=kernel, normalize=False)
        depth_count = cv2.boxFilter(valid, ddepth=-1, ksize=kernel, normalize=False)
        can_fill = missing & (depth_count > 0.0)
        if not np.any(can_fill):
            break
        filled[can_fill] = depth_sum[can_fill] / depth_count[can_fill]
        valid[can_fill] = 1.0
    result = np.where(valid > 0.0, filled, np.inf).astype(np.float32)
    return result
