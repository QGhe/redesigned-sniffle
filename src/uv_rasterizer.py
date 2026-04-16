"""UV-space triangle rasterization helpers for Stage 2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh_utils import MeshData


@dataclass
class UVRasterization:
    mask: np.ndarray
    face_indices: np.ndarray
    barycentric: np.ndarray
    positions: np.ndarray
    normals: np.ndarray | None
    uv_pixels: np.ndarray


def rasterize_mesh_to_uv(mesh: MeshData, resolution: int) -> UVRasterization:
    """Rasterize mesh triangles into UV image space.

    This MVP assumes ``mesh.faces`` and ``mesh.uv`` share the same indexing,
    which holds for the current Stage 1 dataset when loaded through trimesh.
    """

    if mesh.uv is None:
        raise ValueError("Mesh does not contain UV coordinates.")
    if mesh.uv.shape[0] != mesh.vertices.shape[0]:
        raise ValueError(
            "Stage 2 MVP expects UVs to align with mesh vertices after trimesh loading."
        )

    height = int(resolution)
    width = int(resolution)
    mask = np.zeros((height, width), dtype=bool)
    face_indices = np.full((height, width), -1, dtype=np.int32)
    barycentric = np.zeros((height, width, 3), dtype=np.float32)
    positions = np.zeros((height, width, 3), dtype=np.float32)
    normals = None
    if mesh.vertex_normals is not None:
        normals = np.zeros((height, width, 3), dtype=np.float32)
    uv_pixels = np.zeros((height, width, 2), dtype=np.float32)

    uv_faces = mesh.uv[mesh.faces]
    vertex_faces = mesh.vertices[mesh.faces]
    normal_faces = mesh.vertex_normals[mesh.faces] if mesh.vertex_normals is not None else None

    for face_index, (uv_tri, vertex_tri) in enumerate(zip(uv_faces, vertex_faces)):
        raster_tri = _uv_to_pixel_coords(uv_tri, width=width, height=height)
        min_x = max(int(np.floor(np.min(raster_tri[:, 0]))), 0)
        max_x = min(int(np.ceil(np.max(raster_tri[:, 0]))), width - 1)
        min_y = max(int(np.floor(np.min(raster_tri[:, 1]))), 0)
        max_y = min(int(np.ceil(np.max(raster_tri[:, 1]))), height - 1)
        if min_x > max_x or min_y > max_y:
            continue

        triangle_area = _edge_function(raster_tri[0], raster_tri[1], raster_tri[2])
        if abs(triangle_area) <= 1e-8:
            continue

        for py in range(min_y, max_y + 1):
            for px in range(min_x, max_x + 1):
                sample = np.array([px + 0.5, py + 0.5], dtype=np.float64)
                w0 = _edge_function(raster_tri[1], raster_tri[2], sample) / triangle_area
                w1 = _edge_function(raster_tri[2], raster_tri[0], sample) / triangle_area
                w2 = _edge_function(raster_tri[0], raster_tri[1], sample) / triangle_area
                bary = np.array([w0, w1, w2], dtype=np.float64)
                if np.min(bary) < -1e-6 or np.max(bary) > 1.0 + 1e-6:
                    continue
                if mask[py, px]:
                    continue

                mask[py, px] = True
                face_indices[py, px] = face_index
                barycentric[py, px] = bary.astype(np.float32)
                positions[py, px] = (bary @ vertex_tri).astype(np.float32)
                uv_pixels[py, px] = sample.astype(np.float32)
                if normals is not None and normal_faces is not None:
                    interpolated = bary @ normal_faces[face_index]
                    norm = np.linalg.norm(interpolated)
                    if norm > 1e-8:
                        interpolated = interpolated / norm
                    normals[py, px] = interpolated.astype(np.float32)

    return UVRasterization(
        mask=mask,
        face_indices=face_indices,
        barycentric=barycentric,
        positions=positions,
        normals=normals,
        uv_pixels=uv_pixels,
    )


def _uv_to_pixel_coords(uv: np.ndarray, width: int, height: int) -> np.ndarray:
    pixels = np.empty((3, 2), dtype=np.float64)
    pixels[:, 0] = uv[:, 0] * max(width - 1, 1)
    pixels[:, 1] = (1.0 - uv[:, 1]) * max(height - 1, 1)
    return pixels


def _edge_function(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0]))
