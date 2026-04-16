"""Mesh loading helpers for Stage 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh


@dataclass
class MeshData:
    path: Path
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None
    vertex_normals: np.ndarray | None


def load_mesh(path: Path) -> MeshData:
    mesh = trimesh.load(path, process=False, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Expected a mesh at {path}, got {type(mesh)!r}")

    uv = None
    if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
        uv = np.asarray(mesh.visual.uv)

    vertex_normals = None
    if getattr(mesh, "vertex_normals", None) is not None:
        vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float64)

    return MeshData(
        path=path,
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        uv=uv,
        vertex_normals=vertex_normals,
    )
