"""I/O helpers for Stage 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import imageio.v3 as iio
import numpy as np
import yaml


def resolve_path(path_str: str | Path, root: Path | None = None) -> Path:
    path = Path(path_str)
    if path.is_absolute() or root is None:
        return path
    return (root / path).resolve()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data


def load_image(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in {".hdr", ".exr"}:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f"Failed to read HDR image: {path}")
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image = iio.imread(path)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    return image


def glob_paths(pattern: str | Path, root: Path | None = None) -> list[Path]:
    pattern_path = resolve_path(pattern, root=root)
    parent = pattern_path.parent
    return sorted(parent.glob(pattern_path.name))


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
