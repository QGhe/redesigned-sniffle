"""Debug image generation helpers for Stage 1."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_overlay(
    image_rgb: np.ndarray,
    projected_points: np.ndarray,
    valid_mask: np.ndarray,
    point_radius: int,
    point_color_bgr: tuple[int, int, int],
) -> np.ndarray:
    if image_rgb.dtype != np.uint8:
        image_to_draw = _to_uint8(image_rgb)
    else:
        image_to_draw = image_rgb.copy()

    overlay = cv2.cvtColor(image_to_draw, cv2.COLOR_RGB2BGR)
    height, width = overlay.shape[:2]
    for (x, y), is_valid in zip(projected_points, valid_mask):
        if not is_valid:
            continue
        ix = int(round(float(x)))
        iy = int(round(float(y)))
        if ix < 0 or iy < 0 or ix >= width or iy >= height:
            continue
        cv2.circle(overlay, (ix, iy), point_radius, point_color_bgr, thickness=-1)
    return overlay


def save_overlay(path: Path, overlay_bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), overlay_bgr)


def save_comparison_strip(
    path: Path,
    reference_rgb: np.ndarray,
    overlay_bgr: np.ndarray,
    render_reference_rgb: np.ndarray | None,
) -> None:
    panels = [
        _label_panel(cv2.cvtColor(_to_uint8(reference_rgb), cv2.COLOR_RGB2BGR), "reference"),
        _label_panel(overlay_bgr, "overlay"),
    ]
    if render_reference_rgb is not None:
        render_panel = cv2.cvtColor(_to_uint8(render_reference_rgb), cv2.COLOR_RGB2BGR)
        panels.append(_label_panel(render_panel, "upstream_render"))
    strip = cv2.hconcat(panels)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), strip)


def _label_panel(image_bgr: np.ndarray, label: str) -> np.ndarray:
    panel = image_bgr.copy()
    cv2.putText(
        panel,
        label,
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return panel


def _to_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    finite = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    if finite.dtype.kind == "f":
        scaled = np.clip(finite, 0.0, 1.0)
        return (scaled * 255.0).round().astype(np.uint8)
    return np.clip(finite, 0, 255).astype(np.uint8)
