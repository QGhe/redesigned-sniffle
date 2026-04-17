"""Composite a stitched UV over diffuse, filling black holes from the diffuse tile."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .io_utils import ensure_output_dir, load_image, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fill black regions in a stitched UV with the diffuse tile.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/compose_blackfill_diffuse.yaml"),
        help="Path to the compose YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))

    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))
    diffuse_rgb = _load_float_rgb(resolve_path(config["diffuse_path"], root=project_root))
    stitched_rgb = _load_float_rgb(resolve_path(config["stitched_path"], root=project_root), shape_hw=diffuse_rgb.shape[:2])

    black_threshold = float(config.get("black_threshold", 0.02))
    edge_blur_sigma = float(config.get("edge_blur_sigma", 3.0))
    color_match_blur_sigma = float(config.get("color_match_blur_sigma", 21.0))
    color_match_strength = float(config.get("color_match_strength", 1.0))

    valid = np.max(stitched_rgb, axis=2) > black_threshold
    aligned = _align_to_diffuse(
        stitched_rgb=stitched_rgb,
        diffuse_rgb=diffuse_rgb,
        valid_mask=valid,
        blur_sigma=color_match_blur_sigma,
        match_strength=color_match_strength,
    )
    alpha = valid.astype(np.float32)
    if edge_blur_sigma > 1e-6:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=edge_blur_sigma, sigmaY=edge_blur_sigma)
    alpha = np.clip(alpha, 0.0, 1.0)
    composite = diffuse_rgb * (1.0 - alpha[:, :, None]) + aligned * alpha[:, :, None]

    _write_rgb(output_root / "composited_diffuse.png", composite, bit_depth=8)
    _write_rgb(output_root / "composited_diffuse_16bit.png", composite, bit_depth=16)
    cv2.imwrite(str(output_root / "composite_alpha_mask.png"), np.clip(alpha * 255.0, 0.0, 255.0).round().astype(np.uint8))
    _write_rgb(output_root / "stitched_aligned.png", aligned, bit_depth=8)


def _load_float_rgb(path: Path, shape_hw: tuple[int, int] | None = None) -> np.ndarray:
    image = load_image(path)
    if shape_hw is not None and image.shape[:2] != shape_hw:
        image = cv2.resize(image, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR)
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535.0
    return np.clip(image.astype(np.float32), 0.0, 1.0)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    ).astype(np.float32)


def _masked_low_frequency(image: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-6:
        result = image.astype(np.float32).copy()
        result[~mask] = 0.0
        return result
    masked = image.astype(np.float32).copy()
    masked[~mask] = 0.0
    valid = mask.astype(np.float32)
    blurred_rgb = cv2.GaussianBlur(masked, (0, 0), sigmaX=sigma, sigmaY=sigma)
    blurred_valid = cv2.GaussianBlur(valid, (0, 0), sigmaX=sigma, sigmaY=sigma)
    result = np.zeros_like(image, dtype=np.float32)
    can_use = blurred_valid > 1e-6
    for channel in range(image.shape[2]):
        result[:, :, channel][can_use] = blurred_rgb[:, :, channel][can_use] / blurred_valid[can_use]
    result[~mask] = 0.0
    return np.clip(result, 0.0, 1.0)


def _align_to_diffuse(
    stitched_rgb: np.ndarray,
    diffuse_rgb: np.ndarray,
    valid_mask: np.ndarray,
    blur_sigma: float,
    match_strength: float,
) -> np.ndarray:
    if not np.any(valid_mask):
        return stitched_rgb
    stitched_low = _masked_low_frequency(stitched_rgb, valid_mask, blur_sigma)
    diffuse_low = _masked_low_frequency(diffuse_rgb, valid_mask, blur_sigma)
    aligned = stitched_rgb + (diffuse_low - stitched_low) * float(match_strength)
    aligned[~valid_mask] = 0.0
    return np.clip(aligned.astype(np.float32), 0.0, 1.0)


def _write_rgb(path: Path, rgb: np.ndarray, bit_depth: int) -> None:
    if bit_depth == 16:
        image = np.clip(rgb * 65535.0, 0.0, 65535.0).round().astype(np.uint16)
    else:
        image = np.clip(rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
