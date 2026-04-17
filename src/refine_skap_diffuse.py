"""Build a balanced SKAP diffuse input from stitched stage2 guidance."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .io_utils import ensure_output_dir, load_image, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine a balanced SKAP diffuse input.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/refine_skap_diffuse.yaml"),
        help="Path to the refine YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))
    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))

    diffuse_rgb = _load_float_rgb(resolve_path(config["diffuse_path"], root=project_root))
    stitched_rgb = _load_float_rgb(
        resolve_path(config["stitched_path"], root=project_root),
        shape_hw=diffuse_rgb.shape[:2],
    )
    id_mask_rgb = _load_float_rgb(
        resolve_path(config["id_mask_path"], root=project_root),
        shape_hw=diffuse_rgb.shape[:2],
    )

    black_threshold = float(config.get("black_threshold", 0.02))
    stitched_valid = np.max(stitched_rgb, axis=2) > black_threshold
    diffuse_luma = _luma(diffuse_rgb)
    stitched_luma = _luma(stitched_rgb)

    green_mask = (id_mask_rgb[:, :, 1] > 0.75) & (id_mask_rgb[:, :, 0] < 0.35) & (id_mask_rgb[:, :, 2] < 0.35)
    lip_mask = (id_mask_rgb[:, :, 0] > 0.75) & (id_mask_rgb[:, :, 1] < 0.35) & (id_mask_rgb[:, :, 2] < 0.35)
    id_allowed = ~green_mask

    aligned_stitched = _align_to_diffuse(
        stitched_rgb=stitched_rgb,
        diffuse_rgb=diffuse_rgb,
        valid_mask=stitched_valid,
        blur_sigma=float(config.get("color_match_blur_sigma", 17.0)),
        match_strength=float(config.get("color_match_strength", 1.0)),
    )
    aligned_luma = _luma(aligned_stitched)

    guide_sigma = float(config.get("guide_blur_sigma", 18.0))
    low = _masked_low_frequency(aligned_luma, stitched_valid, guide_sigma)
    guidance = aligned_luma - low
    guidance = _normalize_signed(
        guidance=guidance,
        valid_mask=stitched_valid,
        clip_percentile=float(config.get("guide_clip_percentile", 96.0)),
        tanh_gain=float(config.get("guide_tanh_gain", 1.4)),
    )

    # Suppress bright spec blobs harder than darker directional troughs, but keep
    # enough signal so SKAP can still read skin flow from the diffuse.
    pos_scale = float(config.get("positive_scale", 0.22))
    neg_scale = float(config.get("negative_scale", 0.62))
    guidance = np.where(guidance >= 0.0, guidance * pos_scale, guidance * neg_scale).astype(np.float32)
    guidance = cv2.GaussianBlur(
        guidance,
        (0, 0),
        sigmaX=float(config.get("guidance_smooth_sigma", 1.0)),
        sigmaY=float(config.get("guidance_smooth_sigma", 1.0)),
    )

    process_mask = id_allowed & stitched_valid
    process_mask &= diffuse_luma > float(config.get("dark_luma_threshold", 0.20))
    process_mask &= stitched_luma > float(config.get("stitched_luma_threshold", 0.06))

    central_weight = _build_central_face_weight(process_mask)
    lip_relief_weight = _build_lip_relief_weight(lip_mask)
    valid_distance = cv2.distanceTransform(stitched_valid.astype(np.uint8), cv2.DIST_L2, 3)
    valid_weight = np.clip(valid_distance / float(config.get("valid_edge_softness_px", 36.0)), 0.0, 1.0)
    region_weight = central_weight * valid_weight
    region_weight = np.power(np.clip(region_weight, 0.0, 1.0), float(config.get("region_gamma", 1.0)))
    region_weight[~process_mask] = 0.0
    lip_weight = lip_relief_weight * float(config.get("lip_region_scale", 0.35))
    lip_weight[green_mask] = 0.0

    strength = float(config.get("guide_strength", 0.075))
    lip_strength = float(config.get("lip_guide_strength", strength * 0.35))
    target_luma = np.clip(
        diffuse_luma
        + guidance * region_weight * strength
        + guidance * lip_weight * lip_strength,
        0.0,
        1.0,
    )
    refined_rgb = _apply_luma_preserve_chroma(diffuse_rgb, target_luma)

    # Non-skin and untrusted regions fall back exactly to the original diffuse.
    refined_rgb[green_mask | ~stitched_valid] = diffuse_rgb[green_mask | ~stitched_valid]
    refined_rgb[lip_mask] = _blend_region(
        base_rgb=diffuse_rgb,
        refined_rgb=refined_rgb,
        weight=lip_weight,
    )[lip_mask]

    _write_rgb(output_root / "refined_skap_diffuse.png", refined_rgb, bit_depth=8)
    _write_rgb(output_root / "refined_skap_diffuse_16bit.png", refined_rgb, bit_depth=16)
    _write_rgb(output_root / "aligned_stitched_debug.png", aligned_stitched, bit_depth=8)
    cv2.imwrite(str(output_root / "process_mask.png"), process_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "green_exclusion_mask.png"), green_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "lip_mask.png"), lip_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "region_weight.png"), np.clip(region_weight * 255.0, 0.0, 255.0).round().astype(np.uint8))
    cv2.imwrite(str(output_root / "lip_weight.png"), np.clip(lip_weight * 255.0, 0.0, 255.0).round().astype(np.uint8))
    cv2.imwrite(str(output_root / "guidance_preview.png"), _signed_to_uint8(guidance))


def _load_float_rgb(path: Path, shape_hw: tuple[int, int] | None = None) -> np.ndarray:
    image = load_image(path)
    if shape_hw is not None and image.shape[:2] != shape_hw:
        image = cv2.resize(image, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR)
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    elif image.dtype == np.uint16:
        image = image.astype(np.float32) / 65535.0
    else:
        image = np.clip(image.astype(np.float32), 0.0, 1.0)
    return image


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    ).astype(np.float32)


def _masked_low_frequency(gray: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-6:
        result = gray.astype(np.float32).copy()
        result[~mask] = 0.0
        return result
    masked = gray.astype(np.float32).copy()
    masked[~mask] = 0.0
    valid = mask.astype(np.float32)
    blur_gray = cv2.GaussianBlur(masked, (0, 0), sigmaX=sigma, sigmaY=sigma)
    blur_valid = cv2.GaussianBlur(valid, (0, 0), sigmaX=sigma, sigmaY=sigma)
    result = np.zeros_like(gray, dtype=np.float32)
    can_use = blur_valid > 1e-6
    result[can_use] = blur_gray[can_use] / blur_valid[can_use]
    result[~mask] = 0.0
    return result


def _align_to_diffuse(
    stitched_rgb: np.ndarray,
    diffuse_rgb: np.ndarray,
    valid_mask: np.ndarray,
    blur_sigma: float,
    match_strength: float,
) -> np.ndarray:
    if not np.any(valid_mask):
        return stitched_rgb
    stitched_low = _masked_low_frequency_rgb(stitched_rgb, valid_mask, blur_sigma)
    diffuse_low = _masked_low_frequency_rgb(diffuse_rgb, valid_mask, blur_sigma)
    aligned = stitched_rgb + (diffuse_low - stitched_low) * float(match_strength)
    aligned[~valid_mask] = 0.0
    return np.clip(aligned.astype(np.float32), 0.0, 1.0)


def _masked_low_frequency_rgb(rgb: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    channels = []
    for idx in range(3):
        channels.append(_masked_low_frequency(rgb[:, :, idx], mask, sigma))
    return np.stack(channels, axis=2).astype(np.float32)


def _normalize_signed(
    guidance: np.ndarray,
    valid_mask: np.ndarray,
    clip_percentile: float,
    tanh_gain: float,
) -> np.ndarray:
    result = guidance.astype(np.float32).copy()
    values = np.abs(result[valid_mask])
    if values.size == 0:
        return np.zeros_like(result, dtype=np.float32)
    extent = max(float(np.percentile(values, clip_percentile)), 1e-6)
    result = result / extent
    if tanh_gain > 1e-6:
        result = np.tanh(result * tanh_gain) / np.tanh(tanh_gain)
    result[~valid_mask] = 0.0
    return np.clip(result.astype(np.float32), -1.0, 1.0)


def _build_central_face_weight(process_mask: np.ndarray) -> np.ndarray:
    if not np.any(process_mask):
        return np.zeros(process_mask.shape, dtype=np.float32)
    ys, xs = np.where(process_mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = max(y1 - y0 + 1, 1)
    w = max(x1 - x0 + 1, 1)
    yy, xx = np.mgrid[0:process_mask.shape[0], 0:process_mask.shape[1]].astype(np.float32)
    xn = (xx - (x0 + x1) * 0.5) / max(w * 0.34, 1.0)
    yn = (yy - (y0 + y0 + h * 0.50) * 0.5) / max(h * 0.30, 1.0)
    gaussian = np.exp(-(xn * xn + yn * yn) * 0.5).astype(np.float32)

    # Downweight lateral ears and very low neck / lower edge.
    y_rel = (yy - y0) / max(float(h), 1.0)
    vertical = np.clip((y_rel - 0.06) / 0.20, 0.0, 1.0) * np.clip((0.82 - y_rel) / 0.22, 0.0, 1.0)
    edge_distance = cv2.distanceTransform(process_mask.astype(np.uint8), cv2.DIST_L2, 3)
    edge_weight = np.clip(edge_distance / 120.0, 0.0, 1.0)
    # Add explicit forehead / nose / cheek emphasis so the retained signal
    # concentrates where SKAP benefits the most from readable flow cues.
    forehead = np.exp(-(((xx - (x0 + x1) * 0.5) / max(w * 0.22, 1.0)) ** 2 + ((yy - (y0 + h * 0.24)) / max(h * 0.12, 1.0)) ** 2) * 0.5)
    nose = np.exp(-(((xx - (x0 + x1) * 0.5) / max(w * 0.09, 1.0)) ** 2 + ((yy - (y0 + h * 0.47)) / max(h * 0.17, 1.0)) ** 2) * 0.5)
    cheek_l = np.exp(-(((xx - (x0 + w * 0.33)) / max(w * 0.15, 1.0)) ** 2 + ((yy - (y0 + h * 0.50)) / max(h * 0.15, 1.0)) ** 2) * 0.5)
    cheek_r = np.exp(-(((xx - (x0 + w * 0.67)) / max(w * 0.15, 1.0)) ** 2 + ((yy - (y0 + h * 0.50)) / max(h * 0.15, 1.0)) ** 2) * 0.5)
    hotspot = np.maximum.reduce([forehead.astype(np.float32), nose.astype(np.float32), cheek_l.astype(np.float32), cheek_r.astype(np.float32)])
    weight = np.maximum(gaussian, hotspot * 0.95) * vertical.astype(np.float32)
    weight = np.maximum(weight, edge_weight * 0.55)
    weight[~process_mask] = 0.0
    return np.clip(weight.astype(np.float32), 0.0, 1.0)


def _build_lip_relief_weight(lip_mask: np.ndarray) -> np.ndarray:
    if not np.any(lip_mask):
        return np.zeros(lip_mask.shape, dtype=np.float32)
    weight = cv2.GaussianBlur(lip_mask.astype(np.float32), (0, 0), sigmaX=9.0, sigmaY=9.0)
    return np.clip(weight.astype(np.float32), 0.0, 1.0)


def _apply_luma_preserve_chroma(diffuse_rgb: np.ndarray, target_luma: np.ndarray) -> np.ndarray:
    source_luma = np.maximum(_luma(diffuse_rgb), 1e-6)
    scale = (target_luma / source_luma).astype(np.float32)
    return np.clip(diffuse_rgb * scale[:, :, None], 0.0, 1.0).astype(np.float32)


def _blend_region(base_rgb: np.ndarray, refined_rgb: np.ndarray, weight: np.ndarray) -> np.ndarray:
    w = np.clip(weight.astype(np.float32), 0.0, 1.0)
    return base_rgb * (1.0 - w[:, :, None]) + refined_rgb * w[:, :, None]


def _signed_to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip((image * 0.5 + 0.5) * 255.0, 0.0, 255.0).round().astype(np.uint8)


def _write_rgb(path: Path, rgb: np.ndarray, bit_depth: int) -> None:
    if bit_depth == 16:
        image = np.clip(rgb * 65535.0, 0.0, 65535.0).round().astype(np.uint16)
    else:
        image = np.clip(rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
