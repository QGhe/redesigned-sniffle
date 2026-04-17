"""Stitch Stage 2 per-camera UV bakes into a detail-preserving UV."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .blender import best_view_blend, top2_blend, weighted_blend
from .io_utils import ensure_output_dir, load_yaml, resolve_path


@dataclass
class CameraTile:
    stem: str
    rgb: np.ndarray
    rgb_for_blend: np.ndarray
    valid: np.ndarray
    viewdot: np.ndarray
    score: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stitch Stage 2 single-camera UVs.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage2_stitch_from_single_hdr4096.yaml"),
        help="Path to the Stage 2 stitch YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))
    input_root = resolve_path(config["input_root"], root=project_root)
    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))

    stems = config.get("camera_image_stems")
    if isinstance(stems, list) and stems:
        camera_stems = [str(item) for item in stems]
    else:
        camera_stems = sorted(path.name for path in input_root.iterdir() if path.is_dir())
    if not camera_stems:
        raise RuntimeError(f"No camera directories found under {input_root}")

    tiles: list[CameraTile] = []
    geometry_mask = None
    for stem in camera_stems:
        camera_dir = input_root / stem
        rgb = _load_rgb(camera_dir)
        valid = _load_mask(camera_dir / "uv_valid_mask_single.png", rgb.shape[:2])
        viewdot = _load_viewdot(camera_dir / "uv_viewdot_single.png", rgb.shape[:2])
        coverage = _load_mask(camera_dir / "uv_coverage_single.png", rgb.shape[:2])
        if geometry_mask is None:
            geometry_mask = coverage
        rgb_for_blend = _compress_highlights_rgb(
            rgb=rgb,
            valid_mask=valid,
            enabled=bool(config.get("highlight_compress_enable", False)),
            threshold=float(config.get("highlight_compress_threshold", 0.82)),
            knee_strength=float(config.get("highlight_compress_knee_strength", 0.65)),
            detail_restore=float(config.get("highlight_detail_restore", 0.75)),
        )
        score = _build_score(
            rgb=rgb_for_blend,
            valid=valid,
            viewdot=viewdot,
            viewdot_power=float(config.get("viewdot_power", 1.4)),
            detail_blur_sigma=float(config.get("detail_blur_sigma", 9.0)),
            detail_boost=float(config.get("detail_boost", 1.25)),
            highlight_boost=float(config.get("highlight_boost", 0.75)),
            highlight_penalty=float(config.get("highlight_penalty", 0.0)),
            highlight_penalty_threshold=float(config.get("highlight_penalty_threshold", 0.85)),
            score_blur_sigma=float(config.get("score_blur_sigma", 0.0)),
        )
        tiles.append(CameraTile(stem=stem, rgb=rgb, rgb_for_blend=rgb_for_blend, valid=valid, viewdot=viewdot, score=score))

    assert geometry_mask is not None
    samples = np.stack([item.rgb_for_blend for item in tiles], axis=0)
    valid = np.stack([item.valid for item in tiles], axis=0)
    scores = np.stack([item.score for item in tiles], axis=0)

    blend_mode = str(config.get("blend_mode", "top2"))
    if blend_mode == "best_view":
        stitched_rgb, best_index = best_view_blend(samples, scores, valid)
    elif blend_mode == "weighted":
        stitched_rgb, best_index = weighted_blend(samples, scores, valid)
    elif blend_mode == "top2":
        stitched_rgb, best_index = top2_blend(samples, scores, valid)
    else:
        raise ValueError(f"Unsupported blend_mode: {blend_mode}")

    coverage_count = valid.sum(axis=0).astype(np.uint8)
    stitched_rgb[~geometry_mask] = 0.0
    stitched_raw = stitched_rgb.copy()
    if bool(config.get("fill_holes", True)):
        stitched_rgb = _inpaint_inside_mask(
            image_rgb=stitched_rgb,
            geometry_mask=geometry_mask,
            valid_mask=(coverage_count > 0),
            radius=float(config.get("inpaint_radius", 3.0)),
        )

    _write_outputs(
        output_root=output_root,
        stitched_raw=stitched_raw,
        stitched_filled=stitched_rgb,
        coverage_count=coverage_count,
        best_index=best_index,
        geometry_mask=geometry_mask,
        scores=scores,
        camera_names=[item.stem for item in tiles],
    )


def _load_rgb(camera_dir: Path) -> np.ndarray:
    path_hdr = camera_dir / "uv_spec_baked_single.hdr"
    path_16 = camera_dir / "uv_spec_baked_single_16bit.png"
    path_8 = camera_dir / "uv_spec_baked_single.png"
    if path_hdr.exists():
        image = cv2.imread(str(path_hdr), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path_hdr)
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    if path_16.exists():
        image = cv2.imread(str(path_16), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path_16)
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535.0
    image = cv2.imread(str(path_8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path_8)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _load_mask(path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return np.zeros(shape_hw, dtype=bool)
    return image > 0


def _load_viewdot(path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return np.zeros(shape_hw, dtype=np.float32)
    return np.clip((image.astype(np.float32) / 255.0) * 2.0 - 1.0, -1.0, 1.0)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    ).astype(np.float32)


def _masked_blur(gray: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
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


def _build_score(
    rgb: np.ndarray,
    valid: np.ndarray,
    viewdot: np.ndarray,
    viewdot_power: float,
    detail_blur_sigma: float,
    detail_boost: float,
    highlight_boost: float,
    highlight_penalty: float,
    highlight_penalty_threshold: float,
    score_blur_sigma: float,
) -> np.ndarray:
    positive_view = np.clip(viewdot, 0.0, 1.0)
    view_weight = np.power(positive_view, max(viewdot_power, 1e-6), dtype=np.float32)
    luma = _luma(rgb)
    low = _masked_blur(luma, valid, detail_blur_sigma)
    detail = np.abs(luma - low)
    detail_norm = np.zeros_like(luma, dtype=np.float32)
    highlight_norm = np.zeros_like(luma, dtype=np.float32)
    if np.any(valid):
        detail_vals = detail[valid]
        detail_scale = max(float(np.percentile(detail_vals, 97.0)), 1e-6)
        detail_norm[valid] = np.clip(detail_vals / detail_scale, 0.0, 1.0)
        luma_vals = luma[valid]
        lo = float(np.percentile(luma_vals, 50.0))
        hi = max(float(np.percentile(luma_vals, 98.0)) - lo, 1e-6)
        highlight_norm[valid] = np.clip((luma_vals - lo) / hi, 0.0, 1.0)
    score = view_weight * (1.0 + detail_boost * detail_norm) * (1.0 + highlight_boost * highlight_norm)
    if highlight_penalty > 1e-6:
        overbright = np.zeros_like(luma, dtype=np.float32)
        if np.any(valid):
            overbright[valid] = np.clip(
                (luma[valid] - highlight_penalty_threshold) / max(1.0 - highlight_penalty_threshold, 1e-6),
                0.0,
                1.0,
            )
        score *= 1.0 / (1.0 + highlight_penalty * overbright)
    score *= valid.astype(np.float32)
    if score_blur_sigma > 1e-6:
        score = cv2.GaussianBlur(score, (0, 0), sigmaX=score_blur_sigma, sigmaY=score_blur_sigma)
        score *= valid.astype(np.float32)
    return np.clip(score.astype(np.float32), 0.0, None)


def _compress_highlights_rgb(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    enabled: bool,
    threshold: float,
    knee_strength: float,
    detail_restore: float,
) -> np.ndarray:
    image = np.maximum(rgb.astype(np.float32), 0.0)
    if not enabled or not np.any(valid_mask):
        return image

    luma = _luma(image)
    low = _masked_blur(luma, valid_mask, 11.0)
    detail = luma - low

    compressed = low.copy()
    bright = valid_mask & (compressed > threshold)
    if np.any(bright):
        excess = compressed[bright] - threshold
        compressed[bright] = threshold + excess / (1.0 + excess * max(knee_strength, 1e-6))

    target_luma = np.maximum(compressed + detail * float(detail_restore), 0.0)
    source_luma = np.maximum(luma, 1e-6)
    scaled = image * (target_luma / source_luma)[:, :, None]
    scaled[~valid_mask] = 0.0
    return np.maximum(scaled.astype(np.float32), 0.0)


def _inpaint_inside_mask(
    image_rgb: np.ndarray,
    geometry_mask: np.ndarray,
    valid_mask: np.ndarray,
    radius: float,
) -> np.ndarray:
    missing = geometry_mask & ~valid_mask
    if not np.any(missing):
        return image_rgb
    image_u8 = np.clip(image_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    filled_u8 = cv2.inpaint(image_u8, missing.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    filled = filled_u8.astype(np.float32) / 255.0
    filled[~geometry_mask] = 0.0
    return filled


def _write_outputs(
    output_root: Path,
    stitched_raw: np.ndarray,
    stitched_filled: np.ndarray,
    coverage_count: np.ndarray,
    best_index: np.ndarray,
    geometry_mask: np.ndarray,
    scores: np.ndarray,
    camera_names: list[str],
) -> None:
    raw_u8 = np.clip(stitched_raw * 255.0, 0.0, 255.0).round().astype(np.uint8)
    filled_u8 = np.clip(stitched_filled * 255.0, 0.0, 255.0).round().astype(np.uint8)
    filled_u16 = np.clip(stitched_filled * 65535.0, 0.0, 65535.0).round().astype(np.uint16)
    cv2.imwrite(str(output_root / "uv_stage2_stitched_raw.hdr"), cv2.cvtColor(stitched_raw.astype(np.float32), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_stage2_stitched.hdr"), cv2.cvtColor(stitched_filled.astype(np.float32), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_stage2_stitched_raw.png"), cv2.cvtColor(raw_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_stage2_stitched.png"), cv2.cvtColor(filled_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_stage2_stitched_16bit.png"), cv2.cvtColor(filled_u16, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_geometry_mask.png"), geometry_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "uv_coverage_count.png"), _normalize_to_uint8(coverage_count.astype(np.float32)))
    score_preview = _normalize_to_uint8(scores.max(axis=0))
    cv2.imwrite(str(output_root / "uv_score_preview.png"), score_preview)
    best_vis = np.zeros((*best_index.shape, 3), dtype=np.uint8)
    palette = np.array(
        [
            [230, 80, 70],
            [70, 170, 230],
            [90, 210, 130],
            [235, 190, 70],
            [180, 110, 235],
            [245, 130, 160],
        ],
        dtype=np.uint8,
    )
    valid_any = coverage_count > 0
    for idx, _name in enumerate(camera_names):
        best_vis[valid_any & (best_index == idx)] = palette[idx % len(palette)]
    cv2.imwrite(str(output_root / "uv_best_camera_index.png"), cv2.cvtColor(best_vis, cv2.COLOR_RGB2BGR))


def _normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    valid = np.isfinite(image)
    if not np.any(valid):
        return np.zeros(image.shape, dtype=np.uint8)
    values = image[valid]
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo <= 1e-8:
        return np.zeros(image.shape, dtype=np.uint8)
    normalized = np.clip((image - lo) / (hi - lo), 0.0, 1.0)
    return (normalized * 255.0).round().astype(np.uint8)


if __name__ == "__main__":
    main()
