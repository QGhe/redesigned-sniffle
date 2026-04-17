"""Specular detail extraction helpers for Stage 4."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetailExtractionResult:
    input_rgb: np.ndarray
    prefiltered_rgb: np.ndarray
    low_rgb: np.ndarray
    detail_raw: np.ndarray
    detail_normalized: np.ndarray
    detail_centered: np.ndarray
    detail_uint8: np.ndarray
    detail_uint16: np.ndarray | None
    detail_centered_uint8: np.ndarray
    detail_centered_uint16: np.ndarray | None
    valid_mask: np.ndarray
    spot_residual: np.ndarray
    spot_suppression_weight: np.ndarray


def extract_specular_detail(
    image_rgb: np.ndarray,
    valid_mask: np.ndarray,
    mode: str,
    blur_sigma: float,
    detail_strength: float,
    normalize_percentile_low: float,
    normalize_percentile_high: float,
    output_16bit: bool,
    pre_blur_sigma: float = 0.0,
    pre_median_ksize: int = 0,
    pre_bilateral_d: int = 0,
    pre_bilateral_sigma_color: float = 0.0,
    pre_bilateral_sigma_space: float = 0.0,
    post_median_ksize: int = 0,
    detail_clip_percentile: float = 95.0,
    detail_tanh_gain: float = 1.5,
    detail_weight: np.ndarray | None = None,
    spot_median_ksize: int = 0,
    spot_threshold_percentile: float = 75.0,
    spot_threshold_scale: float = 1.0,
    spot_suppression_strength: float = 0.0,
) -> DetailExtractionResult:
    """Extract inspectable mid/high-frequency detail from a UV bake."""

    image = np.clip(image_rgb.astype(np.float32), 0.0, 1.0)
    mask = valid_mask.astype(bool)
    if not np.any(mask):
        zeros = np.zeros_like(image, dtype=np.float32)
        return DetailExtractionResult(
            input_rgb=image,
            prefiltered_rgb=zeros,
            low_rgb=zeros,
            detail_raw=zeros,
            detail_normalized=zeros,
            detail_centered=zeros,
            detail_uint8=np.zeros_like((image * 255.0).astype(np.uint8)),
            detail_uint16=np.zeros_like((image * 65535.0).astype(np.uint16)) if output_16bit else None,
            detail_centered_uint8=np.zeros_like((image * 255.0).astype(np.uint8)),
            detail_centered_uint16=np.zeros_like((image * 65535.0).astype(np.uint16)) if output_16bit else None,
            valid_mask=mask,
            spot_residual=np.zeros(mask.shape, dtype=np.float32),
            spot_suppression_weight=np.zeros(mask.shape, dtype=np.float32),
        )

    working_rgb = _prefilter_image(
        image=image,
        pre_blur_sigma=pre_blur_sigma,
        pre_median_ksize=pre_median_ksize,
        bilateral_d=pre_bilateral_d,
        bilateral_sigma_color=pre_bilateral_sigma_color,
        bilateral_sigma_space=pre_bilateral_sigma_space,
    )
    low_rgb = _estimate_low_frequency(working_rgb, mask, blur_sigma)
    detail_gray = _extract_detail_gray(
        image_luma=_luma(working_rgb),
        low_luma=_luma(low_rgb),
        mode=mode,
    )
    detail_gray, spot_residual, spot_suppression_weight = _postprocess_detail_gray(
        detail_gray=detail_gray,
        valid_mask=mask,
        post_median_ksize=post_median_ksize,
        clip_percentile=detail_clip_percentile,
        tanh_gain=detail_tanh_gain,
        detail_weight=detail_weight,
        spot_median_ksize=spot_median_ksize,
        spot_threshold_percentile=spot_threshold_percentile,
        spot_threshold_scale=spot_threshold_scale,
        spot_suppression_strength=spot_suppression_strength,
    )
    detail_raw = np.repeat(detail_gray[:, :, None], 3, axis=2)
    detail_raw[~mask] = 0.0

    normalized_gray = _normalize_detail_gray(
        detail_gray=detail_gray,
        valid_mask=mask,
        detail_strength=detail_strength,
        percentile_low=normalize_percentile_low,
        percentile_high=normalize_percentile_high,
    )
    detail_normalized = np.repeat(normalized_gray[:, :, None], 3, axis=2)
    detail_normalized[~mask] = 0.0
    centered_gray = _encode_centered_detail_gray(
        detail_gray=detail_gray,
        valid_mask=mask,
        percentile_high=normalize_percentile_high,
    )
    detail_centered = np.repeat(centered_gray[:, :, None], 3, axis=2)
    detail_centered[~mask] = 0.0

    detail_uint8 = np.clip(detail_normalized * 255.0, 0.0, 255.0).round().astype(np.uint8)
    detail_uint16 = None
    if output_16bit:
        detail_uint16 = np.clip(detail_normalized * 65535.0, 0.0, 65535.0).round().astype(np.uint16)
    detail_centered_uint8 = np.clip(detail_centered * 255.0, 0.0, 255.0).round().astype(np.uint8)
    detail_centered_uint16 = None
    if output_16bit:
        detail_centered_uint16 = np.clip(detail_centered * 65535.0, 0.0, 65535.0).round().astype(np.uint16)

    return DetailExtractionResult(
        input_rgb=image,
        prefiltered_rgb=working_rgb,
        low_rgb=low_rgb,
        detail_raw=detail_raw,
        detail_normalized=detail_normalized,
        detail_centered=detail_centered,
        detail_uint8=detail_uint8,
        detail_uint16=detail_uint16,
        detail_centered_uint8=detail_centered_uint8,
        detail_centered_uint16=detail_centered_uint16,
        valid_mask=mask,
        spot_residual=spot_residual,
        spot_suppression_weight=spot_suppression_weight,
    )


def _prefilter_image(
    image: np.ndarray,
    pre_blur_sigma: float,
    pre_median_ksize: int,
    bilateral_d: int,
    bilateral_sigma_color: float,
    bilateral_sigma_space: float,
) -> np.ndarray:
    filtered = image.astype(np.float32).copy()
    median_ksize = _sanitize_odd_ksize(pre_median_ksize)
    if median_ksize > 1:
        filtered_u8 = np.clip(filtered * 255.0, 0.0, 255.0).round().astype(np.uint8)
        filtered_u8 = cv2.medianBlur(filtered_u8, median_ksize)
        filtered = filtered_u8.astype(np.float32) / 255.0
    if bilateral_d > 0 and bilateral_sigma_color > 0.0 and bilateral_sigma_space > 0.0:
        filtered = cv2.bilateralFilter(
            filtered,
            d=int(bilateral_d),
            sigmaColor=float(bilateral_sigma_color),
            sigmaSpace=float(bilateral_sigma_space),
        )
    if pre_blur_sigma > 1e-6:
        filtered = cv2.GaussianBlur(
            filtered,
            (0, 0),
            sigmaX=float(pre_blur_sigma),
            sigmaY=float(pre_blur_sigma),
        )
    return np.clip(filtered.astype(np.float32), 0.0, 1.0)


def _estimate_low_frequency(image: np.ndarray, valid_mask: np.ndarray, blur_sigma: float) -> np.ndarray:
    masked = image.astype(np.float32).copy()
    masked[~valid_mask] = 0.0
    valid_float = valid_mask.astype(np.float32)

    blurred_rgb = cv2.GaussianBlur(masked, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    blurred_valid = cv2.GaussianBlur(valid_float, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    low = np.zeros_like(image, dtype=np.float32)
    can_use = blurred_valid > 1e-6
    for channel in range(3):
        low_channel = np.zeros(valid_mask.shape, dtype=np.float32)
        low_channel[can_use] = blurred_rgb[:, :, channel][can_use] / blurred_valid[can_use]
        low[:, :, channel] = low_channel
    low[~valid_mask] = 0.0
    return np.clip(low, 0.0, 1.0)


def _extract_detail_gray(image_luma: np.ndarray, low_luma: np.ndarray, mode: str) -> np.ndarray:
    if mode == "gaussian_highpass":
        detail = image_luma - low_luma
    elif mode == "local_contrast":
        denom = np.maximum(low_luma, 1e-3)
        detail = (image_luma / denom) - 1.0
    elif mode == "unsharp":
        detail = 1.25 * (image_luma - low_luma)
    else:
        raise ValueError(f"Unsupported detail extraction mode: {mode}")
    return detail.astype(np.float32)


def _postprocess_detail_gray(
    detail_gray: np.ndarray,
    valid_mask: np.ndarray,
    post_median_ksize: int,
    clip_percentile: float,
    tanh_gain: float,
    detail_weight: np.ndarray | None,
    spot_median_ksize: int,
    spot_threshold_percentile: float,
    spot_threshold_scale: float,
    spot_suppression_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    processed = detail_gray.astype(np.float32).copy()
    median_ksize = _sanitize_odd_ksize(post_median_ksize)
    if median_ksize > 1:
        processed = cv2.medianBlur(processed, median_ksize)

    if detail_weight is not None:
        processed *= np.clip(detail_weight.astype(np.float32), 0.0, 1.0)

    values = np.abs(processed[valid_mask])
    if values.size == 0:
        processed[~valid_mask] = 0.0
        zeros = np.zeros(valid_mask.shape, dtype=np.float32)
        return processed, zeros, zeros

    processed, spot_residual, spot_suppression_weight = _suppress_spot_noise(
        detail_gray=processed,
        valid_mask=valid_mask,
        median_ksize=spot_median_ksize,
        threshold_percentile=spot_threshold_percentile,
        threshold_scale=spot_threshold_scale,
        suppression_strength=spot_suppression_strength,
    )

    values = np.abs(processed[valid_mask])
    extent = max(float(np.percentile(values, clip_percentile)), 1e-6)
    normalized = processed / extent
    if tanh_gain > 1e-6:
        normalized = np.tanh(normalized * tanh_gain) / np.tanh(tanh_gain)
    processed = normalized * extent
    processed[~valid_mask] = 0.0
    return processed.astype(np.float32), spot_residual, spot_suppression_weight


def _suppress_spot_noise(
    detail_gray: np.ndarray,
    valid_mask: np.ndarray,
    median_ksize: int,
    threshold_percentile: float,
    threshold_scale: float,
    suppression_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    processed = detail_gray.astype(np.float32).copy()
    residual = np.zeros(valid_mask.shape, dtype=np.float32)
    suppression_weight = np.zeros(valid_mask.shape, dtype=np.float32)

    median_ksize = _sanitize_odd_ksize(median_ksize)
    if median_ksize <= 1 or suppression_strength <= 1e-6:
        processed[~valid_mask] = 0.0
        return processed, residual, suppression_weight

    local_baseline = cv2.medianBlur(processed, median_ksize)
    residual = processed - local_baseline
    residual_values = np.abs(residual[valid_mask])
    if residual_values.size == 0:
        processed[~valid_mask] = 0.0
        return processed, residual, suppression_weight

    threshold = float(np.percentile(residual_values, threshold_percentile))
    threshold = max(threshold * max(threshold_scale, 1e-6), 1e-6)
    suppression_weight = np.clip((np.abs(residual) - threshold) / threshold, 0.0, 1.0).astype(np.float32)
    processed = processed - residual * suppression_weight * float(suppression_strength)
    processed[~valid_mask] = 0.0
    residual[~valid_mask] = 0.0
    suppression_weight[~valid_mask] = 0.0
    return processed.astype(np.float32), residual.astype(np.float32), suppression_weight


def _normalize_detail_gray(
    detail_gray: np.ndarray,
    valid_mask: np.ndarray,
    detail_strength: float,
    percentile_low: float,
    percentile_high: float,
) -> np.ndarray:
    values = detail_gray[valid_mask]
    if values.size == 0:
        return np.zeros(detail_gray.shape, dtype=np.float32)

    lo = float(np.percentile(values, percentile_low))
    hi = float(np.percentile(values, percentile_high))
    if hi <= lo + 1e-6:
        hi = lo + 1e-6

    normalized = (detail_gray - lo) / (hi - lo)
    normalized = np.clip(normalized, 0.0, 1.0)
    centered = (normalized - 0.5) * detail_strength + 0.5
    centered = np.clip(centered, 0.0, 1.0).astype(np.float32)
    centered[~valid_mask] = 0.0
    return centered


def _encode_centered_detail_gray(
    detail_gray: np.ndarray,
    valid_mask: np.ndarray,
    percentile_high: float,
) -> np.ndarray:
    values = np.abs(detail_gray[valid_mask])
    if values.size == 0:
        return np.zeros(detail_gray.shape, dtype=np.float32)

    extent = float(np.percentile(values, percentile_high))
    extent = max(extent, 1e-6)
    centered = np.clip(detail_gray / extent, -1.0, 1.0) * 0.5 + 0.5
    centered = centered.astype(np.float32)
    centered[~valid_mask] = 0.0
    return centered


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    ).astype(np.float32)


def _sanitize_odd_ksize(value: int) -> int:
    if value <= 1:
        return 0
    return value if value % 2 == 1 else value + 1
