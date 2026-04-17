"""Utility helpers for Stage 5 diffuse-based hybrid refinement."""

from __future__ import annotations

import cv2
import numpy as np


def luma(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    ).astype(np.float32)


def saturation(rgb: np.ndarray) -> np.ndarray:
    max_c = np.max(rgb, axis=2)
    min_c = np.min(rgb, axis=2)
    denom = np.maximum(max_c, 1e-6)
    return ((max_c - min_c) / denom).astype(np.float32)


def masked_low_frequency(image: np.ndarray, mask: np.ndarray, blur_sigma: float) -> np.ndarray:
    if blur_sigma <= 1e-6:
        output = image.astype(np.float32).copy()
        output[~mask] = 0.0
        return output

    masked = image.astype(np.float32).copy()
    masked[~mask] = 0.0
    valid = mask.astype(np.float32)
    blurred_rgb = cv2.GaussianBlur(masked, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    blurred_valid = cv2.GaussianBlur(valid, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    low = np.zeros_like(image, dtype=np.float32)
    can_use = blurred_valid > 1e-6
    for channel in range(image.shape[2]):
        low[:, :, channel][can_use] = blurred_rgb[:, :, channel][can_use] / blurred_valid[can_use]
    low[~mask] = 0.0
    return np.clip(low, 0.0, 1.0)


def build_helper_uv_mask(
    geometry_mask: np.ndarray,
    uv_mask_weight: np.ndarray | None,
    baking_mask_weight: np.ndarray | None,
) -> np.ndarray:
    helper = geometry_mask.astype(np.float32)
    if uv_mask_weight is not None:
        helper = np.maximum(helper, uv_mask_weight)
    if baking_mask_weight is not None:
        helper = np.maximum(helper, baking_mask_weight)
    helper = cv2.GaussianBlur(helper, (0, 0), sigmaX=2.0, sigmaY=2.0)
    return helper > 0.03


def build_skin_masks(
    diffuse_rgb: np.ndarray,
    helper_uv_mask: np.ndarray,
    roi_mask: np.ndarray,
    trusted_mask: np.ndarray,
    skin_expand_px: int,
    dark_feature_luma_threshold: float,
    dark_feature_saturation_threshold: float,
    dark_feature_blur_sigma: float,
) -> dict[str, np.ndarray]:
    roi_seed = roi_mask.astype(np.uint8)
    if roi_seed.sum() == 0:
        roi_seed = trusted_mask.astype(np.uint8)

    radius = max(int(skin_expand_px), 1)
    kernel_size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    expanded_skin = cv2.dilate(roi_seed, kernel) > 0
    expanded_skin &= helper_uv_mask

    diffuse_luma = luma(diffuse_rgb)
    diffuse_sat = saturation(diffuse_rgb)
    dark_features = (diffuse_luma < dark_feature_luma_threshold) & (diffuse_sat < dark_feature_saturation_threshold)
    if dark_feature_blur_sigma > 1e-6:
        dark_float = cv2.GaussianBlur(
            dark_features.astype(np.float32),
            (0, 0),
            sigmaX=dark_feature_blur_sigma,
            sigmaY=dark_feature_blur_sigma,
        )
        dark_features = dark_float > 0.35

    dark_features &= expanded_skin
    skin_process_mask = expanded_skin & ~dark_features
    trusted_skin_mask = trusted_mask & skin_process_mask
    fill_mask = skin_process_mask & ~trusted_skin_mask
    non_skin_exclusion_mask = helper_uv_mask & ~skin_process_mask
    return {
        "helper_uv_mask": helper_uv_mask,
        "dark_feature_mask": dark_features,
        "skin_process_mask": skin_process_mask,
        "trusted_skin_mask": trusted_skin_mask,
        "fill_mask": fill_mask,
        "non_skin_exclusion_mask": non_skin_exclusion_mask,
    }


def align_surface_reference_to_base(
    base_rgb: np.ndarray,
    surface_rgb: np.ndarray,
    trusted_mask: np.ndarray,
    blur_sigma: float,
    match_strength: float,
) -> np.ndarray:
    if not np.any(trusted_mask):
        return np.zeros_like(base_rgb, dtype=np.float32)
    base_low = masked_low_frequency(base_rgb, trusted_mask, blur_sigma)
    surface_low = masked_low_frequency(surface_rgb, trusted_mask, blur_sigma)
    aligned = surface_rgb + (base_low - surface_low) * float(match_strength)
    aligned[~trusted_mask] = 0.0
    return np.clip(aligned.astype(np.float32), 0.0, 1.0)


def color_match_hybrid_to_reference(
    hybrid_rgb: np.ndarray,
    color_reference_rgb: np.ndarray,
    trusted_mask: np.ndarray,
    blur_sigma: float,
    match_strength: float,
) -> np.ndarray:
    if not np.any(trusted_mask):
        return np.clip(hybrid_rgb.astype(np.float32), 0.0, 1.0)
    hybrid_low = masked_low_frequency(hybrid_rgb, trusted_mask, blur_sigma)
    reference_low = masked_low_frequency(color_reference_rgb, trusted_mask, blur_sigma)
    corrected = hybrid_rgb.astype(np.float32) + (reference_low - hybrid_low) * float(match_strength)
    corrected[~trusted_mask] = hybrid_rgb[~trusted_mask]
    return np.clip(corrected.astype(np.float32), 0.0, 1.0)


def fill_missing_surface_reference(
    aligned_surface: np.ndarray,
    trusted_mask: np.ndarray,
    fill_mask: np.ndarray,
) -> np.ndarray:
    filled = aligned_surface.astype(np.float32).copy()
    if not np.any(fill_mask):
        return filled
    inpaint_mask = fill_mask.astype(np.uint8) * 255
    aligned_u8 = np.clip(aligned_surface * 255.0, 0.0, 255.0).round().astype(np.uint8)
    filled_u8 = cv2.inpaint(aligned_u8, inpaint_mask, 5.0, cv2.INPAINT_TELEA)
    filled = filled_u8.astype(np.float32) / 255.0
    filled[~(trusted_mask | fill_mask)] = 0.0
    return np.clip(filled, 0.0, 1.0)


def fill_missing_skin_regions(
    hybrid_rgb: np.ndarray,
    skin_process_mask: np.ndarray,
    trusted_skin_mask: np.ndarray,
    fill_mask: np.ndarray,
    color_reference_rgb: np.ndarray,
    reference_blur_sigma: float,
    reference_mix: float,
) -> np.ndarray:
    filled = hybrid_rgb.astype(np.float32).copy()
    if not np.any(fill_mask):
        filled[~skin_process_mask] = hybrid_rgb[~skin_process_mask]
        return np.clip(filled, 0.0, 1.0)

    work_rgb = hybrid_rgb.astype(np.float32).copy()
    work_rgb[~trusted_skin_mask] = 0.0
    work_u8 = np.clip(work_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    inpaint_mask = fill_mask.astype(np.uint8) * 255
    inpaint_u8 = cv2.inpaint(work_u8, inpaint_mask, 5.0, cv2.INPAINT_TELEA)
    inpaint_rgb = inpaint_u8.astype(np.float32) / 255.0

    reference_low = masked_low_frequency(
        color_reference_rgb.astype(np.float32),
        skin_process_mask,
        reference_blur_sigma,
    )
    mix = float(np.clip(reference_mix, 0.0, 1.0))
    filled[fill_mask] = inpaint_rgb[fill_mask] * (1.0 - mix) + reference_low[fill_mask] * mix
    filled[trusted_skin_mask] = hybrid_rgb[trusted_skin_mask]
    filled[~skin_process_mask] = hybrid_rgb[~skin_process_mask]
    return np.clip(filled.astype(np.float32), 0.0, 1.0)


def extract_guidance_signal(
    surface_rgb: np.ndarray,
    skin_mask: np.ndarray,
    blur_sigma: float,
    clip_percentile: float,
    tanh_gain: float,
) -> np.ndarray:
    if not np.any(skin_mask):
        return np.zeros(skin_mask.shape, dtype=np.float32)
    surface_luma = luma(surface_rgb)
    low = masked_low_frequency(
        np.repeat(surface_luma[:, :, None], 3, axis=2),
        skin_mask,
        blur_sigma,
    )[:, :, 0]
    signal = surface_luma - low
    values = np.abs(signal[skin_mask])
    if values.size == 0:
        return np.zeros(skin_mask.shape, dtype=np.float32)
    extent = max(float(np.percentile(values, clip_percentile)), 1e-6)
    signal = signal / extent
    if tanh_gain > 1e-6:
        signal = np.tanh(signal * tanh_gain) / np.tanh(tanh_gain)
    signal[~skin_mask] = 0.0
    return np.clip(signal.astype(np.float32), -1.0, 1.0)


def decode_centered_detail_signal(detail_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    signal = np.clip((luma(detail_rgb) - 0.5) / 0.5, -1.0, 1.0).astype(np.float32)
    signal[~mask] = 0.0
    return signal


def encode_centered_detail_signal(signal: np.ndarray, mask: np.ndarray) -> np.ndarray:
    centered = np.clip(signal * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    rgb = np.repeat(centered[:, :, None], 3, axis=2)
    rgb[~mask] = 0.0
    return rgb


def compose_detail_signal(
    stage4_signal: np.ndarray,
    guidance_signal: np.ndarray,
    trusted_skin_mask: np.ndarray,
    fill_mask: np.ndarray,
    skin_process_mask: np.ndarray,
    guidance_mix: float,
    fill_guidance_scale: float,
) -> np.ndarray:
    combined = np.zeros(skin_process_mask.shape, dtype=np.float32)
    combined[trusted_skin_mask] = (
        stage4_signal[trusted_skin_mask] * (1.0 - float(guidance_mix))
        + guidance_signal[trusted_skin_mask] * float(guidance_mix)
    )
    combined[fill_mask] = guidance_signal[fill_mask] * float(fill_guidance_scale)
    combined[~skin_process_mask] = 0.0
    return np.clip(combined.astype(np.float32), -1.0, 1.0)


def build_detail_weight_map(
    process_mask: np.ndarray,
    trusted_skin_mask: np.ndarray,
    fill_mask: np.ndarray,
    coverage: np.ndarray,
    enhancement_mask: np.ndarray,
    mask_blur_sigma: float,
    edge_softness_px: float,
    coverage_gamma: float,
    weight_floor: float,
    fill_weight_scale: float,
) -> np.ndarray:
    weight = process_mask.astype(np.float32)
    if np.any(process_mask) and enhancement_mask.size > 0:
        blurred_enhancement = enhancement_mask.astype(np.float32)
        if mask_blur_sigma > 1e-6:
            blurred_enhancement = cv2.GaussianBlur(
                blurred_enhancement,
                (0, 0),
                sigmaX=mask_blur_sigma,
                sigmaY=mask_blur_sigma,
            )
        weight *= np.clip(blurred_enhancement, 0.0, 1.0)

    coverage_weight = np.clip(coverage.astype(np.float32) / 255.0, 0.0, 1.0)
    if coverage_gamma > 1e-6:
        coverage_weight = np.power(coverage_weight, coverage_gamma)
    weight *= coverage_weight
    if edge_softness_px > 1e-6 and np.any(process_mask):
        distance = cv2.distanceTransform(process_mask.astype(np.uint8), cv2.DIST_L2, 3)
        edge_weight = np.clip(distance / edge_softness_px, 0.0, 1.0).astype(np.float32)
        weight *= edge_weight

    weight = np.clip(weight, 0.0, 1.0)
    weight[trusted_skin_mask] = float(weight_floor) + (1.0 - float(weight_floor)) * weight[trusted_skin_mask]
    weight[fill_mask] *= float(fill_weight_scale)
    weight[~process_mask] = 0.0
    return np.clip(weight.astype(np.float32), 0.0, 1.0)
