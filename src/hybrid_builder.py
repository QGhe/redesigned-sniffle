"""Hybrid diffuse generation helpers for Stage 5."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HybridBuildResult:
    diffuse_rgb: np.ndarray
    detail_rgb: np.ndarray
    detail_signal: np.ndarray
    hybrid_rgb: np.ndarray
    hybrid_uint8: np.ndarray
    hybrid_uint16: np.ndarray | None
    detail_channel_preview: np.ndarray


def build_hybrid_diffuse(
    diffuse_rgb: np.ndarray,
    detail_rgb: np.ndarray,
    valid_mask: np.ndarray,
    mode: str,
    detail_encoding: str,
    detail_strength: float,
    output_16bit: bool,
    detail_weight: np.ndarray | None = None,
    detail_signal_limit: float = 1.0,
    smooth_amount: float = 0.0,
    smooth_d: int = 0,
    smooth_sigma_color: float = 0.0,
    smooth_sigma_space: float = 0.0,
) -> HybridBuildResult:
    diffuse = np.clip(diffuse_rgb.astype(np.float32), 0.0, 1.0)
    detail = np.clip(detail_rgb.astype(np.float32), 0.0, 1.0)
    mask = valid_mask.astype(bool)
    detail_signal = _decode_detail_signal(detail=detail, mask=mask, encoding=detail_encoding)
    if detail_signal_limit < 1.0:
        limit = max(float(detail_signal_limit), 1e-6)
        detail_signal = np.clip(detail_signal, -limit, limit)
    if detail_weight is not None:
        detail_signal *= np.clip(detail_weight.astype(np.float32), 0.0, 1.0)

    hybrid = _blend_hybrid(
        diffuse=diffuse,
        detail_signal=detail_signal,
        mask=mask,
        mode=mode,
        detail_strength=detail_strength,
    )
    hybrid = _smooth_hybrid(
        hybrid=hybrid,
        mask=mask,
        smooth_amount=smooth_amount,
        smooth_d=smooth_d,
        smooth_sigma_color=smooth_sigma_color,
        smooth_sigma_space=smooth_sigma_space,
        smooth_weight=detail_weight,
    )
    hybrid[~mask] = diffuse[~mask]

    hybrid_uint8 = np.clip(hybrid * 255.0, 0.0, 255.0).round().astype(np.uint8)
    hybrid_uint16 = None
    if output_16bit:
        hybrid_uint16 = np.clip(hybrid * 65535.0, 0.0, 65535.0).round().astype(np.uint16)

    detail_preview = _detail_preview_rgb(detail_signal=detail_signal, mask=mask)
    return HybridBuildResult(
        diffuse_rgb=diffuse,
        detail_rgb=detail,
        detail_signal=detail_signal,
        hybrid_rgb=hybrid,
        hybrid_uint8=hybrid_uint8,
        hybrid_uint16=hybrid_uint16,
        detail_channel_preview=detail_preview,
    )


def _blend_hybrid(
    diffuse: np.ndarray,
    detail_signal: np.ndarray,
    mask: np.ndarray,
    mode: str,
    detail_strength: float,
) -> np.ndarray:
    diffuse_luma = _luma(diffuse)
    detail_delta = detail_signal * detail_strength

    if mode == "add":
        hybrid_luma = np.clip(diffuse_luma + detail_delta, 0.0, 1.0)
        hybrid = _apply_luma_preserve_chroma(diffuse=diffuse, target_luma=hybrid_luma)
    elif mode == "softlight_like":
        detail_soft = np.clip(0.5 + detail_delta, 0.0, 1.0)
        hybrid = _softlight(diffuse, np.repeat(detail_soft[:, :, None], 3, axis=2))
    elif mode == "skap_blue_detail":
        # Preserve the original diffuse look in R/G so the head tile can still
        # connect to the untouched body tiles, while placing stronger readable
        # surface-direction cues into B for SKAP's channel selection.
        blue = np.clip(
            diffuse[:, :, 2]
            + detail_delta * 1.10
            + (diffuse_luma - diffuse[:, :, 2]) * 0.12,
            0.0,
            1.0,
        )
        hybrid = diffuse.copy()
        hybrid[:, :, 2] = blue
    elif mode == "channel_packed":
        r = diffuse_luma
        g = np.clip(diffuse_luma * 1.05, 0.0, 1.0)
        b = np.clip(diffuse_luma + detail_delta, 0.0, 1.0)
        hybrid = np.stack([r, g, b], axis=2)
    else:
        raise ValueError(f"Unsupported hybrid blend mode: {mode}")

    hybrid[~mask] = diffuse[~mask]
    return np.clip(hybrid.astype(np.float32), 0.0, 1.0)


def _decode_detail_signal(detail: np.ndarray, mask: np.ndarray, encoding: str) -> np.ndarray:
    detail_luma = _luma(detail)
    if encoding == "centered":
        signal = np.clip((detail_luma - 0.5) / 0.5, -1.0, 1.0)
    elif encoding == "legacy_normalized":
        valid_values = detail_luma[mask]
        if valid_values.size == 0:
            signal = np.zeros(detail_luma.shape, dtype=np.float32)
        else:
            neutral = float(np.median(valid_values))
            scale = max(float(np.percentile(np.abs(valid_values - neutral), 98.0)), 1e-6)
            signal = np.clip((detail_luma - neutral) / scale, -1.0, 1.0)
    else:
        raise ValueError(f"Unsupported detail encoding: {encoding}")
    signal[~mask] = 0.0
    return signal.astype(np.float32)


def _detail_preview_rgb(detail_signal: np.ndarray, mask: np.ndarray) -> np.ndarray:
    preview_gray = np.clip(detail_signal * 0.5 + 0.5, 0.0, 1.0)
    preview = np.repeat(preview_gray[:, :, None], 3, axis=2)
    preview[~mask] = 0.0
    return np.clip(preview, 0.0, 1.0)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    ).astype(np.float32)


def _softlight(base: np.ndarray, blend: np.ndarray) -> np.ndarray:
    return ((1.0 - 2.0 * blend) * base * base + 2.0 * blend * base).astype(np.float32)


def _apply_luma_preserve_chroma(diffuse: np.ndarray, target_luma: np.ndarray) -> np.ndarray:
    source_luma = np.maximum(_luma(diffuse), 1e-6)
    scale = (target_luma / source_luma).astype(np.float32)
    return np.clip(diffuse * scale[:, :, None], 0.0, 1.0).astype(np.float32)


def _smooth_hybrid(
    hybrid: np.ndarray,
    mask: np.ndarray,
    smooth_amount: float,
    smooth_d: int,
    smooth_sigma_color: float,
    smooth_sigma_space: float,
    smooth_weight: np.ndarray | None,
) -> np.ndarray:
    if smooth_amount <= 1e-6 or smooth_d <= 0 or smooth_sigma_color <= 0.0 or smooth_sigma_space <= 0.0:
        return hybrid

    filtered = cv2_bilateral_rgb(
        hybrid,
        d=smooth_d,
        sigma_color=smooth_sigma_color,
        sigma_space=smooth_sigma_space,
    )
    weight = mask.astype(np.float32) * float(smooth_amount)
    if smooth_weight is not None:
        weight *= np.clip(smooth_weight.astype(np.float32), 0.0, 1.0)
    return hybrid * (1.0 - weight[:, :, None]) + filtered * weight[:, :, None]


def cv2_bilateral_rgb(image: np.ndarray, d: int, sigma_color: float, sigma_space: float) -> np.ndarray:
    channels = []
    for idx in range(image.shape[2]):
        channels.append(
            cv2.bilateralFilter(
                image[:, :, idx].astype(np.float32),
                d=int(d),
                sigmaColor=float(sigma_color),
                sigmaSpace=float(sigma_space),
            )
        )
    return np.stack(channels, axis=2).astype(np.float32)
