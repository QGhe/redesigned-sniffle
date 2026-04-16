"""Multi-camera UV blending helpers for Stage 3."""

from __future__ import annotations

import numpy as np


def best_view_blend(samples: np.ndarray, weights: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    safe_weights = np.where(valid, weights, -1.0)
    best_index = np.argmax(safe_weights, axis=0)
    best_weight = np.take_along_axis(safe_weights, best_index[None, ...], axis=0)[0]
    best_rgb = np.take_along_axis(samples, best_index[None, ..., None], axis=0)[0]
    best_rgb[best_weight <= 0.0] = 0.0
    return best_rgb, best_index.astype(np.int32)


def weighted_blend(samples: np.ndarray, weights: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    masked_weights = np.where(valid, weights, 0.0)
    weight_sum = masked_weights.sum(axis=0, keepdims=True)
    safe_sum = np.where(weight_sum <= 1e-8, 1.0, weight_sum)
    blended = (samples * masked_weights[..., None]).sum(axis=0) / safe_sum[0, ..., None]
    blended[weight_sum[0] <= 1e-8] = 0.0
    best_index = np.argmax(masked_weights, axis=0).astype(np.int32)
    return blended, best_index


def top2_blend(samples: np.ndarray, weights: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    masked_weights = np.where(valid, weights, 0.0)
    num_cameras = masked_weights.shape[0]
    if num_cameras == 1:
        return weighted_blend(samples, weights, valid)

    top2_idx = np.argpartition(masked_weights, kth=max(num_cameras - 2, 0), axis=0)[-2:]
    top2_weights = np.take_along_axis(masked_weights, top2_idx, axis=0)
    top2_samples = np.take_along_axis(samples, top2_idx[..., None], axis=0)
    weight_sum = top2_weights.sum(axis=0, keepdims=True)
    safe_sum = np.where(weight_sum <= 1e-8, 1.0, weight_sum)
    blended = (top2_samples * top2_weights[..., None]).sum(axis=0) / safe_sum[0, ..., None]
    blended[weight_sum[0] <= 1e-8] = 0.0
    best_of_two = np.argmax(top2_weights, axis=0)[None, ...]
    best_index = np.take_along_axis(top2_idx, best_of_two, axis=0)[0].astype(np.int32)
    return blended, best_index
