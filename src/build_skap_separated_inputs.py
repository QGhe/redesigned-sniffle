"""Build separated SKAP inputs: base diffuse, detail guide, and packed variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .io_utils import ensure_output_dir, load_image, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build separated SKAP input assets.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/build_skap_separated_inputs.yaml"),
        help="Path to the SKAP separated-input YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))
    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))

    diffuse_rgb = _load_float_rgb(resolve_path(config["diffuse_path"], root=project_root))
    id_mask_rgb = _load_float_rgb(
        resolve_path(config["id_mask_path"], root=project_root),
        shape_hw=diffuse_rgb.shape[:2],
    )
    source_raw_key = "source_raw_path" if "source_raw_path" in config else "stage3_raw_path"
    source_filled_key = "source_filled_path" if "source_filled_path" in config else "stage3_filled_path"
    source_coverage_key = "source_coverage_path" if "source_coverage_path" in config else "stage3_coverage_path"
    source_label = str(config.get("source_label", "surface_source"))
    source_raw_rgb = _load_float_rgb(
        resolve_path(config[source_raw_key], root=project_root),
        shape_hw=diffuse_rgb.shape[:2],
    )
    source_filled_rgb = _load_float_rgb(
        resolve_path(config[source_filled_key], root=project_root),
        shape_hw=diffuse_rgb.shape[:2],
    )
    coverage = _load_gray(
        resolve_path(config[source_coverage_key], root=project_root),
        shape_hw=diffuse_rgb.shape[:2],
    )

    green_mask = _green_mask(id_mask_rgb)
    lip_mask = _lip_mask(id_mask_rgb)
    excluded_mask = green_mask
    skin_candidate_mask = ~excluded_mask

    hdr_process_mask = skin_candidate_mask & ~lip_mask & (coverage > 0.02)
    hdr_base_rgb = _build_hdr_aware_base(
        diffuse_rgb=diffuse_rgb,
        process_mask=hdr_process_mask,
        compress_enabled=bool(config.get("hdr_compress_enable", False)),
        low_sigma=float(config.get("hdr_low_sigma", 18.0)),
        threshold=float(config.get("hdr_threshold", 0.72)),
        rolloff_power=float(config.get("hdr_rolloff_power", 1.65)),
        target_white=float(config.get("hdr_target_white", 0.92)),
    )

    base_diffuse = _build_base_diffuse_aligned(
        diffuse_rgb=hdr_base_rgb,
        skin_candidate_mask=skin_candidate_mask,
        lip_mask=lip_mask,
        dark_hole_threshold=float(config.get("base_dark_hole_threshold", 0.10)),
        inpaint_radius=float(config.get("base_inpaint_radius", 3.0)),
        edge_blur_sigma=float(config.get("base_edge_blur_sigma", 2.5)),
    )

    detail_guide = _build_detail_guide(
        diffuse_rgb=diffuse_rgb,
        source_raw_rgb=source_raw_rgb,
        source_filled_rgb=source_filled_rgb,
        coverage=coverage,
        skin_candidate_mask=skin_candidate_mask,
        lip_mask=lip_mask,
        low_sigma=float(config.get("guide_low_sigma", 18.0)),
        smooth_sigma=float(config.get("guide_smooth_sigma", 1.2)),
        spot_median_ksize=int(config.get("guide_spot_median_ksize", 3)),
        clip_percentile=float(config.get("guide_clip_percentile", 95.0)),
        tanh_gain=float(config.get("guide_tanh_gain", 1.35)),
        positive_scale=float(config.get("guide_positive_scale", 0.18)),
        negative_scale=float(config.get("guide_negative_scale", 0.38)),
        skin_weight_gamma=float(config.get("guide_skin_weight_gamma", 1.0)),
    )

    strengths = {
        "low": float(config.get("detail_strength_low", 0.08)),
        "mid": float(config.get("detail_strength_mid", 0.14)),
        "high": float(config.get("detail_strength_high", 0.20)),
    }
    packed_outputs: dict[str, np.ndarray] = {}
    packed_mask = _build_packed_detail_mask(
        detail_guide=detail_guide,
        excluded_mask=excluded_mask,
        skin_candidate_mask=skin_candidate_mask,
    )
    for name, strength in strengths.items():
        packed_outputs[name] = _build_packed_input(
            base_rgb=base_diffuse,
            detail_guide=detail_guide,
            excluded_mask=excluded_mask,
            packed_mask=packed_mask,
            strength=strength,
            channel=str(config.get("packed_channel", "B")),
        )

    _write_rgb(output_root / "base_diffuse_aligned.png", base_diffuse, bit_depth=8)
    _write_rgb(output_root / "base_diffuse_aligned_16bit.png", base_diffuse, bit_depth=16)
    _write_hdr(output_root / "base_diffuse_aligned.hdr", base_diffuse)
    _write_rgb(output_root / "hdr_base_preview.png", hdr_base_rgb, bit_depth=8)
    _write_hdr(output_root / "hdr_base_preview.hdr", hdr_base_rgb)
    detail_guide_centered = detail_guide * 0.5 + 0.5
    _write_gray_rgb(output_root / "skap_detail_guide.png", detail_guide_centered)
    _write_gray_rgb(output_root / "skap_detail_guide_16bit.png", detail_guide_centered, bit_depth=16)
    for name, image in packed_outputs.items():
        _write_rgb(output_root / f"skap_input_packed_{name}.png", image, bit_depth=8)
        _write_rgb(output_root / f"skap_input_packed_{name}_16bit.png", image, bit_depth=16)
        _write_hdr(output_root / f"skap_input_packed_{name}.hdr", image)

    cv2.imwrite(str(output_root / "idmask_green_exclusion.png"), excluded_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "idmask_lip_region.png"), lip_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "packed_detail_mask.png"), np.clip(packed_mask * 255.0, 0.0, 255.0).round().astype(np.uint8))
    _write_gray_rgb(output_root / "skap_detail_delta_preview.png", detail_guide_centered)
    _write_rgb(output_root / "source_raw_resized.png", source_raw_rgb, bit_depth=8)
    _write_rgb(output_root / "source_filled_resized.png", source_filled_rgb, bit_depth=8)
    compare = np.concatenate(
        [
            _to_u8_rgb(base_diffuse),
            _to_u8_rgb(np.repeat(detail_guide_centered[:, :, None], 3, axis=2)),
            _to_u8_rgb(packed_outputs["low"]),
            _to_u8_rgb(packed_outputs["mid"]),
            _to_u8_rgb(packed_outputs["high"]),
        ],
        axis=1,
    )
    cv2.imwrite(str(output_root / "skap_input_compare_strip.png"), cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))

    metrics_mask = (coverage > 0.02) & skin_candidate_mask & ~lip_mask
    metrics_lines, recommended_name = _build_channel_metrics_summary(
        base_diffuse=base_diffuse,
        packed_outputs=packed_outputs,
        source_raw_rgb=source_raw_rgb,
        metrics_mask=metrics_mask,
    )
    (output_root / "channel_metrics.txt").write_text("\n".join(metrics_lines) + "\n", encoding="utf-8")

    summary = [
        "SKAP Separated Inputs",
        "",
        f"source_label={source_label}",
        f"detail_strength_low={strengths['low']:.4f}",
        f"detail_strength_mid={strengths['mid']:.4f}",
        f"detail_strength_high={strengths['high']:.4f}",
        f"recommended_input=skap_input_packed_{recommended_name}.png",
        "recommended_channel=B",
        "",
        "Notes:",
        "- base_diffuse_aligned stays close to the HDR-aware base low-frequency color.",
        "- skap_detail_guide is a neutral grayscale guide with 0 as neutral in internal representation.",
        "- skap_input_packed injects the guide only into one channel while keeping overall color close to the base diffuse.",
    ]
    (output_root / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")


def _load_float_rgb(path: Path, shape_hw: tuple[int, int] | None = None) -> np.ndarray:
    image = load_image(path)
    if shape_hw is not None and image.shape[:2] != shape_hw:
        image = cv2.resize(image, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR)
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    elif image.dtype == np.uint16:
        image = image.astype(np.float32) / 65535.0
    else:
        image = np.maximum(image.astype(np.float32), 0.0)
    return image


def _load_gray(path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return np.zeros(shape_hw, dtype=np.float32)
    if image.shape[:2] != shape_hw:
        image = cv2.resize(image, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    ).astype(np.float32)


def _green_mask(id_mask_rgb: np.ndarray) -> np.ndarray:
    return (
        (id_mask_rgb[:, :, 1] > 0.75)
        & (id_mask_rgb[:, :, 0] < 0.35)
        & (id_mask_rgb[:, :, 2] < 0.35)
    )


def _lip_mask(id_mask_rgb: np.ndarray) -> np.ndarray:
    return (
        (id_mask_rgb[:, :, 0] > 0.75)
        & (id_mask_rgb[:, :, 1] < 0.35)
        & (id_mask_rgb[:, :, 2] < 0.35)
    )


def _build_base_diffuse_aligned(
    diffuse_rgb: np.ndarray,
    skin_candidate_mask: np.ndarray,
    lip_mask: np.ndarray,
    dark_hole_threshold: float,
    inpaint_radius: float,
    edge_blur_sigma: float,
) -> np.ndarray:
    base = diffuse_rgb.astype(np.float32).copy()
    diffuse_luma = _luma(diffuse_rgb)
    # Only repair obviously dark gaps that fall inside likely skin territory.
    hole_mask = skin_candidate_mask & ~lip_mask & (diffuse_luma < dark_hole_threshold)
    if np.any(hole_mask):
        u8 = _to_u8_rgb(diffuse_rgb)
        filled = cv2.inpaint(u8, hole_mask.astype(np.uint8) * 255, inpaint_radius, cv2.INPAINT_TELEA)
        filled_rgb = filled.astype(np.float32) / 255.0
        alpha = hole_mask.astype(np.float32)
        if edge_blur_sigma > 1e-6:
            alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=edge_blur_sigma, sigmaY=edge_blur_sigma)
        alpha = np.clip(alpha, 0.0, 1.0)
        base = diffuse_rgb * (1.0 - alpha[:, :, None]) + filled_rgb * alpha[:, :, None]
    return np.clip(base.astype(np.float32), 0.0, None)


def _build_hdr_aware_base(
    diffuse_rgb: np.ndarray,
    process_mask: np.ndarray,
    compress_enabled: bool,
    low_sigma: float,
    threshold: float,
    rolloff_power: float,
    target_white: float,
) -> np.ndarray:
    base = np.maximum(diffuse_rgb.astype(np.float32), 0.0)
    if not compress_enabled or not np.any(process_mask):
        return base

    luma = _luma(base)
    low = _masked_gaussian(luma, process_mask, low_sigma)
    detail = luma - low

    compressed_low = low.copy()
    bright = process_mask & (compressed_low > threshold)
    if np.any(bright):
        excess = np.maximum(compressed_low[bright] - threshold, 0.0)
        shoulder = excess / (1.0 + np.power(excess, max(rolloff_power, 1e-6)))
        compressed_low[bright] = threshold + shoulder

    target_luma = compressed_low + detail
    if np.any(process_mask):
        white_point = max(float(np.percentile(target_luma[process_mask], 99.7)), 1e-6)
        scale = min(target_white / white_point, 1.0)
        target_luma[process_mask] *= scale

    source_luma = np.maximum(luma, 1e-6)
    scaled = base * (target_luma / source_luma)[:, :, None]
    scaled[~process_mask] = base[~process_mask]
    return np.maximum(scaled.astype(np.float32), 0.0)


def _build_detail_guide(
    diffuse_rgb: np.ndarray,
    source_raw_rgb: np.ndarray,
    source_filled_rgb: np.ndarray,
    coverage: np.ndarray,
    skin_candidate_mask: np.ndarray,
    lip_mask: np.ndarray,
    low_sigma: float,
    smooth_sigma: float,
    spot_median_ksize: int,
    clip_percentile: float,
    tanh_gain: float,
    positive_scale: float,
    negative_scale: float,
    skin_weight_gamma: float,
) -> np.ndarray:
    diffuse_luma = _luma(diffuse_rgb)
    source_luma = _luma(source_filled_rgb)
    valid = (coverage > 0.02) & skin_candidate_mask & ~lip_mask

    # Align the projected low-frequency luma toward the diffuse so the guide carries
    # mostly directional detail rather than broad brightness mismatch.
    aligned_luma = _align_gray_to_reference(
        source=source_luma,
        reference=diffuse_luma,
        valid_mask=valid,
        blur_sigma=21.0,
    )
    detail = aligned_luma - _masked_gaussian(aligned_luma, valid, low_sigma)

    if spot_median_ksize >= 3 and spot_median_ksize % 2 == 1:
        detail = cv2.medianBlur(detail.astype(np.float32), spot_median_ksize)

    detail = _normalize_signed(detail, valid, clip_percentile, tanh_gain)
    detail = np.where(detail >= 0.0, detail * positive_scale, detail * negative_scale).astype(np.float32)
    detail = cv2.GaussianBlur(detail, (0, 0), sigmaX=smooth_sigma, sigmaY=smooth_sigma)

    skin_weight = _build_skin_detail_weight(valid)
    if skin_weight_gamma > 1e-6:
        skin_weight = np.power(np.clip(skin_weight, 0.0, 1.0), skin_weight_gamma)
    detail *= skin_weight
    detail[~valid] = 0.0
    return np.clip(detail.astype(np.float32), -1.0, 1.0)


def _build_channel_metrics_summary(
    base_diffuse: np.ndarray,
    packed_outputs: dict[str, np.ndarray],
    source_raw_rgb: np.ndarray,
    metrics_mask: np.ndarray,
) -> tuple[list[str], str]:
    if not np.any(metrics_mask):
        return ["No valid metrics mask pixels were available."], next(iter(packed_outputs.keys()))

    reference_hp = _highpass(_luma(source_raw_rgb), sigma=11.0)
    reference_values = reference_hp[metrics_mask]

    lines = [
        "SKAP Channel Metrics",
        "",
        "Reference detail source: high-pass luma from source_raw_resized.png",
        "",
    ]
    best_name = next(iter(packed_outputs.keys()))
    best_score = -1e9
    base_b = base_diffuse[:, :, 2]
    base_b_hp = _highpass(base_b, sigma=11.0)
    base_b_corr = _safe_corr(reference_values, base_b_hp[metrics_mask])
    base_b_std = float(base_b_hp[metrics_mask].std())
    lines.append(f"base_diffuse.B: hp_std={base_b_std:.6f}, corr_to_source={base_b_corr:.6f}")
    lines.append("")

    for name, image in packed_outputs.items():
        channel_hp = _highpass(image[:, :, 2], sigma=11.0)
        channel_values = channel_hp[metrics_mask]
        hp_std = float(channel_values.std())
        corr = _safe_corr(reference_values, channel_values)
        score = corr * 0.75 + min(hp_std / max(base_b_std, 1e-6), 2.0) * 0.25
        lines.append(f"{name}.B: hp_std={hp_std:.6f}, corr_to_source={corr:.6f}, score={score:.6f}")
        if score > best_score:
            best_score = score
            best_name = name

    lines.extend(
        [
            "",
            f"Recommended packed level: {best_name}",
            "Recommended SKAP channel: B",
        ]
    )
    return lines, best_name


def _highpass(gray: np.ndarray, sigma: float) -> np.ndarray:
    low = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    return gray.astype(np.float32) - low


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    a_std = float(a.std())
    b_std = float(b.std())
    if a_std <= 1e-8 or b_std <= 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _align_gray_to_reference(
    source: np.ndarray,
    reference: np.ndarray,
    valid_mask: np.ndarray,
    blur_sigma: float,
) -> np.ndarray:
    if not np.any(valid_mask):
        return source
    source_low = _masked_gaussian(source, valid_mask, blur_sigma)
    reference_low = _masked_gaussian(reference, valid_mask, blur_sigma)
    aligned = source + (reference_low - source_low)
    aligned[~valid_mask] = 0.0
    return aligned.astype(np.float32)


def _masked_gaussian(gray: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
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


def _normalize_signed(detail: np.ndarray, valid_mask: np.ndarray, clip_percentile: float, tanh_gain: float) -> np.ndarray:
    values = np.abs(detail[valid_mask])
    if values.size == 0:
        return np.zeros_like(detail, dtype=np.float32)
    extent = max(float(np.percentile(values, clip_percentile)), 1e-6)
    normalized = detail / extent
    if tanh_gain > 1e-6:
        normalized = np.tanh(normalized * tanh_gain) / np.tanh(tanh_gain)
    normalized[~valid_mask] = 0.0
    return np.clip(normalized.astype(np.float32), -1.0, 1.0)


def _build_skin_detail_weight(valid_mask: np.ndarray) -> np.ndarray:
    if not np.any(valid_mask):
        return np.zeros(valid_mask.shape, dtype=np.float32)
    ys, xs = np.where(valid_mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = max(y1 - y0 + 1, 1)
    w = max(x1 - x0 + 1, 1)
    yy, xx = np.mgrid[0:valid_mask.shape[0], 0:valid_mask.shape[1]].astype(np.float32)

    forehead = np.exp(-(((xx - (x0 + x1) * 0.5) / max(w * 0.24, 1.0)) ** 2 + ((yy - (y0 + h * 0.22)) / max(h * 0.13, 1.0)) ** 2) * 0.5)
    nose = np.exp(-(((xx - (x0 + x1) * 0.5) / max(w * 0.09, 1.0)) ** 2 + ((yy - (y0 + h * 0.48)) / max(h * 0.18, 1.0)) ** 2) * 0.5)
    cheek_l = np.exp(-(((xx - (x0 + w * 0.34)) / max(w * 0.16, 1.0)) ** 2 + ((yy - (y0 + h * 0.50)) / max(h * 0.16, 1.0)) ** 2) * 0.5)
    cheek_r = np.exp(-(((xx - (x0 + w * 0.66)) / max(w * 0.16, 1.0)) ** 2 + ((yy - (y0 + h * 0.50)) / max(h * 0.16, 1.0)) ** 2) * 0.5)
    chin = np.exp(-(((xx - (x0 + x1) * 0.5) / max(w * 0.16, 1.0)) ** 2 + ((yy - (y0 + h * 0.70)) / max(h * 0.12, 1.0)) ** 2) * 0.5)

    edge_distance = cv2.distanceTransform(valid_mask.astype(np.uint8), cv2.DIST_L2, 3)
    edge_weight = np.clip(edge_distance / 140.0, 0.0, 1.0)
    weight = np.maximum.reduce(
        [
            forehead.astype(np.float32),
            nose.astype(np.float32),
            cheek_l.astype(np.float32),
            cheek_r.astype(np.float32),
            chin.astype(np.float32),
        ]
    )
    weight = np.maximum(weight * 0.95, edge_weight * 0.45)
    weight[~valid_mask] = 0.0
    return np.clip(weight.astype(np.float32), 0.0, 1.0)


def _build_packed_input(
    base_rgb: np.ndarray,
    detail_guide: np.ndarray,
    excluded_mask: np.ndarray,
    packed_mask: np.ndarray,
    strength: float,
    channel: str,
) -> np.ndarray:
    packed = base_rgb.astype(np.float32).copy()
    channel_map = {"R": 0, "G": 1, "B": 2}
    idx = channel_map.get(channel.upper(), 2)
    base_luma = _luma(base_rgb)
    guided_channel = np.clip(base_luma + detail_guide * float(strength), 0.0, 1.0)
    blend = np.clip(packed_mask * 0.88, 0.0, 0.88)
    packed[:, :, idx] = np.clip(base_rgb[:, :, idx] * (1.0 - blend) + guided_channel * blend, 0.0, 1.0)
    packed[excluded_mask] = base_rgb[excluded_mask]
    return np.clip(packed.astype(np.float32), 0.0, 1.0)


def _build_packed_detail_mask(detail_guide: np.ndarray, excluded_mask: np.ndarray, skin_candidate_mask: np.ndarray) -> np.ndarray:
    valid = skin_candidate_mask & ~excluded_mask
    if not np.any(valid):
        return np.zeros(detail_guide.shape, dtype=np.float32)
    ys, xs = np.where(valid)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h = max(y1 - y0 + 1, 1)
    w = max(x1 - x0 + 1, 1)
    yy, xx = np.mgrid[0:detail_guide.shape[0], 0:detail_guide.shape[1]].astype(np.float32)

    central = np.exp(
        -(
            (((xx - (x0 + x1) * 0.5) / max(w * 0.32, 1.0)) ** 2)
            + (((yy - (y0 + h * 0.46)) / max(h * 0.28, 1.0)) ** 2)
        ) * 0.5
    ).astype(np.float32)
    forehead = np.exp(
        -(
            (((xx - (x0 + x1) * 0.5) / max(w * 0.26, 1.0)) ** 2)
            + (((yy - (y0 + h * 0.22)) / max(h * 0.12, 1.0)) ** 2)
        ) * 0.5
    ).astype(np.float32)
    cheeks = np.maximum(
        np.exp(
            -(
                (((xx - (x0 + w * 0.34)) / max(w * 0.16, 1.0)) ** 2)
                + (((yy - (y0 + h * 0.50)) / max(h * 0.16, 1.0)) ** 2)
            ) * 0.5
        ).astype(np.float32),
        np.exp(
            -(
                (((xx - (x0 + w * 0.66)) / max(w * 0.16, 1.0)) ** 2)
                + (((yy - (y0 + h * 0.50)) / max(h * 0.16, 1.0)) ** 2)
            ) * 0.5
        ).astype(np.float32),
    )
    edge_distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
    edge_weight = np.clip(edge_distance / 180.0, 0.0, 1.0)
    amplitude = np.clip(np.abs(detail_guide) / 0.10, 0.0, 1.0)
    amplitude = cv2.GaussianBlur(amplitude, (0, 0), sigmaX=5.0, sigmaY=5.0)

    mask = np.maximum.reduce([central * 0.75, forehead * 0.95, cheeks * 0.85, edge_weight * 0.35])
    mask *= amplitude
    mask *= valid.astype(np.float32)
    return np.clip(mask.astype(np.float32), 0.0, 1.0)


def _to_u8_rgb(rgb: np.ndarray) -> np.ndarray:
    return np.clip(_preview_tonemap(rgb) * 255.0, 0.0, 255.0).round().astype(np.uint8)


def _write_rgb(path: Path, rgb: np.ndarray, bit_depth: int) -> None:
    preview = _preview_tonemap(rgb)
    if bit_depth == 16:
        image = np.clip(preview * 65535.0, 0.0, 65535.0).round().astype(np.uint16)
    else:
        image = np.clip(preview * 255.0, 0.0, 255.0).round().astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def _write_gray_rgb(path: Path, gray_or_rgb: np.ndarray, bit_depth: int = 8) -> None:
    if gray_or_rgb.ndim == 2:
        rgb = np.repeat(gray_or_rgb[:, :, None], 3, axis=2)
    else:
        rgb = gray_or_rgb
    _write_rgb(path, rgb, bit_depth)


def _preview_tonemap(rgb: np.ndarray) -> np.ndarray:
    image = np.maximum(rgb.astype(np.float32), 0.0)
    return image / (1.0 + image)


def _write_hdr(path: Path, rgb: np.ndarray) -> None:
    image = np.maximum(rgb.astype(np.float32), 0.0)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
