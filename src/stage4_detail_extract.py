"""Stage 4 specular detail extraction."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .detail_extract import extract_specular_detail
from .io_utils import ensure_output_dir, load_image, load_yaml, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 4 specular detail extraction.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage4_detail_extract.yaml"),
        help="Path to the Stage 4 YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))
    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))

    input_path = resolve_path(config["input_uv_baked_path"], root=project_root)
    compare_raw_path = resolve_path(config["input_uv_baked_raw_path"], root=project_root)
    geometry_mask_path = resolve_path(config["geometry_mask_path"], root=project_root)
    coverage_path = resolve_path(config["coverage_path"], root=project_root)
    enhancement_mask_path = resolve_path(config["enhancement_mask_path"], root=project_root) if config.get("enhancement_mask_path") else None

    image_rgb = _load_float_rgb(input_path)
    compare_raw_rgb = _load_float_rgb(compare_raw_path) if compare_raw_path.exists() else None
    geometry_mask = _load_mask(geometry_mask_path, image_rgb.shape[:2])
    coverage = _load_grayscale(coverage_path, image_rgb.shape[:2])
    valid_mask = geometry_mask & (coverage > 0)
    detail_weight = _build_detail_weight_map(
        valid_mask=valid_mask,
        coverage=coverage,
        enhancement_mask_path=enhancement_mask_path,
        shape_hw=image_rgb.shape[:2],
        mask_blur_sigma=float(config.get("enhancement_mask_blur_sigma", 8.0)),
        edge_softness_px=float(config.get("edge_softness_px", 18.0)),
        coverage_gamma=float(config.get("coverage_gamma", 0.5)),
        weight_floor=float(config.get("detail_weight_floor", 0.0)),
    )

    mode = str(config.get("detail_mode", "gaussian_highpass"))
    compare_modes = config.get("compare_modes", [])
    blur_sigma = float(config.get("blur_sigma", 9.0))
    detail_strength = float(config.get("detail_strength", 1.25))
    p_low = float(config.get("normalize_percentile_low", 2.0))
    p_high = float(config.get("normalize_percentile_high", 98.0))
    output_16bit = bool(config.get("output_16bit", True))

    requested_modes = [mode]
    if isinstance(compare_modes, list):
        for item in compare_modes:
            item_str = str(item)
            if item_str not in requested_modes:
                requested_modes.append(item_str)

    results: dict[str, object] = {}
    for current_mode in requested_modes:
        results[current_mode] = extract_specular_detail(
            image_rgb=image_rgb,
            valid_mask=valid_mask,
            mode=current_mode,
            blur_sigma=blur_sigma,
            detail_strength=detail_strength,
            normalize_percentile_low=p_low,
            normalize_percentile_high=p_high,
            output_16bit=output_16bit,
            pre_blur_sigma=float(config.get("pre_blur_sigma", 0.0)),
            pre_median_ksize=int(config.get("pre_median_ksize", 0)),
            pre_bilateral_d=int(config.get("pre_bilateral_d", 0)),
            pre_bilateral_sigma_color=float(config.get("pre_bilateral_sigma_color", 0.0)),
            pre_bilateral_sigma_space=float(config.get("pre_bilateral_sigma_space", 0.0)),
            post_median_ksize=int(config.get("post_median_ksize", 0)),
            detail_clip_percentile=float(config.get("detail_clip_percentile", 95.0)),
            detail_tanh_gain=float(config.get("detail_tanh_gain", 1.5)),
            detail_weight=detail_weight,
            spot_median_ksize=int(config.get("spot_median_ksize", 0)),
            spot_threshold_percentile=float(config.get("spot_threshold_percentile", 75.0)),
            spot_threshold_scale=float(config.get("spot_threshold_scale", 1.0)),
            spot_suppression_strength=float(config.get("spot_suppression_strength", 0.0)),
        )

    _save_stage4_outputs(
        output_root=output_root,
        primary_mode=mode,
        primary_result=results[mode],
        all_results=results,
        geometry_mask=geometry_mask,
        coverage=coverage,
        detail_weight=detail_weight,
        compare_raw_rgb=compare_raw_rgb,
        config=config,
    )
    _write_mode_summary(
        output_root=output_root,
        results=results,
    )
    _write_mode_contact_sheet(
        output_root=output_root,
        results=results,
        geometry_mask=geometry_mask,
    )
    _write_log(
        output_root=output_root,
        input_path=input_path,
        compare_raw_path=compare_raw_path if compare_raw_path.exists() else None,
        geometry_mask_pixels=int(geometry_mask.sum()),
        covered_pixels=int(valid_mask.sum()),
        config=config,
        result=results[mode],
        available_modes=requested_modes,
    )


def _load_float_rgb(path: Path) -> np.ndarray:
    image = load_image(path)
    if image.dtype.kind != "f":
        image = image.astype(np.float32) / 255.0
    else:
        image = np.clip(image.astype(np.float32), 0.0, 1.0)
    return image


def _load_mask(path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.ones(shape_hw, dtype=bool)
    if mask.shape[:2] != shape_hw:
        mask = cv2.resize(mask, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def _load_grayscale(path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return np.zeros(shape_hw, dtype=np.uint8)
    if image.shape[:2] != shape_hw:
        image = cv2.resize(image, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR)
    return image


def _load_weight_map(path: Path | None, shape_hw: tuple[int, int]) -> np.ndarray | None:
    if path is None:
        return None
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    if image.shape[:2] != shape_hw:
        image = cv2.resize(image, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR)
    return image.astype(np.float32) / 255.0


def _build_detail_weight_map(
    valid_mask: np.ndarray,
    coverage: np.ndarray,
    enhancement_mask_path: Path | None,
    shape_hw: tuple[int, int],
    mask_blur_sigma: float,
    edge_softness_px: float,
    coverage_gamma: float,
    weight_floor: float,
) -> np.ndarray:
    weight = valid_mask.astype(np.float32)
    enhancement_weight = _load_weight_map(enhancement_mask_path, shape_hw)
    if enhancement_weight is not None:
        if mask_blur_sigma > 1e-6:
            enhancement_weight = cv2.GaussianBlur(
                enhancement_weight,
                (0, 0),
                sigmaX=mask_blur_sigma,
                sigmaY=mask_blur_sigma,
            )
        weight *= np.clip(enhancement_weight, 0.0, 1.0)

    coverage_weight = np.clip(coverage.astype(np.float32) / 255.0, 0.0, 1.0)
    if coverage_gamma > 1e-6:
        coverage_weight = np.power(coverage_weight, coverage_gamma)
    weight *= coverage_weight

    if edge_softness_px > 1e-6:
        distance = cv2.distanceTransform(valid_mask.astype(np.uint8), cv2.DIST_L2, 3)
        edge_weight = np.clip(distance / edge_softness_px, 0.0, 1.0)
        weight *= edge_weight.astype(np.float32)

    weight = np.clip(weight, 0.0, 1.0)
    weight[valid_mask] = float(weight_floor) + (1.0 - float(weight_floor)) * weight[valid_mask]
    weight[~valid_mask] = 0.0
    return np.clip(weight.astype(np.float32), 0.0, 1.0)


def _save_stage4_outputs(
    output_root: Path,
    primary_mode: str,
    primary_result,
    all_results: dict[str, object],
    geometry_mask: np.ndarray,
    coverage: np.ndarray,
    detail_weight: np.ndarray,
    compare_raw_rgb: np.ndarray | None,
    config: dict[str, object],
) -> None:
    _write_result_outputs(
        output_root=output_root,
        result=primary_result,
        geometry_mask=geometry_mask,
        coverage=coverage,
        detail_weight=detail_weight,
        compare_raw_rgb=compare_raw_rgb,
        config=config,
        mode=primary_mode,
        mirror_to_root=True,
    )
    mode_root = ensure_output_dir(output_root / "modes")
    for mode_name, result in all_results.items():
        _write_result_outputs(
            output_root=ensure_output_dir(mode_root / mode_name),
            result=result,
            geometry_mask=geometry_mask,
            coverage=coverage,
            detail_weight=detail_weight,
            compare_raw_rgb=compare_raw_rgb,
            config=config,
            mode=mode_name,
            mirror_to_root=False,
        )


def _write_result_outputs(
    output_root: Path,
    result,
    geometry_mask: np.ndarray,
    coverage: np.ndarray,
    detail_weight: np.ndarray,
    compare_raw_rgb: np.ndarray | None,
    config: dict[str, object],
    mode: str,
    mirror_to_root: bool,
) -> None:
    cv2.imwrite(
        str(output_root / "uv_spec_detail.png"),
        cv2.cvtColor(result.detail_uint8, cv2.COLOR_RGB2BGR),
    )
    if result.detail_uint16 is not None:
        cv2.imwrite(
            str(output_root / "uv_spec_detail_16bit.png"),
            cv2.cvtColor(result.detail_uint16, cv2.COLOR_RGB2BGR),
        )
    cv2.imwrite(
        str(output_root / "uv_spec_detail_centered.png"),
        cv2.cvtColor(result.detail_centered_uint8, cv2.COLOR_RGB2BGR),
    )
    if result.detail_centered_uint16 is not None:
        cv2.imwrite(
            str(output_root / "uv_spec_detail_centered_16bit.png"),
            cv2.cvtColor(result.detail_centered_uint16, cv2.COLOR_RGB2BGR),
        )

    low_uint8 = np.clip(result.low_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    cv2.imwrite(
        str(output_root / "uv_spec_low.png"),
        cv2.cvtColor(low_uint8, cv2.COLOR_RGB2BGR),
    )
    prefiltered_u8 = np.clip(result.prefiltered_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    cv2.imwrite(
        str(output_root / "uv_spec_prefiltered.png"),
        cv2.cvtColor(prefiltered_u8, cv2.COLOR_RGB2BGR),
    )

    raw_gray = np.mean(result.detail_raw, axis=2)
    raw_vis = _normalize_signed_to_uint8(raw_gray, mask=result.valid_mask)
    cv2.imwrite(str(output_root / "uv_spec_detail_raw_debug.png"), raw_vis)
    spot_residual_vis = _normalize_signed_to_uint8(result.spot_residual, mask=result.valid_mask)
    cv2.imwrite(str(output_root / "uv_spot_residual_debug.png"), spot_residual_vis)
    spot_weight_u8 = np.clip(result.spot_suppression_weight * 255.0, 0.0, 255.0).round().astype(np.uint8)
    cv2.imwrite(str(output_root / "uv_spot_suppression_weight.png"), spot_weight_u8)
    cv2.imwrite(str(output_root / "uv_geometry_mask.png"), geometry_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "uv_coverage_reference.png"), coverage)
    detail_weight_u8 = np.clip(detail_weight * 255.0, 0.0, 255.0).round().astype(np.uint8)
    cv2.imwrite(str(output_root / "uv_detail_weight.png"), detail_weight_u8)

    if compare_raw_rgb is not None:
        compare_result = extract_specular_detail(
            image_rgb=compare_raw_rgb,
            valid_mask=result.valid_mask,
            mode=mode,
            blur_sigma=float(config.get("blur_sigma", 9.0)),
            detail_strength=float(config.get("detail_strength", 1.25)),
            normalize_percentile_low=float(config.get("normalize_percentile_low", 2.0)),
            normalize_percentile_high=float(config.get("normalize_percentile_high", 98.0)),
            output_16bit=False,
            pre_blur_sigma=float(config.get("pre_blur_sigma", 0.0)),
            pre_median_ksize=int(config.get("pre_median_ksize", 0)),
            pre_bilateral_d=int(config.get("pre_bilateral_d", 0)),
            pre_bilateral_sigma_color=float(config.get("pre_bilateral_sigma_color", 0.0)),
            pre_bilateral_sigma_space=float(config.get("pre_bilateral_sigma_space", 0.0)),
            post_median_ksize=int(config.get("post_median_ksize", 0)),
            detail_clip_percentile=float(config.get("detail_clip_percentile", 95.0)),
            detail_tanh_gain=float(config.get("detail_tanh_gain", 1.5)),
            detail_weight=detail_weight,
            spot_median_ksize=int(config.get("spot_median_ksize", 0)),
            spot_threshold_percentile=float(config.get("spot_threshold_percentile", 75.0)),
            spot_threshold_scale=float(config.get("spot_threshold_scale", 1.0)),
            spot_suppression_strength=float(config.get("spot_suppression_strength", 0.0)),
        )
        cv2.imwrite(
            str(output_root / "uv_spec_detail_raw_input_compare.png"),
            cv2.cvtColor(compare_result.detail_uint8, cv2.COLOR_RGB2BGR),
        )

    if mirror_to_root:
        preview_strip = _build_mode_preview_strip(result=result, geometry_mask=geometry_mask)
        cv2.imwrite(str(output_root / "uv_spec_detail_mode_preview.png"), preview_strip)


def _build_mode_preview_strip(result, geometry_mask: np.ndarray) -> np.ndarray:
    input_u8 = np.clip(result.input_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    low_u8 = np.clip(result.low_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    detail_u8 = result.detail_uint8
    input_u8[~geometry_mask] = 0
    low_u8[~geometry_mask] = 0
    detail_u8 = detail_u8.copy()
    detail_u8[~geometry_mask] = 0
    return cv2.cvtColor(np.concatenate([input_u8, low_u8, detail_u8], axis=1), cv2.COLOR_RGB2BGR)


def _write_mode_summary(output_root: Path, results: dict[str, object]) -> None:
    lines = ["Stage 4 mode summary:"]
    for mode_name, result in results.items():
        values = np.mean(result.detail_raw, axis=2)[result.valid_mask]
        if values.size == 0:
            lines.append(f"{mode_name}: no valid pixels")
            continue
        lines.append(
            f"{mode_name}: raw_min={float(values.min()):.6f}, "
            f"raw_max={float(values.max()):.6f}, "
            f"raw_mean={float(values.mean()):.6f}, "
            f"raw_std={float(values.std()):.6f}"
        )
    (output_root / "stage4_mode_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mode_contact_sheet(
    output_root: Path,
    results: dict[str, object],
    geometry_mask: np.ndarray,
) -> None:
    panels: list[np.ndarray] = []
    for mode_name, result in results.items():
        panel = result.detail_uint8.copy()
        panel[~geometry_mask] = 0
        panel_bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
        label_band = np.full((48, panel.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(
            label_band,
            mode_name,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
        panels.append(np.concatenate([label_band, panel_bgr], axis=0))
    if panels:
        contact = np.concatenate(panels, axis=1)
        cv2.imwrite(str(output_root / "uv_spec_detail_mode_compare.png"), contact)


def _normalize_signed_to_uint8(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = np.zeros(image.shape, dtype=np.uint8)
    if not np.any(mask):
        return output
    values = image[mask]
    extent = max(abs(float(values.min())), abs(float(values.max())), 1e-6)
    normalized = np.clip((image / extent) * 0.5 + 0.5, 0.0, 1.0)
    output[mask] = (normalized[mask] * 255.0).round().astype(np.uint8)
    return output


def _write_log(
    output_root: Path,
    input_path: Path,
    compare_raw_path: Path | None,
    geometry_mask_pixels: int,
    covered_pixels: int,
    config: dict[str, object],
    result,
    available_modes: list[str],
) -> None:
    detail_values = np.mean(result.detail_raw, axis=2)[result.valid_mask]
    lines = [
        "Stage: stage4_detail_extract",
        f"Input baked UV: {input_path}",
        f"Input raw UV: {compare_raw_path if compare_raw_path is not None else 'disabled'}",
        f"Detail mode: {config.get('detail_mode', 'gaussian_highpass')}",
        f"Compare modes: {available_modes}",
        f"Blur sigma: {config.get('blur_sigma', 9.0)}",
        f"Detail strength: {config.get('detail_strength', 1.25)}",
        f"Normalize percentile low: {config.get('normalize_percentile_low', 2.0)}",
        f"Normalize percentile high: {config.get('normalize_percentile_high', 98.0)}",
        f"Pre blur sigma: {config.get('pre_blur_sigma', 0.0)}",
        f"Pre median ksize: {config.get('pre_median_ksize', 0)}",
        f"Pre bilateral d: {config.get('pre_bilateral_d', 0)}",
        f"Pre bilateral sigma color: {config.get('pre_bilateral_sigma_color', 0.0)}",
        f"Pre bilateral sigma space: {config.get('pre_bilateral_sigma_space', 0.0)}",
        f"Post median ksize: {config.get('post_median_ksize', 0)}",
        f"Detail clip percentile: {config.get('detail_clip_percentile', 95.0)}",
        f"Detail tanh gain: {config.get('detail_tanh_gain', 1.5)}",
        f"Spot median ksize: {config.get('spot_median_ksize', 0)}",
        f"Spot threshold percentile: {config.get('spot_threshold_percentile', 75.0)}",
        f"Spot threshold scale: {config.get('spot_threshold_scale', 1.0)}",
        f"Spot suppression strength: {config.get('spot_suppression_strength', 0.0)}",
        f"Enhancement mask: {config.get('enhancement_mask_path', 'disabled')}",
        f"Detail weight floor: {config.get('detail_weight_floor', 0.0)}",
        f"Geometry mask pixels: {geometry_mask_pixels}",
        f"Covered pixels: {covered_pixels}",
        f"Output 16bit: {bool(config.get('output_16bit', True))}",
        "Active assumptions:",
        "- stage4_default_input=stage3_uv_spec_baked_raw_png",
        "- uv_geometry_mask_and_uv_coverage_limit_which_regions_are_trusted",
        "- uv_helper_roi_mask_is_used_to_reduce_non_skin_and_boundary_amplification_when_available",
        "- spot_suppression_reduces_isolated_high_frequency_spikes_before_centered_detail_encoding",
        "- preview_outputs_are_not_used_as_formal_stage4_inputs",
        "- goal=isolate_mid_high_frequency_skin_and_surface_detail_not_large_scale_brightness",
        "- uv_spec_detail_png_is_inspection_oriented_not_direct_stage5_blend_input",
        "- uv_spec_detail_centered_png_is_stage5_ready_with_0p5_as_neutral_detail",
    ]
    if detail_values.size > 0:
        lines.extend(
            [
                f"Detail raw min: {float(detail_values.min()):.6f}",
                f"Detail raw max: {float(detail_values.max()):.6f}",
                f"Detail raw mean: {float(detail_values.mean()):.6f}",
                f"Detail raw std: {float(detail_values.std()):.6f}",
                f"Spot suppression mean: {float(result.spot_suppression_weight[result.valid_mask].mean()):.6f}",
                f"Spot suppression max: {float(result.spot_suppression_weight[result.valid_mask].max()):.6f}",
            ]
        )

    log_path = output_root / "stage4_log.txt"
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved log to: {log_path}")


if __name__ == "__main__":
    main()
