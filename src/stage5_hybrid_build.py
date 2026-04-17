"""Stage 5 hybrid diffuse generation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .hybrid_builder import build_hybrid_diffuse
from .io_utils import ensure_output_dir, load_image, load_yaml, resolve_path
from .stage5_refine_utils import (
    align_surface_reference_to_base,
    build_detail_weight_map,
    build_helper_uv_mask,
    build_skin_masks,
    color_match_hybrid_to_reference,
    decode_centered_detail_signal,
    fill_missing_surface_reference,
    fill_missing_skin_regions,
    luma,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 5 hybrid diffuse generation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage5_hybrid_build.yaml"),
        help="Path to the Stage 5 YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    config = load_yaml(resolve_path(args.config, root=project_root))
    output_root = ensure_output_dir(resolve_path(config["output_root"], root=project_root))

    base_path_key = "base_uv_path" if "base_uv_path" in config else "diffuse_uv_path"
    base_path = resolve_path(config[base_path_key], root=project_root)
    detail_path = resolve_path(config["detail_map_path"], root=project_root)
    color_reference_path = resolve_path(config["color_reference_path"], root=project_root)
    geometry_mask_path = resolve_path(config["geometry_mask_path"], root=project_root)
    coverage_path = resolve_path(config["coverage_path"], root=project_root)
    enhancement_mask_path = resolve_path(config["enhancement_mask_path"], root=project_root) if config.get("enhancement_mask_path") else None
    uv_mask_path = resolve_path(config["uv_mask_path"], root=project_root) if config.get("uv_mask_path") else None
    baking_mask_path = resolve_path(config["baking_mask_path"], root=project_root) if config.get("baking_mask_path") else None
    surface_reference_path = resolve_path(config["surface_reference_path"], root=project_root) if config.get("surface_reference_path") else None

    color_reference_rgb = _load_float_rgb(color_reference_path)
    shape_hw = color_reference_rgb.shape[:2]
    base_stage_rgb = _load_float_rgb(base_path, shape_hw=shape_hw)
    detail_rgb = _load_float_rgb(detail_path, shape_hw=shape_hw)
    surface_reference_rgb = _load_float_rgb(surface_reference_path, shape_hw=shape_hw) if surface_reference_path else None
    geometry_mask = _load_mask(geometry_mask_path, shape_hw)
    coverage = _load_grayscale(coverage_path, shape_hw)
    trusted_mask = geometry_mask & (coverage > 0)
    roi_mask = _load_mask(enhancement_mask_path, shape_hw) if enhancement_mask_path else np.zeros(shape_hw, dtype=bool)
    helper_uv_mask = build_helper_uv_mask(
        geometry_mask=geometry_mask,
        uv_mask_weight=_load_weight_map(uv_mask_path, shape_hw),
        baking_mask_weight=_load_weight_map(baking_mask_path, shape_hw),
    )
    mask_bundle = build_skin_masks(
        diffuse_rgb=color_reference_rgb,
        helper_uv_mask=helper_uv_mask,
        roi_mask=roi_mask,
        trusted_mask=trusted_mask,
        skin_expand_px=int(config.get("skin_expand_px", 96)),
        dark_feature_luma_threshold=float(config.get("dark_feature_luma_threshold", 0.16)),
        dark_feature_saturation_threshold=float(config.get("dark_feature_saturation_threshold", 0.30)),
        dark_feature_blur_sigma=float(config.get("dark_feature_blur_sigma", 3.0)),
    )

    profiles = _resolve_profiles(config)
    primary_profile = str(config.get("primary_profile", profiles[0]["name"]))
    detail_encoding = str(config.get("detail_map_encoding", "centered"))
    output_16bit = bool(config.get("output_16bit", True))

    candidates: list[dict[str, Any]] = []
    primary_result = None
    for profile in profiles:
        detail_weight = build_detail_weight_map(
            process_mask=mask_bundle["skin_process_mask"],
            trusted_skin_mask=mask_bundle["trusted_skin_mask"],
            fill_mask=mask_bundle["fill_mask"],
            coverage=coverage,
            enhancement_mask=roi_mask.astype(np.float32),
            mask_blur_sigma=float(config.get("enhancement_mask_blur_sigma", 8.0)),
            edge_softness_px=float(config.get("edge_softness_px", 18.0)),
            coverage_gamma=float(config.get("coverage_gamma", 0.5)),
            weight_floor=float(config.get("detail_weight_floor", 0.0)),
            fill_weight_scale=float(profile.get("fill_weight_scale", config.get("fill_weight_scale", 0.55))),
        )

        precolor_result = build_hybrid_diffuse(
            diffuse_rgb=base_stage_rgb,
            detail_rgb=detail_rgb,
            valid_mask=mask_bundle["trusted_skin_mask"],
            mode=str(profile.get("blend_mode", config.get("blend_mode", "softlight_like"))),
            detail_encoding=detail_encoding,
            detail_strength=float(profile.get("precolor_detail_strength", profile.get("detail_strength", config.get("detail_strength", 0.08)))),
            output_16bit=output_16bit,
            detail_weight=detail_weight,
            detail_signal_limit=float(profile.get("precolor_detail_signal_limit", profile.get("detail_signal_limit", config.get("detail_signal_limit", 0.4)))),
            smooth_amount=float(profile.get("precolor_smooth_amount", 0.0)),
            smooth_d=int(profile.get("precolor_smooth_d", 0)),
            smooth_sigma_color=float(profile.get("precolor_smooth_sigma_color", 0.0)),
            smooth_sigma_space=float(profile.get("precolor_smooth_sigma_space", 0.0)),
        )
        color_matched_hybrid = color_match_hybrid_to_reference(
            hybrid_rgb=precolor_result.hybrid_rgb,
            color_reference_rgb=color_reference_rgb,
            trusted_mask=mask_bundle["trusted_skin_mask"],
            blur_sigma=float(profile.get("color_match_blur_sigma", config.get("color_match_blur_sigma", 21.0))),
            match_strength=float(profile.get("color_match_strength", config.get("color_match_strength", 1.0))),
        )
        surface_reference_debug = None
        if surface_reference_rgb is not None:
            aligned_surface = align_surface_reference_to_base(
                base_rgb=color_reference_rgb,
                surface_rgb=surface_reference_rgb,
                trusted_mask=mask_bundle["trusted_skin_mask"],
                blur_sigma=float(profile.get("surface_reference_blur_sigma", config.get("surface_reference_blur_sigma", 19.0))),
                match_strength=float(profile.get("surface_reference_match_strength", config.get("surface_reference_match_strength", 1.0))),
            )
            filled_surface = fill_missing_surface_reference(
                aligned_surface=aligned_surface,
                trusted_mask=mask_bundle["trusted_skin_mask"],
                fill_mask=mask_bundle["fill_mask"],
            )
            surface_reference_debug = filled_surface
            color_matched_hybrid = _blend_surface_reference(
                hybrid_rgb=color_matched_hybrid,
                surface_reference_rgb=filled_surface,
                process_mask=mask_bundle["skin_process_mask"],
                detail_weight=detail_weight,
                mix=float(profile.get("surface_reference_mix", config.get("surface_reference_mix", 0.0))),
            )
        final_hybrid = fill_missing_skin_regions(
            hybrid_rgb=color_matched_hybrid,
            skin_process_mask=mask_bundle["skin_process_mask"],
            trusted_skin_mask=mask_bundle["trusted_skin_mask"],
            fill_mask=mask_bundle["fill_mask"],
            color_reference_rgb=color_reference_rgb,
            reference_blur_sigma=float(profile.get("fill_reference_blur_sigma", config.get("fill_reference_blur_sigma", 19.0))),
            reference_mix=float(profile.get("fill_reference_mix", config.get("fill_reference_mix", 0.28))),
        )
        result = build_hybrid_diffuse(
            diffuse_rgb=final_hybrid,
            detail_rgb=detail_rgb,
            valid_mask=mask_bundle["skin_process_mask"],
            mode="softlight_like",
            detail_encoding=detail_encoding,
            detail_strength=float(profile.get("final_detail_strength", config.get("final_detail_strength", 0.0))),
            output_16bit=output_16bit,
            detail_weight=detail_weight,
            detail_signal_limit=float(profile.get("final_detail_signal_limit", config.get("final_detail_signal_limit", 0.25))),
            smooth_amount=float(profile.get("hybrid_smooth_amount", config.get("hybrid_smooth_amount", 0.25))),
            smooth_d=int(profile.get("hybrid_smooth_d", config.get("hybrid_smooth_d", 5))),
            smooth_sigma_color=float(profile.get("hybrid_smooth_sigma_color", config.get("hybrid_smooth_sigma_color", 0.035))),
            smooth_sigma_space=float(profile.get("hybrid_smooth_sigma_space", config.get("hybrid_smooth_sigma_space", 4.0))),
        )
        profile_output_root = output_root if profile["name"] == primary_profile else ensure_output_dir(output_root / "candidates" / profile["name"])
        _write_profile_outputs(
            output_root=profile_output_root,
            result=result,
            precolor_hybrid_rgb=precolor_result.hybrid_rgb,
            color_matched_rgb=color_matched_hybrid,
            diffuse_rgb=color_reference_rgb,
            geometry_mask=geometry_mask,
            coverage=coverage,
            detail_weight=detail_weight,
            mask_bundle=mask_bundle,
            base_stage_rgb=base_stage_rgb,
            surface_reference_rgb=surface_reference_debug,
        )
        metrics = _compute_candidate_metrics(
            base_rgb=color_reference_rgb,
            hybrid_rgb=result.hybrid_rgb,
            skin_mask=mask_bundle["skin_process_mask"],
            detail_weight=detail_weight,
            fill_mask=mask_bundle["fill_mask"],
        )
        candidates.append({"profile": profile, "result": result, "metrics": metrics})
        if profile["name"] == primary_profile:
            primary_result = result

    _write_candidate_summary(output_root=output_root, candidates=candidates)
    _write_log(
        output_root=output_root,
        base_path=base_path,
        detail_path=detail_path,
        color_reference_path=color_reference_path,
        geometry_mask_pixels=int(geometry_mask.sum()),
        trusted_pixels=int(mask_bundle["trusted_skin_mask"].sum()),
        skin_process_pixels=int(mask_bundle["skin_process_mask"].sum()),
        fill_pixels=int(mask_bundle["fill_mask"].sum()),
        non_skin_pixels=int(mask_bundle["non_skin_exclusion_mask"].sum()),
        config=config,
        primary_profile=primary_profile,
        primary_result=primary_result,
        detail_encoding=detail_encoding,
        candidates=candidates,
    )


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
    return np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)


def _resolve_profiles(config: dict[str, Any]) -> list[dict[str, Any]]:
    raw_profiles = config.get("candidate_profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles:
        return [
            {
                "name": str(config.get("primary_profile", "balanced")),
                "blend_mode": str(config.get("blend_mode", "softlight_like")),
                "precolor_detail_strength": float(config.get("precolor_detail_strength", 0.08)),
                "precolor_detail_signal_limit": float(config.get("precolor_detail_signal_limit", 0.4)),
                "color_match_strength": float(config.get("color_match_strength", 1.0)),
                "color_match_blur_sigma": float(config.get("color_match_blur_sigma", 21.0)),
                "fill_reference_mix": float(config.get("fill_reference_mix", 0.28)),
                "fill_reference_blur_sigma": float(config.get("fill_reference_blur_sigma", 19.0)),
                "final_detail_strength": float(config.get("final_detail_strength", 0.0)),
                "final_detail_signal_limit": float(config.get("final_detail_signal_limit", 0.25)),
                "hybrid_smooth_amount": float(config.get("hybrid_smooth_amount", 0.25)),
                "hybrid_smooth_d": int(config.get("hybrid_smooth_d", 5)),
                "hybrid_smooth_sigma_color": float(config.get("hybrid_smooth_sigma_color", 0.035)),
                "hybrid_smooth_sigma_space": float(config.get("hybrid_smooth_sigma_space", 4.0)),
                "fill_weight_scale": float(config.get("fill_weight_scale", 0.55)),
            }
        ]
    profiles: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_profiles):
        if isinstance(raw, dict):
            profile = dict(raw)
            profile.setdefault("name", f"candidate_{idx+1:02d}")
            profile.setdefault("blend_mode", str(config.get("blend_mode", "softlight_like")))
            profiles.append(profile)
    if not profiles:
        raise ValueError("No valid candidate_profiles found in Stage 5 config.")
    return profiles


def _write_profile_outputs(
    output_root: Path,
    result,
    precolor_hybrid_rgb: np.ndarray,
    color_matched_rgb: np.ndarray,
    diffuse_rgb: np.ndarray,
    geometry_mask: np.ndarray,
    coverage: np.ndarray,
    detail_weight: np.ndarray,
    mask_bundle: dict[str, np.ndarray],
    base_stage_rgb: np.ndarray,
    surface_reference_rgb: np.ndarray | None,
) -> None:
    cv2.imwrite(str(output_root / "uv_hybrid_skap.png"), cv2.cvtColor(result.hybrid_uint8, cv2.COLOR_RGB2BGR))
    if result.hybrid_uint16 is not None:
        cv2.imwrite(str(output_root / "uv_hybrid_skap_16bit.png"), cv2.cvtColor(result.hybrid_uint16, cv2.COLOR_RGB2BGR))
    diffuse_u8 = np.clip(diffuse_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    precolor_u8 = np.clip(precolor_hybrid_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    color_matched_u8 = np.clip(color_matched_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    preview_u8 = np.clip(result.detail_channel_preview * 255.0, 0.0, 255.0).round().astype(np.uint8)
    base_stage_u8 = np.clip(base_stage_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
    cv2.imwrite(str(output_root / "uv_base_reference.png"), cv2.cvtColor(diffuse_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_hybrid_precolor_base.png"), cv2.cvtColor(precolor_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_hybrid_color_matched.png"), cv2.cvtColor(color_matched_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_stage3_base_reference.png"), cv2.cvtColor(base_stage_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_detail_reference.png"), cv2.cvtColor(preview_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_detail_filled_for_hybrid.png"), cv2.cvtColor(color_matched_u8, cv2.COLOR_RGB2BGR))
    if surface_reference_rgb is not None:
        surface_u8 = np.clip(surface_reference_rgb * 255.0, 0.0, 255.0).round().astype(np.uint8)
        cv2.imwrite(str(output_root / "uv_surface_reference_filled.png"), cv2.cvtColor(surface_u8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_root / "uv_geometry_mask.png"), geometry_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "uv_coverage_reference.png"), coverage)
    cv2.imwrite(str(output_root / "uv_detail_weight.png"), np.clip(detail_weight * 255.0, 0.0, 255.0).round().astype(np.uint8))
    cv2.imwrite(str(output_root / "uv_skin_process_mask.png"), mask_bundle["skin_process_mask"].astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "uv_skin_trusted_mask.png"), mask_bundle["trusted_skin_mask"].astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "uv_skin_fill_mask.png"), mask_bundle["fill_mask"].astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "uv_non_skin_exclusion_mask.png"), mask_bundle["non_skin_exclusion_mask"].astype(np.uint8) * 255)
    cv2.imwrite(str(output_root / "uv_dark_feature_mask.png"), mask_bundle["dark_feature_mask"].astype(np.uint8) * 255)
    id_mask = np.zeros((*geometry_mask.shape, 3), dtype=np.uint8)
    id_mask[:, :, 1] = mask_bundle["non_skin_exclusion_mask"].astype(np.uint8) * 255
    cv2.imwrite(str(output_root / "uv_skap_id_mask.png"), cv2.cvtColor(id_mask, cv2.COLOR_RGB2BGR))
    compare = np.concatenate([base_stage_u8, precolor_u8, color_matched_u8, result.hybrid_uint8], axis=1)
    cv2.imwrite(str(output_root / "uv_hybrid_compare_strip.png"), cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))
    diff_vis = np.abs(result.hybrid_uint8.astype(np.int16) - diffuse_u8.astype(np.int16)).astype(np.uint8)
    alignment_compare = np.concatenate([diffuse_u8, color_matched_u8, result.hybrid_uint8, diff_vis], axis=1)
    cv2.imwrite(str(output_root / "uv_diffuse_alignment_compare.png"), cv2.cvtColor(alignment_compare, cv2.COLOR_RGB2BGR))


def _compute_candidate_metrics(
    base_rgb: np.ndarray,
    hybrid_rgb: np.ndarray,
    skin_mask: np.ndarray,
    detail_weight: np.ndarray,
    fill_mask: np.ndarray,
) -> dict[str, float]:
    if not np.any(skin_mask):
        return {"mean_abs": 0.0, "luma_corr": 0.0, "detail_weight_mean": 0.0, "fill_pixels": 0.0}
    diff = np.abs(hybrid_rgb - base_rgb)
    corr = np.corrcoef(luma(base_rgb)[skin_mask], luma(hybrid_rgb)[skin_mask])[0, 1]
    return {
        "mean_abs": float(diff[skin_mask].mean()),
        "luma_corr": float(corr),
        "detail_weight_mean": float(detail_weight[skin_mask].mean()),
        "fill_pixels": float(fill_mask.sum()),
    }


def _write_candidate_summary(output_root: Path, candidates: list[dict[str, Any]]) -> None:
    lines = ["Stage 5 Candidate Summary", ""]
    panels: list[np.ndarray] = []
    for candidate in candidates:
        profile = candidate["profile"]
        metrics = candidate["metrics"]
        lines.append(f"[{profile['name']}]")
        lines.append(f"precolor_detail_strength={profile.get('precolor_detail_strength', profile.get('detail_strength'))}")
        lines.append(f"color_match_strength={profile.get('color_match_strength')}")
        lines.append(f"fill_reference_mix={profile.get('fill_reference_mix')}")
        lines.append(f"fill_weight_scale={profile.get('fill_weight_scale')}")
        lines.append(f"mean_abs_vs_diffuse={metrics['mean_abs']:.6f}")
        lines.append(f"luma_corr_vs_diffuse={metrics['luma_corr']:.6f}")
        lines.append(f"detail_weight_mean={metrics['detail_weight_mean']:.6f}")
        lines.append(f"fill_pixels={int(metrics['fill_pixels'])}")
        lines.append("")

        hybrid_u8 = candidate["result"].hybrid_uint8
        label_band = np.full((48, hybrid_u8.shape[1], 3), 24, dtype=np.uint8)
        cv2.putText(label_band, str(profile["name"]), (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2, cv2.LINE_AA)
        panels.append(np.concatenate([label_band, cv2.cvtColor(hybrid_u8, cv2.COLOR_RGB2BGR)], axis=0))

    (output_root / "stage5_candidate_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    if panels:
        cv2.imwrite(str(output_root / "uv_hybrid_candidate_compare.png"), np.concatenate(panels, axis=1))


def _blend_surface_reference(
    hybrid_rgb: np.ndarray,
    surface_reference_rgb: np.ndarray,
    process_mask: np.ndarray,
    detail_weight: np.ndarray,
    mix: float,
) -> np.ndarray:
    if mix <= 1e-6:
        return hybrid_rgb
    weight = np.clip(detail_weight.astype(np.float32), 0.0, 1.0) * float(mix)
    weight *= process_mask.astype(np.float32)
    return hybrid_rgb * (1.0 - weight[:, :, None]) + surface_reference_rgb * weight[:, :, None]


def _write_log(
    output_root: Path,
    base_path: Path,
    detail_path: Path,
    color_reference_path: Path,
    geometry_mask_pixels: int,
    trusted_pixels: int,
    skin_process_pixels: int,
    fill_pixels: int,
    non_skin_pixels: int,
    config: dict[str, object],
    primary_profile: str,
    primary_result,
    detail_encoding: str,
    candidates: list[dict[str, Any]],
) -> None:
    values = primary_result.hybrid_rgb[primary_result.hybrid_rgb[:, :, 0] >= 0.0]
    lines = [
        "Stage: stage5_hybrid_build",
        f"Hybrid base input: {base_path}",
        f"Detail input: {detail_path}",
        f"Color reference input: {color_reference_path}",
        f"Detail encoding: {detail_encoding}",
        f"Primary profile: {primary_profile}",
        f"Geometry mask pixels: {geometry_mask_pixels}",
        f"Trusted skin pixels: {trusted_pixels}",
        f"Skin process pixels: {skin_process_pixels}",
        f"Skin fill pixels: {fill_pixels}",
        f"Non-skin exclusion pixels: {non_skin_pixels}",
        f"Output 16bit: {bool(config.get('output_16bit', True))}",
        "Active assumptions:",
        "- stage3_or_previous_hybrid_output_is_used_as_the_primary_stage5_base",
        "- diffuse_reference_is_used_only_for_low_frequency_color_matching_and_fill_guidance",
        "- non_skin_exclusion_mask_is_heuristic_and_should_be_checked_via_debug_outputs",
        "- fill_mask_only_targets_expanded_skin_regions_not_the_whole_uv_island",
        "- hybrid_output_is_proxy_texture_for_skap_workflow_not_final_basecolor",
        "",
        "Candidate metrics:",
    ]
    for candidate in candidates:
        metrics = candidate["metrics"]
        lines.append(
            f"- {candidate['profile']['name']}: mean_abs_vs_diffuse={metrics['mean_abs']:.6f}, "
            f"luma_corr_vs_diffuse={metrics['luma_corr']:.6f}, detail_weight_mean={metrics['detail_weight_mean']:.6f}"
        )
    if values.size > 0:
        lines.extend(
            [
                "",
                f"Hybrid min: {float(values.min()):.6f}",
                f"Hybrid max: {float(values.max()):.6f}",
                f"Hybrid mean: {float(values.mean()):.6f}",
                f"Hybrid std: {float(values.std()):.6f}",
            ]
        )
    log_path = output_root / "stage5_log.txt"
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved log to: {log_path}")


if __name__ == "__main__":
    main()
