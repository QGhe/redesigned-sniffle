# HDR And Specfix Worklog

## Summary

This round focused on two structural problems in the pipeline:

1. HDR inputs were not actually being preserved as HDR in the working pipeline.
2. Multi-view stitching over-favored central specular peaks, causing the middle face to look metallic.

## HDR Findings

### Root cause

- Original input files under `data/liujing_0000/images/specular_hdr/*.hdr` are true HDR inputs.
- `cv2.imread(..., IMREAD_UNCHANGED)` reads them as `float32`.
- The previous `load_image()` implementation used `imageio`, which read `.hdr` as `uint8`.
- Stage 2 then clipped sampled values to `[0, 1]` before writing PNG outputs.

### Fixes

- `src/io_utils.py`
  - `.hdr` and `.exr` paths are now read with OpenCV in unchanged mode
  - RGB channel order is restored after OpenCV BGR decode
- `src/stage2_single_camera.py`
  - now writes `uv_spec_baked_single.hdr`
- `src/stage2_stitch_from_single.py`
  - now prefers `.hdr` inputs when available
  - now writes stitched HDR outputs:
    - `uv_stage2_stitched_raw.hdr`
    - `uv_stage2_stitched.hdr`

### OpenEXR note

- EXR writing is not currently available in this environment because the installed OpenCV build has OpenEXR codec support disabled.
- Radiance HDR output works and is now the primary floating-point delivery format in this repo.

## Specfix Findings

### Root cause

The earlier Stage 2 stitch favored bright frontal specular hits too aggressively:

- `blend_mode: top2`
- `highlight_boost` rewarded peak luminance
- central face regions therefore preferred very strong mirror-like frontal views

This made forehead / nose highlights look metallic after stitching.

### Fixes

- Added a highlight-compression path before blending
- Added highlight penalty support in score computation
- Added a new config:
  - `configs/stage2_stitch_from_single_hdr4096_specfix.yaml`
- Switched this specfix branch to:
  - `blend_mode: weighted`
  - reduced highlight reward
  - added highlight penalty
  - added pre-blend highlight rolloff

### Main output

- `output/stage2_stitched_hdr4096_specfix/uv_stage2_stitched_raw.hdr`

### Practical result

Compared with the previous stitched HDR:

- central forehead / nose highlights are materially reduced
- lateral facial detail remains readable
- the result is a better starting point for downstream SKAP-oriented processing

## Recommended Next Input

For the next SKAP rebuild, use:

- `output/stage2_stitched_hdr4096_specfix/uv_stage2_stitched_raw.hdr`

Do not continue from the older:

- `output/stage2_stitched_hdr4096/uv_stage2_stitched_raw.hdr`

## Final Validation Status

The formal `specfix` branch has now been rerun end-to-end and revalidated after abandoning the temporary manual masking experiment.

Validated pipeline:

1. `src.stage2_single_camera` with `configs/stage2_single_camera_hdr4096.yaml`
2. `src.stage2_stitch_from_single` with `configs/stage2_stitch_from_single_hdr4096_specfix.yaml`
3. `src.build_skap_separated_inputs` with `configs/stage5_skap_hdr_aware_specfix.yaml`

Validated outputs:

- Stage 2 stitched HDR:
  - `output/stage2_stitched_hdr4096_specfix/uv_stage2_stitched_raw.hdr`
- Stage 5 base:
  - `output/stage5_skap_hdr_aware_specfix/base_diffuse_aligned.hdr`
  - `output/stage5_skap_hdr_aware_specfix/base_diffuse_aligned.png`
- Stage 5 packed SKAP input:
  - `output/stage5_skap_hdr_aware_specfix/skap_input_packed_high.hdr`
  - `output/stage5_skap_hdr_aware_specfix/skap_input_packed_high.png`

Deliverable copies:

- `output/deliverables/liujing_head_stage2_stitched_specfix_raw.hdr`
- `output/deliverables/liujing_head_stage2_stitched_specfix_raw_preview.png`
- `output/deliverables/liujing_head_skap_specfix_base.hdr`
- `output/deliverables/liujing_head_skap_specfix_base_preview.png`
- `output/deliverables/liujing_head_skap_specfix_packed_high.hdr`
- `output/deliverables/liujing_head_skap_specfix_packed_high_preview.png`

## Current Recommendation

Use the current Stage 5 `specfix` outputs as the project handoff baseline:

- `base_diffuse_aligned` is the preferred low-frequency color base.
- `skap_input_packed_high` is the current direct SKAP candidate.
- Recommended SKAP channel: `B`

From `output/stage5_skap_hdr_aware_specfix/channel_metrics.txt`:

- `base_diffuse.B: hp_std=0.013558, corr_to_source=0.818322`
- `high.B: hp_std=0.014535, corr_to_source=0.809611, score=0.875240`

These metrics indicate that the current packed result preserves slightly stronger readable high-frequency guidance than the base while remaining close to the validated `specfix` source branch.

## Retired Attempt

The temporary manual skin-packed masking experiment was not adopted because it introduced unwanted facial color drift. It is not the approved branch for downstream use.

## Reproduction Commands

```powershell
python -m src.stage2_single_camera --config configs/stage2_single_camera_hdr4096.yaml
python -m src.stage2_stitch_from_single --config configs/stage2_stitch_from_single_hdr4096_specfix.yaml
python -m src.build_skap_separated_inputs --config configs/stage5_skap_hdr_aware_specfix.yaml
```
