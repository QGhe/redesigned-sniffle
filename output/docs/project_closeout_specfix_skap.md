# Project Closeout: Specfix SKAP Handoff

## Final Branch

The project should now continue from the validated HDR-aware `specfix` branch.

Approved processing path:

1. Stage 2 single-camera bake
2. Stage 2 `specfix` stitch
3. Stage 5 HDR-aware SKAP packaging

Do not continue from:

- old Stage 2 stitched HDR outputs under `output/stage2_stitched_hdr4096`
- temporary manual masking experiments

## Final Files To Use

Primary stitched HDR source:

- `output/deliverables/liujing_head_stage2_stitched_specfix_raw.hdr`

Approved low-frequency base:

- `output/deliverables/liujing_head_skap_specfix_base.hdr`
- preview: `output/deliverables/liujing_head_skap_specfix_base_preview.png`

Approved SKAP input candidate:

- `output/deliverables/liujing_head_skap_specfix_packed_high.hdr`
- preview: `output/deliverables/liujing_head_skap_specfix_packed_high_preview.png`

## SKAP Usage Note

Current recommendation:

- input file: `liujing_head_skap_specfix_packed_high.hdr`
- preferred channel: `B`

This packed result keeps the overall appearance close to the validated base while preserving stronger directional skin detail cues than the plain base diffuse.

## Why This Version Was Chosen

- HDR inputs are now preserved as floating-point data instead of being collapsed to 8-bit early in the pipeline.
- The `specfix` stitch avoids the earlier frontal metallic highlight bias.
- The resulting base is visually steadier than the temporary experimental branches.
- The Stage 5 packed result is the current best balance between readable detail guidance and acceptable facial appearance.

## Reproduction

```powershell
python -m src.stage2_single_camera --config configs/stage2_single_camera_hdr4096.yaml
python -m src.stage2_stitch_from_single --config configs/stage2_stitch_from_single_hdr4096_specfix.yaml
python -m src.build_skap_separated_inputs --config configs/stage5_skap_hdr_aware_specfix.yaml
```

## Next Phase

The pipeline work for this task is considered closed enough to hand off.

Suggested next phase:

1. Test `liujing_head_skap_specfix_packed_high.hdr` in SKAP using channel `B`.
2. Evaluate the generated result against the body texture integration target.
3. Only reopen this pipeline if SKAP feedback shows a concrete remaining defect such as insufficient skin flow guidance or localized artifact carry-through.
