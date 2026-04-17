# Stage 5 SKAP Guideline Redo

## Goal

Regenerate the head diffuse input so it follows the SKAP Diffuse workflow guideline:

- keep diffuse-like low-frequency skin color
- preserve readable surface flow and specular-direction detail
- make at least one RGB channel clearly better than the original diffuse for SKAP channel selection

## Stage 0-4 Validation

### Stage 0

- `data/liujing_0000` remains the working dataset root.
- Original source data under `liujing_diffuse` was not used as an output location.
- No Stage 0 blocker was found for this redo.

### Stage 1

- Camera / mesh / image assets are present in the working dataset.
- Existing reprojection debug and camera parsing outputs are already available.
- No new Stage 1 blocker was found for this redo.

### Stage 2

- `output/stage2_stitched_hdr4096/uv_stage2_stitched_raw.png` preserves the strongest readable specular and surface-direction signal among the available baked UV intermediates.
- For SKAP-oriented input generation, this branch is better than the softer multi-view weighted merge used later in Stage 3.

### Stage 3

- Current `stage3_multi_camera` remains structurally valid for inspection and seam-aware fusion.
- However, it is not the best Stage 5 source for SKAP because the weighted 6-view merge reduces view-dependent highlight structure and runs at a much softer detail level.
- Conclusion: keep Stage 3 for debug / coverage inspection, but do not use it as the primary Stage 5 signal source for this task.

### Stage 4

- The Stage 4 branch based on Stage 2 stitched UV is still the right direction.
- For the final SKAP guideline redo, the packed Stage 5 input was rebuilt directly from the high-resolution stitched source branch so the surviving detail signal stays stronger and more correlated with the original projected specular information.

## Stage 5 Redo

### New config

- `configs/stage5_skap_guideline.yaml`

### Updated script

- `src/build_skap_separated_inputs.py`

Main changes:

- generalized the input naming from `stage3_*` to generic `source_*`
- added channel-detail metrics against the high-detail stitched source
- wrote a recommendation file so the preferred packed level is explicit

### New output

- `output/stage5_skap_guideline/skap_input_packed_high.png`
- recommended SKAP channel: `B`

### Quantitative check

From `output/stage5_skap_guideline/channel_metrics.txt`:

- original `diffuse.1001.png` blue-channel high-pass correlation to source detail: `0.069475`
- new `skap_input_packed_high.png` blue-channel high-pass correlation to source detail: `0.486641`

This confirms the new Stage 5 result carries materially more readable source-derived surface detail than the original diffuse while still keeping the overall diffuse look.

## Deliverables

- `output/deliverables/liujing_head_skap_guideline_1001.png`
- `output/deliverables/liujing_head_skap_guideline_1001_16bit.png`
- `output/deliverables/liujing_head_skap_detail_guide.png`

## Practical Recommendation

Use:

- `output/deliverables/liujing_head_skap_guideline_1001.png`

And in SKAP, prefer:

- `B` channel

If you want a slightly safer fallback with weaker detail injection, use:

- `output/stage5_skap_guideline/skap_input_packed_mid.png`
