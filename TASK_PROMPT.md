# Task Prompt Rules

Read and follow `README_DEV.md` before doing any work.

## Non-Negotiable Rules

1. Work in stages only.
2. Do not jump ahead.
3. Do not build a black box first.
4. Prefer correctness over polish.
5. Reprojection correctness is higher priority than enhancement.
6. Save intermediate outputs for inspection.
7. Do not refactor unrelated code.
8. Do not add heavy dependencies without explanation.
9. Do not claim success without runnable instructions and debug outputs.
10. Stop after finishing the requested stage.
11. Never write into `D:/code/specular_detail/liujing_diffuse`.
12. Always read working data from `D:/code/specular_detail/data`.
13. Always write debug files and results into `D:/code/specular_detail/output`.

## Mandatory End-of-Round Output

At the end of every round, always output these four sections:

### Newly Added Files
List every file added or modified.

### Run Command
Provide the exact command to run.

### Expected Result
Describe the output files, images, logs, or folders I should see.

### Known Issues
List current limitations, assumptions, and likely failure points.

If any of these four sections are missing, the round is incomplete.

## Assumption Rule

At the start of each stage, explicitly state active assumptions:
- camera convention
- image color space
- UV convention
- mesh validity
- whether images are undistorted

Do not hide assumptions.

## Debug Rule

Always provide inspectable debug outputs before claiming geometry-related work is correct.

Examples:
- reprojection overlay
- visibility map
- UV coverage
- UV confidence
- seam debug

## Current Stage Priority

Unless I explicitly say otherwise, only work on the currently requested stage.
Do not implement future stages early.

## Current Starting Task

Start with:
- `tools/prepare_dataset.py`
- project skeleton
- requirements
- config
- camera loading
- mesh loading
- image loading
- reprojection debug
- minimal runnable example

Do not implement UV baking, multi-view blending, detail extraction, or hybrid diffuse yet.