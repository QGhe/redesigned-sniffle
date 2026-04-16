
---

## README_DEV.md

```md
# Development Rules for Codex

## 1. Project Purpose

This project builds a production-oriented utility for a digital human texture pipeline.

The tool should:
- project multi-view facial specular photos onto a reconstructed mesh
- bake the projected result into UV space
- extract usable surface-detail cues
- generate a hybrid diffuse texture suitable for SKAP Diffuse workflow

This project is not a generic rendering experiment.
This is not a black-box demo.
The output must be inspectable, debuggable, modular, and practical.

---

## 2. Core Principles

Follow these principles at all times:

1. Do not build a black box first.
2. Implement features in small stages.
3. Every stage must be runnable and inspectable.
4. Every intermediate result must be saved for human review.
5. Never silently change assumptions, file formats, or conventions.
6. Prefer explicit configuration over hardcoded behavior.
7. Do not optimize before correctness is verified.
8. Geometry alignment and reprojection correctness have higher priority than visual enhancement.
9. Code alone is not considered completion.
10. A plausible image is not enough. The result must be verifiable.

---

## 3. Data Safety Rules

Original source dataset:

`D:/code/specular_detail/liujing_diffuse`

Working dataset root:

`D:/code/specular_detail/data`

Output root:

`D:/code/specular_detail/output`

Rules:
- never write into the original source dataset
- never modify or rename files in the original source dataset
- never use the original source dataset as the active working output location
- always copy required files into `data` first
- always write debug files, logs, caches, and outputs into `output`

Treat the original source dataset as read-only reference material only.

---

## 4. Required Development Workflow

Work in small stages only.

For each stage:
1. explain what will be added
2. add only the files needed for that stage
3. provide the exact run command
4. describe expected outputs
5. list known limitations / known issues

After each stage, stop and wait for the next instruction unless explicitly asked to continue.

Do not jump ahead and implement later stages prematurely.
Do not merge multiple major stages into one response unless explicitly requested.

---

## 5. Mandatory Output Format for Every Response

At the end of each development round, always report these four items:

### Newly Added Files
List every new file added or modified.

### Run Command
Provide the exact command to run the current stage.

### Expected Result
Describe what files, images, logs, or outputs should appear if successful.

### Known Issues
List current limitations, unimplemented parts, assumptions, and likely failure points.

If any of these four sections are missing, the response is incomplete.

---

## 6. Scope Boundaries

Do not do the following unless explicitly requested:
- do not refactor unrelated modules
- do not rename files casually
- do not introduce new frameworks without necessity
- do not rewrite the project structure after it has been established
- do not add GUI unless explicitly requested
- do not add training code or ML models unless explicitly requested
- do not add cloud services, databases, or web backends
- do not add hidden preprocessing steps without documenting them

This project should stay focused.

---

## 7. Implementation Order

Strictly follow this order:

### Stage 0
Dataset preparation helper.  
Create `tools/prepare_dataset.py` and define the working dataset structure under `data/liujing_0000`.

### Stage 1
Project skeleton, config loading, image loading, mesh loading, camera loading, reprojection debug.

### Stage 2
Single-camera UV baking MVP.

### Stage 3
Multi-camera visibility and blending.

### Stage 4
Specular detail extraction.

### Stage 5
Hybrid diffuse generation.

### Stage 6
Optional polish, performance, packaging, and documentation cleanup.

Do not skip stages.
Do not backfill missing debug capability later.
Do not work on later stages until the current stage is runnable.

---

## 8. Stage 0 Requirements

`tools/prepare_dataset.py` must:
- create the required folder structure under `data/liujing_0000`
- copy required source files from the original dataset
- never modify the original dataset
- optionally copy both HDR and JPG reference files
- copy masks
- copy the mesh and rename it to `head.obj`
- optionally generate `data/liujing_0000/metadata/dataset_manifest.yaml`

The script should be safe, explicit, and readable.

---

## 9. Debug-First Rule

This project is debug-driven.

Before any UV bake or blending logic is trusted, the system must provide visual debug outputs:
- per-camera reprojection overlay
- per-camera visibility / depth check
- UV coverage map
- UV confidence map
- seam / artifact debug image where applicable

If reprojection is not aligned, all downstream results are considered invalid.

---

## 10. Code Quality Rules

All code must be:
- modular
- readable
- commented where necessary
- written with clear function boundaries

Requirements:
- each module should have a focused responsibility
- important functions must include docstrings
- input validation must be explicit
- errors must be informative
- avoid dumping all logic into `main.py`
- avoid duplicated math and utility code
- avoid giant functions when smaller helpers make behavior clearer

Prefer clarity over cleverness.

---

## 11. Configuration Rules

All important behavior must be configurable.

Use config files or CLI args for:
- camera convention
- UV resolution
- blending mode
- visibility epsilon
- detail extraction mode
- detail strength
- linear/sRGB handling
- mask paths
- output paths

Do not hardcode project-specific paths inside source code.

---

## 12. File and Module Discipline

Keep source files organized by responsibility.

Suggested responsibilities:
- `src/io_utils.py`: file reading/writing
- `src/camera_utils.py`: intrinsics/extrinsics, undistortion, reprojection
- `src/mesh_utils.py`: mesh and UV access
- `src/uv_rasterizer.py`: UV-space rasterization
- `src/visibility.py`: visibility and depth checks
- `src/projector.py`: image projection and sampling
- `src/blender.py`: multi-view blending
- `src/detail_extract.py`: high-frequency extraction
- `src/hybrid_builder.py`: hybrid diffuse generation
- `src/debug_utils.py`: debug visualization
- `src/main.py`: CLI orchestration only
- `tools/prepare_dataset.py`: working dataset copier and manifest generator

Do not mix unrelated logic into the wrong module.

---

## 13. Assumption Transparency

Whenever assumptions are made, state them clearly.

Examples:
- camera extrinsics assumed to be world-to-camera
- images assumed to be undistorted
- diffuse assumed to be sRGB
- specular assumed to be grayscale or luminance-dominant
- mesh assumed to have valid UVs
- UV origin direction assumed in a specific way

Never hide assumptions inside code without reporting them.

At the start of each stage, explicitly list all active assumptions.

---

## 14. Dependency Discipline

Use as few dependencies as necessary.

Before introducing a dependency:
1. explain why it is necessary
2. explain whether an existing dependency can already solve it
3. explain which part of the project uses it
4. explain how to install it

Do not introduce heavy dependencies casually.

---

## 15. Testing and Validation Rules

Every stage must have a minimal validation path.

Validation can include:
- test command
- debug images
- expected output files
- small deterministic sample run

Do not claim a feature works unless there is a concrete way to run and inspect it.

If something is only partially implemented, say so directly.

---

## 16. Logging Rules

The tool must log important steps:
- files loaded
- camera count
- image sizes
- mesh stats
- UV resolution
- output paths
- warnings about missing data
- warnings about invalid texels or low coverage

Logs should help a human quickly understand what happened.

---

## 17. Intermediate Output Rules

Never discard intermediate outputs if they are useful for debugging.

Prefer saving intermediate images/maps rather than hiding them in memory only.

Examples:
- copied dataset summary
- generated dataset manifest
- undistorted input images
- reprojection overlays
- per-camera depth / visibility maps
- UV coverage map
- UV confidence map
- baked specular before detail extraction
- extracted detail map before hybrid blend

---

## 18. Known Problem Reporting

If there are unresolved issues, always say them explicitly.

Examples:
- reprojection appears slightly offset on ears
- visibility uses an approximate method only
- high-pass extraction may amplify noise
- no seam optimization yet
- no automatic mask generation yet

Do not present unfinished features as final.

---

## 19. Change Safety Rules

Before changing existing behavior:
- explain what behavior is changing
- explain why it needs to change
- explain what files are affected

Avoid breaking previous commands unless necessary.
If a breaking change is unavoidable, document migration steps.

Do not perform broad refactors unless explicitly requested.
Small local cleanup is allowed only when directly needed for the current stage.

---

## 20. Definition of Done

A stage is only considered done when:
1. code is added
2. it runs
3. output files are produced
4. outputs are inspectable
5. current limitations are reported

Code alone is not considered completion.

A feature is not complete because it looks plausible.
A feature is complete only when it is runnable, inspectable, and its limitations are stated.

---

## 21. Response Style Rules

Keep responses practical and structured.

Every implementation response should include:
- what was implemented
- which files changed
- how to run it
- what output to expect
- what is still missing

Avoid unnecessary long theory unless asked.
Prefer actionable instructions.

---

## 22. Forbidden Behaviors

Do not:
- invent file formats without documenting them
- silently fabricate placeholder math for critical geometry logic
- skip debug outputs
- claim “done” without runnable instructions
- replace staged development with a large all-in-one implementation
- remove existing debug artifacts unless explicitly told
- assume correctness without visual verification
- silently change camera convention or UV convention
- add hidden heuristics without documenting them

---

## 23. Current Priority

The current priority is:
1. correctness
2. inspectability
3. modularity
4. controlled iteration
5. performance optimization later

Always prioritize geometry correctness and debug visibility over visual polish.

---

## 24. Immediate Instruction

Start with:
- Stage 0 dataset preparation helper
- Stage 1 project skeleton
- requirements
- config
- camera loading
- mesh loading
- image loading
- reprojection debug
- minimal runnable example

Do not implement later stages yet.