"""Prepare the working dataset for Stage 0.

This script copies the minimal assets needed for development from the
read-only source dataset into the working dataset under ``data/``.
It never writes into the source dataset.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


REQUIRED_IMAGE_BASENAMES = [
    "364056001174_IMG",
    "364056001218_IMG",
    "364056001203_IMG",
    "573056001168_IMG",
]

OPTIONAL_STAGE3_IMAGE_BASENAMES = [
    "424056000012_IMG",
    "364056001084_IMG",
]


@dataclass(frozen=True)
class CopyItem:
    source: Path
    target: Path
    required: bool = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Copy Stage 0 dataset subset.")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("D:/code/specular_detail/liujing_diffuse"),
        help="Read-only source dataset root.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("D:/code/specular_detail/data/liujing_0000"),
        help="Working dataset root.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing files in the working dataset.",
    )
    return parser.parse_args()


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_file(source: Path, target: Path, overwrite: bool) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Required file not found: {source}")
    ensure_directory(target.parent)
    if target.exists() and not overwrite:
        return
    shutil.copy2(source, target)


def copy_tree(source: Path, target: Path, overwrite: bool) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"Required directory not found: {source}")
    ensure_directory(target)
    for item in source.rglob("*"):
        relative_path = item.relative_to(source)
        destination = target / relative_path
        if item.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        copy_file(item, destination, overwrite=overwrite)


def camera_mapping(cam_res_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for cam_file in sorted(cam_res_dir.glob("*.yml")):
        file_line = ""
        with cam_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("File:"):
                    file_line = line
                    break
        if not file_line:
            continue
        quoted_parts = file_line.split('"')
        if len(quoted_parts) < 2:
            continue
        image_name = Path(quoted_parts[1]).name
        mapping[image_name] = cam_file.name
    return mapping


def build_copy_plan(source_root: Path, dataset_root: Path) -> list[CopyItem]:
    disney_root = source_root / "0000" / "Disney"
    mesh_source = source_root / "0000" / "textureComplete" / "face_0000_pr_head.obj"
    legacy_mesh_source = source_root / "output" / "0000" / "Head" / "textures" / "0.obj"
    calib_ball_root = source_root / "calib_ball"

    plan: list[CopyItem] = [
        CopyItem(disney_root / "calib_res", dataset_root / "cameras" / "calib_res"),
        CopyItem(disney_root / "calib_res_deaf", dataset_root / "cameras" / "calib_res_deaf"),
        CopyItem(disney_root / "cam_res", dataset_root / "cameras" / "cam_res"),
        CopyItem(disney_root / "cam_res_mat", dataset_root / "cameras" / "cam_res_mat"),
        CopyItem(source_root / "0000" / "render", dataset_root / "cameras" / "render_configs"),
        CopyItem(calib_ball_root / "svoboda" / "0", dataset_root / "cameras" / "svoboda" / "0"),
        CopyItem(calib_ball_root / "config.yml", dataset_root / "metadata" / "calib_ball_config.yaml"),
        CopyItem(disney_root / "mask", dataset_root / "images" / "masks"),
        CopyItem(mesh_source, dataset_root / "mesh" / "head.obj"),
        CopyItem(legacy_mesh_source, dataset_root / "mesh" / "legacy_textures_0.obj", required=False),
        CopyItem(source_root / "0000" / "textureComplete" / "uvmask.png", dataset_root / "textures" / "uv_helpers" / "uvmask.png", required=False),
        CopyItem(source_root / "0000" / "textureComplete" / "baking_mask.png", dataset_root / "textures" / "uv_helpers" / "baking_mask.png", required=False),
        CopyItem(source_root / "0000" / "textureComplete" / "roiMask.png", dataset_root / "textures" / "uv_helpers" / "roiMask.png", required=False),
        CopyItem(source_root / "output" / "0000" / "Head" / "textures" / "medium_normal.png", dataset_root / "textures" / "uv_helpers" / "medium_normal.png", required=False),
    ]

    image_dir = disney_root / "img"
    pick_dir = image_dir / "pick"
    image_mask_dir = image_dir / "mask"
    render_dir = image_dir / "output" / "render"
    for image_base in REQUIRED_IMAGE_BASENAMES:
        hdr_name = f"{image_base}.hdr"
        jpg_name = f"{image_base}.jpg"
        plan.append(
            CopyItem(
                pick_dir / hdr_name,
                dataset_root / "images" / "specular_hdr" / hdr_name,
            )
        )
        plan.append(
            CopyItem(
                pick_dir / jpg_name,
                dataset_root / "images" / "reference_jpg" / jpg_name,
                required=False,
            )
        )
        for suffix in [
            "_mask.png",
            "_mask_disp.png",
            "_mask_hair.png",
            "_mask_neck.png",
            "_mask_remap.png",
        ]:
            plan.append(
                CopyItem(
                    image_mask_dir / f"{image_base}{suffix}",
                    dataset_root / "images" / "masks_selected" / f"{image_base}{suffix}",
                    required=False,
                )
            )
        plan.append(
            CopyItem(
                render_dir / f"{image_base.replace('_IMG', '')}_render_mesh.jpg",
                dataset_root / "debug" / "reference_render" / f"{image_base}_render_mesh.jpg",
                required=False,
            )
        )
        plan.append(
            CopyItem(
                render_dir / f"{image_base.replace('_IMG', '')}_blend.jpg",
                dataset_root / "debug" / "reference_render" / f"{image_base}_blend.jpg",
                required=False,
            )
        )

    for image_base in REQUIRED_IMAGE_BASENAMES:
        plan.append(
            CopyItem(
                disney_root / "mask" / "2Dmask" / f"{image_base.replace('_IMG', '')}_mask.png",
                dataset_root / "images" / "per_image_masks" / f"{image_base}_mask.png",
                required=False,
            )
        )

    for image_base in OPTIONAL_STAGE3_IMAGE_BASENAMES:
        hdr_name = f"{image_base}.hdr"
        jpg_name = f"{image_base}.jpg"
        plan.append(
            CopyItem(
                pick_dir / hdr_name,
                dataset_root / "images" / "specular_hdr" / hdr_name,
                required=False,
            )
        )
        plan.append(
            CopyItem(
                pick_dir / jpg_name,
                dataset_root / "images" / "reference_jpg" / jpg_name,
                required=False,
            )
        )
        plan.append(
            CopyItem(
                image_dir / "mask" / f"{image_base.replace('_IMG', '')}_mask.png",
                dataset_root / "images" / "per_image_masks" / f"{image_base}_mask.png",
                required=False,
            )
        )

    diffuse_source_dir = source_root / "output" / "0000" / "Head" / "textures"
    for diffuse_tile in sorted(diffuse_source_dir.glob("diffuse.100*.png")):
        plan.append(
            CopyItem(
                diffuse_tile,
                dataset_root / "textures" / "diffuse_uv" / diffuse_tile.name,
                required=False,
            )
        )

    return plan


def execute_copy_plan(plan: Iterable[CopyItem], overwrite: bool) -> list[str]:
    copied_targets: list[str] = []
    for item in plan:
        if item.source.is_dir():
            copy_tree(item.source, item.target, overwrite=overwrite)
            copied_targets.append(str(item.target))
            continue

        if not item.source.exists():
            if item.required:
                raise FileNotFoundError(f"Required path not found: {item.source}")
            continue

        copy_file(item.source, item.target, overwrite=overwrite)
        copied_targets.append(str(item.target))
    return copied_targets


def write_manifest(
    dataset_root: Path,
    source_root: Path,
    overwrite: bool,
) -> Path:
    manifest_path = dataset_root / "metadata" / "dataset_manifest.yaml"
    if manifest_path.exists() and not overwrite:
        return manifest_path

    cam_dir = dataset_root / "cameras" / "cam_res"
    image_to_camera = camera_mapping(cam_dir) if cam_dir.exists() else {}

    selected_images: list[dict[str, object]] = []
    for image_base in REQUIRED_IMAGE_BASENAMES:
        image_name = f"{image_base}.jpg"
        cam_name = image_to_camera.get(image_name)
        camera_stem = Path(cam_name).stem if cam_name else None
        selected_images.append(
            {
                "image_base": image_base,
                "specular_hdr": f"images/specular_hdr/{image_base}.hdr",
                "reference_jpg": (
                    f"images/reference_jpg/{image_base}.jpg"
                    if (dataset_root / "images" / "reference_jpg" / f"{image_base}.jpg").exists()
                    else None
                ),
                "camera_file": f"cameras/cam_res/{cam_name}" if cam_name else None,
                "calibration_file": (
                    f"cameras/calib_res/check_{camera_stem}.yml" if camera_stem else None
                ),
                "has_camera_mapping": cam_name is not None,
            }
        )

    manifest = {
        "dataset_id": "liujing_0000",
        "source_root": str(source_root),
        "working_root": str(dataset_root),
        "mesh": "mesh/head.obj",
        "legacy_mesh": "mesh/legacy_textures_0.obj",
        "masks_dir": "images/masks",
        "camera_debug_assets": {
            "disney_cam_res": "cameras/cam_res",
            "disney_cam_res_mat": "cameras/cam_res_mat",
            "render_configs": "cameras/render_configs",
            "svoboda_set": "cameras/svoboda/0",
            "calib_ball_config": "metadata/calib_ball_config.yaml",
        },
        "diffuse_uv_tiles": sorted(
            str(path.relative_to(dataset_root)).replace("\\", "/")
            for path in (dataset_root / "textures" / "diffuse_uv").glob("diffuse.100*.png")
        ),
        "selected_images": selected_images,
        "notes": [
            "Source dataset is treated as read-only.",
            "Stage 1 defaults to textureComplete/face_0000_pr_head.obj as the working mesh.",
            "Disney cam_res_mat works directly with the selected working mesh at scale 1.0.",
            "573056001168_IMG currently has no matching camera entry in cameras/cam_res.",
        ],
    }

    ensure_directory(manifest_path.parent)
    with manifest_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False, allow_unicode=True)
    return manifest_path


def create_directory_structure(dataset_root: Path) -> None:
    directories = [
        dataset_root / "cameras" / "calib_res",
        dataset_root / "cameras" / "calib_res_deaf",
        dataset_root / "cameras" / "cam_res",
        dataset_root / "cameras" / "cam_res_mat",
        dataset_root / "cameras" / "render_configs",
        dataset_root / "cameras" / "svoboda" / "0",
        dataset_root / "images" / "specular_hdr",
        dataset_root / "images" / "reference_jpg",
        dataset_root / "images" / "masks",
        dataset_root / "images" / "masks_selected",
        dataset_root / "images" / "per_image_masks",
        dataset_root / "mesh",
        dataset_root / "textures" / "diffuse_uv",
        dataset_root / "textures" / "uv_helpers",
        dataset_root / "metadata",
        dataset_root / "debug" / "reference_render",
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    dataset_root = args.dataset_root.resolve()

    if dataset_root == source_root or source_root in dataset_root.parents:
        raise ValueError("Dataset root must not be the source root or a child of it.")

    create_directory_structure(dataset_root)
    plan = build_copy_plan(source_root=source_root, dataset_root=dataset_root)
    copied_targets = execute_copy_plan(plan, overwrite=args.overwrite)
    manifest_path = write_manifest(
        dataset_root=dataset_root,
        source_root=source_root,
        overwrite=args.overwrite,
    )

    print(f"Prepared dataset at: {dataset_root}")
    print(f"Copied targets: {len(copied_targets)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
