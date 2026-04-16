"""Camera loading and reprojection helpers for Stage 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import cv2
import numpy as np


@dataclass
class Camera:
    name: str
    image_name: str
    image_path: Path
    source: str
    calibration_path: Path | None = None
    camera_path: Path | None = None
    k: np.ndarray | None = None
    distortion: np.ndarray | None = None
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    rotation: np.ndarray | None = None
    projection_matrix: np.ndarray | None = None


def _read_opencv_matrix(node: cv2.FileNode, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    matrix = node.mat()
    if matrix is None:
        raise ValueError("Failed to read OpenCV matrix node.")
    result = np.asarray(matrix, dtype=np.float64)
    if expected_shape is not None and tuple(result.shape) != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {result.shape}.")
    return result


def _read_image_name_from_camera_file(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("File:"):
                parts = line.split('"')
                if len(parts) >= 2:
                    return Path(parts[1]).name
                break
    raise ValueError(f"Could not parse image name from camera file: {path}")


def load_camera_pair(
    camera_path: Path,
    calibration_path: Path,
    image_path: Path,
) -> Camera:
    calibration_fs = cv2.FileStorage(str(calibration_path), cv2.FILE_STORAGE_READ)
    camera_fs = cv2.FileStorage(str(camera_path), cv2.FILE_STORAGE_READ)
    if not calibration_fs.isOpened():
        raise ValueError(f"Failed to open calibration file: {calibration_path}")
    if not camera_fs.isOpened():
        raise ValueError(f"Failed to open camera file: {camera_path}")

    k = _read_opencv_matrix(calibration_fs.getNode("K"), expected_shape=(3, 3))
    distortion = _read_opencv_matrix(calibration_fs.getNode("D")).reshape(-1)
    transform = _read_opencv_matrix(camera_fs.getNode("Transform")).reshape(-1)
    if transform.size != 6:
        raise ValueError(f"Expected 6 values in Transform, got {transform.size}: {camera_path}")

    calibration_fs.release()
    camera_fs.release()

    image_name = _read_image_name_from_camera_file(camera_path)
    return Camera(
        name=camera_path.stem,
        image_name=image_name,
        image_path=image_path,
        source="disney_cam_res",
        calibration_path=calibration_path,
        camera_path=camera_path,
        k=k,
        distortion=distortion,
        rvec=transform[3:].astype(np.float64).reshape(3, 1),
        tvec=transform[:3].astype(np.float64).reshape(3, 1),
    )


def parse_render_config_overrides(render_config_dir: Path) -> dict[str, str]:
    overrides: dict[str, str] = {}
    if not render_config_dir.exists():
        return overrides

    camera_pattern = re.compile(r'cam_extri_path:\s*$')
    image_pattern = re.compile(r'img_path2:\s*"([^"]+)"')
    list_item_pattern = re.compile(r'-\s*"([^"]+)"')

    for config_path in sorted(render_config_dir.glob("*.yml")):
        lines = config_path.read_text(encoding="utf-8").splitlines()
        current_camera_file: str | None = None
        expect_camera_list_item = False
        for line in lines:
            if camera_pattern.search(line):
                expect_camera_list_item = True
                continue
            if expect_camera_list_item:
                match = list_item_pattern.search(line)
                if match:
                    current_camera_file = Path(match.group(1)).name
                expect_camera_list_item = False
                continue
            image_match = image_pattern.search(line)
            if image_match and current_camera_file:
                overrides[current_camera_file] = Path(image_match.group(1)).name
                break
    return overrides


def load_camera_mat(
    camera_path: Path,
    calibration_path: Path,
    image_name: str,
    image_path: Path,
) -> Camera:
    calibration_fs = cv2.FileStorage(str(calibration_path), cv2.FILE_STORAGE_READ)
    camera_fs = cv2.FileStorage(str(camera_path), cv2.FILE_STORAGE_READ)
    if not calibration_fs.isOpened():
        raise ValueError(f"Failed to open calibration file: {calibration_path}")
    if not camera_fs.isOpened():
        raise ValueError(f"Failed to open camera file: {camera_path}")

    k = _read_opencv_matrix(calibration_fs.getNode("K"), expected_shape=(3, 3))
    distortion = _read_opencv_matrix(calibration_fs.getNode("D")).reshape(-1)
    rotation = _read_opencv_matrix(camera_fs.getNode("R"), expected_shape=(3, 3))
    tvec = _read_opencv_matrix(camera_fs.getNode("t")).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(rotation)

    calibration_fs.release()
    camera_fs.release()

    return Camera(
        name=camera_path.stem,
        image_name=image_name,
        image_path=image_path,
        source="disney_cam_res_mat",
        calibration_path=calibration_path,
        camera_path=camera_path,
        k=k,
        distortion=distortion,
        rvec=rvec,
        tvec=tvec,
        rotation=rotation,
    )


def build_disney_cameras(
    camera_dir: Path,
    camera_mat_dir: Path | None,
    calibration_dir: Path,
    image_lookup: dict[str, Path],
    preferred_source: str,
    render_overrides: dict[str, str] | None = None,
) -> tuple[list[Camera], list[str]]:
    cameras: list[Camera] = []
    warnings: list[str] = []
    render_overrides = render_overrides or {}
    for camera_path in sorted(camera_dir.glob("*.yml")):
        image_name = render_overrides.get(camera_path.name, _read_image_name_from_camera_file(camera_path))
        image_path = image_lookup.get(image_name)
        if image_path is None:
            warnings.append(
                f"Skipped camera {camera_path.name}: image {image_name} not found in working dataset."
            )
            continue

        calibration_path = calibration_dir / f"check_{camera_path.stem}.yml"
        if not calibration_path.exists():
            warnings.append(
                f"Skipped camera {camera_path.name}: missing calibration {calibration_path.name}."
            )
            continue

        mat_path = camera_mat_dir / camera_path.name if camera_mat_dir else None
        if preferred_source == "disney_cam_res_mat" and mat_path and mat_path.exists():
            cameras.append(load_camera_mat(mat_path, calibration_path, image_name, image_path))
        else:
            cameras.append(load_camera_pair(camera_path, calibration_path, image_path))
    return cameras, warnings


def _read_whitespace_matrix(path: Path, rows: int, cols: int) -> np.ndarray:
    values = np.array([float(token) for token in path.read_text(encoding="utf-8").split()], dtype=np.float64)
    if values.size != rows * cols:
        raise ValueError(f"Expected {rows * cols} values in {path}, got {values.size}")
    return values.reshape(rows, cols)


def load_svoboda_camera(
    camera_index: int,
    image_name: str,
    image_path: Path,
    svoboda_dir: Path,
) -> Camera:
    prefix = f"camera{camera_index}"
    pmat_path = svoboda_dir / f"{prefix}.Pmat.cal"
    focal_path = svoboda_dir / f"{prefix}.Focal"
    transform_path = svoboda_dir / f"{prefix}.Transform"
    if not pmat_path.exists():
        raise FileNotFoundError(f"Missing P matrix file: {pmat_path}")

    projection_matrix = _read_whitespace_matrix(pmat_path, rows=3, cols=4)
    k = None
    distortion = None
    rotation = None
    rvec = None
    tvec = None

    if focal_path.exists():
        focal = _read_whitespace_matrix(focal_path, rows=3, cols=3)
        k = np.array(
            [
                [focal[0, 0], focal[0, 1], focal[2, 0]],
                [focal[1, 0], focal[1, 1], focal[2, 1]],
                [focal[0, 2], focal[1, 2], focal[2, 2]],
            ],
            dtype=np.float64,
        )

    if transform_path.exists():
        transform = _read_whitespace_matrix(transform_path, rows=1, cols=12).reshape(-1)
        rotation = transform[:9].reshape(3, 3)
        tvec = transform[9:].reshape(3, 1)
        rvec, _ = cv2.Rodrigues(rotation)

    return Camera(
        name=str(camera_index),
        image_name=image_name,
        image_path=image_path,
        source="svoboda_pmat",
        camera_path=pmat_path,
        k=k,
        distortion=distortion,
        rvec=rvec,
        tvec=tvec,
        rotation=rotation,
        projection_matrix=projection_matrix,
    )


def build_svoboda_cameras(
    svoboda_dir: Path,
    image_lookup: dict[str, Path],
    image_to_camera_index: dict[str, int],
) -> tuple[list[Camera], list[str]]:
    cameras: list[Camera] = []
    warnings: list[str] = []
    for image_name, image_path in sorted(image_lookup.items()):
        camera_index = image_to_camera_index.get(image_name)
        if camera_index is None:
            warnings.append(f"Skipped image {image_name}: no calib_ball camera index mapping.")
            continue
        try:
            cameras.append(load_svoboda_camera(camera_index, image_name, image_path, svoboda_dir))
        except FileNotFoundError as exc:
            warnings.append(str(exc))
    return cameras, warnings


def undistort_image(image: np.ndarray, camera: Camera) -> np.ndarray:
    return cv2.undistort(image, camera.k, camera.distortion)


def project_points(
    points_xyz: np.ndarray,
    camera: Camera,
    mesh_scale_to_camera: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    scaled_points = np.asarray(points_xyz, dtype=np.float64) * float(mesh_scale_to_camera)
    if camera.projection_matrix is not None:
        homogeneous_points = np.concatenate(
            [scaled_points, np.ones((scaled_points.shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        projected_h = (camera.projection_matrix @ homogeneous_points.T).T
        depth = projected_h[:, 2]
        safe_depth = np.where(np.abs(depth) < 1e-12, 1e-12, depth)
        projected = projected_h[:, :2] / safe_depth[:, None]
        return projected, depth > 0

    if camera.rvec is None or camera.tvec is None or camera.k is None:
        raise ValueError(f"Camera {camera.name} does not have projection parameters.")

    projected, _ = cv2.projectPoints(
        scaled_points.reshape(-1, 1, 3),
        camera.rvec,
        camera.tvec,
        camera.k,
        camera.distortion,
    )
    projected = projected.reshape(-1, 2)
    in_front = _points_in_camera_front(scaled_points, camera)
    return projected, in_front


def _points_in_camera_front(points_xyz: np.ndarray, camera: Camera) -> np.ndarray:
    if camera.rotation is not None:
        rotation_matrix = camera.rotation
    elif camera.rvec is not None:
        rotation_matrix, _ = cv2.Rodrigues(camera.rvec)
    else:
        raise ValueError(f"Camera {camera.name} is missing rotation information.")
    if camera.tvec is None:
        raise ValueError(f"Camera {camera.name} is missing translation information.")
    camera_space = (rotation_matrix @ points_xyz.T) + camera.tvec
    return camera_space[2] > 0


def camera_center_world(camera: Camera) -> np.ndarray | None:
    if camera.rotation is not None and camera.tvec is not None:
        return (-camera.rotation.T @ camera.tvec).reshape(3)
    if camera.rvec is not None and camera.tvec is not None:
        rotation_matrix, _ = cv2.Rodrigues(camera.rvec)
        return (-rotation_matrix.T @ camera.tvec).reshape(3)
    return None
