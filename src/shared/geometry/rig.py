"""Metric camera adapter. V3 order, K scaling and rectification follow dense.py."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.spatial.transform import Rotation, Slerp

from src.shared.common import CAMERAS

OPTICAL_TO_FLU = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
WORLD_TO_THREE = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)


def transform(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Construct one or a batch of proper rigid transforms."""
    R = np.asarray(R, float)
    if not (
        np.allclose(R.swapaxes(-1, -2) @ R, np.eye(3), atol=1e-6)
        and np.allclose(np.linalg.det(R), 1)
        and np.isfinite(p).all()
    ):
        raise ValueError("Invalid rotation or position")
    T = np.broadcast_to(np.eye(4), R.shape[:-2] + (4, 4)).copy()
    T[..., :3, :3] = R
    T[..., :3, 3] = p
    return T


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]
    fisheye: bool
    T_ego_cam: np.ndarray

    def scaled(self, size: tuple[int, int]) -> Camera:
        w, h = size
        K = np.diag([w / self.size[0], h / self.size[1], 1]) @ self.K
        return Camera(K, self.dist, size, self.fisheye, self.T_ego_cam)

    def maps(self, size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Destination rectified OpenCV pixels to native distorted source pixels."""
        size = size or self.size
        init = cv2.fisheye.initUndistortRectifyMap if self.fisheye else cv2.initUndistortRectifyMap
        return init(self.K, self.dist, np.eye(3), self.scaled(size).K, size, cv2.CV_32FC1)

    def rectify(
        self, image: np.ndarray, size: tuple[int, int] | None = None, mask: bool = False
    ) -> np.ndarray:
        if image.shape[1::-1] != self.size:
            raise ValueError("Raw image size mismatch")
        return cv2.remap(
            image, *self.maps(size), cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR, borderValue=0
        )

    def project(self, xyz: np.ndarray, raw: bool = False) -> np.ndarray:
        """Camera-space XYZ to pixels. Behind-camera projections are undefined."""
        xyz = np.asarray(xyz, float).reshape(-1, 1, 3)
        if np.any(xyz[..., 2] <= 0):
            raise ValueError("Behind camera")
        if raw:
            project = cv2.fisheye.projectPoints if self.fisheye else cv2.projectPoints
            return project(xyz, np.zeros(3), np.zeros(3), self.K, self.dist)[0].reshape(-1, 2)
        uvw = xyz[:, 0] @ self.K.T
        return uvw[:, :2] / uvw[:, 2:]

    def rays(self, uv: np.ndarray, raw: bool = False) -> np.ndarray:
        uv = np.asarray(uv, float).reshape(-1, 2)
        if raw:
            undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
            uv = undistort(uv.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)
        return np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(self.K).T


def calibration(path: Path, name: str, T_ego_cam: np.ndarray) -> Camera:
    """Read the six-camera ZIP, a directory of NPZs, or a single pinhole MAT."""
    filename = ("rear" if name == "back" else name) + ".npz"
    if path.suffix == ".mat":
        data = loadmat(path)
    elif path.suffix == ".zip":
        with ZipFile(path) as archive:
            data = dict(np.load(io.BytesIO(archive.read(filename))))
    else:
        data = dict(np.load(path / filename))
    return Camera(
        data["K"].astype(float),
        data["dist"].astype(float).ravel(),
        tuple(map(int, data["image_size"].ravel())),
        "fisheye" in str(data.get("model", "")).lower(),
        T_ego_cam,
    )


def provisional(path: Path) -> dict[str, np.ndarray]:
    """The supplied JSON is relative to front optical axes, not a rear axle."""
    return {
        name: transform(
            OPTICAL_TO_FLU @ d["camera_to_front_R"], OPTICAL_TO_FLU @ d["camera_center_in_front_m"]
        )
        for name, d in json.loads(path.read_text()).items()
    }


@dataclass
class Rig:
    times: np.ndarray
    poses: np.ndarray
    cameras: dict[str, Camera]
    ids: np.ndarray | None = None

    def at(self, times: np.ndarray) -> np.ndarray:
        """Interpolate without extrapolating beyond the source keyframes."""
        times = np.atleast_1d(times)
        rotation = Slerp(self.times, Rotation.from_matrix(self.poses[:, :3, :3]))(times)
        p = np.stack([np.interp(times, self.times, col) for col in self.poses[:, :3, 3].T], axis=-1)
        return transform(rotation.as_matrix(), p)

    def verify(self, sync: list[dict]) -> None:
        if self.ids is None:
            return
        matched = {r["frame_seq_no"]: r for r in sync}
        for t, seq in zip(self.times, self.ids, strict=True):
            row = matched.get(seq)
            if (
                row is None
                or abs(row["t"] - t) > 1e-5
                or not self.cameras.keys() <= row["cameras"].keys()
            ):
                raise ValueError(f"Unmatched rig keyframe {seq} at {t}")


def load_rig(cfg: dict) -> Rig:
    """Read V3 or the replacement NPZ contract. No imports from the snapshot."""
    with np.load(cfg["rig"]) as file:
        a = dict(file)
    ids = None
    if "vehicle_R" in a:
        poses = transform(a["vehicle_R"], a["vehicle_P"])
        extrinsics = transform(a["Q"], a["C"])
        names = CAMERAS
        ids = a["actual"][0]
        if not np.all(a["actual"] == ids):
            raise ValueError("V3 camera IDs disagree")
        composed = poses[None] @ extrinsics[:, None]
        np.testing.assert_allclose(composed, transform(a["Rs"], a["Cs"]), atol=1e-7)
    else:
        poses = a["T_world_ego"]
        if "T_ego_cam" in a:
            names = a["cameras"].tolist()
            extrinsics = a["T_ego_cam"]
        else:
            prior = provisional(Path(cfg["extrinsics"]))
            names = list(prior)
            extrinsics = np.array(list(prior.values()))
        ids = a.get("frame_seq_no")
    for matrices in (poses, extrinsics):
        np.testing.assert_allclose(
            matrices, transform(matrices[:, :3, :3], matrices[:, :3, 3]), atol=1e-7
        )
    if len(poses) != len(a["times"]) or not np.all(np.diff(a["times"]) > 0):
        raise ValueError("Invalid pose times")
    cameras = {
        name: calibration(Path(cfg["calibration"]), name, T)
        for name, T in zip(names, extrinsics, strict=True)
    }
    if "vehicle_R" in a:
        np.testing.assert_allclose(
            [c.scaled((960, 622)).K for c in cameras.values()], a["K"], atol=1e-6
        )
    return Rig(a["times"], poses, cameras, ids)


def ground_plane(cfg: dict) -> np.ndarray:
    """z = ax + by + c, derived from a configurable provisional road plane."""
    if not cfg.get("planes"):
        return np.zeros(3)
    plane = json.loads(Path(cfg["planes"]).read_text())[cfg["plane_index"]]
    n = np.asarray(plane["normal"])
    if abs(n[2]) < 0.9:
        raise ValueError("Expected near-horizontal plane")
    return np.r_[-n[:2], n @ plane["center"]] / n[2]
