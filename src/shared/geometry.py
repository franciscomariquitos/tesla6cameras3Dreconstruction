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

from src.shared.io import CAMERAS, PERSON1_INPUT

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
    plane: np.ndarray | None = None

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


def person1_cameras(data: dict, clip: str) -> Rig:
    """Load the definitive camera arrays in their documented native pixel domain."""
    if np.asarray(data["schema_version"]).item() != 1 or np.asarray(data["clip"]).item() != clip:
        raise ValueError("Unsupported Person 1 bundle version or recording mismatch")
    names = np.asarray(data["cameras"])
    if (
        names.ndim != 1
        or names.dtype.kind != "U"
        or "front" not in names
        or len(set(names)) != len(names)
        or not set(names) <= set(CAMERAS)
    ):
        raise ValueError("Expected unique Tesla camera names including front")
    times = np.asarray(data["times"])
    if times.ndim != 1 or len(times) < 2:
        raise ValueError("Expected at least two Person 1 pose times")
    n, m = len(times), len(names)
    shapes = dict(
        K=(m, 3, 3),
        image_size=(m, 2),
        model=(m,),
        dist_count=(m,),
        T_world_ego=(n, 4, 4),
        T_ego_cam=(m, 4, 4),
        frame_seq_no=(n,),
        frame_pts=(n, m),
        frame_present=(n, m),
        pts_time_base=(m, 2),
    )
    for key, shape in shapes.items():
        if np.shape(data[key]) != shape:
            raise ValueError(f"{key} must have shape {shape}")
    for key in ("image_size", "dist_count", "frame_seq_no", "frame_pts", "pts_time_base"):
        if np.asarray(data[key]).dtype.kind not in "iu":
            raise ValueError(f"{key} must use integer values")
    ids = data["frame_seq_no"]
    if not np.isfinite(times).all() or times[0] < 0 or not np.all(times[1:] > times[:-1]):
        raise ValueError("Person 1 times must increase on the front clip clock")
    if np.any(ids < 0) or not np.all(ids[1:] > ids[:-1]):
        raise ValueError("Person 1 SEI identifiers must increase")
    present = data["frame_present"]
    if (
        not np.isin(present, [False, True]).all()
        or not present[:, names.tolist().index("front")].all()
    ):
        raise ValueError("Invalid presence flags or missing front association")
    if np.any(data["pts_time_base"] <= 0):
        raise ValueError("PTS time bases must be positive rational seconds per tick")
    poses, extrinsics = data["T_world_ego"], data["T_ego_cam"]
    for matrices in (poses, extrinsics):
        if not np.allclose(matrices, transform(matrices[:, :3, :3], matrices[:, :3, 3]), atol=1e-7):
            raise ValueError("Invalid homogeneous transforms")
    d = data["dist"]
    if d.ndim != 2 or d.shape[0] != m or not np.isfinite(d).all():
        raise ValueError("Expected finite padded distortion rows")
    cameras = {}
    counts = {"opencv_pinhole": {0, 4, 5, 8, 12, 14}, "opencv_fisheye": {4}}
    for j, name in enumerate(names):
        K, model, count = data["K"][j], data["model"][j], data["dist_count"][j]
        size = data["image_size"][j]
        if (
            not np.isfinite(K).all()
            or K[0, 0] <= 0
            or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or np.any(size <= 0)
        ):
            raise ValueError(f"Invalid native calibration for {name}")
        if model not in counts or count not in counts[model] or count > d.shape[1]:
            raise ValueError(f"Unsupported distortion for {name}")
        dist = d[j, :count] if count else np.zeros(5)
        cameras[name] = Camera(
            K.astype(float),
            dist.astype(float),
            tuple(map(int, size)),
            model == "opencv_fisheye",
            extrinsics[j],
        )
    plane = data.get("ground_plane_world")
    if plane is not None and (np.shape(plane) != (3,) or not np.isfinite(plane).all()):
        raise ValueError("ground_plane_world must contain finite a, b, c for z = ax + by + c")
    return Rig(times, poses, cameras, ids, plane)


def verify_person1_frames(cfg: dict, data: dict, rig: Rig) -> None:
    """Check PTS against the decoded, exact-SEI join before using definitive poses."""
    from fractions import Fraction

    from src.shared.recordings import source

    out = Path(cfg["output"])
    sync_path = out / "manifest" / cfg["clip"] / "sync.json"
    sync = {row["frame_seq_no"]: row for row in json.loads(sync_path.read_text())}
    inventory = json.loads((out / "inventory.json").read_text())[cfg["clip"]]["cameras"]
    for j, (name, camera) in enumerate(rig.cameras.items()):
        _, frames = source(cfg, name)
        meta = inventory[name]
        if tuple(meta["size"]) != camera.size or Fraction(
            *map(int, data["pts_time_base"][j])
        ) != Fraction(meta["time_base"]):
            raise ValueError(f"Image size or PTS time base mismatch for {name}")
        for i, seq in enumerate(rig.ids):
            row = sync.get(int(seq))
            if row is None or abs(row["t"] - rig.times[i]) > 1e-5:
                raise ValueError(f"Unmatched Person 1 pose at SEI {seq}")
            if data["frame_present"][i, j]:
                index = row["cameras"].get(name)
                if index is None or frames[index]["pts"] != data["frame_pts"][i, j]:
                    raise ValueError(f"Person 1 PTS mismatch for {name} at SEI {seq}")


def load_rig(cfg: dict) -> Rig:
    """Read V3 or the replacement NPZ contract. No imports from the snapshot."""
    if cfg.get("geometry_source", "v3") not in ("v3", "person1"):
        raise ValueError("Unknown geometry source")
    if cfg.get("geometry_source") == "person1":
        root = PERSON1_INPUT
        missing = [
            name
            for name in ("README.md", "cameras.npz", "pointcloud.ply")
            if not (root / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Incomplete Person 1 bundle in {root}: {', '.join(missing)}")
        with np.load(root / "cameras.npz", allow_pickle=False) as file:
            data = dict(file)
        rig = person1_cameras(data, cfg["clip"])
        verify_person1_frames(cfg, data, rig)
        return rig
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


def ground_plane(cfg: dict, rig: Rig | None = None, *, display_only: bool = False) -> np.ndarray:
    """z = ax + by + c, derived from a configurable provisional road plane."""
    if cfg.get("geometry_source") == "person1":
        if rig is None:
            raise ValueError("Load the definitive rig before using its ground plane")
        if rig.plane is not None:
            return rig.plane
        if not (display_only or cfg.get("assume_flat_ground")):
            raise ValueError("A registered road plane or explicit assume_flat_ground is required")
        return np.zeros(3)
    if not cfg.get("planes"):
        return np.zeros(3)
    plane = json.loads(Path(cfg["planes"]).read_text())[cfg["plane_index"]]
    n = np.asarray(plane["normal"])
    if abs(n[2]) < 0.9:
        raise ValueError("Expected near-horizontal plane")
    return np.r_[-n[:2], n @ plane["center"]] / n[2]


def person1_cloud(vertices) -> tuple[np.ndarray, np.ndarray]:
    """Read metric PLY vertex columns and supply a neutral display color if absent."""
    columns = {prop.name for prop in vertices.properties}
    if not {"x", "y", "z"} <= columns:
        raise ValueError("Person 1 PLY requires x, y, z vertex properties")
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")])
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Person 1 point cloud must have finite vertices")
    colors = ("red", "green", "blue")
    if not columns.intersection(colors):
        return xyz, np.full(xyz.shape, 170, dtype=np.uint8)
    if any(k not in columns or vertices[k].dtype != np.uint8 for k in colors):
        raise ValueError("Person 1 PLY color requires red, green, blue byte columns")
    return xyz, np.column_stack([vertices[k] for k in colors])


V3_DEMO_VERSION = "34962c772b96a0f41d823ed85766936324adc30eb30ffac13eaee311fb379be9"


def world_identity(cfg: dict) -> dict:
    """Bind metric products to a recording and the exact delivered geometry bytes."""
    from hashlib import sha256

    source = cfg.get("geometry_source", "v3")
    if source not in ("v3", "person1"):
        raise ValueError("Unknown geometry source")
    paths = (
        [PERSON1_INPUT / "cameras.npz", PERSON1_INPUT / "pointcloud.ply"]
        if source == "person1"
        else [Path(cfg["rig"]), Path(cfg["calibration"])]
    )
    digest = sha256()
    for path in paths:
        if path.is_dir():  # unpacked calibration
            files = sorted(path.glob("*.npz"))
        else:
            files = [path]
        for file in files:
            part = sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    part.update(chunk)
            digest.update(part.digest())
    return dict(
        clip=cfg["clip"],
        geometry=source,
        version=digest.hexdigest(),
        units="m",
        axes="world_z_up",
        clock="front_seconds",
    )
