"""Validate Person 2 scene outputs against shared source records."""

import gzip
import json
import struct
from pathlib import Path

import cv2
import numpy as np

from src.shared.geometry import load_rig, world_identity
from src.shared.recordings import source


def check_scene(cfg: dict) -> dict:
    out = Path(cfg["output"])
    scene = Path(cfg.get("web_output", out / "web")) / "scene"
    tl = json.loads((scene / "timeline.json").read_text())
    path, rows = source(cfg, "front")
    if tl["clip"] != cfg["clip"] or not path.is_file():
        raise ValueError("Source mismatch")
    times = np.array([r["t"] for r in tl["frames"]])
    if not np.all(np.diff(times) > 0):
        raise ValueError("Timeline order")
    rig = load_rig(cfg)
    if "world" in tl:
        if tl["world"] != world_identity(cfg):
            raise ValueError("Wrong scene world")
        if (
            tl.get("semantic")
            and json.loads((scene / tl["semantic"]).read_text())["world"] != tl["world"]
        ):
            raise ValueError("Wrong object world")
    elif cfg.get("geometry_source") == "person1":
        raise ValueError("Rebuild unversioned scene")
    poses = rig.at(times)
    for T, f in zip(poses, tl["frames"], strict=True):
        src = rows[f["index"]]
        for key in ["t", "pts", "frame_seq_no"]:
            if f[key] != src[key]:
                raise ValueError(f"Front {key} mismatch")
        if f["speed_mps"] != src["vehicle_speed_mps"]:
            raise ValueError("Speed mismatch")
        np.testing.assert_allclose(T.ravel(), f["T_we"], atol=1e-8)
        for key in ["front", "rectified"]:
            im = cv2.imread(str(scene / f[key]))
            if im is None or list(im.shape[1::-1]) != tl["front_camera"]["size"]:
                raise ValueError(f[key])
    with gzip.open(scene / tl["static"], "rb") as file:
        magic, version, n = struct.unpack("<4sII", file.read(12))
        if (magic, version, n) != (b"NGSP", 2, tl["n_static"]):
            raise ValueError("SPZ header mismatch")
    if tl.get("mesh") and (scene / tl["mesh"]).stat().st_size != Path(cfg["mesh"]).stat().st_size:
        raise ValueError("Mesh size mismatch")
    if tl.get("atlas"):
        road = cv2.imread(str(scene / tl["atlas"]["texture"]), cv2.IMREAD_UNCHANGED)
        if road is None or list(road.shape) != tl["atlas"]["shape_hw"] + [4]:
            raise ValueError("Atlas size mismatch")
    return dict(
        front_frames=len(times),
        images_checked=2 * len(times),
        max_interval_s=float(np.diff(times).max()),
        rgb_samples=n,
        pose_path_m=float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum()),
    )
