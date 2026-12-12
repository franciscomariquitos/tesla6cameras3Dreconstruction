"""Cross-check the real export against local source records. No model or fitting."""

from __future__ import annotations

import gzip
import json
import struct
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.common import save_json
from src.geometry.rig import load_rig
from src.ingest.tesla import source
from src.segmentation.instances import valid_mask


def binary(path: Path, size: tuple[int, int]) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (
        im is None
        or im.dtype != np.uint8
        or im.shape != size[::-1]
        or np.any((im != 0) & (im != 255))
    ):
        raise ValueError(f"Expected a native binary mask at {path}")
    return im


def check_scene(cfg: dict) -> dict:
    out = Path(cfg["output"])
    scene = out / "web/scene"
    tl = json.loads((scene / "timeline.json").read_text())
    path, rows = source(cfg, "front")
    if tl["clip"] != cfg["clip"] or not path.is_file():
        raise ValueError("Source mismatch")
    times = np.array([r["t"] for r in tl["frames"]])
    if not np.all(np.diff(times) > 0):
        raise ValueError("Timeline order")
    rig = load_rig(cfg)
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


def check_masks(cfg: dict) -> dict:
    out = Path(cfg["output"])
    sync = {
        r["frame_seq_no"]: r
        for r in json.loads((out / "manifest" / cfg["clip"] / "sync.json").read_text())
    }
    report = {}
    for name in cfg["inference"]["cameras"]:
        _, rows = source(cfg, name)
        base = out / "inference" / cfg["clip"] / name
        doc = json.loads((base / "frames.json").read_text())
        labels = Counter()
        tracks = Counter()
        for f in doc["frames"]:
            r = sync[f["frame_seq_no"]]
            source_row = rows[r["cameras"][name]]
            if f["t"] != r["t"] or f["pts"] != source_row["pts"] or f["space"] != "raw":
                raise ValueError("Mask timing or domain mismatch")
            size = tuple(f["size"])
            valid = binary(base / f["valid"], size)
            masks = []
            for d in f["detections"]:
                labels[d["label"]] += 1
                if d["track"]:
                    if not d["track"].startswith(f"{cfg['clip']}/{name}/"):
                        raise ValueError("Track namespace")
                    tracks[d["track"]] += 1
                masks.append((d["class_id"], binary(base / d["mask"], size)))
            expected = valid_mask(valid.shape, masks, doc["parameters"]["margin_px"])
            if not np.array_equal(valid, expected):
                raise ValueError("Incorrect exclusion polarity or union")
        report[name] = dict(
            images=len(doc["frames"]),
            labels=dict(labels),
            detections=sum(labels.values()),
            assigned=sum(tracks.values()),
            track_ids=len(tracks),
        )
    return report


def validate(cfg: dict) -> None:
    out = Path(cfg["output"])
    files = {
        str(f): f.stat().st_size
        for root in cfg.get("inventory_roots", [])
        for f in sorted(Path(root).rglob("*"))
        if f.is_file()
    }
    save_json(out / "input_files.json", files)
    report = dict(scene=check_scene(cfg), masks=check_masks(cfg))
    save_json(out / "validation.json", report)
    print(json.dumps(report, indent=2))
