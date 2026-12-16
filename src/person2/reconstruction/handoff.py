"""Interchange between calibrated masked frames and optional reconstruction stages.

The optional V3 pair smoke test runs separately from the interactive scene.
"""

from __future__ import annotations

import json
import os
import runpy
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from unittest.mock import patch

import cv2
import numpy as np

from src.person2.export.scene import spz
from src.shared.common import save_image, save_json
from src.shared.geometry.rig import Rig, load_rig
from src.shared.ingest.tesla import extract, source


@dataclass
class View:
    camera: str
    seq: int
    t: float
    rgb: np.ndarray
    valid: np.ndarray
    K: np.ndarray
    T_world_cam: np.ndarray


@dataclass
class Depth:
    view: View
    z_m: np.ndarray
    weight: np.ndarray


@dataclass
class Surface:
    xyz: np.ndarray
    rgb: np.ndarray
    faces: np.ndarray | None = None


class Backend(Protocol):
    """Metric world geometry, OpenCV camera Z depths, RGB bytes and zero-based faces."""

    def mvs(self, reference: View, neighbours: list[View]) -> Depth: ...
    def fuse_tsdf(self, maps: Iterable[Depth], voxel_m: float) -> Surface: ...
    def clean(self, cloud: Surface) -> Surface: ...
    def mesh(self, cloud: Surface) -> Surface: ...
    def texture(self, mesh: Surface, views: Iterable[View], glb: Path) -> None: ...
    def optimize_gaussians(self, initial: Path, views: Iterable[View], settings: dict) -> Path: ...


def unproject(depth: Depth) -> Surface:
    """Backproject only valid, supported samples from a rectified depth image."""
    v = depth.view
    if depth.z_m.shape != v.valid.shape or depth.weight.shape != v.valid.shape:
        raise ValueError("Depth/weight grid mismatch")
    y, x = np.nonzero(
        (v.valid == 255)
        & np.isfinite(depth.z_m)
        & (depth.z_m > 0)
        & np.isfinite(depth.weight)
        & (depth.weight > 0)
    )
    p = (np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(v.K).T) * depth.z_m[y, x, None]
    return Surface(p @ v.T_world_cam[:3, :3].T + v.T_world_cam[:3, 3], v.rgb[y, x])


def initialize(cfg: dict, surface: Surface, dest: Path) -> None:
    """Untrained isotropic FaceNinja initialization and a portable v2 point preview."""
    xyz = np.asarray(surface.xyz, np.float32)
    rgb = np.asarray(surface.rgb)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape or rgb.dtype != np.uint8:
        raise ValueError("Expected Nx3 XYZ and uint8 RGB")
    spz(cfg, xyz, rgb, dest / "static.spz")
    np.savez_compressed(
        dest / "static.npz", xyz=xyz, rgb=rgb, w=np.ones(len(xyz), np.float32), sigma=cfg["sigma_m"]
    )


def reprojection(rig: Rig, sparse: dict, size: tuple[int, int]) -> dict:
    """Replay stored observations through the adapter, without any fitting."""
    ci, ti = sparse["obs_cam"], sparse["obs_time"]
    cams = list(rig.cameras.values())
    poses = rig.poses[ti] @ np.array([c.T_ego_cam for c in cams])[ci]
    delta = sparse["pts"][sparse["obs_pt"]] - poses[:, :3, 3]
    p = np.einsum("nji,nj->ni", poses[:, :3, :3], delta)
    if np.any(p[:, 2] <= 0):
        raise ValueError("Landmark behind camera")
    h = np.einsum("nij,nj->ni", np.array([c.scaled(size).K for c in cams])[ci], p)
    errors = np.linalg.norm(h[:, :2] / h[:, 2:] - sparse["uv"], axis=1)
    np.testing.assert_allclose(errors, sparse["err"], atol=1e-6)
    return dict(
        landmarks=len(sparse["pts"]),
        observations=len(ci),
        median_px=float(np.median(errors)),
        p90_px=float(np.percentile(errors, 90)),
        max_delta_px=float(np.max(abs(errors - sparse["err"]))),
    )


def views(cfg: dict, rig: Rig, camera: str) -> Iterable[View]:
    """Stream masked rectified observations without loading a sequence in memory."""
    cam = rig.cameras[camera]
    w = cfg["handoff"]["width"]
    size = (w, round(w * cam.size[1] / cam.size[0]))
    maps = cam.maps(size)
    inside = (
        (maps[0] >= 0) & (maps[1] >= 0) & (maps[0] < cam.size[0] - 1) & (maps[1] < cam.size[1] - 1)
    )
    base = Path(cfg["output"]) / "inference" / cfg["clip"] / camera
    frames = json.loads((base / "frames.json").read_text())["frames"]
    video, rows = source(cfg, camera)
    by_seq = {r["frame_seq_no"]: r for r in rows}
    images = extract(video, [by_seq[f["frame_seq_no"]] for f in frames])
    transforms = rig.at([f["t"] for f in frames]) @ cam.T_ego_cam
    for (row, bgr), f, T in zip(images, frames, transforms, strict=True):
        if row["pts"] != f["pts"] or f["space"] != "raw" or f["camera"] != camera:
            raise ValueError("Mismatched mask")
        raw = cv2.imread(str(base / f["valid"]), 0)
        if raw is None or raw.shape != bgr.shape[:2] or cam.size != raw.shape[::-1]:
            raise ValueError("Missing or incorrectly sized mask")
        valid = cv2.remap(raw, *maps, cv2.INTER_NEAREST)
        valid[~inside] = 0
        rgb = cv2.remap(bgr, *maps, cv2.INTER_LINEAR)[:, :, ::-1].copy()
        yield View(camera, f["frame_seq_no"], f["t"], rgb, valid, cam.scaled(size).K, T)


def v3_pair(cfg: dict, a: View, b: View, dest: Path) -> dict:
    """Call the supplied dense_pair only for a bounded diagnostic pair."""
    opts = cfg["handoff"]
    env = dict(PIV_INPUT=str(dest), PIV_TELEM=str(dest), PIV_EXTRINSICS=cfg["extrinsics"])
    with patch.dict(os.environ, env):
        dense = runpy.run_path(opts["v3_dense"])["dense_pair"]
    relative = np.linalg.inv(b.T_world_cam) @ a.T_world_cam
    baseline = float(np.linalg.norm(relative[:3, 3]))
    if a.camera != b.camera or baseline < 0.1:
        raise ValueError("Need a temporal baseline")
    # Snapshot takes a single validity array for both lookups. Intersect conservatively.
    keep = (a.valid == 255) & (b.valid == 255)
    res = dense(
        a.rgb[:, :, ::-1].copy(),
        b.rgb[:, :, ::-1].copy(),
        a.K,
        keep,
        relative[:3, :3],
        relative[:3, 3],
        grid=opts["grid"],
    )
    if res is None or not len(res[0]):
        raise ValueError("No supported V3 dense pair samples")
    p, rgb, faces, stats = res
    world = p @ a.T_world_cam[:3, :3].T + a.T_world_cam[:3, 3]
    initialize(cfg, Surface(world, rgb, faces), dest)
    np.savez_compressed(dest / "mesh.npz", xyz=world, rgb=rgb, faces=faces)
    # Diagnostic directly in the reference image. Unobserved cells remain black.
    uvw = p @ a.K.T
    x, y = np.rint(uvw[:, :2] / uvw[:, 2:]).astype(int).T
    if not keep[y, x].all():
        raise ValueError("Masked points in initialization")
    sparse = np.zeros_like(a.rgb)
    sparse[y, x] = rgb
    preview = np.hstack([a.rgb, cv2.dilate(sparse, np.ones((opts["grid"],) * 2, np.uint8))])
    save_image(dest / "preview.jpg", preview[:, :, ::-1])
    return dict(seq=[a.seq, b.seq], times=[a.t, b.t], baseline_m=baseline, **stats)


def prepare(cfg: dict) -> None:
    """Export a compact index, rectified RGB, masks, poses and optional V3 check."""
    opts = cfg["handoff"]
    rig = load_rig(cfg)
    out = Path(cfg["output"])
    rig.verify(json.loads((out / "manifest" / cfg["clip"] / "sync.json").read_text()))
    cv2.setNumThreads(3)
    dest = out / "handoff"
    index = []
    report = {}
    if opts.get("sparse"):
        with np.load(opts["sparse"]) as data:
            report["reprojection"] = reprojection(rig, dict(data), tuple(opts["sparse_size"]))
    for camera in opts["cameras"]:
        for v in views(cfg, rig, camera):
            name = f"{camera}/{v.seq}"
            save_image(dest / (name + ".png"), v.rgb[:, :, ::-1])
            save_image(dest / (name + "-valid.png"), v.valid)
            index.append(
                dict(
                    camera=camera,
                    seq=v.seq,
                    t=v.t,
                    rgb=name + ".png",
                    valid=name + "-valid.png",
                    K=v.K.tolist(),
                    T_world_cam=v.T_world_cam.tolist(),
                )
            )
    save_json(dest / "views.json", dict(clip=cfg["clip"], space="rectified", views=index))
    report["views"] = len(index)
    if opts.get("v3_dense"):
        front = [r for r in index if r["camera"] == "front"]

        def nearest(t):
            r = min(front, key=lambda r: abs(r["t"] - t))
            return View(
                "front",
                r["seq"],
                r["t"],
                cv2.imread(str(dest / r["rgb"]))[:, :, ::-1],
                cv2.imread(str(dest / r["valid"]), 0),
                np.array(r["K"]),
                np.array(r["T_world_cam"]),
            )

        report["pair"] = v3_pair(cfg, *(nearest(t) for t in opts["pair_s"]), dest / "pair")
    save_json(dest / "report.json", report)
    print(report)
