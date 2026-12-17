"""Inverse mapping of real masked images into a planar, path-aligned road corridor."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from src.person3.segmentation import load_frames
from src.shared.geometry import Camera, ground_plane, load_rig, world_identity
from src.shared.io import binary, save_image, save_json
from src.shared.recordings import extract, source


class Mosaic:
    """Sparse work list inside the corridor. No extrapolation into unobserved cells."""

    def __init__(self, path: np.ndarray, plane: np.ndarray, step: float, half_width: float):
        self.step = step
        delta = path[-1] - path[0]
        if np.linalg.norm(delta) < 1e-3:
            raise ValueError("Need a directed path")
        forward = delta / np.linalg.norm(delta)
        right = np.array([forward[1], -forward[0]])
        basis = np.stack([forward, right])
        local = path @ basis.T
        low = local.min(0) - half_width
        w, h = np.ceil((local.max(0) + half_width - low) / step).astype(int)
        if w * h > 10_000_000:
            raise ValueError("Atlas too large, increase texel spacing")
        self.shape = (h, w)
        self.origin = low @ basis
        self.axes = basis
        # Interpolate centreline to avoid scallops between sparsely spaced knots.
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(local, axis=0), axis=1))]
        sample = np.linspace(0, s[-1], int(s[-1] / step) + 2)
        line = np.stack([np.interp(sample, s, col) for col in local.T], axis=1)
        xy = (np.indices(self.shape).reshape(2, -1)[::-1].T + 0.5) * step + low
        dist = cKDTree(line).query(xy, distance_upper_bound=half_width)[0]
        self.ids = np.flatnonzero(np.isfinite(dist))
        en = xy[self.ids] @ basis
        self.xyz = np.c_[en, en @ plane[:2] + plane[2]]
        self.tree = cKDTree(en)
        self.count = np.zeros(len(en), np.uint16)
        self.best = np.zeros(len(en), np.float32)
        self.weight = np.zeros(len(en), np.float32)
        self.bgr = np.zeros_like(self.xyz, dtype=np.float32)

    def add(
        self, cam: Camera, T_world_cam: np.ndarray, bgr: np.ndarray, valid: np.ndarray, policy: dict
    ) -> int:
        """Project texel centres into the original lens. Mask sampling stays nearest."""
        if bgr.shape[1::-1] != cam.size or valid.shape != bgr.shape[:2]:
            raise ValueError("Bad raw frame")
        origin = T_world_cam[:3, 3]
        ids = np.asarray(self.tree.query_ball_point(origin[:2], policy["far_m"]), dtype=int)
        p = (self.xyz[ids] - origin) @ T_world_cam[:3, :3]
        keep = (p[:, 2] > policy["near_m"]) & (p[:, 2] < policy["far_m"])
        ids, p = ids[keep], p[keep]
        if not len(ids):
            return 0
        # Limit the pinhole polynomial to its calibrated field to avoid fold-back.
        if not cam.fisheye:
            approx = cam.project(p) / cam.size
            keep = ((approx > -0.15) & (approx < 1.15)).all(1)
            ids, p = ids[keep], p[keep]
        if not len(ids):
            return 0
        uv = cam.project(p, raw=True)
        u, v = (uv / cam.size).T
        keep = (
            (u > policy["edge"])
            & (u < 1 - policy["edge"])
            & (v > policy["top"])
            & (v < policy["bottom"])
        )
        ids, uv, p = ids[keep], uv[keep], p[keep]
        if not len(ids):
            return 0
        x, y = np.rint(uv).astype(int).T
        keep = valid[y, x] == 255
        ids, uv, p = ids[keep], uv[keep], p[keep]
        # Sharp nearby views dominate. Blend comparable views, reducing distant ghosting.
        distance = np.linalg.norm(p, axis=1)
        score = policy["weight"] * (policy["near_m"] / distance) ** 4
        # OpenCV remap requires both destination dimensions below 32767.
        for start in range(0, len(ids), 30000):
            sl = slice(start, start + 30000)
            k = ids[sl]
            colour = cv2.remap(bgr, uv[sl, None, :].astype(np.float32), None, cv2.INTER_LINEAR)[
                :, 0
            ]
            self.count[k] += 1
            self.bgr[k] += colour * score[sl, None]
            self.weight[k] += score[sl]
            self.best[k] = np.maximum(self.best[k], score[sl])
        return len(ids)

    def raster(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rgba = np.zeros((np.prod(self.shape), 4), np.uint8)
        confidence = np.zeros(len(rgba), np.uint8)
        counts = np.zeros(len(rgba), np.uint16)
        observed = self.count > 0
        ids = self.ids[observed]
        rgba[ids, :3] = np.rint(self.bgr[observed] / self.weight[observed, None]).clip(0, 255)
        rgba[ids, 3] = 255
        counts[ids] = self.count[observed]
        confidence[ids] = np.rint(
            255
            * np.minimum(1, self.best[observed] ** 0.25)
            * np.minimum(1, self.count[observed] / 3)
        )
        return (
            rgba.reshape(*self.shape, 4),
            confidence.reshape(self.shape),
            counts.reshape(self.shape),
        )

    def write(self, dest: Path) -> dict:
        image, confidence, counts = self.raster()
        save_image(dest / "atlas.png", image)
        save_image(dest / "coverage.png", image[:, :, 3])
        save_image(dest / "confidence.png", confidence)
        save_image(dest / "observations.png", counts)
        corners = (
            self.origin
            + (np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * self.shape[::-1] * self.step)
            @ self.axes
        )
        return dict(
            texel_m=self.step,
            corners_xy=corners.tolist(),
            shape_hw=list(map(int, self.shape)),
            observed_m2=float((counts > 0).sum() * self.step**2),
            corridor_fraction=float(np.mean(self.count > 0)),
            multi_view_m2=float((counts >= 2).sum() * self.step**2),
        )


def atlas(cfg: dict, front_only: bool = False) -> None:
    out = Path(cfg["output"])
    opts = cfg["atlas"]
    rig = load_rig(cfg)
    plane = ground_plane(cfg, rig)
    mosaics = [
        Mosaic(rig.poses[:, :2, 3], plane, s, opts["half_width_m"]) for s in opts["texels_m"]
    ]
    target = out / ("atlas-front" if front_only else "atlas")
    inputs = {}
    for camera, policy in opts["cameras"].items():
        if front_only and camera != "front":
            continue
        base, doc = load_frames(cfg, camera)
        records = doc["frames"]
        path, rows = source(cfg, camera)
        by_id = {r["frame_seq_no"]: r for r in rows}
        images = extract(path, [by_id[f["frame_seq_no"]] for f in records])
        cam = rig.cameras[camera]
        transforms = rig.at([f["t"] for f in records]) @ cam.T_ego_cam
        support = []
        for (row, bgr), f, T in zip(images, records, transforms, strict=True):
            if row["pts"] != f["pts"] or f["space"] != "raw" or f["camera"] != camera:
                raise ValueError("Mask/image mismatch")
            valid = binary(base / f["valid"], cam.size)
            support.append([m.add(cam, T, bgr, valid, policy) for m in mosaics])
        inputs[camera] = dict(images=len(support), contributions=np.sum(support, axis=0).tolist())
    reports = []
    for mosaic in mosaics:
        report = mosaic.write(target / f"{mosaic.step:g}")
        reports.append(report)
        print(report, flush=True)
    save_json(
        target / "metrics.json",
        dict(
            world=world_identity(cfg),
            inputs=inputs,
            resolutions=reports,
            plane=plane.tolist(),
            parameters=opts,
        ),
    )
