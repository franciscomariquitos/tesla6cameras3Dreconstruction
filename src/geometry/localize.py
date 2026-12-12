"""Ground contact and independently associated bearing observations in metres."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from src.geometry.rig import Camera


def intersect(
    origin: np.ndarray, direction: np.ndarray, plane: np.ndarray, max_range: float
) -> np.ndarray | None:
    """Intersect a ray with z = ax + by + c, rejecting non-forward or grazing hits."""
    normal = np.array([-plane[0], -plane[1], 1.0])
    denom = normal @ direction
    if not np.isfinite(denom) or denom >= -1e-6 * np.linalg.norm(direction):
        return None
    depth = (plane[2] - normal @ origin) / denom
    if not 0 < depth * np.linalg.norm(direction) <= max_range:
        return None
    return origin + depth * direction


def estimate(
    cam: Camera, T_world_ego: np.ndarray, raw_uv: list, plane: np.ndarray, opts: dict
) -> dict:
    """Unproject raw contact, perturb pitch, height and row independently."""
    camera = T_world_ego @ cam.T_ego_cam
    origin = camera[:3, 3]
    u, v = raw_uv
    if not (0 <= u < cam.size[0] and 0 <= v < cam.size[1]):
        return {"reject": "image"}
    rays = cam.rays([[u, v], [u, v - opts["row_px"]], [u, v + opts["row_px"]]], raw=True)

    def hit(ray, dy=0.0, pitch=0.0):
        d = camera[:3, :3] @ Rotation.from_euler("x", pitch, degrees=True).apply(ray)
        return intersect(origin + [0, 0, dy], d, plane, opts["range_m"])

    xyz = hit(rays[0])
    if xyz is None:
        return {"reject": "ray"}
    perturb = {
        "pitch": [hit(rays[0], pitch=s * opts["pitch_deg"]) for s in (-1, 1)],
        "height": [hit(rays[0], dy=s * opts["height_m"]) for s in (-1, 1)],
        "pixel": [hit(r) for r in rays[1:]],
    }
    if any(p is None for pair in perturb.values() for p in pair):
        return {"reject": "unstable"}
    deltas = {
        key: float(max(np.linalg.norm(p - xyz) for p in pair)) for key, pair in perturb.items()
    }
    if max(deltas.values()) > opts["max_shift_m"]:
        return {"reject": "sensitivity", "shift_m": deltas}
    return dict(xyz=xyz.tolist(), shift_m=deltas)


@dataclass
class Bearing:
    camera: str
    seq: int
    origin: np.ndarray
    direction: np.ndarray


def triangulate(
    observations: list[Bearing],
    *,
    static: bool = False,
    min_angle_deg: float = 1.0,
    max_residual_m: float = 0.3,
) -> np.ndarray:
    """Least-squares line intersection. Correspondences must be supplied by the caller."""
    if len({r.seq for r in observations}) > 1 and not static:
        raise ValueError("Temporal triangulation requires an independently static target")
    if len({(r.camera, r.seq) for r in observations}) != len(observations) or len(observations) < 2:
        raise ValueError("Need distinct views")
    origins = np.array([r.origin for r in observations], float)
    d = np.array([r.direction for r in observations], float)
    if not np.isfinite([origins, d]).all() or np.any(np.linalg.norm(d, axis=1) == 0):
        raise ValueError("Invalid ray")
    d /= np.linalg.norm(d, axis=1)[:, None]
    if np.min(np.abs(d @ d.T)) > np.cos(np.radians(min_angle_deg)):
        raise ValueError("Insufficient parallax")
    proj = np.eye(3) - d[:, :, None] * d[:, None, :]
    point = np.linalg.solve(proj.sum(0), (proj @ origins[:, :, None]).sum(0).ravel())
    if (
        np.any(np.sum(d * (point - origins), axis=1) <= 0)
        or np.linalg.norm(np.cross(d, point - origins), axis=1).max() > max_residual_m
    ):
        raise ValueError("Inconsistent bearings")
    return point
