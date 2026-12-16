"""Namespaced world tracks. No implicit cross-camera or temporal associations."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.stats import theilslopes


class Association(Protocol):
    """Future cross-camera matcher. Return groups of track keys for one SEI ID."""

    def __call__(self, seq: int, observations: dict[str, list[dict]]) -> list[list[str]]: ...


def interpolate(samples: list[dict], t: float, max_gap: float) -> np.ndarray | None:
    times = np.array([s["t"] for s in samples])
    j = int(np.searchsorted(times, t))
    if j < len(times) and t == times[j]:
        return np.asarray(samples[j]["xyz"])
    if j == 0 or j == len(times) or times[j] - times[j - 1] > max_gap:
        return None
    a = (t - times[j - 1]) / (times[j] - times[j - 1])
    return (1 - a) * np.asarray(samples[j - 1]["xyz"]) + a * np.asarray(samples[j]["xyz"])


def motion(samples: list[dict], opts: dict) -> dict:
    """Robust planar velocity. Leave poorly supported or incoherent motion unknown."""
    t = np.array([r["t"] for r in samples])
    p = np.asarray([r["xyz"][:2] for r in samples])
    res = dict(motion="unknown", velocity_mps=None)
    if len(t) < opts["min_samples"] or np.ptp(t) < opts["min_span_s"]:
        return res
    v = np.array([theilslopes(x, t).slope for x in p.T])
    err = p - (t - t[0])[:, None] * v
    scatter = np.median(np.linalg.norm(err - np.median(err, axis=0), axis=1))
    res.update(velocity_mps=v.tolist(), scatter_m=float(scatter))
    if scatter <= opts["scatter_m"]:
        if np.linalg.norm(v) < opts["stationary_mps"]:
            res["motion"] = "stationary"
        if np.linalg.norm(v) > opts["moving_mps"]:
            res["motion"] = "moving"
    return res
