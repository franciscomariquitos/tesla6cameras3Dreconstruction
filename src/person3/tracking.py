"""Namespaced world tracks. No implicit cross-camera or temporal associations."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Iterator

import numpy as np
from scipy.stats import theilslopes


def track_key(clip: str, camera: str, number: int) -> str:
    return f"{clip}/{camera}/{number}"


def _fingerprint(mask: np.ndarray) -> bytes:
    return hashlib.blake2b(mask, digest_size=16).digest()


def track_ids(tracked, camera: str, clip: str, masks_for: Callable) -> dict[bytes, str | None]:
    """Associate tracker IDs with their original masks while preserving ambiguity."""
    ids = {}
    if tracked.boxes.id is not None:
        for mask, number in zip(masks_for(tracked), tracked.boxes.id.tolist(), strict=True):
            signature = _fingerprint(mask)
            ids[signature] = track_key(clip, camera, int(number)) if signature not in ids else None
    return ids


def tracked_predictions(model, images: Iterable, tracker: str, options: dict) -> Iterator:
    # Save pre-tracker results, since BoT-SORT can suppress new instances.
    original = []
    model.add_callback(
        "on_predict_postprocess_end", lambda predictor: original.append(predictor.results[0])
    )
    for row, image in images:
        original.clear()
        result = model.track(image, persist=True, tracker=tracker, **options)[0]
        yield row, image, original[0], result


def interpolate(samples: list[dict], t: float, max_gap: float) -> np.ndarray | None:
    times = np.array([s["t"] for s in samples])
    j = int(np.searchsorted(times, t))
    if j < len(times) and t == times[j]:
        return None if samples[j]["xyz"] is None else np.asarray(samples[j]["xyz"])
    if j == 0 or j == len(times) or times[j] - times[j - 1] > max_gap:
        return None
    if samples[j - 1]["xyz"] is None or samples[j]["xyz"] is None:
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
