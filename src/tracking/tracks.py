"""Namespaced world tracks. No implicit cross-camera or temporal associations."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.stats import theilslopes

from src.common import save_json
from src.export.scene import ground_plane
from src.geometry.localize import estimate
from src.geometry.rig import load_rig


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


def localize(cfg: dict) -> None:
    rig = load_rig(cfg)
    plane = ground_plane(cfg)
    out = Path(cfg["output"])
    opts = cfg["localization"]
    stats = Counter()
    observations = []
    groups = defaultdict(list)
    for camera in cfg["inference"]["cameras"]:
        path = out / "inference" / cfg["clip"] / camera / "frames.json"
        records = json.loads(path.read_text())["frames"]
        transforms = rig.at([r["t"] for r in records])
        for r, T in zip(records, transforms, strict=True):
            for d in r["detections"]:
                if not d["contact_px"] or not d["track"]:
                    stats["no_contact_or_id"] += 1
                    continue
                hit = estimate(rig.cameras[camera], T, d["contact_px"], plane, opts)
                stats[hit.get("reject", "accepted")] += 1
                entry = dict(
                    track=d["track"],
                    label=d["label"],
                    t=r["t"],
                    seq=r["frame_seq_no"],
                    confidence=d["confidence"],
                    ego_yaw_rad=float(np.arctan2(T[1, 0], T[0, 0])),
                    **hit,
                )
                observations.append(entry)
                if "xyz" in hit:
                    groups[d["track"]].append(entry)
    tracks = []
    for key, samples in groups.items():
        name = Counter(s["label"] for s in samples).most_common(1)[0][0]
        fit = motion(samples, opts)
        tracks.append(
            dict(
                id=key,
                label=name,
                source="estimated",
                dimensions_m=opts["templates"][name],
                samples=samples,
                **fit,
            )
        )
    save_json(
        out / "tracks.json",
        dict(stats=stats, parameters=opts, observations=observations, tracks=tracks),
    )
    print(stats)
    for tr in tracks:
        print(
            tr["id"],
            tr["label"],
            len(tr["samples"]),
            tr["motion"],
            tr["velocity_mps"],
            tr.get("scatter_m"),
        )
