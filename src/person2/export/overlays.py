"""Attach optional road and semantic layers to a compatible exported scene."""

import json
import shutil
from pathlib import Path

import numpy as np

from src.person2.export.scene import install_viewer
from src.person2.tracking.tracks import interpolate
from src.shared.common import save_json
from src.shared.geometry.rig import ground_plane, load_rig


def display_tracks(tracks: list[dict], times: list[float], max_gap: float) -> list[dict]:
    """Resample only short supported intervals. Keep original IDs and motion ambiguity."""
    result = []
    for track in tracks:
        samples = track["samples"]
        static = track["motion"] == "stationary"
        velocity = track.get("velocity_mps")
        yaw = np.median([s["ego_yaw_rad"] for s in samples])
        if track["motion"] == "moving" and velocity:
            yaw = np.arctan2(velocity[1], velocity[0])
        median = np.median([s["xyz"] for s in samples], axis=0)
        positions = []
        for t in times:
            xyz = interpolate(samples, t, max_gap)
            if xyz is not None:
                positions.append([t, *(median if static else xyz)])
        if positions:
            result.append(
                dict(
                    id=track["id"],
                    label=track["label"],
                    motion=track["motion"],
                    yaw_rad=float(yaw),
                    dimensions_m=track["dimensions_m"],
                    source=track["source"],
                    positions=positions,
                )
            )
    return result


def attach(cfg: dict) -> None:
    out = Path(cfg["output"])
    web = out / "web"
    scene = web / "scene"
    tl = json.loads((scene / "timeline.json").read_text())
    times = [f["t"] for f in tl["frames"]]
    if tl["clip"] != cfg["clip"]:
        raise ValueError("Rebuild for this recording")
    np.testing.assert_allclose(
        load_rig(cfg).at(times).reshape(-1, 16), [f["T_we"] for f in tl["frames"]], atol=1e-7
    )
    np.testing.assert_allclose(ground_plane(cfg), tl["plane"])
    opts = cfg["display"]
    if opts.get("atlas_m"):
        meta = json.loads((out / "atlas/metrics.json").read_text())
        np.testing.assert_allclose(meta["plane"], tl["plane"])
        step = opts["atlas_m"]
        report = next(r for r in meta["resolutions"] if r["texel_m"] == step)
        shutil.copyfile(out / "atlas" / f"{step:g}" / "atlas.png", scene / "road.png")
        tl["atlas"] = dict(texture="road.png", **report)
    if opts.get("tracks"):
        data = json.loads((out / "tracks.json").read_text())
        if any(not tr["id"].startswith(cfg["clip"] + "/") for tr in data["tracks"]):
            raise ValueError("Unrelated tracks")
        rendered = display_tracks(data["tracks"], times, opts["max_gap_s"])
        save_json(scene / "semantic.json", dict(tracks=rendered, max_gap_s=opts["max_gap_s"]))
        tl["semantic"] = "semantic.json"
        print("Estimated tracks:", len(rendered))
    install_viewer(cfg, web)
    save_json(scene / "timeline.json", tl)
