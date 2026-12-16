"""Provisional horizontal odometry on the decoded front PTS clock."""

from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from src.shared.common import save_json
from src.shared.geometry.rig import transform
from src.shared.ingest.tesla import source


def integrate(t: np.ndarray, v: np.ndarray, heading: np.ndarray, max_gap: float = 0.5) -> dict:
    """Trapezoid rule in ENU. Fill only short, bounded measurement gaps."""
    t, v, heading = map(lambda a: np.asarray(a, float), (t, v, heading))
    if (
        len(t) < 2
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(t) > max_gap)
    ):
        raise ValueError("Invalid timestamps or gap")

    def fill(a, good, angular=False):
        if not good[0] or not good[-1] or np.any(np.diff(t[good]) > max_gap):
            raise ValueError("Unbounded or long telemetry gap")
        values = np.unwrap(np.deg2rad(a[good])) if angular else a[good]
        return np.interp(t, t[good], values)

    ok_v = np.isfinite(v) & (v >= 0) & (v <= 100)
    ok_h = np.isfinite(heading) & (heading >= 0) & (heading <= 360)
    speed = fill(v, ok_v)
    yaw = np.pi / 2 - fill(heading, ok_h, True)
    velocity = np.column_stack([speed * np.cos(yaw), speed * np.sin(yaw), speed])
    east, north, distance = cumulative_trapezoid(velocity, t, axis=0, initial=0).T
    return dict(
        times=t,
        speed_mps=speed,
        yaw_rad=yaw,
        east_m=east,
        north_m=north,
        distance_m=distance,
        displacement_m=np.hypot(east, north),
        interpolated=~(ok_v & ok_h),
    )


def gps_enu(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """WGS84 ECEF to first-fix tangent plane, assuming zero ellipsoid height."""
    valid = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (np.abs(lat) <= 90)
        & (np.abs(lon) <= 180)
        & ((lat != 0) | (lon != 0))
    )
    en = np.full((len(lat), 2), np.nan)
    if not valid.any():
        return en
    lat, lon = np.radians(lat[valid]), np.radians(lon[valid])
    e2 = 6.69437999014e-3
    r = 6378137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    p = np.c_[
        r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * (1 - e2) * np.sin(lat)
    ]
    a, b = lat[0], lon[0]
    en[valid] = (p - p[0]) @ np.array(
        [[-np.sin(b), np.cos(b), 0], [-np.sin(a) * np.cos(b), -np.sin(a) * np.sin(b), np.cos(a)]]
    ).T
    return en


def trajectory(cfg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, rows = source(cfg, "front")
    if cfg.get("interval"):
        start, end = cfg["interval"]
        i = int(np.argmin([abs(r["t"] - start) for r in rows]))
        rows = [r for r in rows[i:] if r["t"] <= end]

    def field(name):
        return np.array([r.get(name, np.nan) for r in rows])

    out = Path(cfg["output"]) / "poses" / cfg["clip"]
    out.mkdir(parents=True, exist_ok=True)
    t = field("t")
    a = integrate(t, field("vehicle_speed_mps"), field("heading_deg"), cfg["max_gap_s"])
    gps = gps_enu(field("latitude_deg"), field("longitude_deg"))
    a.update(gps_east_m=gps[:, 0], gps_north_m=gps[:, 1], frame_seq_no=field("frame_seq_no"))
    p = np.c_[a["east_m"], a["north_m"], np.full(len(t), cfg["height_m"])]
    T = transform(Rotation.from_euler("z", a["yaw_rad"]).as_matrix(), p)
    cols = {**a, **{f"T{i}{j}": T[:, i, j] for i in range(4) for j in range(4)}}
    np.savetxt(
        out / "vehicle_poses.csv",
        np.column_stack(list(cols.values())),
        delimiter=",",
        header=",".join(cols),
        comments="",
        fmt="%.12g",
    )
    np.savez(out / "vehicle_poses.npz", **a, T_world_ego=T)
    valid = np.flatnonzero(np.isfinite(gps[:, 0]))
    delta = None
    if len(valid):
        delta = np.linalg.norm(gps[valid] - (p[valid, :2] - p[valid[0], :2]), axis=1)
    report = dict(
        method="provisional SEI only",
        samples=len(t),
        interval_s=[t[0], t[-1]],
        distance_m=a["distance_m"][-1],
        displacement_m=a["displacement_m"][-1],
        interpolated=int(a["interpolated"].sum()),
        gps_samples=len(valid),
        gps_rms_difference_m=float(np.sqrt(np.mean(delta**2))) if delta is not None else None,
    )
    print(report)
    save_json(out / "diagnostics.json", report)
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle("Provisional SEI trajectory · " + cfg["clip"])
    for panel, y, label in [
        (ax[0, 0], a["speed_mps"], "Speed (m/s)"),
        (ax[0, 1], 90 - np.degrees(a["yaw_rad"]), "Heading (° clockwise from north)"),
    ]:
        panel.plot(t, y)
        panel.set(xlabel="Front PTS (s)", ylabel=label)
    ax[1, 0].plot(*p[:, :2].T, label="Integrated")
    if len(valid):
        ax[1, 0].plot(*(gps + p[valid[0], :2]).T, ".", label="GPS", alpha=0.6)
    ax[1, 0].set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
    ax[1, 0].set_adjustable("datalim")
    ax[1, 1].plot(t, a["distance_m"], label="Travelled")
    ax[1, 1].plot(t, a["displacement_m"], "--", label="Displacement")
    ax[1, 1].set(xlabel="Front PTS (s)", ylabel="Metres")
    for panel in ax[1]:
        panel.legend()
    fig.savefig(out / "trajectory.png", dpi=120)
    plt.close(fig)
