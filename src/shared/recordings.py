"""Tesla AVCC ingestion. Adapted from the project's V3 dense.py SEI reader.

Pair pictures with packet metadata by integer PTS, then cameras by exact SEI ID.
"""

from __future__ import annotations

import csv
import json
import shutil
import struct
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile

import av
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from src.shared.geometry import transform
from src.shared.io import CAMERAS, save_json

FIELDS = {
    3: "frame_seq_no",
    4: "vehicle_speed_mps",
    11: "latitude_deg",
    12: "longitude_deg",
    13: "heading_deg",
}


def varint(buf: bytes, i: int) -> tuple[int, int]:
    result = 0
    for shift in range(0, 70, 7):
        byte = buf[i]
        i += 1
        result |= (byte & 127) << shift
        if byte < 128:
            return result, i
    raise ValueError("Invalid protobuf varint")


def parse_packet(buf: bytes) -> tuple[dict, bool]:
    """Read BBBi protobuf fields and report whether an AVC slice is present."""
    at = 0
    data = {}
    picture = False
    while at + 4 <= len(buf):
        length = struct.unpack_from(">I", buf, at)[0]
        at += 4
        if not length or at + length > len(buf):
            break
        kind = buf[at] & 31
        if kind in (1, 5):
            picture = True
        if kind == 6:
            rbsp = buf[at + 1 : at + length].replace(b"\x00\x00\x03", b"\x00\x00")
            _, marker, b = rbsp.partition(b"BBBi")
            if marker:
                i = 0
                try:
                    while i < len(b):
                        key, i = varint(b, i)
                        field, wire = divmod(key, 8)
                        if not field:
                            break
                        if wire == 0:
                            value, i = varint(b, i)
                        elif wire in (1, 5):
                            fmt = "<d" if wire == 1 else "<f"
                            value = struct.unpack_from(fmt, b, i)[0]
                            i += struct.calcsize(fmt)
                        elif wire == 2:
                            n, i = varint(b, i)
                            i += n
                            continue
                        else:
                            break
                        if field in FIELDS:
                            data[FIELDS[field]] = value
                except (IndexError, ValueError, struct.error):
                    # Some encoders leave the RBSP stop bit after the payload.
                    pass
        at += length
    return data, picture


def discover(raw: Path, cache: Path) -> dict[str, dict[str, Path]]:
    """Prefer original MP4s, otherwise materialize named members in a private cache."""
    clips = defaultdict(dict)

    def identify(name: str):
        stem = Path(name).stem
        clip, _, camera = stem.rpartition("-")
        if clip and camera in CAMERAS and Path(name).suffix.lower() == ".mp4":
            return clip, camera

    for path in sorted(raw.rglob("*.mp4")):
        if key := identify(path.name):
            clip, camera = key
            if camera in clips[clip]:
                raise ValueError(f"Ambiguous input {key}")
            clips[clip][camera] = path
    for path in sorted(raw.rglob("*.zip")):
        with ZipFile(path) as z:
            for info in z.infolist():
                if key := identify(info.filename):
                    clip, camera = key
                    if camera in clips[clip]:
                        continue
                    dest = cache / f"{info.CRC:08x}" / Path(info.filename).name
                    if not dest.exists() or dest.stat().st_size != info.file_size:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        tmp = dest.with_suffix(".part")
                        with z.open(info) as src, tmp.open("wb") as out:
                            shutil.copyfileobj(src, out)
                        tmp.replace(dest)
                    clips[clip][camera] = dest
    if not clips:
        raise FileNotFoundError(f"No Tesla MP4s under {raw}")
    return dict(clips)


def anomalies(ids: list[int | None]) -> dict:
    present = [i for i in ids if i is not None]
    return dict(
        missing_ids=len(ids) - len(present),
        repeated=[k for k, n in Counter(present).items() if n > 1],
        gaps=[[i + 1, j - 1] for i, j in zip(present, present[1:]) if j > i + 1],
        reversals=sum(j < i for i, j in zip(present, present[1:])),
    )


def scan(path: Path, csv_path: Path) -> tuple[list[dict], dict]:
    """Decode for verification, without retaining video frames."""
    csv_rows = []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig") as file:
            csv_rows = list(csv.DictReader(file))
    pending = defaultdict(deque)
    rows = []
    ids = []
    conflicts = Counter()
    max_diff = defaultdict(float)
    no_slice = 0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 4
        if stream.codec_context.name != "h264" or stream.codec_context.extradata[4] & 3 != 3:
            raise ValueError("Expected Tesla AVC with 4-byte lengths")
        for packet in container.demux(stream):
            if packet.size:
                d, picture = parse_packet(bytes(packet))
                index = len(ids)
                ids.append(d.get("frame_seq_no"))
                if index < len(csv_rows):
                    record = csv_rows[index]
                    if int(record["frame_seq_no"]) != ids[-1]:
                        conflicts["frame_seq_no"] += 1
                    else:
                        for name in FIELDS.values():
                            if record.get(name):
                                value = float(record[name])
                                if name in d:
                                    diff = abs(value - d[name])
                                    max_diff[name] = max(max_diff[name], diff)
                                    if diff > 1e-5:
                                        conflicts[name] += 1
                                elif np.isfinite(value):
                                    d[name] = value
                if not picture:
                    no_slice += 1
                    continue
                pending[packet.pts].append((index, d))
            for frame in packet.decode():
                if frame.pts is None or not pending[frame.pts]:
                    raise ValueError(f"Unmatched decoded PTS in {path}")
                index, d = pending[frame.pts].popleft()
                rows.append(dict(index=len(rows), packet=index, pts=frame.pts, **d))
        time_base = stream.time_base
        size = [stream.width, stream.height]
    for row in rows:
        row["t"] = float((row["pts"] - rows[0]["pts"]) * time_base)
    issues = anomalies([r.get("frame_seq_no") for r in rows])
    summary = dict(
        file=str(path),
        size=size,
        time_base=str(time_base),
        packets=len(ids),
        decoded=len(rows),
        no_slice=no_slice,
        undecoded=sum(map(len, pending.values())),
        duration_s=rows[-1]["t"],
        first_seq=rows[0].get("frame_seq_no"),
        last_seq=rows[-1].get("frame_seq_no"),
        pts_nonincreasing=sum(a["pts"] >= b["pts"] for a, b in zip(rows, rows[1:])),
        packet_issues=anomalies(ids),
        decoded_issues=issues,
        csv_rows=len(csv_rows),
        csv_conflicts=dict(conflicts),
        max_csv_delta=dict(max_diff),
    )
    return rows, summary


def synchronize(tables: dict[str, list[dict]]) -> list[dict]:
    """Return one row per unambiguous front exposure. Never substitute a neighbour."""
    by_seq = {}
    for camera, rows in tables.items():
        counts = Counter(r.get("frame_seq_no") for r in rows)
        by_seq[camera] = {
            r["frame_seq_no"]: r
            for r in rows
            if "frame_seq_no" in r and counts[r["frame_seq_no"]] == 1
        }
    return [
        dict(
            t=row["t"],
            frame_seq_no=seq,
            cameras={k: v[seq]["index"] for k, v in by_seq.items() if seq in v},
        )
        for seq, row in by_seq["front"].items()
    ]


def audit(cfg: dict) -> dict:
    out = Path(cfg["output"])
    inventory = {}
    for clip, paths in discover(Path(cfg["raw"]), out / "cache").items():
        tables = {}
        stats = {}
        dest = out / "manifest" / clip
        for camera, path in paths.items():
            rows, report = scan(path, Path(cfg["telemetry"]) / f"{clip}-{camera}_sei.csv")
            save_json(dest / f"{camera}.json", rows)
            tables[camera], stats[camera] = rows, report
            print(
                clip, camera, len(rows), report["first_seq"], report["decoded_issues"], flush=True
            )
        synced = synchronize(tables)
        for camera, s in stats.items():
            s["first_offset_from_front"] = (
                s["first_seq"] - stats["front"]["first_seq"]
                if None not in (s["first_seq"], stats["front"]["first_seq"])
                else None
            )
            s["matched_front"] = sum(camera in r["cameras"] for r in synced)
        save_json(dest / "sync.json", synced)
        inventory[clip] = dict(cameras=stats, all_six=sum(len(r["cameras"]) == 6 for r in synced))
        save_json(out / "inventory.json", inventory)
    return inventory


def source(cfg: dict, camera: str) -> tuple[Path, list[dict]]:
    out = Path(cfg["output"])
    clip = cfg["clip"]
    info = json.loads((out / "inventory.json").read_text())[clip]["cameras"][camera]
    if info["pts_nonincreasing"]:
        raise ValueError("Non-increasing PTS")
    rows = json.loads((out / "manifest" / clip / f"{camera}.json").read_text())
    return Path(info["file"]), rows


def extract(path: Path, rows: list[dict]) -> Iterator[tuple[dict, np.ndarray]]:
    """Seek to a preceding keyframe, then verify every selected picture by PTS."""
    wanted = {r["pts"]: r for r in rows}
    if not wanted:
        return
    if len(wanted) != len(rows):
        raise ValueError("Repeated PTS")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 4
        container.seek(min(wanted), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts in wanted:
                yield wanted.pop(frame.pts), frame.to_ndarray(format="bgr24")
                if not wanted:
                    return
    raise ValueError(f"Missing requested PTS {list(wanted)[:5]}")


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


def check_frame(frame: dict, clip: str, camera: str, meta: dict, rows: list, sync: dict) -> int:
    """Join a native prediction to exactly one decoded frame, including legacy rows."""
    seq = frame["frame_seq_no"]
    joined = sync.get(seq)
    index = joined["cameras"].get(camera) if joined else None
    if type(seq) is not int or index is None or not 0 <= index < len(rows):
        raise ValueError("Missing synchronized frame")
    row = rows[index]
    expected = dict(
        clip=clip,
        camera=camera,
        pts=row["pts"],
        t=joined["t"],
        size=meta["size"],
        space="raw",
        local_t=row["t"],
    )
    if (
        row["frame_seq_no"] != seq
        or row["index"] != index
        or type(frame["pts"]) is not int
        or frame.get("index", index) != index
        or frame.get("pts_time_base", meta["time_base"]) != meta["time_base"]
        or any(frame.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("Frame identity, timing or pixel domain mismatch")
    return index
