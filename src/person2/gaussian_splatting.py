"""Front-camera Phase 1 preparation from the original V3 BA observations."""

import json
from pathlib import Path

import cv2
import numpy as np

from src.person2.reconstruction import reprojection
from src.shared.geometry import load_rig
from src.shared.io import save_image, save_json
from src.shared.recordings import extract, source


def gaussian_splits(count: int, evaluation: list[int], guard: list[int]) -> list[str]:
    held = set(evaluation)
    gap = set(guard)
    if not held or held & gap or not (held | gap) <= set(range(count)):
        raise ValueError("Invalid Gaussian dataset split")
    splits = ["eval" if i in held else "guard" if i in gap else "train" for i in range(count)]
    if "train" not in splits:
        raise ValueError("No training views")
    return splits


def rectified_masks(
    raw: np.ndarray, maps: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Accept an RGB sample only when its entire bilinear footprint is valid."""
    if raw.ndim != 2 or raw.dtype != np.uint8 or not np.isin(raw, (0, 255)).all():
        raise ValueError("Expected a binary raw exclusion mask")
    x, y = maps
    height, width = raw.shape
    inside = (x >= 0) & (y >= 0) & (x < width - 1) & (y < height - 1)
    iy, ix = np.nonzero(inside)
    u, v = np.floor(x[iy, ix]).astype(int), np.floor(y[iy, ix]).astype(int)
    valid = np.zeros(inside.shape, dtype=np.uint8)
    valid[iy, ix] = np.minimum.reduce([raw[v, u], raw[v, u + 1], raw[v + 1, u], raw[v + 1, u + 1]])
    return inside.astype(np.uint8) * 255, valid


def reprojection_panel(image, observed, predicted, seq: int, t: float, width: int) -> np.ndarray:
    """Compare distorted pixel observations and predictions on the original image."""
    h, w = image.shape[:2]
    size = (width, round(width * h / w))
    photo = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    matches = photo.copy()
    scale = np.array(size) / (w, h)
    for a, b in zip(observed, predicted, strict=True):
        qa, qb = (tuple(np.rint((p + 0.5) * scale - 0.5).astype(int)) for p in (a, b))
        cv2.circle(matches, qa, 3, (255, 215, 0), 1, cv2.LINE_AA)
        cv2.circle(matches, qb, 1, (0, 110, 255), -1, cv2.LINE_AA)
    for img, title in (
        (photo, f"Original front  |  SEI {seq}  |  {t:.4f} s"),
        (matches, "Cyan: BA observations  |  Orange: projected points"),
    ):
        cv2.rectangle(img, (0, 0), (size[0], 38), (19, 25, 30), -1)
        cv2.putText(
            img, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA
        )
    return np.hstack((photo, matches))


def plot_gaussian_alignment(
    dest: Path,
    pts: np.ndarray,
    poses: np.ndarray,
    frames: list[dict],
    times: np.ndarray,
    sei_distance: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz = poses[:, :3, 3]
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    fig, (map_ax, dist_ax) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    map_ax.scatter(pts[:, 0], pts[:, 1], s=3, c="#808995", alpha=0.55, label="BA seed points")
    map_ax.plot(xyz[:, 0], xyz[:, 1], c="#2482ad", linewidth=1)
    for split, color, marker in (
        ("train", "#2482ad", "o"),
        ("eval", "#d95724", "s"),
        ("guard", "#848484", "x"),
    ):
        mask = [f["split"] == split for f in frames]
        map_ax.scatter(xyz[mask, 0], xyz[mask, 1], s=20, color=color, marker=marker, label=split)
    forward = poses[::4, :2, 2]
    map_ax.quiver(*xyz[::4, :2].T, *forward.T, color="#183c51", scale_units="xy", scale=0.45)
    map_ax.set(
        xlabel="V3 world X (m)",
        ylabel="V3 world Y (m)",
        title="Front camera centres and sparse seed",
    )
    map_ax.set_aspect("equal", adjustable="datalim")
    map_ax.legend(fontsize=8)
    dist_ax.plot(times, distance, label="V3 front camera centres")
    dist_ax.plot(times, sei_distance, "--", label="Integrated front SEI speed")
    dist_ax.set(
        xlabel="Front clip time (s)",
        ylabel="Cumulative distance (m)",
        title="Metric scale consistency",
    )
    dist_ax.legend(fontsize=8)
    fig.savefig(dest / "alignment.png", dpi=150)
    plt.close(fig)


def prepare_gaussians(cfg: dict) -> None:
    """Prepare a bounded, front-only experiment using the exact V3 BA knots."""
    from collections import defaultdict
    from fractions import Fraction

    from plyfile import PlyData, PlyElement

    from src.person3.segmentation import MOVABLE, infer, load_frames
    from src.shared.io import binary

    if cfg.get("geometry_source") != "v3":
        raise ValueError("Phase 1 requires the matching V3 rig and sparse BA archive")
    opts = cfg["gaussians"]
    dest = Path(opts["output"])
    if not dest.resolve().is_relative_to(Path("results").resolve()):
        raise ValueError("Gaussian dataset output must be under results/")
    out = Path(cfg["output"])
    if dest.resolve() == out.resolve():
        raise ValueError("Use a separate output directory for the Gaussian experiment")
    rig = load_rig(cfg)
    if rig.ids is None:
        raise ValueError("The V3 rig must carry exact frame IDs")
    manifest = out / "manifest" / cfg["clip"]
    sync = json.loads((manifest / "sync.json").read_text())
    rig.verify(sync)
    front_index = {r["frame_seq_no"]: r["cameras"]["front"] for r in sync}
    video, rows = source(cfg, "front")
    selected = [rows[front_index[int(i)]] for i in rig.ids]
    meta = json.loads((out / "inventory.json").read_text())[cfg["clip"]]["cameras"]["front"]
    clock = Fraction(meta["time_base"])
    for row in selected:
        np.testing.assert_allclose(
            float((row["pts"] - rows[0]["pts"]) * clock), row["t"], atol=1e-8
        )
    with np.load(cfg["handoff"]["sparse"], allow_pickle=False) as archive:
        sparse = dict(archive)
    ba_size = tuple(cfg["handoff"]["sparse_size"])
    replay = reprojection(rig, sparse, ba_size)
    train_split = gaussian_splits(len(selected), opts["eval_knots"], opts["guard_knots"])
    dest.mkdir(parents=True, exist_ok=True)
    if "mask_root" in opts:
        mask_root = Path(opts["mask_root"])
    else:
        mask_root = dest / "mask_inference"
        infer(
            cfg,
            cameras=["front"],
            tracking=False,
            sequences=set(map(int, rig.ids)),
            destination=mask_root,
        )
    mask_dir, doc = load_frames(cfg, "front", mask_root)
    if doc["parameters"]["margin_px"] != cfg["inference"]["margin_px"]:
        raise ValueError("Phase 1 mask margin mismatch")
    masks = {r["frame_seq_no"]: r for r in doc["frames"]}
    if set(masks) != set(map(int, rig.ids)):
        raise ValueError("Expected masks for exactly the V3 rig knots")
    cam = rig.cameras["front"]
    poses = rig.poses @ cam.T_ego_cam
    width = opts["width"]
    size = (width, round(width * cam.size[1] / cam.size[0]))
    maps = cam.maps(size)
    K = cam.scaled(size).K
    ba_cam = cam.scaled(ba_size)
    front_id = list(rig.cameras).index("front")
    xyz = sparse["pts"]
    votes = defaultdict(list)
    frames = []
    raw_errors = []
    unconstrained_seed = set()
    for i, ((row, image), expected, T, split) in enumerate(
        zip(extract(video, selected), selected, poses, train_split, strict=True)
    ):
        seq = expected["frame_seq_no"]
        mask = masks[seq]
        if (
            row["pts"] != expected["pts"]
            or mask["pts"] != row["pts"]
            or mask["space"] != "raw"
            or mask["camera"] != "front"
            or mask["clip"] != cfg["clip"]
            or mask["t"] != row["t"]
            or tuple(mask["size"]) != cam.size
            or image.shape[1::-1] != cam.size
        ):
            raise ValueError(f"Image and mask association mismatch at SEI {seq}")
        raw = binary(mask_dir / mask["valid"], cam.size)
        valid, static = rectified_masks(raw, maps)
        rectified = cv2.remap(image, *maps, cv2.INTER_LINEAR)
        observed = (sparse["obs_cam"] == front_id) & (sparse["obs_time"] == i)
        ids = sparse["obs_pt"][observed]
        measured_rays = ba_cam.rays(sparse["uv"][observed])
        measured_raw = cam.project(measured_rays, raw=True)
        optical = (xyz[ids] - T[:3, 3]) @ T[:3, :3]
        predicted_raw = cam.project(optical, raw=True)
        raw_delta = np.linalg.norm(measured_raw - predicted_raw, axis=1)
        raw_errors.extend(raw_delta.tolist())
        if i in opts["reprojection_knots"]:
            save_image(
                dest / "diagnostics" / f"reprojection-{seq}.jpg",
                reprojection_panel(image, measured_raw, predicted_raw, seq, row["t"], width),
            )
            preview = rectified.copy()
            excluded = (valid != 0) & (static == 0)
            preview[excluded] = (
                preview[excluded].astype(float) * 0.45 + np.array([36, 64, 230]) * 0.55
            ).astype(np.uint8)
            save_image(dest / "diagnostics" / f"mask-{seq}.jpg", preview)
        if split == "train":
            px = np.rint(cam.scaled(size).project(measured_rays)).astype(int)
            x, y = px.T
            use = (
                (sparse["err"][observed] <= opts["color_max_reprojection_px"])
                & (x >= 0)
                & (x < size[0])
                & (y >= 0)
                & (y < size[1])
            )
            distance = np.linalg.norm(optical, axis=1)
            for point, u, v, range_m in zip(ids[use], x[use], y[use], distance[use], strict=True):
                if valid[v, u]:
                    unconstrained_seed.add(int(point))
                    if range_m <= opts["seed_max_range_m"]:
                        votes[int(point)].append((seq, rectified[v, u, ::-1].copy()))
        paths = {
            key: f"{folder}/{seq}.png"
            for key, folder in (("image", "images"), ("valid", "valid"), ("static", "static"))
        }
        for key, png in zip(paths, (rectified, valid, static), strict=True):
            save_image(dest / paths[key], png)
        frames.append(
            dict(
                camera="front",
                split=split,
                knot=i,
                seq=seq,
                t=row["t"],
                pts=row["pts"],
                K=K.tolist(),
                size=list(size),
                T_world_cam=T.tolist(),
                T_cam_world=np.linalg.inv(T).tolist(),
                valid_pixels=int(np.count_nonzero(valid)),
                static_pixels=int(np.count_nonzero(static)),
                observations=int(observed.sum()),
                **paths,
            )
        )

    point_ids = sorted(votes)
    if len(point_ids) < 2:
        raise ValueError("Insufficient supported V3 points in the training split")
    rgb = np.array(
        [np.rint(np.median([color for _, color in votes[p]], axis=0)) for p in point_ids],
        dtype=np.uint8,
    )
    pts = xyz[point_ids]
    np.savez_compressed(dest / "seed.npz", xyz=pts, rgb=rgb, ba_point_ids=point_ids)
    vertices = np.empty(
        len(pts),
        dtype=[
            ("x", "f8"),
            ("y", "f8"),
            ("z", "f8"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    for key, column in zip(vertices.dtype.names, (*pts.T, *rgb.T), strict=True):
        vertices[key] = column
    PlyData([PlyElement.describe(vertices, "vertex")]).write(dest / "pointcloud.ply")
    save_json(dest / "seed_sources.json", {str(p): [seq for seq, _ in votes[p]] for p in point_ids})
    clip_rows = [r for r in rows if rig.times[0] <= r["t"] <= rig.times[-1]]
    times = np.array([r["t"] for r in clip_rows])
    speed = np.array([r["vehicle_speed_mps"] for r in clip_rows], dtype=float)
    if not np.isfinite(speed).all() or np.any(speed < 0):
        raise ValueError("Invalid front SEI speed in V3 interval")
    sei = np.r_[0, np.cumsum((speed[:-1] + speed[1:]) / 2 * np.diff(times))]
    path_m = float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())
    if abs(path_m / sei[-1] - 1) > 0.10:
        raise ValueError("V3 camera travel and front SEI disagree by more than 10%")
    plot_gaussian_alignment(dest, pts, poses, frames, rig.times, np.interp(rig.times, times, sei))
    shared = dict(
        schema_version=1,
        clip=cfg["clip"],
        seed="seed.npz",
        units="m",
        pixel_domain="rectified_opencv",
        pts_time_base=meta["time_base"],
        raw_front=dict(
            K=cam.K.tolist(),
            distortion=cam.dist.tolist(),
            model="opencv_fisheye" if cam.fisheye else "opencv_pinhole",
            size=list(cam.size),
        ),
        excluded_class_ids=sorted(MOVABLE),
        margin_raw_px=cfg["inference"]["margin_px"],
        source_geometry=dict(
            rig=cfg["rig"], calibration=cfg["calibration"], sparse=cfg["handoff"]["sparse"]
        ),
    )
    save_json(dest / "dataset.json", dict(**shared, frames=frames))
    for split in ("train", "eval", "guard"):
        save_json(
            dest / f"{split}.json",
            dict(**shared, frames=[f for f in frames if f["split"] == split]),
        )
    report = dict(
        ba_replay=replay,
        seed_points=len(pts),
        before_range_gate=len(unconstrained_seed),
        seed_max_range_m=opts["seed_max_range_m"],
        dropped_by_range=len(unconstrained_seed) - len(pts),
        seed_bounds_xyz_m=[pts.min(axis=0).tolist(), pts.max(axis=0).tolist()],
        verified_sync_knots=len(selected),
        cameras={
            name: dict(
                model="opencv_fisheye" if c.fisheye else "opencv_pinhole",
                native_size=list(c.size),
                K_native=c.K.tolist(),
                distortion=c.dist.tolist(),
                T_ego_cam=c.T_ego_cam.tolist(),
                observations=int(np.count_nonzero(sparse["obs_cam"] == j)),
                median_reprojection_px=float(np.median(sparse["err"][sparse["obs_cam"] == j])),
            )
            for j, (name, c) in enumerate(rig.cameras.items())
        },
        front_path_m=path_m,
        sei_distance_m=float(sei[-1]),
        front_raw_median_px=float(np.median(raw_errors)),
        front_raw_p90_px=float(np.percentile(raw_errors, 90)),
        split_counts={name: train_split.count(name) for name in ("train", "eval", "guard")},
        train_exclusion_fraction=float(
            1
            - sum(f["static_pixels"] for f in frames if f["split"] == "train")
            / sum(f["valid_pixels"] for f in frames if f["split"] == "train")
        ),
    )
    save_json(dest / "audit.json", report)
    print(report)
