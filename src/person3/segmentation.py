"""Small, offline Ultralytics YOLO-seg and per-camera BoT-SORT runs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from src.person3.tracking import _fingerprint, track_ids, tracked_predictions
from src.shared.io import save_image, save_json
from src.shared.recordings import check_frame, extract, source

MOVABLE = {0, 1, 2, 3, 5, 7}


def contact(mask: np.ndarray) -> list[int] | None:
    """Bottom support candidate, using a low row with multiple foreground pixels."""
    y = np.flatnonzero(np.count_nonzero(mask, axis=1) >= 3)
    if not len(y) or y[-1] >= len(mask) - 2:
        return None
    row = int(y[-1])
    # Centre the support span across both wheels instead of switching between tyres.
    band = max(2, round((row - y[0]) * 0.10))
    xs = np.flatnonzero(mask[max(0, row - band) : row + 1].any(axis=0))
    return [int((xs[0] + xs[-1]) // 2), row]


def valid_mask(
    shape: tuple[int, int], detections: list[tuple[int, np.ndarray]], margin: int
) -> np.ndarray:
    """Return raw static validity. Landmark classes remain valid."""
    valid = np.full(shape, 255, np.uint8)
    for category, mask in detections:
        if mask.shape != shape:
            raise ValueError("Mask resolution mismatch")
        if category in MOVABLE:
            valid[mask != 0] = 0
    if margin:
        valid = cv2.erode(
            valid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1,) * 2)
        )
    return valid


def _masks(result) -> np.ndarray:
    if result.masks is None:
        if len(result.boxes):
            raise ValueError("Use segmentation weights")
        return np.empty((0, *result.orig_shape), dtype=np.uint8)
    masks = result.masks.data.detach().cpu().numpy().astype(np.uint8)
    if masks.shape != (len(result.boxes), *result.orig_shape):
        raise ValueError("Expected retina masks")
    return masks


def serialize(
    raw, tracked, image: np.ndarray, row: dict, camera: str, clip: str, dest: Path, margin: int
) -> dict:
    """Match tracker-selected masks to *all* detections, including unconfirmed ones."""
    ids = track_ids(tracked, camera, clip, _masks) if tracked is not None else {}
    masks = _masks(raw)
    seq = row["frame_seq_no"]
    det = []
    preview = cv2.resize(
        image, (960, round(960 * image.shape[0] / image.shape[1])), interpolation=cv2.INTER_AREA
    )
    for i, (mask, cls, score, box) in enumerate(
        zip(
            masks,
            raw.boxes.cls.tolist(),
            raw.boxes.conf.tolist(),
            raw.boxes.xyxy.tolist(),
            strict=True,
        )
    ):
        category = int(cls)
        name = raw.names[category]
        path = f"instances/{seq}_{i}.png"
        save_image(dest / path, 255 * mask)
        track = ids.get(_fingerprint(mask))
        uv = contact(mask) if category in MOVABLE else None
        det.append(
            dict(
                class_id=category,
                label=name,
                confidence=score,
                xyxy=box,
                mask=path,
                track=track,
                contact_px=uv,
            )
        )
        ratio = 960 / image.shape[1]
        x, y, u, v = np.rint(np.array(box) * ratio).astype(int)
        color = (80, 230, 230) if category in MOVABLE else (100, 240, 90)
        cv2.rectangle(preview, (x, y), (u, v), color, 2)
        text = f"{name} {score:.2f} " + (f"#{track.split('/')[-1]}" if track else "")
        cv2.putText(
            preview,
            text,
            (x, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        if uv:
            cv2.circle(
                preview, tuple(np.rint(np.array(uv) * ratio).astype(int)), 4, (60, 70, 255), -1
            )
    valid = valid_mask(
        image.shape[:2], [(d["class_id"], m) for d, m in zip(det, masks, strict=True)], margin
    )
    valid_path = f"valid/{seq}.png"
    save_image(dest / valid_path, valid)
    save_image(dest / f"preview/{seq}.jpg", preview)
    return dict(
        clip=clip,
        camera=camera,
        t=row["master_t"],
        local_t=row["t"],
        pts=row["pts"],
        frame_seq_no=seq,
        size=list(image.shape[1::-1]),
        space="raw",
        valid=valid_path,
        detections=det,
    )


def infer(
    cfg: dict,
    limit: int | None = None,
    cameras: list[str] | None = None,
    *,
    tracking: bool = True,
    sequences: set[int] | None = None,
    destination: Path | None = None,
) -> None:
    out = Path(cfg["output"])
    opts = cfg["inference"]
    weights = Path(opts["weights"])
    if not weights.is_file():
        raise FileNotFoundError(weights)
    os.environ.update(
        YOLO_CONFIG_DIR=str((out / "yolo").resolve()),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        MPLCONFIGDIR=str((out / "mpl").resolve()),
    )
    import torch
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    torch.set_num_threads(opts["threads"])
    cv2.setNumThreads(2)
    sync = json.loads((out / "manifest" / cfg["clip"] / "sync.json").read_text())
    for camera in cameras or opts["cameras"]:
        dest = (
            (destination or out / ("inference" if tracking else "segmentation"))
            / cfg["clip"]
            / camera
        )
        video, rows = source(cfg, camera)
        selected = [
            {**rows[r["cameras"][camera]], "master_t": r["t"]}
            for r in sync
            if camera in r["cameras"] and opts["interval"][0] <= r["t"] <= opts["interval"][1]
        ]
        stride = opts.get("camera_strides", {}).get(camera, opts["stride"])
        if sequences is None:
            selected = selected[::stride][: limit or opts["limit"]]
        else:
            selected = [r for r in selected if r["frame_seq_no"] in sequences]
            if {r["frame_seq_no"] for r in selected} != sequences:
                raise ValueError(f"{camera} is missing one or more requested SEI IDs")
        if not selected:
            raise ValueError(f"No {camera} frames in interval")
        model = YOLO(str(weights))
        if model.task != "segment":
            raise ValueError("Expected YOLO segmentation model")
        prediction_options = dict(
            device=opts["device"],
            imgsz=opts["imgsz"],
            verbose=False,
            save=False,
            retina_masks=True,
            conf=opts["confidence"],
            classes=opts["classes"],
        )
        images = extract(video, selected)
        if tracking:
            predictions = tracked_predictions(model, images, opts["tracker"], prediction_options)
        else:
            predictions = (
                (row, image, model.predict(image, **prediction_options)[0], None)
                for row, image in images
            )
        meta = json.loads((out / "inventory.json").read_text())[cfg["clip"]]["cameras"][camera]
        frames = []
        for row, image, raw, tracked in predictions:
            record = serialize(
                raw, tracked, image, row, camera, cfg["clip"], dest, opts["margin_px"]
            )
            record.update(index=row["index"], pts_time_base=meta["time_base"])
            frames.append(record)
            print(
                camera, record["frame_seq_no"], len(record["detections"]), "detections", flush=True
            )
        save_json(
            dest / "frames.json",
            dict(
                parameters={**opts, "tracker": opts["tracker"] if tracking else None}, frames=frames
            ),
        )


def export_masks(
    cfg: dict, cameras: list[str] | None = None, *, segmentation_only: bool = False
) -> None:
    """Deliver existing binary masks with their exact identity and native pixel grid."""
    from hashlib import sha256
    from tempfile import NamedTemporaryFile, TemporaryDirectory

    from src.shared.io import binary

    out = Path(cfg["output"])
    clip = cfg["clip"]
    images = (
        out / "segmentation"
        if segmentation_only
        else Path(cfg.get("detections", out / "inference"))
    ) / clip
    dest = out / "person1_masks"
    sync = {
        row["frame_seq_no"]: row
        for row in json.loads((out / "manifest" / clip / "sync.json").read_text())
    }
    inventory = json.loads((out / "inventory.json").read_text())[clip]["cameras"]
    records = []
    for name in dict.fromkeys(cameras or cfg["inference"]["cameras"]):
        _, frames = source(cfg, name)
        meta = inventory[name]
        base = images / name
        manifest = json.loads((base / "frames.json").read_text())
        seen = set()
        for row in manifest["frames"]:
            seq = row["frame_seq_no"]
            joined = sync.get(seq)
            index = joined["cameras"].get(name) if joined is not None else None
            if (
                seq in seen
                or index is None
                or row.get("index", index) != index
                or row.get("pts_time_base", meta["time_base"]) != meta["time_base"]
                or row["clip"] != clip
                or row["camera"] != name
                or row["space"] != "raw"
                or row["size"] != meta["size"]
                or row["t"] != joined["t"]
                or row["pts"] != frames[index]["pts"]
            ):
                raise ValueError(f"Unmatched raw exclusion mask for {name} at SEI {seq}")
            seen.add(seq)
            mask = base / row["valid"]
            if not mask.resolve().is_relative_to(base.resolve()) or mask.suffix != ".png":
                raise ValueError("Unsafe mask path")
            binary(mask, tuple(meta["size"]))
            content = mask.read_bytes()
            digest = sha256(content).hexdigest()
            relative = Path("masks") / name / f"{seq}-{digest}.png"
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.read_bytes() != content:
                with NamedTemporaryFile(dir=target.parent, delete=False) as file:
                    file.write(content)
                Path(file.name).replace(target)
            records.append(
                dict(
                    clip=clip,
                    camera=name,
                    frame_seq_no=seq,
                    index=index,
                    pts=row["pts"],
                    pts_time_base=meta["time_base"],
                    front_time_s=row["t"],
                    image_size=meta["size"],
                    pixel_domain="raw_distorted",
                    mask=relative.as_posix(),
                    excluded_class_ids=sorted(MOVABLE),
                    margin_px=manifest["parameters"]["margin_px"],
                )
            )
    if not records:
        raise ValueError("No matching exclusion masks to export")
    with TemporaryDirectory(dir=dest) as folder:
        temporary_manifest = Path(folder) / "manifest.json"
        save_json(temporary_manifest, dict(schema_version=1, keep=255, exclude=0, frames=records))
        temporary_manifest.replace(dest / "manifest.json")
    print(f"Exported {len(records)} masks to {dest}")


def load_frames(cfg: dict, camera: str, root: Path | None = None) -> tuple[Path, dict]:
    """Read one portable detection/track stream against the shared recording manifest."""
    out = Path(cfg["output"])
    clip = cfg["clip"]
    base = (
        (root if root is not None else Path(cfg.get("detections", out / "inference")))
        / clip
        / camera
    )
    doc = json.loads((base / "frames.json").read_text())
    meta = json.loads((out / "inventory.json").read_text())[clip]["cameras"][camera]
    _, rows = source(cfg, camera)
    sync = {
        r["frame_seq_no"]: r
        for r in json.loads((out / "manifest" / clip / "sync.json").read_text())
    }
    if not doc["frames"] or not doc["parameters"]["weights"]:
        raise ValueError("Missing predictions or detector provenance")
    previous = -1
    for frame in doc["frames"]:
        index = check_frame(frame, clip, camera, meta, rows, sync)
        frame.update(index=index, pts_time_base=meta["time_base"])
        if index <= previous:
            raise ValueError("Duplicate or unordered frame")
        previous = index
        paths = [frame["valid"]]
        for d in frame["detections"]:
            x, y, u, v = d["xyxy"]
            w, h = meta["size"]
            if not (
                0 <= x < u <= w
                and 0 <= y < v <= h
                and 0 <= d["confidence"] <= 1
                and d["label"]
                and type(d["class_id"]) is int
            ):
                raise ValueError("Invalid detection")
            if d["track"] is not None:
                prefix = f"{clip}/{camera}/"
                if not (
                    doc["parameters"].get("tracker")
                    and d["track"].startswith(prefix)
                    and d["track"][len(prefix) :].isdigit()
                ):
                    raise ValueError("Track namespace or provenance")
            paths.append(d["mask"])
        for name in paths:
            path = base / name
            if (
                Path(name).is_absolute()
                or not path.resolve().is_relative_to(base.resolve())
                or path.suffix != ".png"
                or not path.is_file()
            ):
                raise ValueError(f"Missing or unsafe mask {name}")
    return base, doc
