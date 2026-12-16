"""Small, offline Ultralytics YOLO-seg and per-camera BoT-SORT runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from src.shared.common import save_image, save_json
from src.shared.ingest.tesla import extract, source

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


def track_key(clip: str, camera: str, number: int) -> str:
    return f"{clip}/{camera}/{number}"


def _fingerprint(mask: np.ndarray) -> bytes:
    return hashlib.blake2b(mask, digest_size=16).digest()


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
    ids = {}
    if tracked.boxes.id is not None:
        for mask, number in zip(_masks(tracked), tracked.boxes.id.tolist(), strict=True):
            signature = _fingerprint(mask)
            ids[signature] = track_key(clip, camera, int(number)) if signature not in ids else None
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


def infer(cfg: dict, limit: int | None = None, cameras: list[str] | None = None) -> None:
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
        dest = out / "inference" / cfg["clip"] / camera
        video, rows = source(cfg, camera)
        selected = [
            {**rows[r["cameras"][camera]], "master_t": r["t"]}
            for r in sync
            if camera in r["cameras"] and opts["interval"][0] <= r["t"] <= opts["interval"][1]
        ]
        stride = opts.get("camera_strides", {}).get(camera, opts["stride"])
        selected = selected[::stride][: limit or opts["limit"]]
        if not selected:
            raise ValueError(f"No {camera} frames in interval")
        model = YOLO(str(weights))
        if model.task != "segment":
            raise ValueError("Expected YOLO segmentation model")
        # Save pre-tracker results, since BoT-SORT can suppress new instances.
        original = []
        model.add_callback(
            "on_predict_postprocess_end", lambda predictor: original.append(predictor.results[0])
        )
        frames = []
        for row, image in extract(video, selected):
            original.clear()
            result = model.track(
                image,
                persist=True,
                tracker=opts["tracker"],
                device=opts["device"],
                imgsz=opts["imgsz"],
                verbose=False,
                save=False,
                retina_masks=True,
                conf=opts["confidence"],
                classes=opts["classes"],
            )[0]
            record = serialize(
                original[0], result, image, row, camera, cfg["clip"], dest, opts["margin_px"]
            )
            frames.append(record)
            print(
                camera, record["frame_seq_no"], len(record["detections"]), "detections", flush=True
            )
        save_json(dest / "frames.json", dict(parameters=opts, frames=frames))
