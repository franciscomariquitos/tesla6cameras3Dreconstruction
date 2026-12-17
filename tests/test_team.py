"""Synthetic handoffs with no Tesla frames or inference dependencies."""

import struct

import numpy as np
import pytest

from src.person2.export import display_tracks
from src.person3.evaluation import check_masks
from src.person3.localization import load_objects
from src.person3.model_library import catalog
from src.person3.segmentation import load_frames
from src.shared.io import save_image, save_json

SYNC = [dict(t=0.25, frame_seq_no=42, cameras={"front": 0})]
WORLD = dict(
    geometry="synthetic",
    clip="demo",
    version="fixture",
    units="m",
    axes="world_z_up",
    clock="front_seconds",
)


def test_predictions(tmp_path):
    cfg = dict(
        output=str(tmp_path),
        clip="demo",
        inference=dict(cameras=["front"]),
        detections=str(tmp_path / "delivery"),
    )
    manifest = tmp_path / "manifest/demo"
    save_json(manifest / "sync.json", SYNC)
    save_json(manifest / "front.json", [dict(index=0, pts=100, t=0.0, frame_seq_no=42)])
    meta = dict(size=[3, 2], file="unused", time_base="1/100", pts_nonincreasing=0)
    save_json(tmp_path / "inventory.json", dict(demo=dict(cameras=dict(front=meta))))
    base = tmp_path / "delivery/demo/front"
    d = dict(
        label="car",
        class_id=2,
        confidence=0.8,
        mask="instance.png",
        track="demo/front/7",
        xyxy=[0, 0, 2, 1],
    )
    frame = dict(
        clip="demo",
        camera="front",
        index=0,
        pts=100,
        pts_time_base="1/100",
        frame_seq_no=42,
        t=0.25,
        local_t=0.0,
        size=[3, 2],
        space="raw",
        valid="keep.png",
        detections=[d],
    )
    doc = dict(parameters=dict(weights="fixture", tracker="fixture", margin_px=0), frames=[frame])
    path = base / "frames.json"
    save_json(path, doc)
    mask = np.array([[255, 255, 0], [0, 0, 0]], np.uint8)
    save_image(base / "instance.png", mask)
    with pytest.raises(ValueError, match="Missing"):
        load_frames(cfg, "front")
    save_image(base / "keep.png", mask)
    with pytest.raises(ValueError, match="polarity"):
        check_masks(cfg)
    save_image(base / "keep.png", 255 - mask)
    assert check_masks(cfg)["front"]["assigned"] == 1
    for field, bad in dict(
        index=1,
        pts=99,
        pts_time_base="1/50",
        camera="back",
        frame_seq_no=41,
        t=0.26,
        size=[2, 3],
        space="rectified",
    ).items():
        save_json(path, dict(doc, frames=[{**frame, field: bad}]))
        with pytest.raises(ValueError):
            load_frames(cfg, "front")
    d["track"] = "demo/back/7"
    save_json(path, doc)
    with pytest.raises(ValueError, match="namespace"):
        load_frames(cfg, "front")


def test_objects(tmp_path):
    path = tmp_path / "tracks.json"
    sample = dict(t=0.25, camera="front", seq=42, xyz=[1, 2, 0], status="estimated")
    tr = dict(
        id="demo/object1",
        label="car",
        source="synthetic",
        motion="unknown",
        dimensions_m=[4, 2, 1.5],
        yaw_rad=1.2,
        anchor="ground_center",
        samples=[sample],
    )
    doc = dict(schema_version=1, world=WORLD, tracks=[tr])
    save_json(path, doc)
    assert display_tracks(load_objects(path, WORLD, SYNC), [0.25], 0.5)[0]["yaw_rad"] == 1.2
    for key in WORLD:
        with pytest.raises(ValueError, match="world"):
            load_objects(path, {**WORLD, key: "other"}, SYNC)
    sample.update(t=0.26)
    save_json(path, doc)
    with pytest.raises(ValueError, match="time"):
        load_objects(path, WORLD, SYNC)
    sample.update(t=0.25, status="unavailable", xyz=None)
    save_json(path, doc)
    assert not display_tracks(load_objects(path, WORLD, SYNC), [0.25], 0.5)
    del doc["world"]
    save_json(path, doc)
    with pytest.raises(ValueError, match="Unversioned"):
        load_objects(path, WORLD, SYNC)


def test_catalog(tmp_path):
    path = tmp_path / "catalog.json"
    model = dict(
        id="test",
        label="car",
        version="v1",
        path="models/test.glb",
        dimensions_m=[4, 2, 1.5],
        units="m",
        up="+Y",
        forward="+Z",
        anchor="ground_center",
        author="fixture",
        source="fixture",
        license="fixture",
    )
    # JSON-only container for path/schema checks, no mesh.
    (tmp_path / "models").mkdir()
    file = tmp_path / model["path"]
    file.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 24, 4, b"JSON") + b"{}  ")
    save_json(path, dict(schema_version=1, models=[model]))
    assert catalog(path)["test"] == model
    (tmp_path / "escape.glb").write_bytes(file.read_bytes())
    (tmp_path / "models/link.glb").symlink_to(tmp_path / "escape.glb")
    for field, bad in [
        ("units", "cm"),
        ("dimensions_m", [1, 0, 1]),
        ("forward", "+Y"),
        ("license", ""),
        ("path", "../escape.glb"),
        ("path", "models/link.glb"),
        ("path", "models/no.glb"),
    ]:
        save_json(path, dict(schema_version=1, models=[{**model, field: bad}]))
        with pytest.raises(ValueError):
            catalog(path)
