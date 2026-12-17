import json

import numpy as np
import pytest

from src.person3.segmentation import export_masks
from src.shared.io import save_image, save_json


def test_deliver_existing_exclusion_mask(tmp_path):
    cfg = dict(output=str(tmp_path), clip="fixture", inference={"cameras": ["front"]})
    manifest = tmp_path / "manifest/fixture"
    source = {"pts": 17, "t": 0.25, "index": 1, "frame_seq_no": 42}
    save_json(manifest / "front.json", [{}, source])
    save_json(manifest / "sync.json", [{"frame_seq_no": 42, "t": 0.25, "cameras": {"front": 1}}])
    meta = dict(size=[3, 2], file="fixture.mp4", time_base="1/1000", pts_nonincreasing=0)
    save_json(tmp_path / "inventory.json", {"fixture": {"cameras": {"front": meta}}})
    base = tmp_path / "inference/fixture/front"
    mask = base / "valid/42.png"
    save_image(mask, np.array([[255, 0, 255], [255, 255, 255]], np.uint8))
    record = dict(
        clip="fixture",
        camera="front",
        pts=17,
        t=0.25,
        size=[3, 2],
        frame_seq_no=42,
        space="raw",
        valid="valid/42.png",
    )
    doc = dict(parameters={"margin_px": 0}, frames=[record])
    save_json(base / "frames.json", doc)
    export_masks(cfg)
    dest = tmp_path / "person1_masks"
    manifest_file = dest / "manifest.json"
    before = manifest_file.read_bytes()
    delivery = json.loads(before)
    assert delivery["keep"] == 255 and delivery["exclude"] == 0
    (row,) = delivery["frames"]
    assert row["frame_seq_no"] == 42 and row["pts"] == 17 and row["pts_time_base"] == "1/1000"
    assert row["pixel_domain"] == "raw_distorted" and row["image_size"] == [3, 2]
    assert 11 not in row["excluded_class_ids"]
    assert (dest / row["mask"]).read_bytes() == mask.read_bytes()
    record["pts"] = 18
    save_json(base / "frames.json", doc)
    with pytest.raises(ValueError, match="Unmatched raw exclusion mask"):
        export_masks(cfg)
    assert manifest_file.read_bytes() == before
