"""Check native instance and exclusion masks."""

from collections import Counter

import numpy as np

from src.person3.segmentation import load_frames, valid_mask
from src.shared.io import binary


def check_masks(cfg: dict) -> dict:
    report = {}
    for name in cfg["inference"]["cameras"]:
        base, doc = load_frames(cfg, name)
        labels = Counter()
        tracks = Counter()
        for f in doc["frames"]:
            size = tuple(f["size"])
            valid = binary(base / f["valid"], size)
            masks = []
            for d in f["detections"]:
                labels[d["label"]] += 1
                if d["track"]:
                    if not d["track"].startswith(f"{cfg['clip']}/{name}/"):
                        raise ValueError("Track namespace")
                    tracks[d["track"]] += 1
                masks.append((d["class_id"], binary(base / d["mask"], size)))
            expected = valid_mask(valid.shape, masks, doc["parameters"]["margin_px"])
            if not np.array_equal(valid, expected):
                raise ValueError("Incorrect exclusion polarity or union")
        report[name] = dict(
            images=len(doc["frames"]),
            labels=dict(labels),
            detections=sum(labels.values()),
            assigned=sum(tracks.values()),
            track_ids=len(tracks),
        )
    return report
