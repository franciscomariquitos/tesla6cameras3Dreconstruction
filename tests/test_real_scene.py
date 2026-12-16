"""Optional cross-artifact checks when the private demo is present locally."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.person2.validation import check_scene
from src.shared.common import config


def test_oeiras_alignment():
    cfg = config("configs/oeiras.json")
    out = Path(cfg["output"])
    if not (out / "web/scene/timeline.json").exists():
        pytest.skip("Run the private demo first")
    inventory = json.loads((out / "inventory.json").read_text())
    assert len(inventory) >= 2
    for clip, info in inventory.items():
        cams = info["cameras"]
        assert cams["back"]["first_offset_from_front"] == 9
        assert all(not c["csv_conflicts"] for c in cams.values())
        manifest = out / "manifest" / clip
        streams = {k: json.loads((manifest / (k + ".json")).read_text()) for k in cams}
        for row in json.loads((manifest / "sync.json").read_text()):
            assert all(
                streams[k][i]["frame_seq_no"] == row["frame_seq_no"]
                for k, i in row["cameras"].items()
            )
    stats = check_scene(cfg)
    assert stats["front_frames"] == 169
    assert stats["max_interval_s"] < 0.11
    assert 49 < stats["pose_path_m"] < 50
    if (out / "handoff/views.json").exists():
        index = json.loads((out / "handoff/views.json").read_text())
        for view in index["views"]:
            assert (out / "handoff" / view["valid"]).exists()
            T = np.array(view["T_world_cam"])
            np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-8)
