"""Small end-to-end export from a synthetic standardized manifest."""

import json
import runpy
from pathlib import Path

import av
import numpy as np
import pytest

from scripts.person1_bundle import example_cameras
from src.person2.export import build
from src.shared import geometry
from src.shared.io import save_json

REF = "references/diy-tesla-fsd-reality-view"


@pytest.mark.parametrize("definitive", [False, True])
def test_scene(tmp_path, monkeypatch, definitive):
    cfg = dict(
        clip="fixture",
        output=str(tmp_path),
        photo_width=64,
        photo_stride=1,
        rig=str(tmp_path / "poses.npz"),
        calibration=str(tmp_path),
        title="Synthetic",
        cloud=str(tmp_path / "rgb.ply"),
        sigma_m=0.05,
        provenance="synthetic",
        faceninja=REF,
    )
    path = tmp_path / "video.mp4"
    with av.open(str(path), "w") as c:
        stream = c.add_stream("mpeg4", rate=10)
        stream.width, stream.height = 64, 48
        for i in range(3):
            f = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), 40 + i * 80, np.uint8), format="bgr24"
            )
            c.mux(stream.encode(f))
        c.mux(stream.encode())
    with av.open(str(path)) as c:
        time_base = c.streams.video[0].time_base
        rows = [
            dict(pts=f.pts, index=i, t=float(f.time), frame_seq_no=i + 10, vehicle_speed_mps=1.0)
            for i, f in enumerate(c.decode(video=0))
        ]
    dest = tmp_path / "manifest/fixture"
    save_json(
        tmp_path / "inventory.json",
        {
            "fixture": {
                "cameras": {
                    "front": {
                        "file": str(path),
                        "pts_nonincreasing": 0,
                        "time_base": str(time_base),
                        "size": [64, 48],
                    }
                }
            }
        },
    )
    save_json(dest / "front.json", rows)
    save_json(dest / "sync.json", [{**r, "cameras": {"front": r["index"]}} for r in rows])
    T = np.tile(np.eye(4), (2, 1, 1))
    T[1, 0, 3] = 0.2
    np.savez(cfg["rig"], times=[0, 0.2], T_world_ego=T, T_ego_cam=[np.eye(4)], cameras=["front"])
    np.savez(tmp_path / "front.npz", K=np.eye(3), image_size=[64, 48], dist=np.zeros(5))
    Path(cfg["cloud"]).write_text("""ply
format ascii 1.0
element vertex 2
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
-1 0 0 255 0 0
1 0 0 0 255 0
""")
    if definitive:
        monkeypatch.setattr(geometry, "PERSON1_INPUT", tmp_path)
        cfg.update(
            geometry_source="person1",
            provenance="Person 1 · definitive input",
            cloud=str(tmp_path / "pointcloud.ply"),
        )
        (tmp_path / "rgb.ply").rename(cfg["cloud"])
        (tmp_path / "README.md").write_text("Synthetic input")
        camera_data = example_cameras()
        camera_data.update(
            clip="fixture",
            K=[np.eye(3)],
            image_size=[[64, 48]],
            T_world_ego=T,
            T_ego_cam=[np.eye(4)],
            times=[0.0, 0.2],
            frame_seq_no=[10, 12],
            frame_pts=[[rows[0]["pts"]], [rows[2]["pts"]]],
            pts_time_base=[[time_base.numerator, time_base.denominator]],
        )
        camera_data["frame_pts"][1][0] += 1
        np.savez(tmp_path / "cameras.npz", **camera_data)
        with pytest.raises(ValueError, match="PTS mismatch"):
            build(cfg)
        camera_data["frame_pts"][1][0] -= 1
        np.savez(tmp_path / "cameras.npz", **camera_data)
    build(cfg)
    scene = tmp_path / "web/scene"
    tl = json.loads((scene / "timeline.json").read_text())
    assert tl["frames"][1]["T_we"][3] == 0.1
    assert (scene / tl["frames"][1]["front"]).exists()
    assert (scene / tl["frames"][1]["rectified"]).exists()
    np.testing.assert_array_equal(tl["front_camera"]["K"], np.eye(3))
    assert (scene.parent / "index.html").exists()
    assert (scene.parent / "addons/math/ColorSpaces.js").exists()
    decode = runpy.run_path(REF + "/tools/export_web3d.py")["decode_spz"]
    xyz, rgb, _, _ = decode((scene / tl["static"]).read_bytes())
    np.testing.assert_allclose(xyz[:, 0], [-1, 1])
    np.testing.assert_allclose(rgb, [[255, 0, 0], [0, 255, 0]], atol=1)
    from src.person2.evaluation import check_scene

    assert check_scene(cfg)["images_checked"] == 6


def test_reject_interpolated_binary_mask(tmp_path):
    import pytest

    from src.shared.io import binary, save_image

    path = tmp_path / "test.png"
    save_image(path, np.array([[0, 255, 1]], np.uint8))
    with pytest.raises(ValueError):
        binary(path, (3, 1))
