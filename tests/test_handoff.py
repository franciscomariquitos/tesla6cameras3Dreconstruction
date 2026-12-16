import numpy as np
import pytest

from src.person2.reconstruction.handoff import Depth, View, initialize, reprojection, unproject
from src.shared.common import config
from src.shared.geometry.rig import Camera, Rig


def test_unproject_and_bundle(tmp_path):
    cfg = config("configs/oeiras.json", "configs/rtx3060.json")
    assert cfg["inference"]["device"] == "cuda:0"
    assert cfg["inference"]["tracker"] == "botsort.yaml"
    T = np.eye(4)
    T[0, 3] = 3
    view = View(
        "front",
        17,
        0.0,
        np.ones((2, 2, 3), np.uint8),
        np.array([[255, 0], [255, 255]], np.uint8),
        np.eye(3),
        T,
    )
    depth = Depth(view, np.array([[2, 2], [np.nan, 1.0]]), np.ones((2, 2)))
    surface = unproject(depth)
    np.testing.assert_allclose(surface.xyz, [[3, 0, 2], [4, 1, 1]])
    initialize(cfg, surface, tmp_path)
    assert (tmp_path / "static.spz").exists()
    with np.load(tmp_path / "static.npz") as bundle:
        assert set(bundle.files) == {"xyz", "rgb", "w", "sigma"}
    depth.weight = np.ones((1, 1))
    with pytest.raises(ValueError):
        unproject(depth)


def test_reprojection():
    cam = Camera(np.eye(3), np.zeros(5), (2, 2), False, np.eye(4))
    rig = Rig(np.array([1.0, 2.0]), np.tile(np.eye(4), (2, 1, 1)), {"front": cam})
    data = dict(
        obs_cam=[0],
        obs_time=[0],
        obs_pt=[0],
        pts=np.array([[1.0, 1.0, 2.0]]),
        uv=np.array([[0.5, 0.5]]),
        err=np.array([0.0]),
    )
    assert reprojection(rig, data, (2, 2))["median_px"] == 0
    data["err"][0] = 2.0
    with pytest.raises(AssertionError):
        reprojection(rig, data, (2, 2))
