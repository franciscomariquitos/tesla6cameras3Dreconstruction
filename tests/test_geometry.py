import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.geometry.rig import OPTICAL_TO_FLU, WORLD_TO_THREE, Camera, Rig, transform
from src.shared.geometry.trajectory import gps_enu, integrate


def test_straight_stationary_and_invalid():
    poses = integrate([0, 0.1, 0.4], [2, np.nan, 2], [90] * 3)
    assert poses["east_m"][-1] == pytest.approx(0.8)
    assert poses["interpolated"].tolist() == [False, True, False]
    stopped = integrate([0, 0.1, 0.2], [0] * 3, [359, 0, 1])
    assert stopped["distance_m"][-1] == 0
    np.testing.assert_allclose(np.diff(stopped["yaw_rad"]), -np.pi / 180)
    for t in [[0, 0], [0, 2]]:
        with pytest.raises(ValueError):
            integrate(t, [1, 1], [0, 0])
    with pytest.raises(ValueError):
        integrate([0, 0.1], [-1, 0], [20, 20])


def test_circle():
    t = np.linspace(0, 2 * np.pi, 1001)
    poses = integrate(t, np.full(len(t), 2), (90 - np.degrees(t)) % 360)
    np.testing.assert_allclose(poses["east_m"], 2 * np.sin(t), atol=2e-5)
    np.testing.assert_allclose(poses["north_m"], 2 - 2 * np.cos(t), atol=2e-5)
    assert poses["distance_m"][-1] == pytest.approx(4 * np.pi)
    gps = gps_enu(np.array([0, 0, 100]), np.array([1, 1.001, 2]))
    assert gps[1, 0] == pytest.approx(111.3195, abs=0.001)
    assert np.isnan(gps[2]).all()


@pytest.mark.parametrize("fish", [False, True])
def test_projection_and_mask(fish):
    K = np.array([[80.0, 0, 50], [0, 82, 40], [0, 0, 1]])
    d = np.array([0.01, -0.02, 0.001, 0.005])
    cam = Camera(K, d, (100, 80), fish, np.eye(4))
    xyz = np.array([[0.1, 0.2, 1.0], [-0.3, 0.1, 1.0]])
    for raw in [True, False]:
        np.testing.assert_allclose(cam.rays(cam.project(xyz, raw), raw), xyz, atol=1e-6)
    mask = np.eye(80, 100, dtype=np.uint8) * 255
    assert set(np.unique(cam.rectify(mask, mask=True))) == {0, 255}
    np.testing.assert_allclose(cam.scaled((50, 40)).project(xyz), cam.project(xyz) / 2)


def test_basis_and_pose():
    np.testing.assert_array_equal(WORLD_TO_THREE @ np.array([3, 5, 7]), [3, 7, -5])
    assert np.linalg.det(WORLD_TO_THREE) == 1
    ext = transform(OPTICAL_TO_FLU, [0.4, 0, 0])
    poses = transform(
        Rotation.from_euler("z", [0, np.pi / 2]).as_matrix(), [[0, 0, 1.5], [1, 2, 1.5]]
    )
    rig = Rig(np.array([1, 2]), poses, {})
    T = rig.at([2])[0] @ ext
    np.testing.assert_allclose(T @ [1, 2, 3, 1], [2, 5.4, -0.5, 1])
    np.testing.assert_allclose(T @ np.linalg.inv(T), np.eye(4), atol=1e-12)
    np.testing.assert_allclose(rig.at([1.5])[0, :3, 0], [0.5**0.5, 0.5**0.5, 0])
    with pytest.raises(ValueError):
        rig.at([3])


def test_real_v3_adapter():
    from pathlib import Path

    from src.shared.common import config
    from src.shared.geometry.rig import calibration, load_rig, provisional

    cfg = config("configs/oeiras.json")
    if not Path(cfg["rig"]).exists():
        pytest.skip("Private V3 input absent")
    rig = load_rig(cfg)
    ext = provisional(Path(cfg["extrinsics"]))
    np.testing.assert_array_equal(ext["front"][:3, :3], OPTICAL_TO_FLU)
    mat = calibration(Path("data/calibration/K_front.mat"), "front", ext["front"])
    np.testing.assert_allclose(mat.K, rig.cameras["front"].K, atol=1e-5)
    assert sum(c.fisheye for c in rig.cameras.values()) == 5
    assert rig.ids.shape == (36,)
    np.testing.assert_allclose(rig.at(rig.times), rig.poses, atol=1e-8)
