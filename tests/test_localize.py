import numpy as np
import pytest

from src.person2.localization.localize import Bearing, estimate, intersect, triangulate
from src.person2.tracking.tracks import interpolate, motion
from src.shared.geometry.rig import OPTICAL_TO_FLU, Camera, transform


def test_ground():
    plane = np.zeros(3)
    cam = Camera(
        np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]),
        np.zeros(5),
        (640, 480),
        False,
        transform(OPTICAL_TO_FLU, [0.5, 0, 1.5]),
    )
    opts = dict(row_px=3, pitch_deg=0.5, height_m=0.05, range_m=60, max_shift_m=4)
    T = transform(np.eye(3), [2, 0, 0])
    result = estimate(cam, T, [370, 315], plane, opts)
    np.testing.assert_allclose(result["xyz"], [12.5, -1, 0])
    assert result["shift_m"]["height"] == pytest.approx(np.sqrt(101) / 30)
    assert estimate(cam, T, [320, 240], plane, opts)["reject"] == "ray"
    assert estimate(cam, T, [320, 255], plane, opts)["reject"] == "unstable"
    assert estimate(cam, T, [320, 262], plane, opts)["reject"] == "sensitivity"
    assert intersect(np.array([0, 0, 1]), np.array([0, 0, 1]), plane, 50) is None


def test_bearings():
    a = Bearing("a", 1, np.zeros(3), np.array([0, 0, 10]))
    b = Bearing("b", 1, np.array([1.0, 0, 0]), np.array([-1, 0, 10]))
    np.testing.assert_allclose(triangulate([a, b]), [0, 0, 10], atol=1e-10)
    b.seq = 2
    with pytest.raises(ValueError):
        triangulate([a, b])
    np.testing.assert_allclose(triangulate([a, b], static=True), [0, 0, 10], atol=1e-10)
    b.direction = a.direction
    with pytest.raises(ValueError):
        triangulate([a, b], static=True)


def test_motion():
    opts = dict(min_samples=6, min_span_s=1, scatter_m=0.5, stationary_mps=0.3, moving_mps=1.5)
    for speed, kind in [(0, "stationary"), (0.6, "unknown"), (3, "moving")]:
        samples = [dict(t=i * 0.5, xyz=[speed * i * 0.5, 1, 0]) for i in range(7)]
        result = motion(samples, opts)
        assert result["motion"] == kind
        np.testing.assert_allclose(result["velocity_mps"], [speed, 0])
        np.testing.assert_allclose(interpolate(samples, 0.25, 0.6), [speed * 0.25, 1, 0])
        assert interpolate(samples, 0.25, 0.3) is None
        assert interpolate(samples, -1, 0.6) is None
        assert motion(samples[:2], opts)["motion"] == "unknown"


def test_display_only_within_support():
    from src.person2.export.overlays import display_tracks

    tr = dict(
        id="demo/front/1",
        motion="stationary",
        label="car",
        source="synthetic",
        dimensions_m=[4, 2, 1.4],
        samples=[
            dict(t=0.0, xyz=[1, 1, 1], ego_yaw_rad=0),
            dict(t=0.5, xyz=[3, 1, 1], ego_yaw_rad=0),
        ],
    )
    display = display_tracks([tr], [-1, 0, 0.25, 0.5, 1], 0.6)[0]
    assert display["positions"] == [[0, 2, 1, 1], [0.25, 2, 1, 1], [0.5, 2, 1, 1]]
    tr.update(motion="moving", velocity_mps=[0, 2])
    display = display_tracks([tr], [0, 0.25, 0.5], 0.3)[0]
    assert display["yaw_rad"] == pytest.approx(np.pi / 2)
    assert len(display["positions"]) == 2
