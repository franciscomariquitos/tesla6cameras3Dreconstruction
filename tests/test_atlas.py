import numpy as np

from src.person2.ground.atlas import Mosaic
from src.shared.geometry.rig import OPTICAL_TO_FLU, Camera, transform


def test_masked_atlas(tmp_path):
    cam = Camera(
        np.array([[50.0, 0, 50], [0, 50, 40], [0, 0, 1]]),
        np.zeros(5),
        (100, 80),
        False,
        transform(OPTICAL_TO_FLU, [0, 0, 1]),
    )
    img = np.full((80, 100, 3), [20, 50, 105], np.uint8)
    mask = np.full((80, 100), 255, np.uint8)
    mask[:, :50] = 0
    opts = dict(near_m=1.0, far_m=6.0, edge=0.03, top=0.4, bottom=0.95, weight=1.0)
    m = Mosaic(np.array([[0, 0], [5, 0]]), np.zeros(3), 0.05, 1)
    assert m.add(cam, cam.T_ego_cam, img, mask, opts) > 0
    assert (m.xyz[m.count > 0, 1] < 0.06).all()
    assert m.add(cam, cam.T_ego_cam, img, mask * 0, opts) == 0
    rgba, confidence, counts = m.raster()
    assert np.all(rgba[counts == 0] == 0)
    assert np.all(confidence[counts == 0] == 0)
    assert np.all(rgba[counts > 0, :3] == [20, 50, 105])
    metrics = m.write(tmp_path)
    assert 0 < metrics["corridor_fraction"] < 1
    assert metrics["multi_view_m2"] == 0
