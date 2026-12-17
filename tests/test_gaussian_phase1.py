import numpy as np
import pytest

from scripts.train_gaussians import photometric_l1, raster_intrinsics
from src.person2.gaussian_splatting import gaussian_splits, rectified_masks


def test_rectified_exclusions_use_whole_rgb_interpolation_footprint():
    raw = np.full((3, 3), 255, dtype=np.uint8)
    raw[1, 1] = 0
    x = np.array([[0.25, -1, 2, 1.5]], dtype=np.float32)
    y = np.array([[0.25, 0, 0, 1.5]], dtype=np.float32)
    valid, static = rectified_masks(raw, (x, y))
    np.testing.assert_array_equal(valid, [[255, 0, 0, 255]])
    # The nearest raw pixel at (.25, .25) is valid but a bilinear contributor is not.
    np.testing.assert_array_equal(static, [[0, 0, 0, 0]])
    valid, static = rectified_masks(np.full_like(raw, 255), (x, y))
    np.testing.assert_array_equal(valid, static)


def test_pixel_centre_conversion_preserves_focal_length():
    K = np.array([[20.0, 0, 40], [0, 25, 50], [0, 0, 1]])
    expected = K.copy()
    expected[:2, 2] += 0.5
    np.testing.assert_array_equal(raster_intrinsics(K), expected)
    np.testing.assert_array_equal(K[:2, 2], [40, 50])


def test_split_rejects_overlapping_or_out_of_range_knots():
    assert gaussian_splits(5, [3], [2, 4]) == ["train", "train", "guard", "eval", "guard"]
    with pytest.raises(ValueError):
        gaussian_splits(5, [3], [3, 4])
    with pytest.raises(ValueError):
        gaussian_splits(5, [5], [])


def test_masked_loss_ignores_excluded_targets_and_gradients():
    torch = pytest.importorskip("torch")
    render = torch.tensor([[[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]], requires_grad=True)
    mask = torch.tensor([[True, False]])
    a = torch.zeros_like(render)
    b = a.clone()
    b[~mask] = float("nan")
    loss = photometric_l1(render, b, mask)
    assert loss.item() == photometric_l1(render, a, mask).item() == 0.5
    loss.backward()
    assert torch.all(render.grad[~mask] == 0)
    torch.testing.assert_close(render.grad[mask], torch.full((1, 3), 1 / 3))
