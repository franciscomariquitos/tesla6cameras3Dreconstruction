from types import SimpleNamespace

import cv2
import numpy as np

from src.person3.segmentation import contact, serialize, valid_mask
from src.person3.tracking import track_key


def test_support_and_landmark():
    a = np.zeros((20, 30), np.uint8)
    a[6:16, 1:5] = a[6:16, 14:18] = 1
    assert contact(a) == [9, 15]
    traffic = np.fliplr(a)
    valid = valid_mask(a.shape, [(2, a), (11, traffic), (9, traffic)], 0)
    np.testing.assert_array_equal(valid, 255 * (1 - a))
    a[-1] = 1
    assert contact(a) is None
    assert track_key("a", "back", 1) != track_key("a", "front", 1)


def test_tracker_filter_retains_unconfirmed_masks(tmp_path):
    class Data:
        def __init__(self, m):
            self.m = m

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.m

    class Boxes:
        def __init__(self, n, ids):
            self.id = ids
            self.cls = np.full(n, 2)
            self.conf = np.full(n, 0.8)
            self.xyxy = np.array([[1, 1, 6, 6], [12, 1, 17, 6]])[:n]

        def __len__(self):
            return len(self.cls)

    masks = np.zeros((2, 12, 20), np.uint8)
    masks[0, 1:6, 1:6] = masks[1, 1:6, 12:17] = 1

    def result(n, ids):
        return SimpleNamespace(
            orig_shape=(12, 20),
            masks=SimpleNamespace(data=Data(masks[:n])),
            boxes=Boxes(n, ids),
            names={2: "car"},
        )

    row = dict(frame_seq_no=10, master_t=0.2, t=0.1, pts=100)
    rec = serialize(
        result(2, None),
        result(1, np.array([5])),
        np.zeros((12, 20, 3), np.uint8),
        row,
        "front",
        "a",
        tmp_path,
        0,
    )
    assert [r["track"] for r in rec["detections"]] == ["a/front/5", None]
    np.testing.assert_array_equal(
        cv2.imread(str(tmp_path / rec["valid"]), 0), 255 * (1 - masks.max(axis=0))
    )
