import numpy as np
import pytest
from plyfile import PlyData
from scipy.io import savemat

from scripts.person1_bundle import example_cameras, package, read_cameras
from src.shared import geometry
from src.shared.io import config


def test_definitive_selection_disables_provisional_sources(tmp_path, monkeypatch):
    cfg = config("configs/oeiras.json", "configs/person1.json")
    assert cfg["rig"] == "person1_input/cameras.npz"
    assert cfg["cloud"] == "person1_input/pointcloud.ply"
    assert cfg["mesh"] is None and cfg["planes"] is None
    assert cfg["handoff"]["v3_dense"] is None and cfg["handoff"]["sparse"] is None
    monkeypatch.setattr(geometry, "PERSON1_INPUT", tmp_path)
    with pytest.raises(FileNotFoundError, match="Incomplete Person 1 bundle"):
        geometry.load_rig(cfg)


@pytest.mark.parametrize("suffix", [".mat", ".npz"])
def test_adapter(tmp_path, suffix):
    data = example_cameras()
    src = tmp_path / ("export" + suffix)
    if suffix == ".mat":
        savemat(src, data)
    else:
        np.savez(src, **data)
    cloud = tmp_path / "source.ply"
    cloud.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
        "property float y\nproperty float z\nend_header\n3 0 0\n"
    )
    dest = tmp_path / "bundle"
    package(read_cameras(src), cloud, dest, "Fixture notes")
    assert {p.name for p in dest.iterdir()} == {"README.md", "cameras.npz", "pointcloud.ply"}
    rig = geometry.person1_cameras(read_cameras(dest / "cameras.npz"), "synthetic-example")
    np.testing.assert_array_equal(rig.ids, [100, 101])
    np.testing.assert_allclose(rig.poses[-1, :3, 3], [0.1, 0, 0])
    xyz, rgb = geometry.person1_cloud(PlyData.read(dest / "pointcloud.ply")["vertex"])
    np.testing.assert_array_equal(xyz, [[3, 0, 0]])
    np.testing.assert_array_equal(rgb, [[170, 170, 170]])
    with pytest.raises(FileExistsError):
        package(read_cameras(src), cloud, dest, "Fixture notes")


def test_definitive_ground_requires_plane_for_metric_use():
    data = example_cameras()
    del data["ground_plane_world"]
    rig = geometry.person1_cameras(data, "synthetic-example")
    with pytest.raises(ValueError, match="registered road plane"):
        geometry.ground_plane({"geometry_source": "person1"}, rig)
    np.testing.assert_equal(
        geometry.ground_plane({"geometry_source": "person1", "assume_flat_ground": True}, rig),
        np.zeros(3),
    )
