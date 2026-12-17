"""Package an existing MATLAB/Python camera export and a registered metric PLY."""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.io import loadmat

from src.shared.geometry import person1_cameras, person1_cloud
from src.shared.io import PERSON1_INPUT


def example_cameras() -> dict:
    return dict(
        schema_version=1,
        clip="synthetic-example",
        cameras=np.array(["front"]),
        image_size=np.array([[640, 480]]),
        K=np.array([[[500, 0, 320], [0, 500, 240], [0, 0, 1]]]),
        model=np.array(["opencv_pinhole"]),
        dist=np.zeros((1, 5)),
        dist_count=np.array([5]),
        T_ego_cam=np.array([[[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.5], [0, 0, 0, 1]]]),
        T_world_ego=np.array(
            [np.eye(4), [[1, 0, 0, 0.1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]]
        ),
        times=np.array([0.0, 0.1]),
        frame_seq_no=np.array([100, 101]),
        frame_pts=np.array([[0], [100]]),
        frame_present=np.ones((2, 1), dtype=bool),
        pts_time_base=np.array([[1, 1000]]),
        ground_plane_world=np.zeros(3),
    )


def read_cameras(path: Path) -> dict:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return dict(data)
    if path.suffix.lower() != ".mat":
        raise ValueError("Expected a MATLAB v7 or Python NPZ camera export")
    data = {k: v for k, v in loadmat(path, mat_dtype=True).items() if not k.startswith("__")}
    for key in (
        "schema_version",
        "clip",
        "cameras",
        "model",
        "times",
        "frame_seq_no",
        "dist_count",
        "ground_plane_world",
    ):
        if key in data:
            data[key] = data[key].reshape(-1)
    for key in ("clip", "cameras", "model"):
        data[key] = np.array([str(np.asarray(v).item()).strip() for v in data[key]])
    # MATLAB stores numbers as doubles by default. Convert integral IDs and metadata losslessly.
    for key in (
        "schema_version",
        "image_size",
        "frame_seq_no",
        "dist_count",
        "frame_pts",
        "pts_time_base",
    ):
        v = data[key]
        if (
            not np.isfinite(v).all()
            or np.any(v < -(2**63))
            or np.any(v >= 2**63)
            or not np.all(v == np.trunc(v))
        ):
            raise ValueError(f"{key} must contain representable integer values")
        data[key] = v.astype(np.int64)
    return data


def package(data: dict, cloud: Path, dest: Path, notes: str) -> None:
    """Validate the supplied files and publish the cameras file last."""
    person1_cameras(data, str(np.asarray(data["clip"]).item()))
    person1_cloud(PlyData.read(cloud)["vertex"])
    dest.mkdir(parents=True, exist_ok=True)
    cloud_out, camera_out = dest / "pointcloud.ply", dest / "cameras.npz"
    if cloud_out.exists() or camera_out.exists():
        raise FileExistsError(f"Bundle already exists in {dest}. Archive it before replacing it.")
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        stage = Path(folder)
        shutil.copyfile(cloud, stage / cloud_out.name)
        np.savez_compressed(stage / camera_out.name, **data)
        (stage / "README.md").write_text(notes, encoding="utf-8")
        (stage / "README.md").replace(dest / "README.md")
        (stage / cloud_out.name).replace(cloud_out)
        (stage / camera_out.name).replace(camera_out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=Path)
    parser.add_argument("--cloud", type=Path)
    parser.add_argument(
        "--notes", type=Path, help="Recording, coordinates and calibration provenance"
    )
    parser.add_argument(
        "--example", action="store_true", help="Create a synthetic bundle in results"
    )
    args = parser.parse_args()
    if args.example:
        if args.cameras or args.cloud or args.notes:
            parser.error("--example takes no input files")
        dest = Path("results/person1-example")
        if (dest / "cameras.npz").is_file() and (dest / "pointcloud.ply").is_file():
            print(dest)
            return
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
            cloud = Path(folder) / "pointcloud.ply"
            cloud.write_text(
                "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
                "property float z\nend_header\n3 0 0\n4 1 0\n"
            )
            package(
                example_cameras(),
                cloud,
                dest,
                "# Synthetic fixture\n\nTwo invented poses and points in metres. "
                "World axes are forward, left, up at the first pose. "
                "The camera and exposure IDs are synthetic.\n",
            )
    else:
        if not (args.cameras and args.cloud and args.notes):
            parser.error("Provide --cameras, --cloud and --notes")
        dest = PERSON1_INPUT
        data = read_cameras(args.cameras)
        data["delivery_notes"] = np.asarray(args.notes.read_text(encoding="utf-8"))
        contract = (dest / "README.md").read_text(encoding="utf-8")
        package(data, args.cloud, dest, contract)
    print(dest)


if __name__ == "__main__":
    main()
