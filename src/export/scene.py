"""Private, offline FaceNinja scene export. Mesh is already Three.js Y-up."""

from __future__ import annotations

import json
import runpy
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

from src.common import save_image, save_json
from src.geometry.rig import WORLD_TO_THREE, load_rig
from src.ingest.tesla import extract, source


def ply_rgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    v = PlyData.read(path)["vertex"]
    return np.column_stack([v[k] for k in "xyz"]), np.column_stack(
        [v[k] for k in ("red", "green", "blue")]
    )


def mesh_points(path: Path, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample textured triangle centroids from V3's packed, untransformed GLB only."""
    vertices = []
    colours = []
    with path.open("rb") as f:
        magic, version, _, length, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON"):
            raise ValueError("Expected GLB2")
        doc = json.loads(f.read(length))
        offset = f.tell() + 8
        if any(set(node) & {"matrix", "translation", "rotation", "scale"} for node in doc["nodes"]):
            raise ValueError("Use a registered PLY for transformed meshes")

        def view(index):
            buf = doc["bufferViews"][index]
            if "byteStride" in buf or buf["buffer"] != 0:
                raise ValueError("Expected packed buffer")
            f.seek(offset + buf.get("byteOffset", 0))
            return f.read(buf["byteLength"])

        def array(index, dtype, width):
            accessor = doc["accessors"][index]
            if accessor["componentType"] != (5125 if dtype == "<u4" else 5126):
                raise ValueError("Expected V3 uint32 indices and float32 attributes")
            return np.frombuffer(
                view(accessor["bufferView"]),
                dtype,
                accessor["count"] * width,
                accessor.get("byteOffset", 0),
            ).reshape(-1, width)

        for mesh in doc["meshes"]:
            for prim in mesh["primitives"]:
                attr = prim["attributes"]
                idx = array(prim["indices"], "<u4", 1).reshape(-1, 3)[::stride]
                xyz = array(attr["POSITION"], "<f4", 3)[idx].mean(1)
                uv = array(attr["TEXCOORD_0"], "<f4", 2)[idx].mean(1)
                mat = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
                texture = doc["textures"][mat["baseColorTexture"]["index"]]
                image = doc["images"][texture["source"]]
                bgr = cv2.imdecode(
                    np.frombuffer(view(image["bufferView"]), np.uint8), cv2.IMREAD_COLOR
                )
                x, y = np.rint(np.clip(uv, 0, 1) * (np.array(bgr.shape[1::-1]) - 1)).astype(int).T
                vertices.append(xyz @ WORLD_TO_THREE.astype(np.float32))
                colours.append(bgr[y, x, ::-1])
    return np.concatenate(vertices), np.concatenate(colours)


def spz(cfg: dict, xyz: np.ndarray, rgb: np.ndarray, dest: Path) -> None:
    """Use FaceNinja's original encoder without importing its reconstruction pipeline."""
    if not len(xyz) or not np.isfinite(xyz).all() or np.abs(xyz).max() >= 2**22:
        raise ValueError("Empty, invalid or out-of-range SPZ coordinates")
    encoder = runpy.run_path(str(Path(cfg["faceninja"]) / "tools/export_web3d.py"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(encoder["encode_spz"](xyz, rgb, cfg["sigma_m"]))


def install_viewer(cfg: dict, out: Path) -> None:
    """Copy only browser resources, never serve the project or raw capture folders."""
    out.mkdir(parents=True, exist_ok=True)
    for path in Path("viewer").glob("*"):
        if path.suffix in (".js", ".html", ".css"):
            shutil.copyfile(path, out / path.name)
    base = Path("node_modules/three")
    for file in ("LICENSE", "build/three.module.js", "build/three.core.js"):
        dest = out / "three" / file
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(base / file, dest)
    addons = base / "examples/jsm"
    for name in [
        "loaders/GLTFLoader.js",
        "loaders/KTX2Loader.js",
        "utils/BufferGeometryUtils.js",
        "math/ColorSpaces.js",
        "utils/WorkerPool.js",
        "controls/OrbitControls.js",
        "libs/ktx-parse.module.js",
        "libs/meshopt_decoder.module.js",
        "libs/zstddec.module.js",
        "libs/basis/basis_transcoder.js",
        "libs/basis/basis_transcoder.wasm",
    ]:
        dest = out / "addons" / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(addons / name, dest)
    ref = Path(cfg["faceninja"])
    for file in ["LICENSE", "NOTICE", "LICENSES.md"]:
        shutil.copyfile(ref / file, out / ("FaceNinja-" + file))
    for model in ["suv", "sedan", "bus", "boxtruck", "bicycle", "motorcycle"]:
        shutil.copyfile(ref / f"assets/traffic/{model}.opt.glb", out / f"{model}.glb")


def ground_plane(cfg: dict) -> np.ndarray:
    """z = ax + by + c, derived from a configurable provisional road plane."""
    if not cfg.get("planes"):
        return np.zeros(3)
    plane = json.loads(Path(cfg["planes"]).read_text())[cfg["plane_index"]]
    n = np.asarray(plane["normal"])
    if abs(n[2]) < 0.9:
        raise ValueError("Expected near-horizontal plane")
    return np.r_[-n[:2], n @ plane["center"]] / n[2]


def build(cfg: dict) -> None:
    out = Path(cfg["output"])
    web = out / "web"
    scene = web / "scene"
    scene.mkdir(parents=True, exist_ok=True)
    rig = load_rig(cfg)
    sync = json.loads((out / "manifest" / cfg["clip"] / "sync.json").read_text())
    rig.verify(sync)
    video, rows = source(cfg, "front")
    rows = [rows[s["cameras"]["front"]] for s in sync if rig.times[0] <= s["t"] <= rig.times[-1]]
    if len(rows) < 2:
        raise ValueError("No matching front images")
    selected = rows[:: cfg["photo_stride"]]
    if selected[-1] != rows[-1]:
        selected.append(rows[-1])
    times = np.array([r["t"] for r in selected])
    poses = rig.at(times)
    road = ground_plane(cfg)
    frames = []
    width = cfg["photo_width"]
    cam = rig.cameras["front"]
    size = (width, round(width * cam.size[1] / cam.size[0]))
    maps = cam.maps(size)
    front = dict(K=cam.scaled(size).K.tolist(), size=size, T_ego_cam=cam.T_ego_cam.ravel().tolist())
    for (row, bgr), T in zip(extract(video, selected), poses, strict=True):
        if row != selected[len(frames)]:
            raise ValueError("Non-monotone frame selection")
        h, w = bgr.shape[:2]
        if (w, h) != cam.size:
            raise ValueError("Front calibration and image dimensions disagree")
        calibrated = f"rectified/{row['frame_seq_no']}.jpg"
        save_image(scene / calibrated, cv2.remap(bgr, *maps, cv2.INTER_LINEAR))
        name = f"front/{row['frame_seq_no']}.jpg"
        save_image(
            scene / name,
            cv2.resize(bgr, (width, round(width * h / w)), interpolation=cv2.INTER_AREA),
        )
        ground = float(road @ np.r_[T[:2, 3], 1])
        frames.append(
            dict(
                t=row["t"],
                frame_seq_no=row["frame_seq_no"],
                pts=row["pts"],
                index=row["index"],
                speed_mps=row["vehicle_speed_mps"],
                T_we=T.ravel().tolist(),
                ground=ground,
                front=name,
                rectified=calibrated,
                objects=None,
            )
        )
    mesh = cfg.get("mesh")
    if mesh:
        shutil.copyfile(mesh, scene / "environment.glb")
    if cfg.get("cloud"):
        xyz, rgb = ply_rgb(Path(cfg["cloud"]))
        point_source = "Registered RGB cloud"
    else:
        xyz, rgb = mesh_points(Path(mesh), cfg["triangle_stride"])
        point_source = "V3 textured triangle samples"
    spz(cfg, xyz, rgb, scene / "static.spz")
    timeline = dict(
        title=cfg["title"],
        front_camera=front,
        fps=float(1 / np.median(np.diff(times))),
        obj_fps=0,
        obj_cap=0,
        car=dict(length=4.65, width=2.14, height=1.70, rear_overhang=1.0),
        tracks=None,
        static="static.spz",
        n_static=len(xyz),
        sigma=cfg["sigma_m"],
        obj_sigma=cfg["sigma_m"],
        bounds=[xyz.min(0).tolist(), xyz.max(0).tolist()],
        mesh="environment.glb" if mesh else None,
        plane=road.tolist(),
        point_source=point_source,
        frames=frames,
        clip=cfg["clip"],
        provenance=cfg["provenance"],
    )
    save_json(scene / "timeline.json", timeline)
    install_viewer(cfg, web)
    print(f"{scene}: {len(frames)} photos, {times[0]}–{times[-1]} s, {len(xyz)} RGB samples")
