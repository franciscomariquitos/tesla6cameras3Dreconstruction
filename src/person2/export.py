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

from src.person2.segmentation import MOVABLE
from src.person2.tracking import interpolate
from src.shared.geometry import WORLD_TO_THREE, ground_plane, load_rig, person1_cloud
from src.shared.io import save_image, save_json
from src.shared.recordings import extract, source


def ply_rgb(path: Path, *, allow_uncolored: bool = False) -> tuple[np.ndarray, np.ndarray]:
    v = PlyData.read(path)["vertex"]
    if allow_uncolored:
        return person1_cloud(v)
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


def build(cfg: dict) -> None:
    out = Path(cfg["output"])
    web = out / "web"
    scene = web / "scene"
    scene.mkdir(parents=True, exist_ok=True)
    rig = load_rig(cfg)
    sync = json.loads((out / "manifest" / cfg["clip"] / "sync.json").read_text())
    if cfg.get("geometry_source") != "person1":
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
    road = ground_plane(cfg, rig, display_only=True)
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
        xyz, rgb = ply_rgb(
            Path(cfg["cloud"]), allow_uncolored=cfg.get("geometry_source") == "person1"
        )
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


def display_tracks(tracks: list[dict], times: list[float], max_gap: float) -> list[dict]:
    """Resample only short supported intervals. Keep original IDs and motion ambiguity."""
    result = []
    for track in tracks:
        samples = track["samples"]
        static = track["motion"] == "stationary"
        velocity = track.get("velocity_mps")
        yaw = np.median([s["ego_yaw_rad"] for s in samples])
        if track["motion"] == "moving" and velocity:
            yaw = np.arctan2(velocity[1], velocity[0])
        median = np.median([s["xyz"] for s in samples], axis=0)
        positions = []
        for t in times:
            xyz = interpolate(samples, t, max_gap)
            if xyz is not None:
                positions.append([t, *(median if static else xyz)])
        if positions:
            result.append(
                dict(
                    id=track["id"],
                    label=track["label"],
                    motion=track["motion"],
                    yaw_rad=float(yaw),
                    dimensions_m=track["dimensions_m"],
                    source=track["source"],
                    positions=positions,
                )
            )
    return result


def attach(cfg: dict) -> None:
    out = Path(cfg["output"])
    web = out / "web"
    scene = web / "scene"
    tl = json.loads((scene / "timeline.json").read_text())
    times = [f["t"] for f in tl["frames"]]
    if tl["clip"] != cfg["clip"]:
        raise ValueError("Rebuild for this recording")
    if cfg.get("geometry_source") == "person1" and tl["provenance"] != cfg["provenance"]:
        raise ValueError("Rebuild the scene with the definitive geometry")
    rig = load_rig(cfg)
    np.testing.assert_allclose(
        rig.at(times).reshape(-1, 16), [f["T_we"] for f in tl["frames"]], atol=1e-7
    )
    np.testing.assert_allclose(ground_plane(cfg, rig, display_only=True), tl["plane"])
    opts = cfg["display"]
    if opts.get("atlas_m"):
        meta = json.loads((out / "atlas/metrics.json").read_text())
        np.testing.assert_allclose(meta["plane"], tl["plane"])
        step = opts["atlas_m"]
        report = next(r for r in meta["resolutions"] if r["texel_m"] == step)
        shutil.copyfile(out / "atlas" / f"{step:g}" / "atlas.png", scene / "road.png")
        tl["atlas"] = dict(texture="road.png", **report)
    if opts.get("tracks"):
        data = json.loads((out / "tracks.json").read_text())
        if any(not tr["id"].startswith(cfg["clip"] + "/") for tr in data["tracks"]):
            raise ValueError("Unrelated tracks")
        rendered = display_tracks(data["tracks"], times, opts["max_gap_s"])
        save_json(scene / "semantic.json", dict(tracks=rendered, max_gap_s=opts["max_gap_s"]))
        tl["semantic"] = "semantic.json"
        print("Estimated tracks:", len(rendered))
    install_viewer(cfg, web)
    save_json(scene / "timeline.json", tl)


def export_masks(
    cfg: dict, cameras: list[str] | None = None, *, segmentation_only: bool = False
) -> None:
    """Deliver existing binary masks with their exact identity and native pixel grid."""
    from hashlib import sha256
    from tempfile import NamedTemporaryFile, TemporaryDirectory

    from src.shared.io import binary

    out = Path(cfg["output"])
    clip = cfg["clip"]
    images = out / ("segmentation" if segmentation_only else "inference") / clip
    dest = out / "person1_masks"
    sync = {
        row["frame_seq_no"]: row
        for row in json.loads((out / "manifest" / clip / "sync.json").read_text())
    }
    inventory = json.loads((out / "inventory.json").read_text())[clip]["cameras"]
    records = []
    for name in dict.fromkeys(cameras or cfg["inference"]["cameras"]):
        _, frames = source(cfg, name)
        meta = inventory[name]
        base = images / name
        manifest = json.loads((base / "frames.json").read_text())
        seen = set()
        for row in manifest["frames"]:
            seq = row["frame_seq_no"]
            joined = sync.get(seq)
            index = joined["cameras"].get(name) if joined is not None else None
            if (
                seq in seen
                or index is None
                or row["clip"] != clip
                or row["camera"] != name
                or row["space"] != "raw"
                or row["size"] != meta["size"]
                or row["t"] != joined["t"]
                or row["pts"] != frames[index]["pts"]
            ):
                raise ValueError(f"Unmatched raw exclusion mask for {name} at SEI {seq}")
            seen.add(seq)
            mask = base / row["valid"]
            binary(mask, tuple(meta["size"]))
            content = mask.read_bytes()
            digest = sha256(content).hexdigest()
            relative = Path("masks") / name / f"{seq}-{digest}.png"
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.read_bytes() != content:
                with NamedTemporaryFile(dir=target.parent, delete=False) as file:
                    file.write(content)
                Path(file.name).replace(target)
            records.append(
                dict(
                    clip=clip,
                    camera=name,
                    frame_seq_no=seq,
                    pts=row["pts"],
                    pts_time_base=meta["time_base"],
                    front_time_s=row["t"],
                    image_size=meta["size"],
                    pixel_domain="raw_distorted",
                    mask=relative.as_posix(),
                    excluded_class_ids=sorted(MOVABLE),
                    margin_px=manifest["parameters"]["margin_px"],
                )
            )
    if not records:
        raise ValueError("No matching exclusion masks to export")
    with TemporaryDirectory(dir=dest) as folder:
        temporary_manifest = Path(folder) / "manifest.json"
        save_json(temporary_manifest, dict(schema_version=1, keep=255, exclude=0, frames=records))
        temporary_manifest.replace(dest / "manifest.json")
    print(f"Exported {len(records)} masks to {dest}")
