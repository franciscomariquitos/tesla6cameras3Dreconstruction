"""Configuration and local-only outputs. Paths are relative to the project root."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import cv2
import numpy as np

PERSON1_INPUT = Path("person1_input")

CAMERAS = ("front", "back", "left_repeater", "right_repeater", "left_pillar", "right_pillar")


def config(path: str, profile: str | None = None) -> dict:
    cfg = json.loads(Path(path).read_text())
    if profile:
        for key, value in json.loads(Path(profile).read_text()).items():
            if isinstance(value, dict) and key in cfg:
                cfg[key].update(value)
            else:
                cfg[key] = value
    if cfg.get("geometry_source") == "person1":
        if Path(cfg["output"]).resolve() == Path("results/oeiras").resolve():
            raise ValueError("Choose a separate output directory for definitive geometry")
        cfg.update(
            rig=str(PERSON1_INPUT / "cameras.npz"),
            cloud=str(PERSON1_INPUT / "pointcloud.ply"),
            mesh=None,
            planes=None,
            provenance="Person 1 · definitive input",
        )
        if cfg.get("handoff"):
            cfg["handoff"].update(sparse=None, v3_dense=None)
    for key in ("object_output", "web_output"):
        if key in cfg and not Path(cfg[key]).resolve().is_relative_to(Path("results").resolve()):
            raise ValueError("Keep generated files under results/")
    out = Path(cfg["output"]).resolve()
    if not out.is_relative_to(Path("results").resolve()):
        raise ValueError("Keep generated files under results/")
    return cfg


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_image(path: Path, image, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    options = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == ".jpg" else []
    if not cv2.imwrite(str(path), image, options):
        raise OSError(path)


def binary(path: Path, size: tuple[int, int]) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (
        im is None
        or im.dtype != np.uint8
        or im.shape != size[::-1]
        or np.any((im != 0) & (im != 255))
    ):
        raise ValueError(f"Expected a native binary mask at {path}")
    return im


def validate(cfg: dict, checks: Mapping[str, Callable[[dict], dict]]) -> None:
    out = Path(cfg["output"])
    files = {
        str(f): f.stat().st_size
        for root in cfg.get("inventory_roots", [])
        for f in sorted(Path(root).rglob("*"))
        if f.is_file()
    }
    save_json(out / "input_files.json", files)
    report = {name: check(cfg) for name, check in checks.items()}
    save_json(out / "validation.json", report)
    print(json.dumps(report, indent=2))
