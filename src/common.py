"""Configuration and local-only outputs. Paths are relative to the project root."""

import json
from pathlib import Path

import cv2

CAMERAS = ("front", "back", "left_repeater", "right_repeater", "left_pillar", "right_pillar")


def config(path: str, profile: str | None = None) -> dict:
    cfg = json.loads(Path(path).read_text())
    if profile:
        for key, value in json.loads(Path(profile).read_text()).items():
            if isinstance(value, dict) and key in cfg:
                cfg[key].update(value)
            else:
                cfg[key] = value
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
