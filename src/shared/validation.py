"""Shared file inventory, binary mask checks and validation reporting."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import cv2
import numpy as np

from src.shared.common import save_json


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
