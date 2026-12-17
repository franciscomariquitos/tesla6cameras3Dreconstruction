"""Portable, self-contained traffic models supported by the current GLB loader."""

import json
import re
import struct
from pathlib import Path

import numpy as np


def dimensions(values) -> bool:
    a = np.asarray(values)
    return a.shape == (3,) and a.dtype.kind in "ifu" and np.isfinite(a).all() and (a > 0).all()


def catalog(path: Path) -> dict:
    doc = json.loads(path.read_text())
    if doc["schema_version"] != 1 or not isinstance(doc["models"], list):
        raise ValueError("Unsupported asset catalog")
    result = {}
    root = path.parent.resolve()
    for model in doc["models"]:
        key = model["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", key) or key in result:
            raise ValueError("Invalid or duplicate model ID")
        for field in ("label", "version", "author", "source", "license"):
            if not isinstance(model[field], str) or not model[field].strip():
                raise ValueError(f"Missing model {field}")
        if (model["units"], model["up"], model["forward"], model["anchor"]) != (
            "m",
            "+Y",
            "+Z",
            "ground_center",
        ) or not dimensions(model["dimensions_m"]):
            raise ValueError("Unsupported model units, dimensions or convention")
        rel = Path(model["path"])
        file = (root / rel).resolve()
        if (
            rel.is_absolute()
            or ".." in rel.parts
            or not file.is_relative_to(root / "models")
            or file.suffix != ".glb"
            or not file.is_file()
        ):
            raise ValueError("Missing or unsafe GLB path")
        with file.open("rb") as stream:
            header = stream.read(20)
            if len(header) != 20:
                raise ValueError("Truncated GLB")
            magic, version, size, length, kind = struct.unpack("<4sIII4s", header)
            if (magic, version, size, kind) != (
                b"glTF",
                2,
                file.stat().st_size,
                b"JSON",
            ) or length > size - 20:
                raise ValueError("Expected GLB 2")
            metadata = json.loads(stream.read(length))
        if any(
            "uri" in entry for group in ("buffers", "images") for entry in metadata.get(group, [])
        ):
            raise ValueError("Use embedded GLB resources only")
        result[key] = model
    return result
