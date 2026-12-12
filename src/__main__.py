"""Run individual local stages from the project root."""

import argparse
from pathlib import Path

from src.common import config
from src.export.overlays import attach
from src.export.scene import build, ply_rgb, spz
from src.geometry.trajectory import trajectory
from src.ground.atlas import atlas
from src.ingest.tesla import audit
from src.reconstruction.handoff import prepare
from src.segmentation.instances import infer
from src.tracking.tracks import localize
from src.validation import validate


def main() -> None:
    stages = {
        "audit": audit,
        "poses": trajectory,
        "build": build,
        "localize": localize,
        "attach": attach,
        "prepare": prepare,
        "validate": validate,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*stages, "infer", "atlas", "spz"])
    parser.add_argument("--config", default="configs/oeiras.json")
    parser.add_argument("--profile", help="Optional top-level settings overrides")
    parser.add_argument("--limit", type=int, help="Inference images per camera")
    parser.add_argument("--cameras", nargs="+", help="Subset for inference")
    parser.add_argument("--front-only", action="store_true", help="Save an independent front atlas")
    parser.add_argument("--ply", type=Path, help="Standalone RGB cloud for spz")
    args = parser.parse_args()
    cfg = config(args.config, args.profile)
    if args.stage == "infer":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if args.cameras and not set(args.cameras) <= set(cfg["inference"]["cameras"]):
            parser.error("Choose configured cameras only")
        infer(cfg, args.limit, args.cameras)
    elif args.stage == "atlas":
        atlas(cfg, args.front_only)
    elif args.stage == "spz":
        if not args.ply:
            parser.error("--ply is required")
        dest = Path(cfg["output"]) / "clouds" / (args.ply.stem + ".spz")
        spz(cfg, *ply_rgb(args.ply), dest)
        print(dest)
    else:
        stages[args.stage](cfg)


if __name__ == "__main__":
    main()
