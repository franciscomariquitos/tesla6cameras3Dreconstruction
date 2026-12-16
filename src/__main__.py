"""Run individual local stages from the project root."""

import argparse
from functools import partial
from pathlib import Path

from src.person2.export.overlays import attach
from src.person2.export.scene import build, ply_rgb, spz
from src.person2.ground.atlas import atlas
from src.person2.localization.localize import localize
from src.person2.reconstruction.handoff import prepare
from src.person2.segmentation.instances import infer
from src.person2.validation import check_masks, check_scene
from src.shared.common import config
from src.shared.geometry.trajectory import trajectory
from src.shared.ingest.tesla import audit
from src.shared.validation import validate


def main() -> None:
    stages = {
        "audit": audit,
        "poses": trajectory,
        "build": build,
        "localize": localize,
        "attach": attach,
        "prepare": prepare,
        "validate": partial(validate, checks={"scene": check_scene, "masks": check_masks}),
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
