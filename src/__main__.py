"""Run individual local stages from the project root."""

import argparse
from functools import partial
from pathlib import Path

from src.person2.evaluation import check_scene
from src.person2.export import attach, build, ply_rgb, spz
from src.person2.gaussian_splatting import prepare_gaussians
from src.person2.ground import atlas
from src.person2.reconstruction import prepare
from src.person3.evaluation import check_masks
from src.person3.localization import localize
from src.person3.segmentation import export_masks, infer
from src.shared.io import config, validate
from src.shared.recordings import audit, trajectory


def main() -> None:
    stages = {
        "audit": audit,
        "poses": trajectory,
        "build": build,
        "localize": localize,
        "attach": attach,
        "prepare": prepare,
        "prepare-gaussians": prepare_gaussians,
        "validate": partial(validate, checks={"scene": check_scene, "masks": check_masks}),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=[*stages, "infer", "segment", "track", "export-masks", "atlas", "spz"]
    )
    parser.add_argument("--config", default="configs/oeiras.json")
    parser.add_argument("--profile", help="Optional top-level settings overrides")
    parser.add_argument("--limit", type=int, help="Inference images per camera")
    parser.add_argument("--cameras", nargs="+", help="Subset for inference or mask delivery")
    parser.add_argument("--front-only", action="store_true", help="Save an independent front atlas")
    parser.add_argument("--ply", type=Path, help="Standalone RGB cloud for spz")
    parser.add_argument(
        "--segmentation-only",
        action="store_true",
        help="Export masks from segment instead of infer",
    )
    args = parser.parse_args()
    cfg = config(args.config, args.profile)
    if args.stage in {"infer", "segment", "track", "export-masks"}:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if args.cameras and not set(args.cameras) <= set(cfg["inference"]["cameras"]):
            parser.error("Choose configured cameras only")
        if args.stage == "export-masks":
            export_masks(cfg, args.cameras, segmentation_only=args.segmentation_only)
        else:
            infer(cfg, args.limit, args.cameras, tracking=args.stage != "segment")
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
