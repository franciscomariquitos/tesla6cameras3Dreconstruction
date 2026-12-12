"""Stages run independently from the project root."""

import argparse

from src.common import config
from src.export.overlays import attach
from src.export.scene import build
from src.geometry.trajectory import trajectory
from src.ground.atlas import atlas
from src.ingest.tesla import audit
from src.reconstruction.handoff import prepare
from src.segmentation.instances import infer
from src.tracking.tracks import localize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["audit", "poses", "build", "infer", "localize", "atlas", "attach", "prepare"],
    )
    parser.add_argument("--config", default="configs/oeiras.json")
    parser.add_argument("--profile", help="Optional top-level settings overrides")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cameras", nargs="+")
    parser.add_argument("--front-only", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config, args.profile)
    if args.stage == "audit":
        audit(cfg)
    if args.stage == "poses":
        trajectory(cfg)
    if args.stage == "build":
        build(cfg)
    if args.stage == "infer":
        infer(cfg, args.limit, args.cameras)
    if args.stage == "localize":
        localize(cfg)
    if args.stage == "atlas":
        atlas(cfg, args.front_only)
    if args.stage == "attach":
        attach(cfg)
    if args.stage == "prepare":
        prepare(cfg)


if __name__ == "__main__":
    main()
