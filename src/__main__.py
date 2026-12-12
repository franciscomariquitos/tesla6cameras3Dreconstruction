"""Stages run independently from the project root."""

import argparse

from src.common import config
from src.export.scene import build
from src.geometry.trajectory import trajectory
from src.ingest.tesla import audit
from src.segmentation.instances import infer
from src.tracking.tracks import localize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "poses", "build", "infer", "localize"])
    parser.add_argument("--config", default="configs/oeiras.json")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cfg = config(args.config)
    if args.stage == "audit":
        audit(cfg)
    if args.stage == "poses":
        trajectory(cfg)
    if args.stage == "build":
        build(cfg)
    if args.stage == "infer":
        infer(cfg, args.limit)
    if args.stage == "localize":
        localize(cfg)


if __name__ == "__main__":
    main()
