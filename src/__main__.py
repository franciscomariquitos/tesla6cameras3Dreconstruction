"""Stages run independently from the project root."""

import argparse
from src.common import config
from src.ingest.tesla import audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit"])
    parser.add_argument("--config", default="configs/oeiras.json")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.stage == "audit":
        audit(cfg)


if __name__ == "__main__":
    main()
