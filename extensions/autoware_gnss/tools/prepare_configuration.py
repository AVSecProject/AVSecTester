"""Prepare one host-specific configuration; never launches CARLA or Autoware."""
import argparse
import json
from pathlib import Path

import yaml

from gnss_autoware.configuration import prepare_configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("results/autoware_gnss"))
    parser.add_argument("--assets-directory", required=True)
    parser.add_argument("--autoware-data-directory", required=True)
    parser.add_argument("--dds-directory", required=True)
    parser.add_argument("--image", default="avsectester-eagleye:gnss")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ros-domain-id", type=int, default=99)
    parser.add_argument("--carla-port", type=int, default=2480)
    parser.add_argument("--traffic-manager-port", type=int, default=8480)
    parser.add_argument("--dry-run", action="store_true")
    args = vars(parser.parse_args())
    dry_run = args.pop("dry_run")
    config = prepare_configuration(**args)
    target = Path(config["runs"]["output"]) / "experiment.yaml"
    if dry_run:
        print(json.dumps({"configuration": str(target), "runs": config["runs"]["output"],
                          "attack": next(iter(config["attacks"].values()))}, indent=2))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    print(target)


if __name__ == "__main__":
    main()
