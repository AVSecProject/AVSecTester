"""Set ROS parameters in the writable layer of a run container before Autoware starts."""
import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def apply_parameters(specification: Path, root: Path) -> None:
    """Replace existing parameter values. Unknown files and parameters raise ``ValueError``."""
    changed = {}
    for relative, values in json.loads(specification.read_text()).items():
        path = root / "autoware_launch" / "share" / "autoware_launch" / "config" / relative
        if not path.is_file():
            raise ValueError(f"Missing Autoware parameter file {path}")
        document = yaml.safe_load(path.read_text())
        parameters = document["/**"]["ros__parameters"]
        for name, value in values.items():
            *parents, key = name.split(".")
            scope: Any = parameters
            for parent in parents:
                scope = scope.get(parent) if isinstance(scope, dict) else None
            if not isinstance(scope, dict) or key not in scope:
                raise ValueError(f"Autoware parameter file {relative} has no parameter {name!r}")
            print(f"{relative}: {name} {scope[key]!r} -> {value!r}")
            scope[key] = value
        changed[path] = document
    for path, document in changed.items():
        path.write_text(yaml.safe_dump(document, sort_keys=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specification", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/opt/autoware"))
    options = parser.parse_args()
    apply_parameters(options.specification, options.root)


__all__ = ["apply_parameters"]


if __name__ == "__main__":
    main()
