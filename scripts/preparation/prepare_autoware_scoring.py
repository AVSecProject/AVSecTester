"""Prepare the copies of Autoware's models that attacks score in the experiment process.

This converts the camera detector and the neural motion predictor to TorchScript in a temporary
Python environment. It also exports the predictor's map polylines with the Autoware image.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import venv

IMAGE = (
    "ghcr.io/autowarefoundation/autoware@sha256:1db2988caa5dc5bae41548a8d556d0b57f55eb4dd63685426d94fd9c7a786034"
)
"""Same pinned image as ``AutowareDrivingSystem``."""
REQUIREMENTS = ("torch==2.11.0", "onnx==1.23.2", "onnx2torch==1.5.15", "onnxruntime==1.23.2")
_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
_REPOSITORY = Path(__file__).resolve().parents[2]
_EXPORT = "scripts/preparation/export_autoware_polylines.py"


def _export_polylines(maps: Path, output: Path) -> None:
    towns = sorted(path.parent for path in maps.glob("*/lanelet2_map.osm"))
    if not towns:
        raise FileNotFoundError(f"No Autoware map below {maps}. Run avsec prep autoware-assets")
    for town in towns:
        subprocess.run([
            "docker", "run", "--rm", "--pull=never", "--network", "none", "-e", "HOME=/tmp",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--mount", f"type=bind,source={_REPOSITORY / _EXPORT},target=/export.py,readonly",
            "--mount", f"type=bind,source={town.resolve()},target=/map,readonly",
            "--mount", f"type=bind,source={output},target=/output",
            "--entrypoint", "bash", IMAGE, "-c",
            'source /opt/autoware/setup.bash && exec python3 /export.py "$@"', "export",
            "/map", f"/output/simpl_map_{town.name}.npy",
        ], check=True)


def _convert(python: str, data: Path, output: Path) -> None:
    from scripts.preparation.trace_autoware_yolox import MODEL_NAME

    for module, name in (("trace_autoware_yolox", MODEL_NAME), ("trace_autoware_simpl", "simpl")):
        subprocess.run([python, "-m", f"scripts.preparation.{module}", "--data-dir", str(data),
                        "--output", str(output / f"{name}.pt")], check=True, cwd=_REPOSITORY)


def main() -> None:
    """Write all files that the ``autoware_*`` driving adapters read."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Autoware model data directory")
    parser.add_argument("--output", type=Path, default=_REPOSITORY / "models" / "autoware")
    parser.add_argument("--maps", type=Path,
                        default=_REPOSITORY / "data" / "carla_autoware" / "map_tools" / "maps")
    parser.add_argument("--python", help="Python with torch, onnx, onnx2torch and onnxruntime. "
                                         "By default a temporary environment is installed")
    args = parser.parse_args()
    data, output = args.data_dir.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    _export_polylines(args.maps, output)
    if args.python is not None:
        _convert(args.python, data, output)
        return
    with tempfile.TemporaryDirectory(prefix="avsectester-convert-") as directory:
        venv.create(directory, with_pip=True)
        python = str(Path(directory) / "bin" / "python")
        subprocess.run([python, "-m", "pip", "install", "--quiet", "--index-url", _CPU_INDEX,
                        "--extra-index-url", "https://pypi.org/simple", *REQUIREMENTS], check=True)
        _convert(python, data, output)


if __name__ == "__main__":
    main()
