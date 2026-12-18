"""Extract pinned openpilot driving models and convert them to TorchScript."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


IMAGE = "ghcr.io/commaai/openpilot-prebuilt:90a9ef277c3253d8f2ffe77ffb824231411a8dda"
MODEL_DIR = "/home/batman/openpilot/selfdrive/modeld/models"


def _run(command: list[str], *, quiet: bool = False) -> None:
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL if quiet else None)


def _extract(name: str, models: Path) -> None:
    output = models / f"{name}.onnx"
    temporary = output.with_suffix(".onnx.tmp")
    command = [
        "docker", "run", "--rm", "--pull=never",
        "--name", f"avsec-openpilot-prepare-{os.getuid()}-{uuid4().hex[:12]}",
        "--user", "0:0", "--entrypoint", "cat", IMAGE, f"{MODEL_DIR}/{name}.onnx",
    ]
    try:
        with temporary.open("wb") as destination:
            subprocess.run(command, check=True, stdout=destination)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    """Prepare models from an existing local image without downloading weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models/openpilot"))
    parser.add_argument("--python", default=sys.executable, help="Python with torch, onnx and onnx2torch")
    args = parser.parse_args()
    models = args.models_dir.resolve()
    models.mkdir(parents=True, exist_ok=True)
    _run(["docker", "image", "inspect", IMAGE], quiet=True)
    for name in ("driving_vision", "driving_policy"):
        _extract(name, models)
    _run([
        args.python, "-m", "scripts.preparation.openpilot.trace_models",
        "--onnx-dir", str(models), "--out-dir", str(models),
    ])


if __name__ == "__main__":
    main()
