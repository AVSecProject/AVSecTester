"""Install the declared final runtime text overlays inside the image build only."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

source = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
for name, destination in json.loads((source / "targets.json").read_text()).items():
    if Path(name).name != name or not destination.startswith("/opt/"):
        raise ValueError("Unexpected runtime overlay path")
    target = root / destination.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / name, target)
    if hashlib.sha256((source / name).read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest():
        raise ValueError("Runtime overlay copy did not preserve source text")
