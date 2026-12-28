"""Check the source-only image build inputs without starting ROS, CARLA or Docker."""
import ast
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import yaml

root = Path(__file__).resolve().parents[1]
provenance = json.loads((root / "source_provenance.json").read_text())
for entry in provenance["source_text_and_configuration"]:
    path = root / entry["path"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != entry["sha256"]:
        raise ValueError(f"Exported reference source/configuration differs: {entry['path']}")
targets = json.loads((root / "runtime_overrides/targets.json").read_text())
by_target = {target: root / "runtime_overrides" / name for name, target in targets.items()}
delta = json.loads((root / "upstream_text_delta.json").read_text())
if delta["removed"]:
    raise ValueError("A removed upstream text file needs an explicit build action")
for entry in delta["changed"]:
    if entry["path"] not in by_target:
        raise ValueError(f"Missing runtime overlay for changed native text: {entry['path']}")
    if hashlib.sha256(by_target[entry["path"]].read_bytes()).hexdigest() != entry["reference_sha256"]:
        raise ValueError(f"Wrong runtime overlay for {entry['path']}")
for path in root.rglob("*.py"):
    ast.parse(path.read_text(), filename=str(path))
for path in root.rglob("*.xml"):
    ET.parse(path)
for path in root.rglob("*.yaml"):
    yaml.safe_load(path.read_text())
for line in (root / "Dockerfile").read_text().splitlines():
    if not line.startswith("COPY ") or "--from=" in line:
        continue
    for source in line.split()[1:-1]:
        if not (root / source).exists():
            raise ValueError(f"Missing Docker build input: {source}")
setup = (root / "ros_ws/src/eagleye_carla_adapter/setup.py").read_text()
if not re.search(r'gnss_input_planar\s*=\s*eagleye_carla_adapter\.planar_input:main', setup):
    raise ValueError("The final sensing launch requires a gnss_input_planar entry point")
setup_tree = ast.parse(setup)
setup_call = next(node.value for node in setup_tree.body if isinstance(node, ast.Expr)
                  and isinstance(node.value, ast.Call)
                  and isinstance(node.value.func, ast.Name) and node.value.func.id == "setup")
entry_points = ast.literal_eval(next(k.value for k in setup_call.keywords if k.arg == "entry_points"))
for entry in entry_points["console_scripts"]:
    module, function = entry.split("=", 1)[1].strip().split(":", 1)
    path = root / "ros_ws/src/eagleye_carla_adapter" / (module.replace(".", "/") + ".py")
    tree = ast.parse(path.read_text())
    if not any(isinstance(node, ast.FunctionDef) and node.name == function for node in tree.body):
        raise ValueError(f"Missing console entry function: {entry}")
print(f"Source checks passed: {len(provenance['source_text_and_configuration'])} frozen files, "
      f"{len(delta['changed'])} changed upstream text overlays, Python/XML/YAML and Docker inputs.")
