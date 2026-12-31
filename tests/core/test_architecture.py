"""Source dependency layers agree with the documented package architecture."""
import ast
import importlib.util
from pathlib import Path

from scripts.development import write_api_reference as api_reference

ROOT = Path(__file__).resolve().parents[2]
CARLA = "closed_loop.simulators.implemented.carla"
AUTOWARE_CONTAINER = CARLA + ".autoware.container"
AVSTACKS = "closed_loop.avstacks.implemented"
NUREC = "closed_loop.simulators.implemented.nurec"
ROS_INTERCEPTION = "closed_loop.ros_interception"
HARMONIZER_CONTAINER = "closed_loop.harmonizer_service.container"
ALPAMAYO = AVSTACKS + ".alpamayo.stack"
ALPAMAYO_SCORING = AVSTACKS + ".alpamayo.scoring"
OPENPILOT = AVSTACKS + ".openpilot"
AUTOWARE_YOLOX = AVSTACKS + ".autoware_yolox"
AUTOWARE_SIMPL = AVSTACKS + ".autoware_simpl"
CAMERA_COLLISION = AVSTACKS + ".camera_forward_collision"
MODULAR_STACK = AVSTACKS + ".modular"
DETECTOR = AVSTACKS + ".rule_based.detector"
SCORERS = AVSTACKS + ".mmdet_scorers"

OPTIONAL_DEPENDENCY_OWNERS = {
    "carla": (CARLA, "maps.opendrive", "attacks.insertion.carla_panel"),
    "avcarla": (CARLA,),
    "avstack": (CAMERA_COLLISION, MODULAR_STACK, "attacks.implemented.phantom_injection_attack.online"),
    "alpasim_controller": ("closed_loop.simulators.ego_dynamics",),
    "alpasim_driver": (ALPAMAYO, ALPAMAYO_SCORING),
    "alpasim_grpc": (ALPAMAYO, NUREC, "closed_loop.simulators.ego_dynamics"),
    "alpasim_utils": (ALPAMAYO,),
    "autoware_adapi_v1_msgs": (AUTOWARE_CONTAINER,),
    "geometry_msgs": (AUTOWARE_CONTAINER, ROS_INTERCEPTION),
    "nav_msgs": (AUTOWARE_CONTAINER, ROS_INTERCEPTION),
    "sensor_msgs": (AUTOWARE_CONTAINER, ROS_INTERCEPTION),
    "rclpy": (AUTOWARE_CONTAINER, ROS_INTERCEPTION),
    "rosidl_runtime_py": (AUTOWARE_CONTAINER, ROS_INTERCEPTION),
    "grpc": (NUREC,),
    "embreex": ("geometry.mesh",),
    "huggingface_hub": ("rendering.harmonizers",),
    "mmdet": (CAMERA_COLLISION, SCORERS),
    "mmdet3d": (MODULAR_STACK,),
    "scenic": ("datasets.implemented.carla.scenic_scenarios",),
    "torch": (
        "attacks.optimization", ALPAMAYO, ALPAMAYO_SCORING, AUTOWARE_YOLOX, AUTOWARE_SIMPL, OPENPILOT,
        DETECTOR, SCORERS, NUREC + ".scene",
        "rendering", HARMONIZER_CONTAINER, "attacks.implemented.patch_attack.optimization_data",
        "attacks.implemented.lane_shift_patch_attack",
        "attacks.implemented.physical_object_trajectory_attack.prediction_optimization",
        "attacks.implemented.stop_sign_patch_attack.detector_optimization",
        "attacks.implemented.stop_sign_patch_attack.policy_optimization",
        "attacks.implemented.vehicle_hiding_patch_attack.detector_optimization",
        "attacks.implemented.vehicle_hiding_patch_attack.patch_rendering",
        "attacks.implemented.vehicle_hiding_patch_attack.policy_optimization",
    ),
    "torchmetrics": ("rendering.image_similarity",),
    "torchvision": (DETECTOR,),
    "transformer_engine": (HARMONIZER_CONTAINER,),
    "yolox": (DETECTOR,),
}


def _source_modules():
    for path in sorted((ROOT / "avsectester").rglob("*.py")):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        package = module.rsplit(".", 1)[0]
        yield module.removesuffix(".__init__"), package, ast.parse(path.read_text())


def _layer_rules():
    prefixes, exceptions = api_reference.architecture_rules()
    assert prefixes, "Architecture must declare dependency layers"
    for module, _ in prefixes:
        path = ROOT / module.replace(".", "/")
        assert path.is_dir() or path.with_suffix(".py").is_file(), f"Missing module: {module}"
    return prefixes, exceptions


def test_dependency_layers():
    prefixes, exceptions = _layer_rules()

    def level(name):
        matches = [(prefix, rank) for prefix, rank in prefixes
                   if name == prefix or name.startswith(prefix + ".")]
        assert matches, f"Module absent from layer table: {name}"
        return max(matches, key=lambda item: len(item[0]))[1]

    errors = []
    for module, package, source in _source_modules():
        if module == "avsectester":
            continue

        def visit(node, typing_only=False):
            if isinstance(node, ast.If) and (
                isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
                or isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING"
            ):
                for child in node.body:
                    visit(child, True)
                for child in node.orelse:
                    visit(child, typing_only)
                return
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                target = "." * node.level + (node.module or "")
                target = importlib.util.resolve_name(target, package) if node.level else target
                targets = [target]
                if target == "avsectester":
                    targets = [target + "." + alias.name for alias in node.names
                               if (ROOT / "avsectester" / alias.name).is_dir()
                               or (ROOT / "avsectester" / (alias.name + ".py")).is_file()]
            elif isinstance(node, ast.Call) and node.args:
                name = getattr(node.func, "attr", getattr(node.func, "id", None))
                target = node.args[0]
                if name == "import_module" and isinstance(target, ast.Constant):
                    if isinstance(target.value, str):
                        targets = [target.value]
            for target in targets:
                if target.split(".")[0] == "leaderboard":
                    errors.append(f"{module}:{node.lineno} -> {target}")
                if not target.startswith("avsectester") or target == "avsectester":
                    continue
                if level(target) > level(module) and not (
                    typing_only and (module, target) in exceptions
                ):
                    errors.append(f"{module}:{node.lineno} -> {target}")
                if not _allowed_peer_dependency(module, target):
                    errors.append(f"{module}:{node.lineno} -> {target}")
            for child in ast.iter_child_nodes(node):
                visit(child, typing_only)
        visit(source)
    assert not errors, "\n".join(errors)


def _allowed_peer_dependency(module, target):
    source, dependency = module.split("."), target.split(".")
    peers = {"carla", "nurec"}
    if (source[1:4] == dependency[1:4] == ["closed_loop", "simulators", "implemented"]
            and len(source) > 4 and len(dependency) > 4
            and source[4] in peers and dependency[4] in peers and source[4] != dependency[4]):
        return False
    if source[1] == "maps" and dependency[1] == "datasets":
        return False
    if dependency[1:3] == ["attacks", "implemented"]:
        if source[1] == "attacks" and source[2:3] != ["implemented"]:
            return False
        if source[1:3] == ["attacks", "implemented"]:
            return source[:4] == dependency[:4]
    return True


def test_optional_dependency_ownership():
    errors = []
    for module, _, source in _source_modules():
        owner = module.removeprefix("avsectester.")
        for node in ast.walk(source):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                targets = [node.module]
            else:
                continue
            for target in targets:
                allowed = OPTIONAL_DEPENDENCY_OWNERS.get(target.split(".")[0])
                if allowed and not any(owner == prefix or owner.startswith(prefix + ".") for prefix in allowed):
                    errors.append(f"{module}:{node.lineno} imports {target} outside {', '.join(allowed)}")
    assert not errors, "\n".join(errors)


def test_attacks_do_not_import_driving_systems():
    """Attacks reach a driving system through its adapter, so they run against any that binds it."""
    known = {"avsectester.attacks.implemented.lane_shift_patch_attack.offline"}
    importers = {
        module for module, package, source in _source_modules()
        if module.startswith("avsectester.attacks.")
        for node in ast.walk(source) if isinstance(node, ast.ImportFrom)
        if importlib.util.resolve_name("." * node.level + (node.module or ""), package).startswith(
            "avsectester.closed_loop.avstacks.implemented")
    }
    assert importers == known
