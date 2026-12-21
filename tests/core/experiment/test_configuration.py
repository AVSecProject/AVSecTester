"""Configuration is loaded through its public constructors and validation API."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml

from avsectester.attacks import Attack
from avsectester.closed_loop.avstacks import DrivingAdapter
from avsectester.closed_loop.hooks import HookSet
from avsectester.closed_loop.timing import HistoryRequirement, SensorTiming, TimingConfiguration
from avsectester.data_types import Observation
from avsectester.datasets.implemented.carla import CarlaRecipe, PrescribedMotion
from avsectester.datasets.implemented.carla.scripted_driving import AheadOfEgo, Maneuver, ScriptedDriving, SetSpeed
from avsectester.evaluation.implemented.general import DrivingMetrics
from avsectester.experiment import (
    Experiment, ExperimentConfiguration, load_configuration, load_selection_configuration,
)
from avsectester.segments import SegmentFile
from avsectester.selection.implemented.general import WindowSelector
from avsectester.type_paths import configuration_value
from tests.fakes import (
    ConstantAVStack, MemoryDataset, MemorySimulator, MinimalAttack, actor_state,
    dataset_segments, write_test_segments,
)

if TYPE_CHECKING:
    import pathlib as annotation_paths
    from collections.abc import Hashable as AnnotationOption


@dataclass(frozen=True)
class SummaryOption:
    size: int = 2


def test_describe_configuration():
    parameters = {
        "path": Path("assets/face.png"), "integer": np.int64(3),
        "array": np.arange(6, dtype=np.float32).reshape(2, 3),
        "option": SummaryOption(), "tuple": (1, 2),
    }
    dataset = MemoryDataset()
    configuration = ExperimentConfiguration(
        dataset, MemorySimulator(), DrivingAdapter(lambda seed: ConstantAVStack()),
        {"probe": MinimalAttack(assets=parameters)}, segments=dataset_segments(dataset))
    summary = configuration.describe_configuration()
    assert summary["dataset"] == {"type": "tests.fakes:MemoryDataset", "scenarios": ["scene"]}
    saved = summary["attacks"]["probe"]["parameters"]["assets"]
    assert saved == {
        "path": "assets/face.png", "integer": 3, "tuple": [1, 2],
        "array": {"array_dtype": "<f4", "array_shape": [2, 3],
                  "sha256": "e2c0a71510b5394df7773b63fb5f54372b84c3564e67811bde7d665be227976d"},
        "option": {"type": f"{SummaryOption.__module__}:SummaryOption",
                   "parameters": {"size": 2}},
    }
    assert type(saved["integer"]) is int
    invalid = replace(configuration, attacks={"probe": MinimalAttack(assets=float("nan"))})
    with pytest.warns(RuntimeWarning, match="Parameter compatibility is unverified"):
        description = invalid.describe_configuration()["attacks"]["probe"]
    assert description["parameters"] is None and description["parameters_verified"] is False


class NestedPathOptions:
    """A user component distinguishes ordinary strings from filesystem paths."""

    def __init__(self, path: str, source: str | Path):
        self.path = path
        self.source = source


class UserPathAttack(Attack):
    """A user attack declares its own path parameters without framework key names."""

    def __init__(self, source: Path, sources: Sequence[str | Path] = (),
                 untyped=None, payload: Any = None, settings: dict[str, Any] | None = None,
                 nested: NestedPathOptions | None = None, **options):
        self.source = source
        self.sources = sources
        self.untyped = untyped
        self.payload = payload
        self.settings = settings
        self.nested = nested
        self.options = options


class UnresolvedPathAttack(Attack):
    """An unresolved path annotation cannot safely identify filesystem inputs."""

    def __init__(self, source: "annotation_paths.Path"):
        self.source = source


class UnresolvedOptionAttack(Attack):
    """An unrelated forward reference does not hide a valid path annotation."""

    def __init__(self, source: str | Path, setting: "AnnotationOption" = None):
        self.source = source
        self.setting = setting


class SeededAVStack(ConstantAVStack):
    def __init__(self, seed=None):
        super().__init__()
        self.seed = seed


class DeviceOptions:
    """A user component with an explicit execution device."""

    def __init__(self, device="fallback"):
        self.device = device


class DeviceAttack(Attack):
    def __init__(self, device="fallback", nested=None):
        self.device = device
        self.nested = nested


class DeviceAVStack(ConstantAVStack):
    def __init__(self, device="fallback"):
        super().__init__()
        self.device = device


class AddSpeedHook:
    """A user-supplied YAML hook whose constructor option affects observations."""

    def __init__(self, amount=1.):
        self.amount = amount

    def __call__(self, value, context):
        return replace(value, ego_speed=value.ego_speed + self.amount)


def specification():
    return {
        "dataset": {"type": "tests.fakes:MemoryDataset"},
        "simulator": {"type": "tests.fakes:MemorySimulator"},
        "avstack": {"type": "tests.fakes:ConstantAVStack"},
        "attacks": {"probe": {"type": "tests.fakes:MinimalAttack"}},
        "segments": [],
    }


def test_carla_recipe_configuration_round_trip(tmp_path):
    trajectory = (actor_state((0., 0., 0.), 6.), actor_state((.6, 0., 0.), 6.))
    script = ScriptedDriving(
        ((0., 0., 0.), (10., 0., 0.)), 8.,
        maneuvers=(Maneuver(AheadOfEgo(2.), (SetSpeed(4.),)),),
    )
    recipe = CarlaRecipe({"ego": {}, "npcs": [{"spawn": 0}]}, 1, .1,
                        {"ego": PrescribedMotion(trajectory=trajectory), "npc:0": script})
    mapping = configuration_value(recipe)
    spec = specification()
    spec["dataset"] = {"type": "CarlaDataset", "options": {"recipes": {"scene": mapping}}}
    file = tmp_path / "experiment.yaml"
    file.write_text(yaml.safe_dump(spec))
    restored = load_configuration(file).dataset.native("scene")
    assert configuration_value(restored) == mapping


def test_load_configuration(tmp_path):
    spec = specification()
    loaded = load_configuration(spec)
    assert isinstance(loaded.dataset, MemoryDataset)
    assert isinstance(loaded.simulator, MemorySimulator)
    assert isinstance(loaded.avstack.factory(0), ConstantAVStack)
    seeded = specification()
    seeded["avstack"] = {"type": f"{__name__}:SeededAVStack"}
    assert load_configuration(seeded).avstack.factory(5).seed == 5
    seeded["avstack"]["options"] = {"seed": 1}
    with pytest.raises(ValueError, match="reserved"):
        load_configuration(seeded)
    assert isinstance(loaded.attacks["probe"], MinimalAttack)
    assert [(item.name, item.attack_name) for item in loaded.runs.treatments] == [
        ("clean", None), ("probe", "probe"),
    ]
    assert loaded.runs.repeats == 1
    assert load_configuration(loaded) is loaded

    attack_directory = tmp_path / "definitions"
    attack_directory.mkdir()
    (attack_directory / "attack.yaml").write_text(yaml.safe_dump({
        "type": f"{__name__}:UserPathAttack", "options": {"source": "texture.png"},
    }))
    spec["attacks"] = {"probe": "definitions/attack.yaml"}
    spec["runs"] = {"output": "results"}
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(spec))
    for source in (str(path), path):
        loaded = load_configuration(source)
        assert loaded.runs.output == tmp_path / "results"
        assert Path(loaded.attacks["probe"].source) == attack_directory / "texture.png"

    unknown = deepcopy(specification())
    unknown["unexpected"] = True
    with pytest.raises(ValueError, match="Unknown experiment keys"):
        load_configuration(unknown)
    missing = specification()
    missing["attacks"] = {}
    with pytest.raises(ValueError, match="at least one attack"):
        load_configuration(missing)
    several = specification()
    several["attacks"]["other"] = {"type": "tests.fakes:MinimalAttack"}
    assert set(load_configuration(several).attacks) == {"probe", "other"}
    with pytest.raises(ValueError, match="Treatment names must be unique"):
        load_configuration({**specification(), "runs": {"treatments": [
            {"name": "same"}, {"name": "same", "attack_name": "probe"}]}})
    with pytest.raises(ValueError, match="seeds must be a nonempty"):
        load_configuration({**specification(), "runs": {"seeds": []}})
    with pytest.raises(ValueError, match="references unknown attack"):
        load_configuration({**specification(), "runs": {"treatments": [
            {"name": "unknown", "attack_name": "absent"}]}})

    for repeats in (0, -1, True):
        with pytest.raises(ValueError, match="runs.repeats must be a positive integer"):
            load_configuration({**specification(), "runs": {"repeats": repeats}})
    repeated = {**specification(), "runs": {"repeats": 2}}
    with pytest.raises(ValueError, match="MemorySimulator does not support repeated runs"):
        load_configuration(repeated)
    repeated["simulator"] = {"type": "NuRecSimulator", "options": {"renderer": {"type": "NuRecRenderer"}}}
    with pytest.raises(ValueError, match="NuRecSimulator does not support repeated runs"):
        load_configuration(repeated)
    repeated["simulator"] = {"type": "CarlaSimulator", "options": {"client": {"rate": 10.}}}
    assert load_configuration(repeated).runs.repeats == 2
    repeated["simulator"] = {"type": "tests.fakes:MemorySimulator", "options": {"can_repeat_runs": True}}
    assert load_configuration(repeated).runs.repeats == 2
    with pytest.raises(ValueError, match="'repeat-0' is reserved for repeat directories"):
        load_configuration({**specification(), "runs": {"treatments": [{"name": "repeat-0"}]}})


def test_configuration_device():
    spec = specification()
    spec["device"] = "cpu"
    spec["avstack"] = {"type": f"{__name__}:DeviceAVStack"}
    spec["attacks"] = {"probe": {"type": f"{__name__}:DeviceAttack", "options": {
        "nested": {
            "inherited": {"type": f"{__name__}:DeviceOptions"},
            "explicit": {"type": f"{__name__}:DeviceOptions", "options": {"device": "cuda:1"}},
        },
    }}}
    configuration = load_configuration(spec)
    attack = configuration.attacks["probe"]
    assert attack.device == "cpu"
    assert attack.nested["inherited"].device == "cpu"
    assert attack.nested["explicit"].device == "cuda:1"
    assert configuration.avstack.factory(0).device == "cpu"

    explicit = deepcopy(spec)
    explicit.pop("device")
    explicit["avstack"]["options"] = {"device": "cpu"}
    explicit["attacks"]["probe"]["options"]["device"] = "cpu"
    explicit["attacks"]["probe"]["options"]["nested"]["inherited"]["options"] = {"device": "cpu"}
    assert configuration.configuration_summary == load_configuration(explicit).configuration_summary
    assert load_configuration({**spec, "device": "cuda:2"}).attacks["probe"].nested["explicit"].device == "cuda:1"
    assert load_configuration({**spec, "attacks": {"probe": attack}}).attacks["probe"] is attack
    without = deepcopy(spec)
    without.pop("device")
    assert load_configuration(without).attacks["probe"].device == "fallback"
    with pytest.raises(TypeError, match="device.*string"):
        load_configuration({**spec, "device": 0})
    with pytest.raises(ValueError, match="device.*nonempty"):
        load_configuration({**spec, "device": ""})


def test_constructor_paths(tmp_path):
    nurec = specification()
    nurec["simulator"] = {"type": "NuRecSimulator", "options": {"time_step": .1, "renderer": {
        "type": "avsectester.closed_loop.simulators.implemented.nurec:NuRecRenderer", "options": {
            "asset_directory": "../assets", "server_asset_directory": "../server-assets"}}}}
    yaml_path = tmp_path / "probe.yaml"
    yaml_path.write_text(yaml.safe_dump(nurec))
    renderer = load_configuration(yaml_path).simulator.renderer
    assert Path(renderer.asset_directory) == (tmp_path / "../assets").resolve()
    assert renderer.server_asset_directory == "../server-assets"

    absolute = str(tmp_path / "keep" / ".." / "weights.bin")
    uri = "https://example.test/weights.bin"
    options = {
        "source": "weights.bin",
        "sources": ["first.bin", uri, absolute],
        "untyped": "untyped.bin",
        "payload": "payload.bin",
        "settings": {"image": "ordinary.bin", "nested": {"path": "unchanged.bin"}},
        "nested": {
            "type": f"{__name__}:NestedPathOptions",
            "options": {"path": "ordinary-string.bin", "source": "nested.bin"},
        },
        "image": "extra.bin",
        "path": "extra-path.bin",
    }
    spec = specification()
    spec["attacks"] = {"probe": {"type": f"{__name__}:UserPathAttack", "options": options}}
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(spec))
    attack = load_configuration(path).attacks["probe"]
    assert Path(attack.source) == tmp_path / "weights.bin"
    assert Path(attack.sources[0]) == tmp_path / "first.bin"
    assert attack.sources[1:] == [uri, absolute]
    assert attack.untyped == "untyped.bin"
    assert attack.payload == "payload.bin"
    assert attack.settings == options["settings"]
    assert attack.nested.path == "ordinary-string.bin"
    assert Path(attack.nested.source) == tmp_path / "nested.bin"
    assert attack.options == {"image": "extra.bin", "path": "extra-path.bin"}

    spec["attacks"] = {"probe": {
        "type": f"{__name__}:UnresolvedOptionAttack",
        "options": {"source": "valid.bin", "setting": "unchanged.bin"},
    }}
    path.write_text(yaml.safe_dump(spec))
    attack = load_configuration(path).attacks["probe"]
    assert Path(attack.source) == tmp_path / "valid.bin"
    assert attack.setting == "unchanged.bin"

    spec["attacks"] = {"probe": {
        "type": f"{__name__}:UnresolvedPathAttack", "options": {"source": "unknown.bin"},
    }}
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="path annotation") as error:
        load_configuration(path)
    assert "at runtime" in str(error.value)

    spec = specification()
    spec["dataset"] = {"type": "CarlaDataset", "options": {"recipes": {}, "map_directory": "maps"}}
    path.write_text(yaml.safe_dump(spec))
    assert load_configuration(path).dataset.map_directory == tmp_path / "maps"


def test_bundled_configurations_load():
    for path in sorted((Path(__file__).resolve().parents[3] / "configs" / "runs").glob("*.yaml")):
        config = load_configuration(path)
        assert config.attacks
        assert isinstance(config.segments, SegmentFile) and config.scenario_segments
        Experiment.validate_configuration(config)


def test_bundled_selection_configurations_load():
    paths = sorted((Path(__file__).resolve().parents[3] / "configs" / "selection").glob("*.yaml"))
    assert paths
    for path in paths:
        assert load_selection_configuration(path).selection_configuration == yaml.safe_load(path.read_text())


def test_load_selection_configuration(tmp_path):
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(yaml.safe_dump({"type": "tests.fakes:MemoryDataset", "options": {
        "scenarios_error": "selection loading must not access the dataset",
    }}))
    path = tmp_path / "selection.yaml"
    specification = {
        "dataset": dataset.name, "simulator": {"type": "tests.fakes:MemorySimulator"},
        "selector": {"type": "WindowSelector", "options": {"decision_steps": 2}},
        "history": {"samples": 2}, "seed": 11,
    }
    path.write_text(yaml.safe_dump(specification))
    config = load_selection_configuration(path)
    assert isinstance(config.dataset, MemoryDataset)
    assert isinstance(config.simulator, MemorySimulator)
    assert config.selector == WindowSelector(2)
    assert config.history == HistoryRequirement(samples=2) and config.seed == 11
    assert config.split is None and config.deployment_ticks == 0
    assert config.timing == TimingConfiguration() and config.environment == {}
    assert config.selection_configuration == specification
    assert config.dataset_configuration == {"component": dataset.name, "sha256": sha256(dataset.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="Unknown segment selection keys.*unexpected"):
        load_selection_configuration({**specification, "dataset": str(dataset), "unexpected": True})


def test_timing_configuration():
    spec = specification()
    assert load_configuration(spec).runs.timing == TimingConfiguration()
    spec["runs"] = {"timing": {
        "decision_period_us": 100000, "planner_delay_us": 25000,
        "pose_reporting_interval_us": 20000, "force_gt_duration_us": 500000,
        "skip_driver_during_force_gt": False,
        "sensors": {"front": {"frame_interval_us": 33000, "shutter_duration_us": 17000}},
    }}
    config = load_configuration(spec)
    assert config.runs.timing == TimingConfiguration(
        100000, {"front": SensorTiming(33000, 17000)}, pose_reporting_interval_us=20000,
        planner_delay_us=25000, force_gt_duration_us=500000, skip_driver_during_force_gt=False)
    spec["runs"]["timing"]["unexpected"] = 1
    with pytest.raises(ValueError, match="Unknown runs.timing keys"):
        load_configuration(spec)
    del spec["runs"]["timing"]["unexpected"]
    spec["runs"]["timing"]["decision_period_us"] = 200000
    with pytest.raises(ValueError, match="decision_period_us must equal the dataset time grid"):
        load_configuration(spec)


def test_runs_parts():
    dataset = MemoryDataset(scenario_ids=("training", "testing"))
    unpartitioned = dataset_segments(dataset, max_segments=1)
    training, testing = unpartitioned
    segments = (replace(training, part="train"), replace(testing, part="test"))
    spec = {**specification(), "dataset": dataset, "segments": segments}
    assert load_configuration(spec).executed_parts == ("test",)
    chosen = load_configuration({**spec, "runs": {"parts": ["train", "test"]}})
    assert chosen.executed_parts == ("train", "test")
    assert chosen.execution_segments() == tuple(enumerate(segments))
    with pytest.raises(ValueError, match="parts absent.*validation"):
        load_configuration({**spec, "runs": {"parts": ["validation"]}})
    with pytest.raises(ValueError, match="runs.parts requires partitioned"):
        load_configuration({**spec, "segments": unpartitioned, "runs": {"parts": ["test"]}})
    assert load_configuration({**spec, "segments": unpartitioned}).execution_segments() == tuple(enumerate(unpartitioned))
    with pytest.raises(ValueError, match="must not contain duplicates"):
        load_configuration({**spec, "runs": {"parts": ["test", "test"]}})
    with pytest.raises(ValueError, match="not.*present|absent.*test"):
        load_configuration({**spec, "segments": segments[:1]})


def test_segments_configuration(tmp_path):
    dataset = MemoryDataset()
    segments = dataset_segments(dataset, max_segments=1)
    destination = tmp_path / "segments" / "selected.json"
    write_test_segments(destination, dataset, segments)
    spec = specification()
    spec["dataset"]["options"] = {"scenarios_error": "configuration must not access the dataset"}
    spec["segments"] = "../segments/selected.json"
    directory = tmp_path / "configs"
    directory.mkdir()
    path = directory / "experiment.yaml"
    path.write_text(yaml.safe_dump(spec))
    configuration = load_configuration(path)
    assert isinstance(configuration.segments, SegmentFile)
    assert configuration.segments.path == destination
    assert configuration.scenario_segments == segments
    assert load_configuration({**spec, "segments": segments}).scenario_segments == segments
    with pytest.raises(TypeError, match="segments must be a sequence"):
        load_configuration({**spec, "segments": 7})
    del spec["segments"]
    with pytest.raises(ValueError, match="requires 'segments'"):
        load_configuration(spec)


class TimeStepOptions:
    def __init__(self, time_step=7., decision_period_us=7000000):
        self.time_step = time_step
        self.decision_period_us = decision_period_us


def test_dataset_time_step_configures_simulator():
    spec = specification()
    spec["dataset"]["options"] = {"time_step": .2}
    spec["simulator"]["options"] = {"extra_sensors": {
        "nested": {"type": f"{__name__}:TimeStepOptions"},
    }}
    configuration = load_configuration(spec)
    assert configuration.simulator.time_step == .2
    assert configuration.simulator.extra_sensors["nested"].time_step == 7.
    assert configuration.simulator.extra_sensors["nested"].decision_period_us == 7000000
    spec["simulator"]["options"]["time_step"] = .1
    with pytest.raises(ValueError, match="dataset.time_step"):
        load_configuration(spec)
    with pytest.raises(ValueError, match="dataset.time_step"):
        replace(configuration, simulator=MemorySimulator(time_step=.1))


def test_hook_and_treatment_configuration(tmp_path):
    spec = specification()
    spec["hooks"] = [{"stage": "observation", "type": f"{__name__}:AddSpeedHook",
                      "options": {"amount": 3.}}]
    spec["runs"] = {"treatments": [
        {"name": "clean"},
        {"name": "attacked", "attack_name": "probe", "environment": {"world": {"weather": "rain"}}},
    ]}
    path = tmp_path / "hooks.yaml"
    path.write_text(yaml.safe_dump(spec))
    configuration = load_configuration(path)
    assert [(t.name, t.attack_name) for t in configuration.runs.treatments] == [
        ("clean", None), ("attacked", "probe")]
    assert configuration.runs.treatments[1].environment["world"]["weather"] == "rain"
    hooks = configuration.hooks(7)
    assert isinstance(hooks, HookSet) and hooks.seed == 7
    with MemorySimulator().create_runtime() as runtime:
        with hooks.session(runtime, ConstantAVStack()).activate() as session:
            runtime.reset()
            assert session.observe(Observation(0., 0, ego_speed=2.)).ego_speed == 5.

    topic = "/planning/trajectory"
    spec["hooks"][0]["stage"] = topic
    assert load_configuration(spec).hooks(7).hooks[0].stage == topic
    spec["runs"]["recording"] = {"topics": [topic]}
    with pytest.raises(ValueError, match="recording.topics requires modified or observed topics"):
        load_configuration(spec)


def test_metric_configuration():
    spec = specification()
    spec["evaluation"] = {"metrics": [{"type": "DrivingMetrics", "options": {"stop_speed": .2}}]}
    metrics = load_configuration(spec).evaluation.metrics
    assert len(metrics) == 1 and isinstance(metrics[0], DrivingMetrics)
    assert metrics[0].stop_speed == .2
    spec["avstack"] = {"type": "RuleBasedAVStack", "options": {
        "detector": {
            "type": "avsectester.closed_loop.avstacks.implemented.rule_based:YOLOXDetector",
            "options": {"weights_path": "unloaded-weights.pth"},
        },
    }}
    spec["evaluation"] = {"metrics": [{"type": "DetectionMetrics"}]}
    with pytest.raises(ValueError, match="DetectionMetrics requires detections"):
        load_configuration(spec)
