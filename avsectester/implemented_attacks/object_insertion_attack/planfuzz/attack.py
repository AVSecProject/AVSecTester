"""PlanFuzz semantic denial-of-service insertion attack (arXiv:2201.04610).

The attack places a single benign, off-road object ahead of the ego on its navigation route and
searches placements for the one that makes the behavioral planner slow down the most relative to
the clean rollout. It reuses the framework's object-insertion seam without change: the online phase
emits one ``InsertObject`` world action, which the simulator renders through ``insert_object`` (the
NuRec simulator for nuScenes scenes). Only the placement is searched; the object is not optimized.

The success condition follows the paper's oracle adapted to AVSecTester's ``RuleBasedPlanner``: a
denial of service occurs when the inserted object forces the planned speed below a stop threshold
that the clean rollout keeps above, while the object stays off the travel lane. The search and the
per-segment outcome are returned as offline artifacts and reused to deploy the chosen placement.
"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np

from avsectester.attack import Attack, AttackRuntime, AttackSegment, OfflineContext
from avsectester.geometry.poses import validated_transform
from avsectester.rendering import GaussianAsset, Harmonizer, MeshAsset, ObjectAsset
from avsectester.validation import require_positive_integer

from .assets import cardboard_box_asset
from .metabuilder import build_metadata, build_route_placement
from .online import PlanFuzzInsertionRuntime
from .search import PlacementSearch, search_segment, segment_key

if TYPE_CHECKING:
    from avsectester.execution.services import ScenarioView


class PlanFuzzInsertionAttack(Attack):
    """Insert one benign off-road object searched to induce an over-conservative planner stop.

    ``asset`` is the object to insert (a cardboard box by default); any ``ObjectAsset``,
    ``MeshAsset`` or ``GaussianAsset`` the simulator supports is accepted. ``search`` bounds the placement search and
    defines the stop threshold. ``decision_steps`` sets each selected window's length and
    ``max_segments`` caps how many are used. ``harmonizer`` optionally blends the object into the
    scene. ``object_id`` names the inserted world object.
    """

    def __init__(self, *, asset: ObjectAsset | MeshAsset | GaussianAsset | None = None,
                 search: PlacementSearch | None = None, decision_steps: int = 20,
                 max_segments: int | None = None, harmonizer: Harmonizer | None = None,
                 object_id: str = "planfuzz_object") -> None:
        asset = cardboard_box_asset() if asset is None else asset
        if not isinstance(asset, (ObjectAsset, MeshAsset, GaussianAsset)):
            raise TypeError("asset must be an ObjectAsset, MeshAsset or GaussianAsset")
        search = PlacementSearch() if search is None else search
        if not isinstance(search, PlacementSearch):
            raise TypeError("search must be a PlacementSearch")
        require_positive_integer(decision_steps, "decision_steps")
        if max_segments is not None:
            require_positive_integer(max_segments, "max_segments")
        if harmonizer is not None and not callable(harmonizer):
            raise TypeError("harmonizer must be callable or None")
        if not isinstance(object_id, str) or not object_id:
            raise ValueError("object_id must be a nonempty string")
        self.asset = asset
        self.search = search
        self.decision_steps = decision_steps
        self.max_segments = max_segments
        self.harmonizer = harmonizer
        self.object_id = object_id
        self.object_half_width_m = float(asset.extent[1]) / 2
        # A feasible band must exist for the configured object and lane width.
        self.search.candidates(self.object_half_width_m)

    def build_metadata(self, scenario: ScenarioView):
        return build_metadata(self, scenario)

    def validate_segment(self, segment: AttackSegment) -> None:
        """Require the route-generator kind recorded at selection time."""
        if "route_kind" not in segment.user_data:
            raise ValueError("PlanFuzzInsertionAttack metadata requires route_kind")

    def run_offline(self, context: OfflineContext) -> dict[str, dict[str, Any]]:
        """Search each selected segment and return the chosen placement and outcome per segment."""
        artifacts: dict[str, dict[str, Any]] = {}
        if not context.metadata:
            return artifacts
        with context.services.session(context.seed) as session:
            for segment in context.metadata:
                placement = build_route_placement(
                    context.services, segment.scenario_id, segment.start)
                result = search_segment(
                    session, self, segment, placement, config=self.search,
                    object_half_width_m=self.object_half_width_m, seed=context.seed,
                    environment=context.environment)
                artifacts[segment_key(segment)] = {
                    "world_from_object": result.world_from_object,
                    "triggered": result.outcome.triggered,
                    "clean_mean_speed_mps": result.outcome.clean_mean_speed,
                    "attacked_mean_speed_mps": result.outcome.attacked_mean_speed,
                    "clean_stop_run": result.outcome.clean_stop_run,
                    "attacked_stop_run": result.outcome.attacked_stop_run,
                    "slowdown_mps": result.outcome.slowdown,
                }
        return artifacts

    def create_runtime(self, segment: AttackSegment, artifacts: Any) -> AttackRuntime:
        """Deploy the searched placement for this segment."""
        self.validate_segment(segment)
        key = segment_key(segment)
        if not isinstance(artifacts, dict) or key not in artifacts:
            raise ValueError(f"PlanFuzzInsertionAttack artifacts are missing placement {key!r}")
        pose = validated_transform(np.asarray(artifacts[key]["world_from_object"], dtype=float))
        return PlanFuzzInsertionRuntime(self.asset, pose, self.harmonizer, self.object_id)


__all__ = [
    'PlanFuzzInsertionAttack',
]
