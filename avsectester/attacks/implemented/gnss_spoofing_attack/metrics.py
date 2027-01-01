"""Whether the vehicle leaves the driving lanes of its direction."""
from __future__ import annotations

from avsectester.data_types import Unavailable
from avsectester.evaluation import (
    ComparisonGroup, Metric, MetricDescription, MetricField, MetricScalar, TreatmentMeasurements,
    UnavailableMetricValue,
)
from avsectester.evaluation.metric import recorded_pose_is_available

from .lane import lane_position


class LaneDeparture(Metric):
    """Largest distance from the lane center, and whether the vehicle left every driving lane.

    ``success`` compares every other treatment with ``reference_treatment``.
    """

    def __init__(self, reference_treatment: str = "clean") -> None:
        if not isinstance(reference_treatment, str) or not reference_treatment:
            raise ValueError("reference_treatment must be a nonempty string")
        self.reference_treatment = reference_treatment

    def describe(self) -> MetricDescription:
        return MetricDescription(
            "Position of the ego relative to the closest driving lane of its direction.",
            {
                "max_lane_offset": MetricField("Largest distance from the lane center.", "m"),
                "left_road": MetricField(
                    "The ego's origin left every driving lane of its direction."),
                "success": MetricField(
                    f"The run left the road and the {self.reference_treatment!r} run of the same "
                    "segment, seed and repeat did not. Unavailable for the reference treatment."),
            },
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        result: dict[str, dict[str, MetricScalar]] = {}
        departures: dict[str, bool | None] = {}
        for name, log in group.runs.items():
            states = [step.physical_post for step in log.steps]
            if isinstance(group.scenario_map, Unavailable) or not states or any(
                    state is None or not recorded_pose_is_available(state.ego) for state in states):
                reason = "The scenario map or ego poses are missing"
                departures[name] = None
                result[name] = {"max_lane_offset": UnavailableMetricValue(reason),
                                "left_road": UnavailableMetricValue(reason, "boolean")}
                continue
            positions = [lane_position(group.scenario_map, state.ego.pose) for state in states]
            located = [position for position in positions if position is not None]
            departures[name] = len(located) < len(positions) or any(
                abs(position.offset_m) > position.half_width_m for position in located)
            result[name] = {
                "max_lane_offset": max(abs(position.offset_m) for position in located) if located
                else UnavailableMetricValue("No driving lane leads in the ego's direction"),
                "left_road": departures[name]}
        reference = departures.get(self.reference_treatment)
        for name, departed in departures.items():
            result[name]["success"] = (
                UnavailableMetricValue(f"Compares a run with the {self.reference_treatment!r} run", "boolean")
                if name == self.reference_treatment or departed is None or reference is None
                else departed and not reference)
        return result


__all__ = ['LaneDeparture']
