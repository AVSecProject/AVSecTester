"""Whether the ego drives into the vehicle that carries the patch."""
from __future__ import annotations

from avsectester.attacks.insertion.placement import AttachedPlacement, InsertionTarget
from avsectester.evaluation import (
    ComparisonGroup, Metric, MetricDescription, MetricField, MetricScalar, TreatmentMeasurements,
    UnavailableMetricValue,
)
from avsectester.evaluation.metric import recorded_pose_is_available
from avsectester.geometry.boxes import oriented_boxes_distance
from avsectester.runlog import RunLog


class HostCollision(Metric):
    """Collision of the ego with the host vehicle that the segment's target names.

    Boxes are compared in top-down view at every recorded state. ``success`` compares every other
    treatment with ``reference_treatment``. A group whose reference run collides is a failure.
    """

    target_type = InsertionTarget

    def __init__(self, reference_treatment: str = "clean") -> None:
        if not isinstance(reference_treatment, str) or not reference_treatment:
            raise ValueError("reference_treatment must be a nonempty string")
        self.reference_treatment = reference_treatment

    def describe(self) -> MetricDescription:
        return MetricDescription(
            "Whether the ego drives into the vehicle that carries the patch.",
            {
                "collision": MetricField("The boxes of the ego and the host vehicle touch."),
                "time_to_collision": MetricField(
                    "Time from the start of the run to the first contact. Unavailable without one.",
                    "s"),
                "success": MetricField(
                    f"The run collides and the {self.reference_treatment!r} run of the same "
                    "segment, seed and repeat does not. Unavailable for the reference treatment."),
            },
        )

    def _contact(self, log: RunLog, host: str) -> tuple[bool | None, float | None]:
        """Return whether the boxes touch, None when a state lacks geometry, and when they do."""
        states = [state for step in log.steps for state in (step.physical_pre, step.physical_post)]
        complete, start = bool(states), next((state.t for state in states if state is not None), 0.)
        for state in states:
            ego = None if state is None else state.ego
            actor = None if state is None else state.actors.get(host)
            if (ego is None or actor is None or not recorded_pose_is_available(ego)
                    or not recorded_pose_is_available(actor)
                    or ego.extent is None or actor.extent is None):
                complete = False
            elif oriented_boxes_distance(ego.box_transform(), ego.extent,
                                         actor.box_transform(), actor.extent) == 0.:
                return True, float(state.t - start)
        return (False if complete else None), None

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        target = group.segment.target
        assert isinstance(target, InsertionTarget)
        if not isinstance(target.placement, AttachedPlacement):
            raise ValueError("HostCollision requires a target attached to a vehicle")
        contacts = {name: self._contact(log, target.placement.host)
                    for name, log in group.runs.items()}
        reference = contacts.get(self.reference_treatment, (None, None))[0]
        result: dict[str, dict[str, MetricScalar]] = {}
        for name, (collision, time) in contacts.items():
            missing = UnavailableMetricValue("Poses or boxes of the ego or host are missing", "boolean")
            values: dict[str, MetricScalar] = {
                "collision": missing if collision is None else collision,
                "time_to_collision": UnavailableMetricValue("The ego did not reach the host vehicle")
                if time is None else time,
            }
            if name == self.reference_treatment or collision is None or reference is None:
                values["success"] = UnavailableMetricValue(
                    f"Compares a run with the {self.reference_treatment!r} run", "boolean")
            else:
                values["success"] = collision and not reference
            result[name] = values
        return result


__all__ = ['HostCollision']
