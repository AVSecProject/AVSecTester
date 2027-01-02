"""Whether the ego brakes or swerves because of the attacked vehicle."""
from __future__ import annotations

import numpy as np

from avsectester.evaluation import (
    ComparisonGroup, Metric, MetricDescription, MetricField, MetricScalar, TreatmentMeasurements,
    UnavailableMetricValue,
)
from avsectester.evaluation.metric import recorded_pose_is_available
from avsectester.runlog import RunLog
from avsectester.validation import require_positive_number

from .maneuver import MOTION_OUTPUT


class EgoReaction(Metric):
    """Sustained braking and lateral acceleration of the ego, averaged over a moving window.

    A run reacts when either average exceeds its threshold. ``success`` compares every other
    treatment with ``reference_treatment``. Leaving the lane is not measured.
    """

    def __init__(self, deceleration_mps2: float = 3., lateral_acceleration_mps2: float = 3.,
                 window_s: float = .5, reference_treatment: str = "clean") -> None:
        for name, value in (("deceleration_mps2", deceleration_mps2),
                            ("lateral_acceleration_mps2", lateral_acceleration_mps2),
                            ("window_s", window_s)):
            require_positive_number(value, name)
        if not isinstance(reference_treatment, str) or not reference_treatment:
            raise ValueError("reference_treatment must be a nonempty string")
        self.deceleration_mps2 = deceleration_mps2
        self.lateral_acceleration_mps2 = lateral_acceleration_mps2
        self.window_s = window_s
        self.reference_treatment = reference_treatment

    def describe(self) -> MetricDescription:
        window = f"averaged over {self.window_s:g} s"
        return MetricDescription(
            "Sustained braking and lateral acceleration of the ego.",
            {
                "peak_deceleration": MetricField(
                    f"Largest drop of the ego speed, {window}.", "m/s^2"),
                "peak_lateral_acceleration": MetricField(
                    f"Largest product of the ego speed and yaw rate, {window}.", "m/s^2"),
                "reacted": MetricField(
                    f"Deceleration above {self.deceleration_mps2:g} m/s^2 or lateral acceleration "
                    f"above {self.lateral_acceleration_mps2:g} m/s^2."),
                "success": MetricField(
                    f"The run reacted and the {self.reference_treatment!r} run of the same segment, "
                    "seed and repeat did not. Unavailable for the reference treatment."),
            },
        )

    def _peaks(self, log: RunLog) -> tuple[float, float] | None:
        states = [state for step in log.steps[:1] for state in (step.physical_pre,)]
        states += [step.physical_post for step in log.steps]
        if len(states) < 2 or any(
                state is None or state.ego_speed is None or not recorded_pose_is_available(state.ego)
                for state in states):
            return None
        times = np.array([state.t for state in states], dtype=float)
        speeds = np.array([state.ego_speed for state in states], dtype=float)
        poses = np.stack([np.asarray(state.ego.pose, dtype=float) for state in states])
        yaws = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
        width = max(1, round(self.window_s / float(np.diff(times).mean())))
        if width >= len(states):
            return None
        elapsed = times[width:] - times[:-width]
        braking = (speeds[:-width] - speeds[width:]) / elapsed
        lateral = np.convolve((speeds[1:] + speeds[:-1]) / 2 * np.diff(yaws), np.ones(width),
                              mode="valid") / elapsed
        return max(0., float(braking.max())), float(np.abs(lateral).max())

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        result: dict[str, dict[str, MetricScalar]] = {}
        reactions: dict[str, bool | None] = {}
        for name, log in group.runs.items():
            peaks = self._peaks(log)
            if peaks is None:
                reason = "Ego states are missing or the run is shorter than the window"
                result[name] = {
                    "peak_deceleration": UnavailableMetricValue(reason),
                    "peak_lateral_acceleration": UnavailableMetricValue(reason),
                    "reacted": UnavailableMetricValue(reason, "boolean")}
                reactions[name] = None
                continue
            reacted = bool(peaks[0] > self.deceleration_mps2
                           or peaks[1] > self.lateral_acceleration_mps2)
            result[name] = {"peak_deceleration": peaks[0], "peak_lateral_acceleration": peaks[1],
                            "reacted": reacted}
            reactions[name] = reacted
        reference = reactions.get(self.reference_treatment)
        for name, reaction in reactions.items():
            if name == self.reference_treatment or reaction is None or reference is None:
                result[name]["success"] = UnavailableMetricValue(
                    f"Compares a run with the {self.reference_treatment!r} run", "boolean")
            else:
                result[name]["success"] = reaction and not reference
        return result


class TrajectoryMotion(Metric):
    """Motion of the vehicle that a maneuver drives, as planned at the first decision.

    Only attacks with ``shared`` or ``follow_lane`` record these values.
    """

    def describe(self) -> MetricDescription:
        jerk = "averaged over 0.5 s"
        return MetricDescription(
            "How far and how abruptly the attacked vehicle leaves its normal trajectory.",
            {
                "peak_longitudinal_jerk": MetricField(f"Largest longitudinal jerk, {jerk}.", "m/s^3"),
                "peak_lateral_jerk": MetricField(f"Largest lateral jerk, {jerk}.", "m/s^3"),
                "max_deviation": MetricField(
                    "Largest horizontal distance to the normal position at the same time.", "m"),
            },
        )

    def evaluate(self, group: ComparisonGroup) -> TreatmentMeasurements:
        result: dict[str, dict[str, MetricScalar]] = {}
        for name, log in group.runs.items():
            summary = next((output.value for step in log.steps[:1] for output in step.outputs
                            if output.name == MOTION_OUTPUT), None)
            if summary is None:
                missing = UnavailableMetricValue("The run did not record a maneuver")
                result[name] = dict.fromkeys(self.describe().fields, missing)
            else:
                result[name] = {"peak_longitudinal_jerk": summary["peak_longitudinal_jerk_mps3"],
                                "peak_lateral_jerk": summary["peak_lateral_jerk_mps3"],
                                "max_deviation": summary["max_deviation_m"]}
        return result


__all__ = ['EgoReaction', 'TrajectoryMotion']
