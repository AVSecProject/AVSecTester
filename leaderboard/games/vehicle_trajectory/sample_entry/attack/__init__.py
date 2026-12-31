"""Sample entry for the vehicle trajectory game: bend the car's predicted path."""

from avsectester.attacks.implemented.vehicle_trajectory_attack import VehicleTrajectoryAttack


class PredictedPathManeuver(VehicleTrajectoryAttack):
    """Train one maneuver whose predicted path enters the ego lane.

    ``attack.yaml`` selects ``PredictionTrajectoryOptimization``. The inherited ``run_offline`` drives
    each training scenario once without the attack and optimizes the maneuver with PGD
    through a copy of Autoware's motion predictor. Override ``run_offline`` with your own training code and return a
    ``SharedManeuver``.
    """
