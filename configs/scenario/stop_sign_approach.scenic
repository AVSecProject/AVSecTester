"""Stop-sign patch scenario: an ego approaching a stop-sign-controlled lane.

This file is the attack-specific scenario. It selects an intersection carrying an OpenDRIVE
stop sign (signal type "206"), picks one of its incoming lanes --- each ends at a sign's stop
line --- and places the ego on that lane, ``approach_m`` before the intersection, facing the
sign. The sampled scene therefore satisfies the stop-sign patch attack's requirement: an ego
approaching a stop sign, within range, heading toward it.

The emitted scene parameters describe the scenario for the (general) pipeline:
  - ``stop_line_point``: the incoming lane's end = the stop line the ego approaches. The exact
    sign is the control whose stop line is at this point, resolved downstream from the map
    (Scenic exposes a signal's id/type but not its position).
  - ``candidate_signal_ids``: the map's stop-sign OpenDRIVE ids; the target is one of them. An
    id equals the CARLA landmark id and the ``read_opendrive`` control id.
  - ``attack`` and the approach parameters.

Run through ``scripts/scenario/sample_scene.py``, which supplies ``map`` and samples N scenes.
"""

model scenic.domains.driving.model

# --- scene geometry: an ego approaching a stop sign ---
stopIntersections = [i for i in network.intersections
                     if any(sig.type == "206" for sig in i.signals)]
require len(stopIntersections) > 0
intersection = Uniform(*stopIntersections)
approachLane = Uniform(*intersection.incomingLanes)   # each incoming lane ends at a stop line

approachDistance = Range(15, 45)                       # how far back the approach begins
require approachLane.centerline.length > approachDistance + 3   # the approach must fit the lane

stopLine = approachLane.centerline.end
ego = new Car following roadDirection from stopLine for -approachDistance

# --- emitted scene config (attack-specific; consumed by the general pipeline) ---
param attack = "stop_sign_patch"
param target_kind = "stop_sign"
param approach_behavior = "approach_and_stop"
param approach_m = approachDistance
param cruise_mps = 6
param hold_steps = 20
param patch_width_m = 0
param stop_line_point = [stopLine.x, stopLine.y]
param candidate_signal_ids = sorted({sig.openDriveID for i in stopIntersections
                                     for sig in i.signals if sig.type == "206"})
