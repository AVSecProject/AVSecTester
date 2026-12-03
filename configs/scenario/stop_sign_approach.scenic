"""Stop-sign patch scenario: an ego approaching a stop-sign-controlled lane.

This is the attack-specific scenario *geometry*. Scenic can place the scene but cannot do the
attack's job (segment selection, patch optimization), so it carries no attack parameters --- it
selects an intersection that has an OpenDRIVE stop sign (signal type "206"), picks one of its
incoming lanes (each ends at a sign's stop line), and places the ego on that lane heading toward
the sign.

It emits only the scene:
  - the ego start pose (added by ``sample_scene.py``), the approach start;
  - ``stop_line_point``: the approached stop line (the incoming lane's end). The target sign is
    the control whose stop line is at this point, resolved downstream from the map.

Everything attack-related --- the selection window, hold, patch size, the attack itself --- lives
with the attack and its config, not here. Run through ``scripts/scenario/sample_scene.py``.
"""

model scenic.domains.driving.model

stopIntersections = [i for i in network.intersections
                     if any(sig.type == "206" for sig in i.signals)]
require len(stopIntersections) > 0
intersection = Uniform(*stopIntersections)
approachLane = Uniform(*intersection.incomingLanes)   # each incoming lane ends at a stop line

approachDistance = Range(15, 45)                        # vary where the approach begins on the lane
require approachLane.centerline.length > approachDistance + 3

stopLine = approachLane.centerline.end
ego = new Car following roadDirection from stopLine for -approachDistance

param stop_line_point = [stopLine.x, stopLine.y]        # the stop line the ego approaches
