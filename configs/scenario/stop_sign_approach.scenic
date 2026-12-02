"""Stop-sign patch: an ego approaching a stop-sign-controlled lane.

Scenic owns the *scenario selection*: which stop sign (by its OpenDRIVE signal id), which
attack feeds on the scene, and the scene parameters (how far back the approach begins, the
cruise speed, the hold). It picks the sign from the map's OpenDRIVE signals (type "206") and
emits its ``openDriveID`` --- the same id CARLA landmarks and AVSecTester's ``read_opendrive``
use, so the sign Scenic chooses and the sign the attack resolves are the one object.

Scenic's driving domain does not expose a signal's position or controlled lane (its signal
parsing is a work in progress), so the ego spawn and the approach-and-stop route are resolved
on the AVSecTester side (`scripts/scenario/materialize.py`) from ``target_signal_id``. The
``ego`` here only satisfies the driving model; its pose is not used downstream. The attack
never imports Scenic --- it reads the labels materialize writes into the scenario metadata.

Run through `scripts/scenario/sample_scene.py`, which supplies ``map`` and samples N scenes.
"""

model scenic.domains.driving.model

# All OpenDRIVE stop-sign signals (type 206) on ordinary and connecting roads.
stopSignals = [signal for road in network.roads + network.connectingRoads
               for signal in road.signals if signal.type == "206"]
require len(stopSignals) > 0
targetSign = Uniform(*stopSignals)

# --- scenario selection + attack configuration (carried into the scene config) ---
param attack = "stop_sign_patch"            # the implemented attack this scene feeds
param target_kind = "stop_sign"             # the kind of object the attack targets
param target_signal_id = str(targetSign.openDriveID)   # which sign, by OpenDRIVE id
param approach_behavior = "approach_and_stop"          # ego route the materializer authors
param approach_m = Range(40, 60)            # begin the executable approach this far back
param cruise_mps = 6                        # approach cruise speed before braking
param hold_steps = 20                       # decisions held past the stop
param patch_width_m = 0                     # 0 => use the sign's mapped width

# The driving model requires an ego. Its pose is not used downstream (materialize derives the
# approach from target_signal_id), so place it generically to keep the sampled scene valid.
ego = new Car on road
