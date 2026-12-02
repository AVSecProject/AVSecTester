"""Stop-sign patch: an ego approaching a stop-sign-controlled lane.

Scenic samples the *scene configuration* (which lane, how far before the sign the
approach begins, scene parameters). It does not model the stop sign itself --- the
OpenDRIVE signal and its geometry are resolved on the AVSecTester side by
`scripts/scenario/materialize.py` (`read_opendrive`), where the sign becomes the
`patch_host`. The attack parameters below travel with the sampled scene and are written
into the attack metadata, so the attack never imports Scenic.

Run through `scripts/scenario/sample_scene.py`, which supplies `map` and samples N scenes.
"""

model scenic.domains.driving.model

# --- attack configuration (carried into AttackSegment.user_data / the run config) ---
param attack = "stop_sign_patch"        # the implemented attack this scene feeds
param patch_target = "stop_sign"        # which object is the patch host (resolved from the map)
param approach_m = Range(40, 60)        # begin the executable approach this far before the stop line
param hold_steps = 20                   # decisions held past the recorded stop
param patch_width_m = 0                 # 0 => use the sign's mapped width

# --- scene: place the ego on a driving lane; the lane carrying the stop sign is
#     resolved from the map on the AVSecTester side, so here we only choose a start. ---
ego = new Car on road
