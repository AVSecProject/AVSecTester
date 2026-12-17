"""AVSecTester <-> openpilot bridge (runs inside the openpilot container).

Phase A: a minimal `World` whose camera frames and ego speed are supplied externally, driven
through openpilot's own `SimulatorBridge` machinery so the real openpilot processes (modeld,
controlsd, calibrationd, ...) run unmodified. In later phases the frames/speed come from
AVSecTester (CARLA or NuRec) over the wire and the planned path / actuators are returned.
"""
