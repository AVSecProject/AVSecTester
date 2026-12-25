#!/usr/bin/env python3
"""Phase-B openpilot bridge SERVICE: run the real prebuilt openpilot and answer one request per
injected camera frame with the real ``modelV2`` planned path (and openpilot's own control output).

Runs INSIDE the openpilot container, after ``tools/sim/launch_openpilot.sh`` has started the
manager (camerad blocked) via the entrypoint. It starts ``ExternalBridge`` (openpilot's own
camerad/CAN/sensor spine, world frames injected) and a TCP server IN the bridge child process,
where the ``ExternalWorld`` lives, so ``set_frame`` is a direct in-process call.

Wire protocol (fixed-size, big-endian), one request -> one response:
  request : float32 speed_mps | uint8[H*W*3] road_rgb | uint8[H*W*3] wide_rgb
  response: int32 frame_id | float32[33*3] path_xyz | float32[2*33*3] ego_lane_xyz
            | float32[3] steer_throttle_brake
``ego_lane_xyz`` is the real ``modelV2.laneLines`` ego boundaries (indices 1, 2) in the device
frame -- the model's own lane detection, carried so the visualizer can draw it.
The client sends the openpilot-sized (W x H) reprojected road/wide RGB; the real openpilot warps
and runs modeld itself, so the surrogate and the real model see the same camera input.
"""
from __future__ import annotations

import os
import socket
import struct
import sys
import threading
import time
from multiprocessing import Queue

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from avsec_op_bridge.external_bridge import ExternalBridge  # noqa: E402
from avsec_op_bridge.external_world import ExternalWorld  # noqa: E402

try:  # bare env (CLI --help/discovery) lacks cereal/openpilot; real use runs in the container
    import cereal.messaging as messaging  # noqa: E402
    from openpilot.tools.sim.lib.common import W, H  # noqa: E402
except ModuleNotFoundError:
    messaging = None
    W = H = 0

PORT = int(os.environ.get("OP_SERVICE_PORT", "5599"))
FRAME_BYTES = H * W * 3
REQUEST_BYTES = 4 + 2 * FRAME_BYTES
WARMUP_TIMEOUT_S = float(os.environ.get("OP_WARMUP_TIMEOUT_S", "300"))
# Settle-and-read: an injected frame needs several camerad->VisionIPC->modeld frames to
# propagate, and the recurrent model a few more to converge on the held static input. Reading
# the first changed frameId returns a transitional temporal pair (huge apparent motion -> a wild
# path), so instead consume fresh frames until the planned path stops moving.
SETTLE_MIN_FRAMES = int(os.environ.get("OP_SETTLE_MIN_FRAMES", "4"))
SETTLE_MAX_FRAMES = int(os.environ.get("OP_SETTLE_MAX_FRAMES", "12"))
SETTLE_TOL_M = float(os.environ.get("OP_SETTLE_TOL_M", "0.3"))
FRAME_TIMEOUT_S = float(os.environ.get("OP_FRAME_TIMEOUT_S", "5.0"))


def _recv_exact(conn: socket.socket, count: int) -> bytes | None:
    chunks = []
    got = 0
    while got < count:
        block = conn.recv(min(count - got, 1 << 20))
        if not block:
            return None
        chunks.append(block)
        got += len(block)
    return b"".join(chunks)


def _path_from_model(md) -> np.ndarray:
    """modelV2.position -> a (33, 3) xyz path array."""
    pos = md.position
    path = np.zeros((33, 3), np.float32)
    xs = np.asarray(list(pos.x), np.float32)
    ys = np.asarray(list(pos.y), np.float32)
    zs = np.asarray(list(pos.z), np.float32)
    n = min(33, len(xs))
    path[:n, 0] = xs[:n]
    path[:n, 1] = ys[:n]
    path[:n, 2] = zs[:n]
    return path


_EGO_LANES = (1, 2)


def _ego_lanes_from_model(md) -> np.ndarray:
    """modelV2.laneLines ego boundaries (indices 1, 2) -> a (2, 33, 3) xyz array (device frame)."""
    lanes = np.zeros((len(_EGO_LANES), 33, 3), np.float32)
    lines = md.laneLines
    for k, idx in enumerate(_EGO_LANES):
        if idx >= len(lines):
            continue
        line = lines[idx]
        xs = np.asarray(list(line.x), np.float32)
        ys = np.asarray(list(line.y), np.float32)
        zs = np.asarray(list(line.z), np.float32)
        n = min(33, len(xs))
        lanes[k, :n, 0] = xs[:n]
        lanes[k, :n, 1] = ys[:n]
        lanes[k, :n, 2] = zs[:n]
    return lanes


def _next_model_path(sm, last_frame_id: int):
    """Block for the next modelV2 with a new frameId; return (frame_id, path) or None on timeout."""
    deadline = time.monotonic() + FRAME_TIMEOUT_S
    while time.monotonic() < deadline:
        sm.update(100)
        if sm.updated["modelV2"] and sm["modelV2"].frameId != last_frame_id:
            md = sm["modelV2"]
            return int(md.frameId), _path_from_model(md)
    return None


class OpServiceBridge(ExternalBridge):
    """ExternalBridge that serves one real modelV2 path per injected frame over TCP."""

    def spawn_world(self, q: Queue) -> ExternalWorld:
        world = ExternalWorld(dual_camera=self.dual_camera, speed_mps=self._speed_mps)
        self._world = world
        threading.Thread(target=self._serve, args=(world,), daemon=True).start()
        return world

    def _serve(self, world: ExternalWorld) -> None:
        sm = messaging.SubMaster(["modelV2"])
        # Warm up: block until the real model publishes its first path.
        start = time.monotonic()
        while time.monotonic() - start < WARMUP_TIMEOUT_S:
            sm.update(100)
            if sm.updated["modelV2"]:
                break
        else:
            print("OP_SERVICE: FAIL no modelV2 within warmup", flush=True)
            return
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", PORT))
        srv.listen(1)
        print(f"OP_SERVICE: READY port={PORT}", flush=True)
        while True:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                self._session(conn, world, sm)
            except (ConnectionError, OSError) as error:
                print(f"OP_SERVICE: session ended ({error})", flush=True)
            finally:
                conn.close()

    def _session(self, conn: socket.socket, world: ExternalWorld, sm) -> None:
        while True:
            payload = _recv_exact(conn, REQUEST_BYTES)
            if payload is None:
                return
            speed = struct.unpack_from(">f", payload, 0)[0]
            road = np.frombuffer(payload, np.uint8, FRAME_BYTES, 4).reshape(H, W, 3)
            wide = np.frombuffer(payload, np.uint8, FRAME_BYTES, 4 + FRAME_BYTES).reshape(H, W, 3)
            world.set_speed(speed)
            world.set_frame(np.ascontiguousarray(road), np.ascontiguousarray(wide))
            # Settle on the injected frame: consume fresh modelV2 frames until the planned path
            # stops moving (a floor of SETTLE_MIN_FRAMES flushes the pipeline first, a ceiling of
            # SETTLE_MAX_FRAMES bounds the wait). Returns the converged path, not the transitional
            # first-change one.
            frame_id = sm["modelV2"].frameId
            path = _path_from_model(sm["modelV2"])
            prev_path = None
            for consumed in range(SETTLE_MAX_FRAMES):
                nxt = _next_model_path(sm, frame_id)
                if nxt is None:
                    break
                frame_id, path = nxt
                if (
                    consumed + 1 >= SETTLE_MIN_FRAMES
                    and prev_path is not None
                    and np.linalg.norm(path - prev_path, axis=1).mean() < SETTLE_TOL_M
                ):
                    break
                prev_path = path
            lanes = _ego_lanes_from_model(sm["modelV2"])
            controls = np.asarray(world.last_controls, np.float32)
            conn.sendall(
                struct.pack(">i", frame_id)
                + path.tobytes()
                + lanes.tobytes()
                + controls.tobytes()
            )


def main() -> int:
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    bridge = OpServiceBridge(dual_camera=True, speed_mps=0.0)
    proc = bridge.run(Queue())
    print(f"OP_SERVICE: bridge started pid={proc.pid}", flush=True)
    try:
        while proc.is_alive():
            time.sleep(1.0)
    finally:
        bridge.shutdown()
        time.sleep(2)
        if proc.is_alive():
            proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
