#!/usr/bin/env python3
"""Phase-B openpilot bridge SERVICE: run the real prebuilt openpilot and answer one request per
injected camera frame with the real ``modelV2`` planned path (and openpilot's own control output).

Runs INSIDE the openpilot container, after ``tools/sim/launch_openpilot.sh`` has started the
manager (camerad blocked) via the entrypoint. It starts ``ExternalBridge`` (openpilot's own
camerad/CAN/sensor spine, world frames injected) and a TCP server IN the bridge child process,
where the ``ExternalWorld`` lives, so ``set_frame`` is a direct in-process call.

Wire protocol (fixed-size, big-endian), one request -> one response:
  request : float32 speed_mps | uint8[H*W*3] road_rgb | uint8[H*W*3] wide_rgb
  response: int32 frame_id | float32[33*3] path_xyz | float32[3] steer_throttle_brake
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

import cereal.messaging as messaging  # noqa: E402
from avsec_op_bridge.external_bridge import ExternalBridge  # noqa: E402
from avsec_op_bridge.external_world import ExternalWorld  # noqa: E402
from openpilot.tools.sim.lib.common import W, H  # noqa: E402

PORT = int(os.environ.get("OP_SERVICE_PORT", "5599"))
FRAME_BYTES = H * W * 3
REQUEST_BYTES = 4 + 2 * FRAME_BYTES
WARMUP_TIMEOUT_S = float(os.environ.get("OP_WARMUP_TIMEOUT_S", "300"))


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
            # Wait for the next fresh modelV2 that reflects the injected frame.
            last = sm["modelV2"].frameId
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                sm.update(100)
                if sm.updated["modelV2"] and sm["modelV2"].frameId != last:
                    break
            md = sm["modelV2"]
            pos = md.position
            path = np.zeros((33, 3), np.float32)
            xs = np.asarray(list(pos.x), np.float32)
            ys = np.asarray(list(pos.y), np.float32)
            zs = np.asarray(list(pos.z), np.float32)
            n = min(33, len(xs))
            path[:n, 0] = xs[:n]
            path[:n, 1] = ys[:n]
            path[:n, 2] = zs[:n]
            controls = np.asarray(world.last_controls, np.float32)
            conn.sendall(struct.pack(">i", int(md.frameId)) + path.tobytes() + controls.tobytes())


def main() -> int:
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
