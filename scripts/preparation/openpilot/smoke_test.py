#!/usr/bin/env python3
"""Phase-A smoke test: prove the prebuilt openpilot image produces a planned trajectory from
externally injected frames.

Run INSIDE the openpilot container, AFTER `tools/sim/launch_openpilot.sh` is started (manager with
camerad blocked). This starts `ExternalBridge` (feeds a static synthetic frame + fixed speed via
openpilot's own camerad/CAN/sensor path) and waits for `modelV2`; on success it prints the planned
path shape and a few points. Exits 0 on PASS, 1 on timeout.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TIMEOUT_S = float(os.environ.get("SMOKE_TIMEOUT_S", "360"))


def main() -> int:
    import argparse
    from multiprocessing import Queue

    argparse.ArgumentParser(description=__doc__).parse_args()
    import cereal.messaging as messaging
    from avsec_op_bridge.external_bridge import ExternalBridge

    bridge = ExternalBridge(dual_camera=True, speed_mps=10.0)
    queue: Queue = Queue()
    proc = bridge.run(queue)
    print(f"[smoke] ExternalBridge started (pid={proc.pid}); waiting up to {TIMEOUT_S:.0f}s for modelV2 ...", flush=True)

    # modelV2 is the goal; managerState/onroadEvents/selfdriveState/carState mirror openpilot's own
    # CI bridge test and let the heartbeat report exactly which processes fail to come up.
    sm = messaging.SubMaster(["modelV2", "managerState", "onroadEvents", "selfdriveState", "carState"])
    start = time.monotonic()
    last_beat = 0.0
    result = 1
    try:
        while time.monotonic() - start < TIMEOUT_S:
            sm.update(100)
            now = time.monotonic() - start
            if sm.updated["modelV2"]:
                md = sm["modelV2"]
                pos = md.position
                xs = list(pos.x)
                print(f"[smoke] GOT modelV2 after {now:.1f}s: frameId={md.frameId} "
                      f"n_points={len(xs)} x[:5]={[round(v,2) for v in xs[:5]]} "
                      f"y[:5]={[round(v,2) for v in list(pos.y)[:5]]}", flush=True)
                print("SMOKE_RESULT: PASS", flush=True)
                result = 0
                break
            if now - last_beat >= 15:
                last_beat = now
                procs = list(sm["managerState"].processes)
                not_running = [p.name for p in procs if p.shouldBeRunning and not p.running]
                running = [p.name for p in procs if p.running]
                events = [e.name for e in sm["onroadEvents"]]
                print(f"[smoke] ...waiting ({now:.0f}s) bridge_alive={proc.is_alive()} "
                      f"managerState_seen={sm.seen['managerState']} n_running={len(running)} "
                      f"state={sm['selfdriveState'].state} vEgo={sm['carState'].vEgo:.1f}", flush=True)
                print(f"[smoke]    not_running={not_running}", flush=True)
                print(f"[smoke]    onroadEvents={events}", flush=True)
                if len(running) <= 20:
                    print(f"[smoke]    running={running}", flush=True)
        else:
            print("SMOKE_RESULT: FAIL (no modelV2 within timeout)", flush=True)
    finally:
        bridge.shutdown()
        time.sleep(2)
        if proc.is_alive():
            proc.terminate()
    return result


if __name__ == "__main__":
    sys.exit(main())
