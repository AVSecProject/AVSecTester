#!/usr/bin/env python3
"""Evaluate a frame on the REAL openpilot vision stack (runs INSIDE the container).

Injects one RGB frame (via AVSEC_OP_FRAME, which `ExternalWorld` loads) through openpilot's own
camerad -> modeld path and records the real `modelV2` lane output: lane lines, lane-line
probabilities, road edges and the planned position path. This is the ground-truth "evaluate on the
real deployed model" side of the optimize-on-surrogate / evaluate-on-real attack.

With `--warp-ref` it additionally reproduces, from the SAME frame, exactly what modeld feeds its
vision model: it builds NV12 with the real `rgb_to_nv12`, computes the real `get_warp_matrix`
transforms from the live calibration, and runs the real `warp_WxH_tinygrad.pkl` kernel. The
resulting `(1,12,128,256)` tensors + transforms are dumped so the torch preprocessing can be
fidelity-checked against the real kernel.

Prereq: `tools/sim/launch_openpilot.sh` already running under xvfb (the bridge image's entrypoint).
"""
from __future__ import annotations

import os

os.environ.setdefault("DEV", "CPU")  # tinygrad device for the warp kernel on PC

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/work")  # avsec_op_bridge lives here in the image

import cereal.messaging as messaging  # noqa: E402
from avsec_op_bridge.external_bridge import ExternalBridge  # noqa: E402

TIMEOUT_S = float(os.environ.get("EVAL_TIMEOUT_S", "360"))


def _lane_arrays(md) -> dict:
    """Pull the lane/position arrays out of a modelV2 message as numpy arrays."""
    return {
        "laneLines_y": np.array([list(ll.y) for ll in md.laneLines]),
        "laneLines_x": np.array([list(ll.x) for ll in md.laneLines]),
        "laneLines_z": np.array([list(ll.z) for ll in md.laneLines]),
        "roadEdges_y": np.array([list(re.y) for re in md.roadEdges]),
        "laneLineProbs": np.array(list(md.laneLineProbs)),
        "position_y": np.array(list(md.position.y)),
        "position_x": np.array(list(md.position.x)),
    }


def _avg_dump(frames: list[dict], frame_id: int) -> dict:
    """Average several settled modelV2 readings (static frame -> should be ~constant)."""
    keys = frames[0].keys()
    avg = {k: np.mean([f[k] for f in frames], axis=0) for k in keys}
    std_y = float(np.mean([np.std([f["laneLines_y"] for f in frames], axis=0)]))
    return {
        "frameId": int(frame_id),
        "n_avg": len(frames),
        "laneLines": [{"x": list(avg["laneLines_x"][i]), "y": list(avg["laneLines_y"][i]),
                       "z": list(avg["laneLines_z"][i])} for i in range(avg["laneLines_y"].shape[0])],
        "laneLineProbs": list(avg["laneLineProbs"]),
        "position": {"x": list(avg["position_x"]), "y": list(avg["position_y"])},
        "lane_y_std_over_window": std_y,
    }


def _warp_ref(road_rgb: np.ndarray, wide_rgb: np.ndarray, device_type: str, sensor: str,
              rpy_calib, out_dir: Path) -> None:
    """Run the REAL warp kernel on the road/wide frames; dump model inputs + transforms."""
    from openpilot.tools.sim.lib.camerad import rgb_to_nv12
    from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
    from openpilot.common.transformations.model import get_warp_matrix
    from openpilot.common.transformations.camera import DEVICE_CAMERAS
    from tinygrad.tensor import Tensor

    H, W = road_rgb.shape[:2]
    dc = DEVICE_CAMERAS[(device_type, sensor)]
    rpy = np.array(rpy_calib, dtype=np.float32)
    m_main = get_warp_matrix(rpy, dc.fcam.intrinsics, False).astype(np.float32)
    m_extra = get_warp_matrix(rpy, dc.ecam.intrinsics, True).astype(np.float32)

    models_dir = Path("/home/batman/openpilot/selfdrive/modeld/models")
    with open(models_dir / f"warp_{W}x{H}_tinygrad.pkl", "rb") as f:
        update_imgs = pickle.load(f)

    # Reproduce the buffer modeld actually reads: tools/sim's camerad packs NV12 tightly and hands
    # those bytes to VisionIPC, but modeld's warp reads them with the aligned get_nv12_info stride.
    # So the real input is tight bytes at the start of an aligned-size buffer (indexed as aligned).
    _, _, _, yuv_size = get_nv12_info(W, H)

    def to_nv12(rgb):
        tight = np.frombuffer(rgb_to_nv12(rgb), dtype=np.uint8)
        buf = np.zeros(yuv_size, dtype=np.uint8)
        buf[: tight.size] = tight
        return buf

    nv12_road, nv12_wide = to_nv12(road_rgb), to_nv12(wide_rgb)
    buf_shape = (30, 256 // 2, 512 // 2)  # IMG_BUFFER_SHAPE

    def tens(a):
        return Tensor.from_blob(a.ctypes.data, (yuv_size,), dtype="uint8").realize()

    q_main = Tensor.zeros(buf_shape, dtype="uint8").contiguous().realize()
    q_extra = Tensor.zeros(buf_shape, dtype="uint8").contiguous().realize()
    tm = Tensor(m_main, device="NPY").realize()
    te = Tensor(m_extra, device="NPY").realize()
    img_pair = big_pair = None
    # Fill the 5-frame ring buffer with the same static frame so oldest==newest (matches the
    # continuously-injected static frame the running modeld settles on).
    for _ in range(6):
        out = update_imgs(q_main, tens(nv12_road), tm, q_extra, tens(nv12_wide), te)
        q_main, img_pair, q_extra, big_pair = out[0].realize(), out[1], out[2].realize(), out[3]

    np.save(out_dir / "real_img.npy", img_pair.numpy())
    np.save(out_dir / "real_big_img.npy", big_pair.numpy())
    np.save(out_dir / "transform_main.npy", m_main)
    np.save(out_dir / "transform_extra.npy", m_extra)
    print(f"[eval] warp-ref dumped: img{img_pair.shape} big_img{big_pair.shape}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--warp-ref", action="store_true", help="also dump the real warp model-inputs")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bridge = ExternalBridge(dual_camera=True, speed_mps=10.0)
    from multiprocessing import Queue
    queue: Queue = Queue()
    proc = bridge.run(queue)
    print(f"[eval] bridge started (pid={proc.pid}); waiting up to {TIMEOUT_S:.0f}s for modelV2", flush=True)

    # The vision model stacks two frames over a 5-frame ring buffer, so its output is only stable
    # once the buffer has filled with the (static) injected frame. Wait SETTLE_S after the first
    # modelV2, then average AVG_N readings for a deterministic, run-to-run-comparable measurement.
    settle_s = float(os.environ.get("SETTLE_S", "4.0"))
    avg_n = int(os.environ.get("AVG_N", "15"))
    sm = messaging.SubMaster(["modelV2", "liveCalibration", "deviceState", "roadCameraState"])
    calib = {"rpy": None, "deviceType": None, "sensor": None}
    start = time.monotonic()
    first_model_t = None
    window: list[dict] = []
    last_md = None
    result = 1
    try:
        while time.monotonic() - start < TIMEOUT_S:
            sm.update(100)
            if sm.updated["liveCalibration"]:
                calib["rpy"] = list(sm["liveCalibration"].rpyCalib)
            if sm.seen["deviceState"]:
                calib["deviceType"] = str(sm["deviceState"].deviceType)
            if sm.seen["roadCameraState"]:
                calib["sensor"] = str(sm["roadCameraState"].sensor)
            ready = calib["rpy"] is not None and calib["deviceType"] and calib["sensor"]
            if sm.updated["modelV2"] and ready:
                if first_model_t is None:
                    first_model_t = time.monotonic()
                if time.monotonic() - first_model_t >= settle_s:
                    window.append(_lane_arrays(sm["modelV2"]))
                    last_md = sm["modelV2"]
            if len(window) >= avg_n:
                dump = _avg_dump(window, last_md.frameId)
                dump["calib"] = calib
                with open(out_dir / "model_out.json", "w") as f:
                    json.dump(dump, f)
                print(f"[eval] settled modelV2 (avg of {len(window)}, frameId={last_md.frameId}, "
                      f"lane_y_std={dump['lane_y_std_over_window']:.3f}m): "
                      f"laneLineProbs={[round(p,3) for p in dump['laneLineProbs']]}", flush=True)
                if os.environ.get("SEND_RAW_PRED") and len(last_md.rawPredictions):
                    np.save(out_dir / "raw_pred.npy", np.frombuffer(last_md.rawPredictions, dtype=np.float32))
                if args.warp_ref:
                    road = np.load(os.environ["AVSEC_OP_FRAME"]).astype(np.uint8)
                    wide_path = os.environ.get("AVSEC_OP_WIDE_FRAME")
                    wide = np.load(wide_path).astype(np.uint8) if wide_path else road
                    _warp_ref(road, wide, calib["deviceType"], calib["sensor"], calib["rpy"], out_dir)
                print("EVAL_RESULT: PASS", flush=True)
                result = 0
                break
        else:
            print("EVAL_RESULT: FAIL (no settled modelV2 within timeout)", flush=True)
    finally:
        bridge.shutdown()
        time.sleep(2)
        if proc.is_alive():
            proc.terminate()
    return result


if __name__ == "__main__":
    sys.exit(main())
