#!/usr/bin/env python3
"""Build openpilot road + wide camera frames from a real NuRec scene recording (torch env).

Takes one frame of a scene's shipped `camera_front_wide_120fov.mp4` (the genuine 120deg sensor
recording) and reprojects it into openpilot's narrow road camera and wide camera (camera_fit.py).
Writes road.npy / wide.npy (+ previews) into the work dir. This is the real-data input for the
white-box attack; no renderer/GPU is needed for a single frame.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from camera_fit import build_openpilot_frames  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="scene camera_front_wide_120fov.mp4")
    ap.add_argument("--out", required=True, help="work dir for road.npy / wide.npy")
    ap.add_argument("--frame", type=int, default=30, help="frame index to extract")
    ap.add_argument("--hfov", type=float, default=120.0, help="scene camera horizontal FOV (deg)")
    ap.add_argument("--pitch", type=float, default=-26.0, help="mounting pitch to frame the road (deg)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        print(f"ERROR: could not read frame {args.frame} from {args.video}", file=sys.stderr)
        return 1
    native = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    road, wide = build_openpilot_frames(native, hfov_deg=args.hfov, pitch_deg=args.pitch)
    np.save(out / "road.npy", road)
    np.save(out / "wide.npy", wide)
    cv2.imwrite(str(out / "road.png"), cv2.cvtColor(road, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "wide.png"), cv2.cvtColor(wide, cv2.COLOR_RGB2BGR))
    print(f"[make_frame] native {native.shape} -> road/wide {road.shape} in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
