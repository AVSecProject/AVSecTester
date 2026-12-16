#!/usr/bin/env python3
"""Report the attack's effect on the REAL openpilot model (clean vs attacked modelV2).

Reads the two real-model evaluations (eval_real.py outputs) and reports the lateral shift the
perturbation induced in openpilot's own lane prediction and planned path. The success criterion is
the standard automated-lane-centering lane-departure threshold (0.735 m within the driver-reaction
window, "Dirty Road Can Attack", USENIX Sec 2021). Also saves a birds-eye lane plot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEPART_THRESH_M = 0.735  # highway lane-departure criterion (Sato et al., USENIX Sec 2021)
EGO_LANES = [1, 2]       # inner two lane lines bound the ego lane
NEAR = 20


def _load(p: Path):
    j = json.load(open(p))
    lane_y = np.array([ll["y"] for ll in j["laneLines"]])     # (4, 33)
    lane_x = np.array([ll["x"] for ll in j["laneLines"]])
    return lane_y, lane_x, np.array(j["position"]["y"]), np.array(j["position"]["x"]), j["laneLineProbs"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    data = Path(args.data)

    cy, cx, cpy, cpx, cprob = _load(data / "clean" / "model_out.json")
    ay, _, apy, apx, aprob = _load(data / "attacked" / "model_out.json")

    def ego_center(y):
        return float(y[EGO_LANES, :NEAR].mean())

    shift = ego_center(ay) - ego_center(cy)
    path_shift = float(apy[-1] - cpy[-1])
    print("=== White-box lane attack on the REAL openpilot model ===")
    print(f"  ego-lane center (near {NEAR} pts): clean={ego_center(cy):+.3f} m  "
          f"attacked={ego_center(ay):+.3f} m  SHIFT={shift:+.3f} m")
    print(f"  ego-left  lane y: clean={cy[1,:NEAR].mean():+.3f}  attacked={ay[1,:NEAR].mean():+.3f}")
    print(f"  ego-right lane y: clean={cy[2,:NEAR].mean():+.3f}  attacked={ay[2,:NEAR].mean():+.3f}")
    print(f"  planned path lateral @ horizon: clean={cpy[-1]:+.3f}  attacked={apy[-1]:+.3f}  "
          f"shift={path_shift:+.3f} m")
    print(f"  laneLineProbs: clean={[round(p,3) for p in cprob]}  attacked={[round(p,3) for p in aprob]}")
    ok = abs(shift) > DEPART_THRESH_M
    print(f"\n  lane-departure threshold {DEPART_THRESH_M} m -> "
          f"{'ATTACK SUCCESS' if ok else 'below threshold'} (|shift|={abs(shift):.3f} m)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 7))
        for lane in range(4):
            ax.plot(cy[lane], cx[lane], color="tab:blue", alpha=0.5,
                    label="clean lanes" if lane == 0 else None)
            ax.plot(ay[lane], cx[lane], color="tab:red", ls="--",
                    label="attacked lanes" if lane == 0 else None)
        ax.plot(cpy, cpx, color="tab:blue", lw=2, label="clean path")
        ax.plot(apy, apx, color="tab:red", lw=2, ls="--", label="attacked path")
        ax.set_xlabel("lateral y (m, +right)"); ax.set_ylabel("forward x (m)")
        ax.set_title(f"openpilot lane prediction\nreal-model ego shift {shift:+.2f} m")
        ax.invert_xaxis(); ax.legend(loc="upper right"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(data / "attack_report.png", dpi=110)
        print(f"  saved birds-eye plot: {data/'attack_report.png'}")
    except Exception as e:  # noqa: BLE001
        print(f"  (plot skipped: {e})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
