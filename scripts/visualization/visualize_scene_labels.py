"""Project FrameData actor boxes onto recorded NuRec camera images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from avsectester.closed_loop.simulators.base import SensorView
from avsectester.datasets.implemented.nurec import NuRecDataset
from avsectester.evaluations.visualization import draw_boxes3d, filmstrip, save_image
from avsectester.geometry.cameras import BODY_FROM_OPTICAL


def recorded_video_frame(path: str | Path, timestamps, timestamp: float):
    """Choose the nearest recorded sample by time, independently of decision positions."""
    import cv2

    times = np.asarray(timestamps, dtype=float)
    if not len(times) or timestamp < times[0] or timestamp > times[-1]:
        raise ValueError("Requested timestamp lies outside the recorded camera support")
    index = int(np.argmin(np.abs(times - timestamp)))
    video = cv2.VideoCapture(str(path))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = video.read()
    finally:
        video.release()
    if not ok:
        raise ValueError(f"Cannot read video frame {index} from {path}")
    return bgr[:, :, ::-1].copy()


def nurec_examples(usdz: Path, video: Path, output: Path, *, camera_id: str, samples: int) -> None:
    dataset = NuRecDataset([str(usdz)], camera_id=camera_id, time_step=.1)
    scenario = next(dataset.scenarios())
    timeline = dataset.frames(scenario.id)
    timestamps = dataset.camera_timestamps(scenario.id)
    calibration = dataset.cameras(scenario.id)[dataset.camera_id]
    camera, ego_from_sensor = calibration.camera, calibration.rig_from_camera
    positions = np.unique(np.linspace(0, len(timeline) - 1, samples).astype(int))
    images = []
    for position in positions:
        frame = timeline[int(position)]
        data = dataset.frame_data(scenario.id, frame)
        rgb = recorded_video_frame(video, timestamps, frame.timestamp)
        if data.ego is None:
            raise ValueError("NuRec frame has no true ego state")
        ego = data.ego
        actors = data.actors
        cam_from_world = np.linalg.inv(data.ego.pose @ ego_from_sensor)
        view = SensorView(camera_id, rgb, camera, cam_from_world,
                          actors, ego, frame.timestamp, frame.position,
                          sensor_from_world=BODY_FROM_OPTICAL @ cam_from_world)
        images.append(draw_boxes3d(rgb, view, actors=data.actors, max_distance=40.))
    save_image(filmstrip(images, cols=4), output / "labels_nurec.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usdz", type=Path, required=True, help="NuRec reconstruction archive")
    parser.add_argument("--video", type=Path, help="Matching recorded NuRec camera video")
    parser.add_argument("--camera", default="camera_front_wide_120fov")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("tmp/compare"))
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.video is None:
        parser.error("--usdz requires --video from the same scene and camera")
    nurec_examples(args.usdz, args.video, args.output, camera_id=args.camera, samples=args.samples)


if __name__ == "__main__":
    main()
