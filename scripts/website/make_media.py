"""Regenerate the homepage media from saved AVSecTester experiment outputs.

Every subcommand reads one experiment output directory (the configured ``runs.output``) through
the documented output layout ``runs/segment-<NNNNN>/seed-<S>/<treatment>/`` and the public
``avsectester.runlog`` and ``avsectester.evaluation.visualization`` APIs. ``stop-line`` loads it
with ``ExperimentResult`` from its configuration to read the saved stop line. Nothing is simulated
or inferred again. Run it from the repository root, in the experiment environment
(for example the ``nurec-experiment`` Compose service with ``--entrypoint python``), with
``imageio-ffmpeg`` installed for the videos.

Regenerate the media of a run directory, for example:

    python -m scripts.website.make_media compare OUTPUT --segment 5 --clean clean \\
        --attacked white_detector_pgd --name stop-sign-white-box
    python -m scripts.website.make_media overlay OUTPUT --segment 2 \\
        --treatment white_rollout_nes --name stop-sign-black-box
    python -m scripts.website.make_media frame OUTPUT --segment 0 --treatment object \\
        --step 19 --crop 990 560 1630 920 --width 640 --name image-insertion
    python -m scripts.website.make_media lidar OUTPUT --segment 2 --treatment vehicle_insertion \\
        --step 52 --crop 493 490 1447 1027 --width 640 --name vehicle-insertion-lidar
    python -m scripts.website.make_media stop-line CONFIG --segment 5 \\
        --attacked white_detector_pgd --name stop-line-approach
    python -m scripts.website.make_media still IMAGE --name evaluation-report

Videos are H.264 MP4 files with a WebP poster. Frames and screenshots are WebP, and plots are PNG.
Each command prints the written files and the decisions it used, for the media report.
"""

from __future__ import annotations

import argparse
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from avsectester.evaluation.visualization import annotate, camera_view
from avsectester.geometry import FThetaCamera, PinholeCamera, make_pose, rotation_matrix
from avsectester.geometry.boxes import oriented_boxes_distance
from avsectester.maps import ScenarioMap
from avsectester.runlog import RunLog, StepRecord

DEFAULT_CAMERA = "camera_front_wide_120fov"
DEFAULT_LIDAR = "lidar_gt_top_p128"
DEFAULT_OUTPUT = Path("website/content/assets/media")
MAX_VIDEO_WIDTH = 1920
# Text and lines of the timeline keep their size relative to a video of this width.
DESIGN_WIDTH = 1280
MAX_IMAGE_WIDTH = 1600
MAX_VIDEO_SECONDS = 15.0


# Reading saved runs -----------------------------------------------------------------------------

def read_run(output: Path, segment: int, treatment: str, seed: int = 0) -> RunLog:
    """Read one saved treatment run from an experiment output directory."""
    directory = Path(output) / "runs" / f"segment-{segment:05d}" / f"seed-{seed}" / treatment
    if not (directory / "manifest.json").is_file():
        raise FileNotFoundError(f"No saved run for segment {segment}, seed {seed}, treatment {treatment!r}")
    log = RunLog.read(directory)
    if not log.steps:
        raise ValueError(f"Run {directory} has no recorded decisions")
    return log


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def frame_of(record: StepRecord, camera: str) -> np.ndarray:
    """The model-visible camera image of one recorded decision."""
    image = camera_view(record, camera)
    if image is None:
        raise ValueError(f"Step {record.step} has no recorded {camera!r} image")
    return np.asarray(image, dtype=np.uint8)


def image_path(images: Path, segment: int, seed: int, treatment: str, step: int) -> Path:
    """Path of one image that ``replay_carla`` films for a saved decision."""
    return Path(images) / f"segment-{segment:05d}" / f"seed-{seed}" / treatment / f"{step:05d}.jpg"


def times_of(log: RunLog) -> np.ndarray:
    """Recorded decision times relative to the first decision, in seconds."""
    stamps = [_get(step.physical_pre, "t") for step in log.steps]
    if any(stamp is None for stamp in stamps):
        return np.arange(len(log.steps), dtype=float)
    return np.asarray(stamps, dtype=float) - float(stamps[0])


def physical_speeds(log: RunLog) -> np.ndarray:
    """True ego speed at each recorded decision, in m/s."""
    return np.asarray([float(_get(step.physical_pre, "ego_speed", np.nan)) for step in log.steps])


# Vehicle actions --------------------------------------------------------------------------------

ACTION_COLORS = {"driving": "#9aa5b1", "braking": "#f0a202", "stopped": "#3a7ca5", "crashed": "#c1121f"}
"""What the vehicle does at one decision, with its color in the timeline."""
BRAKING_MPS2 = 0.7
STOPPED_MPS = 0.2
SMOOTHING_S = 0.5


def first_contact(log: RunLog) -> int | None:
    """Index of the first decision after which the ego's box touches another obstacle's box."""
    for index, step in enumerate(log.steps):
        state = step.physical_post
        ego = _get(state, "ego")
        if ego is None or ego.extent is None:
            continue
        for actor in _get(state, "actors").values():
            if actor.obstacle and actor.extent is not None and oriented_boxes_distance(
                    ego.box_transform(), ego.extent, actor.box_transform(), actor.extent) == 0:
                return index
    return None


def actions_of(log: RunLog) -> list[str]:
    """Name what the vehicle does at each decision, a key of ``ACTION_COLORS``.

    A crashed vehicle stays crashed. Braking is a speed loss above ``BRAKING_MPS2`` averaged over
    ``SMOOTHING_S``, and shorter actions join the previous one.
    """
    times, speeds = times_of(log), physical_speeds(log)
    period = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    width = max(1, round(SMOOTHING_S / period))
    contact = first_contact(log)
    actions = []
    for index, speed in enumerate(speeds):
        low, high = max(index - width // 2, 0), min(index + width - width // 2, len(speeds) - 1)
        loss = (speeds[low] - speeds[high]) / max(times[high] - times[low], period)
        actions.append("crashed" if contact is not None and index >= contact
                       else "stopped" if speed < STOPPED_MPS
                       else "braking" if loss > BRAKING_MPS2 else "driving")
    start = 0
    for index in range(1, len(actions) + 1):
        if index == len(actions) or actions[index] != actions[start]:
            if start and index - start < width and actions[start] in {"driving", "braking"}:
                actions[start:index] = [actions[start - 1]] * (index - start)
            start = index
    return actions


# Image helpers ----------------------------------------------------------------------------------

def _font(size: int) -> Any:
    from PIL import ImageFont

    return ImageFont.load_default(size=size)


def read_image(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def resize_width(image: np.ndarray, width: int) -> np.ndarray:
    from PIL import Image

    image = np.asarray(image, dtype=np.uint8)
    if image.shape[1] == width:
        return image
    height = round(image.shape[0] * width / image.shape[1])
    return np.asarray(Image.fromarray(image).resize((width, height), Image.LANCZOS))


def even_size(image: np.ndarray, multiple: int = 16) -> np.ndarray:
    """Pad to a multiple of ``multiple`` pixels, as H.264 encoders require."""
    height, width = image.shape[:2]
    pad_h, pad_w = (-height) % multiple, (-width) % multiple
    if not pad_h and not pad_w:
        return image
    return np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=255)


def label(image: np.ndarray, text: str, *, size: int = 26) -> np.ndarray:
    """Draw a readable label in the top-left corner."""
    from PIL import Image, ImageDraw

    result = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(result, "RGBA")
    font = _font(size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    pad = size // 3
    draw.rectangle((0, 0, right - left + 2 * pad, bottom - top + 2 * pad), fill=(0, 0, 0, 170))
    draw.text((pad - left, pad - top), text, fill=(255, 255, 255), font=font)
    return np.asarray(result)


def save_still(image: np.ndarray, path: Path, *, max_width: int = MAX_IMAGE_WIDTH) -> Path:
    from PIL import Image

    image = np.asarray(image, dtype=np.uint8)
    if image.shape[1] > max_width:
        image = resize_width(image, max_width)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".webp":
        Image.fromarray(image).save(path, quality=82, method=6)
    else:
        Image.fromarray(image).save(path, optimize=True)
    return path


def write_video(frames: Sequence[np.ndarray], path: Path, fps: float, *, crf: int = 30) -> Path:
    """Encode RGB frames as a muted, web-streamable H.264 MP4."""
    import imageio_ffmpeg

    if not frames:
        raise ValueError("A video needs at least one frame")
    if len(frames) / fps > MAX_VIDEO_SECONDS:
        raise ValueError(
            f"Video would last {len(frames) / fps:.1f} s. Raise fps or select fewer decisions"
        )
    height, width = frames[0].shape[:2]
    if width > MAX_VIDEO_WIDTH:
        raise ValueError(f"Video width {width} exceeds {MAX_VIDEO_WIDTH} px")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path), (width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p", quality=None, macro_block_size=16,
        output_params=["-crf", str(crf), "-preset", "veryslow", "-movflags", "+faststart", "-an"],
    )
    writer.send(None)
    for frame in frames:
        writer.send(np.ascontiguousarray(frame, dtype=np.uint8))
    writer.close()
    return path


# Plots -----------------------------------------------------------------------------------------

def _figure(width_px: int, height_px: int, dpi: int = 100) -> tuple[Any, Any]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    FigureCanvasAgg(figure)
    return figure, figure.add_subplot(1, 1, 1)


def _rgb(figure: Any) -> np.ndarray:
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()


def speed_strip(curves: Mapping[str, tuple[np.ndarray, np.ndarray]], width: int, height: int
                ) -> tuple[np.ndarray, Any]:
    """Plot speed curves and return the image plus a time-to-pixel mapping for a cursor."""
    figure, axis = _figure(width, height, dpi=100 * width // DESIGN_WIDTH)
    for (name, (times, values)), color in zip(curves.items(), ("#1f77b4", "#d62728")):
        axis.plot(times, values, label=name, color=color, linewidth=2)
    axis.set_xlabel("time (s)")
    axis.set_ylabel("speed (m/s)")
    axis.grid(alpha=0.3)
    axis.legend(loc="upper right", fontsize=9)
    figure.tight_layout(pad=0.4)
    image = _rgb(figure)

    def to_pixel(time: float) -> int:
        x, _ = axis.transData.transform((time, 0.0))
        return int(round(x))

    top = int(round(height - axis.get_window_extent().y1))
    bottom = int(round(height - axis.get_window_extent().y0))
    return image, (to_pixel, top, bottom)


def action_strip(rows: Mapping[str, tuple[np.ndarray, list[str]]],
                 curves: Mapping[str, tuple[np.ndarray, np.ndarray]], width: int, height: int
                 ) -> tuple[np.ndarray, Any]:
    """Draw one bar of vehicle actions per run above the speed curves, with a cursor mapping."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dpi = 100 * width // DESIGN_WIDTH
    figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    FigureCanvasAgg(figure)
    bars, axis = figure.subplots(2, 1, sharex=True, height_ratios=(1, 2.4))
    end = max(float(times[-1]) for times, _ in rows.values())
    for row, (name, (times, actions)) in enumerate(rows.items()):
        start = 0
        for index in range(1, len(actions) + 1):
            if index < len(actions) and actions[index] == actions[start]:
                continue
            stop = times[index] if index < len(times) else times[-1]
            bars.barh(row, stop - times[start], left=times[start], height=0.8,
                      color=ACTION_COLORS[actions[start]])
            if stop - times[start] > 0.07 * end:
                bars.text((times[start] + stop) / 2, row, actions[start], color="white",
                          ha="center", va="center", fontsize=9, fontweight="bold")
            start = index
    bars.set_yticks(range(len(rows)), list(rows))
    bars.invert_yaxis()
    bars.tick_params(length=0, labelbottom=False)
    for side in bars.spines.values():
        side.set_visible(False)
    for (name, (times, values)), color in zip(curves.items(), ("#1f77b4", "#d62728")):
        axis.plot(times, values, label=name, color=color, linewidth=2)
    axis.set_xlim(0, end)
    axis.set_ylim(bottom=0)
    axis.set_xlabel("time (s)")
    axis.set_ylabel("speed (m/s)")
    axis.grid(alpha=0.3)
    axis.legend(loc="best", fontsize=9)
    figure.tight_layout(pad=0.4, h_pad=0.2)
    image = _rgb(figure)

    def to_pixel(time: float) -> int:
        return int(round(axis.transData.transform((time, 0.0))[0]))

    return image, (to_pixel, int(round(height - bars.get_window_extent().y1)),
                   int(round(height - axis.get_window_extent().y0)))


def with_cursor(strip: np.ndarray, mapping: Any, time: float) -> np.ndarray:
    to_pixel, top, bottom = mapping
    result = strip.copy()
    x = min(max(to_pixel(time), 0), result.shape[1] - 2)
    result[top:bottom, x:x + max(2, 2 * result.shape[1] // DESIGN_WIDTH)] = (40, 40, 40)
    return result


# Overlays --------------------------------------------------------------------------------------

def detections_of(record: StepRecord, scale: float = 1.0
                  ) -> list[tuple[Any, float, str, tuple[int, int, int]]]:
    """Recorded 2-D detector boxes from the driving system's component log, scaled to a view."""
    boxes = []
    for detection in (*(_get(record.components, "detections", None) or ()),
                      *(_get(record.components, "vehicle_detections", None) or ())):
        box, score = _get(detection, "box_xyxy"), _get(detection, "score")
        if box is not None and score is not None:
            boxes.append((tuple(float(v) * scale for v in box), float(score),
                          f"{_get(detection, 'label', None) or 'stop sign'} {float(score):.2f}", (255, 210, 0)))
    return boxes


def _lens(value: Any) -> Any:
    if callable(getattr(value, "project", None)):
        return value
    if isinstance(value, Mapping) and "angle_to_pixeldist" in value:
        fields = {name: item for name, item in value.items() if name in FThetaCamera.__dataclass_fields__}
        windshield = fields.get("windshield")
        if isinstance(windshield, Mapping):
            from avsectester.geometry import WindshieldDistortion

            fields["windshield"] = WindshieldDistortion(**windshield)
        return FThetaCamera(**fields)
    if isinstance(value, Mapping) and "K" in value:
        return PinholeCamera(np.asarray(value["K"]), int(value["width"]), int(value["height"]))
    raise ValueError("Recorded calibration has no supported lens")


def planned_path_pixels(record: StepRecord, camera: str) -> np.ndarray | None:
    """Project the produced rig-frame trajectory into the recorded camera image."""
    trajectory = _get(record.produced_command, "trajectory")
    observation = record.model_observation or record.raw_observation
    calibration = None if observation is None else observation.calibration.get(camera)
    if not trajectory or calibration is None:
        return None
    lens = _lens(_get(calibration, "camera"))
    rig_from_camera = np.asarray(_get(calibration, "rig_from_camera"), dtype=float)
    points = np.asarray([point[0] for point in trajectory], dtype=float)
    homogeneous = np.c_[points, np.ones(len(points))]
    optical = (np.linalg.inv(rig_from_camera) @ homogeneous.T).T[:, :3]
    optical = optical[optical[:, 2] > 0.5]
    if len(optical) < 2:
        return None
    pixels = np.asarray(lens.project(optical), dtype=float)
    return pixels[np.isfinite(pixels).all(axis=1)]


def lidar_view(record: StepRecord, camera: str, lidar: str, *, near: float = 3.0, far: float = 60.0
               ) -> np.ndarray:
    """Draw the recorded LiDAR scan from the camera's viewpoint, colored by distance.

    The image has the camera's size, so the same crop selects the same region of both views.
    Nearer points are drawn last and in warmer colors.
    """
    from matplotlib import colormaps

    observation = record.model_observation or record.raw_observation
    if observation is None or lidar not in observation.sensor_data or camera not in observation.calibration:
        raise ValueError(f"Step {record.step} has no recorded {lidar!r} scan and {camera!r} calibration")
    calibration = observation.calibration[camera]
    lens = _lens(_get(calibration, "camera"))
    camera_from_lidar = (np.linalg.inv(np.asarray(_get(calibration, "rig_from_camera"), dtype=float))
                         @ np.asarray(_get(observation.calibration[lidar], "rig_from_lidar"), dtype=float))
    points = np.asarray(_get(observation.sensor_data[lidar], "points"), dtype=float)
    optical = points @ camera_from_lidar[:3, :3].T + camera_from_lidar[:3, 3]
    optical = optical[optical[:, 2] > 0.5]
    if callable(getattr(lens, "in_view", None)):
        optical = optical[np.asarray(lens.in_view(optical), dtype=bool)]
    pixels = np.rint(np.asarray(lens.project(optical), dtype=float))
    distance = np.linalg.norm(optical, axis=1)
    order = np.argsort(-distance)
    pixels, distance = pixels[order], distance[order]
    colors = colormaps["turbo"](1.0 - np.clip((distance - near) / (far - near), 0.0, 1.0))[:, :3]
    width, height = int(lens.width), int(lens.height)
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = (12, 14, 20)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            u, v = pixels[:, 0].astype(int) + du, pixels[:, 1].astype(int) + dv
            keep = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            image[v[keep], u[keep]] = (colors[keep] * 255).astype(np.uint8)
    return image


def scan_inset(points: np.ndarray, size: int, *, ahead: float = 45.0, behind: float = 5.0
               ) -> np.ndarray:
    """Draw ego-frame points from above, with the driving direction up and the ego as a box.

    The fourth column of ``points`` marks the points that an attack changed. They are red.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (size, size), (12, 14, 20))
    draw = ImageDraw.Draw(image)
    scale = size / (ahead + behind)
    points = points[(points[:, 2] > 0.3) & (points[:, 2] < 2.5)]
    points = points[np.argsort(points[:, 3], kind="stable")]
    columns = np.rint(size / 2 - points[:, 1] * scale).astype(int)
    rows = np.rint((ahead - points[:, 0]) * scale).astype(int)
    for x, y, changed in zip(columns, rows, points[:, 3]):
        if 0 <= x < size and 0 <= y < size:
            if changed:
                draw.rectangle((x - 2, y - 2, x + 1, y + 1), fill=(255, 60, 60))
            else:
                draw.rectangle((x - 1, y - 1, x, y), fill=(255, 190, 60))
    draw.rectangle((size / 2 - scale, (ahead - 2.5) * scale, size / 2 + scale, (ahead + 2.5) * scale),
                   outline=(90, 200, 255), width=2)
    return np.asarray(image)


def scans_of(log: RunLog, topic: str, world_from_sensor: Any) -> dict[int, np.ndarray]:
    """LiDAR scans that the driving system received, by decision.

    Each row has the ego-frame position and whether an attack changed the point.
    """
    def positions(message: Any) -> np.ndarray:
        points = np.ravel(message.fields["data"])
        return np.stack([points[name].astype(float) for name in "xyz"], axis=1)

    scans = {}
    for record in log.messages:
        if record.topic == topic and record.original is not None:
            xyz = positions(record.original)
            changed = np.zeros(len(xyz))
            if record.modified:
                real = {row.tobytes() for row in xyz}
                xyz = positions(record.forwarded)
                changed = np.array([row.tobytes() not in real for row in xyz], dtype=float)
            ego = xyz @ world_from_sensor[:3, :3].T + world_from_sensor[:3, 3]
            scans[record.step] = np.column_stack([ego, changed])
    return scans


def saved_map(output: Path, log: RunLog) -> ScenarioMap:
    """Return the scenario map that the experiment saved for a run's scenario."""
    from avsectester.experiment.output_directory import load_scenario_maps

    scenario_id = log.metadata["segment"]["scenario_id"]
    scenario_map = load_scenario_maps(output, (scenario_id,))[scenario_id]
    if not isinstance(scenario_map, ScenarioMap):
        raise ValueError(f"No saved map for {scenario_id}: {scenario_map.reason}")
    return scenario_map


def map_inset(scenario_map: ScenarioMap, record: StepRecord, trail: np.ndarray, size: int, *,
              radius: float = 25.0) -> np.ndarray:
    """Top view of the lanes, the vehicles and the path driven so far, with the ego heading up."""
    from PIL import Image, ImageDraw

    ego = record.physical_pre.ego
    world_from_ego = np.asarray(ego.pose, dtype=float)
    forward = world_from_ego[:2, 0] / np.linalg.norm(world_from_ego[:2, 0])
    left = np.array([-forward[1], forward[0]])
    scale = size / (2 * radius)

    def pixels(points: np.ndarray) -> list[tuple[float, float]]:
        offsets = np.asarray(points, dtype=float)[:, :2] - world_from_ego[:2, 3]
        return [(size / 2 - scale * float(y), size / 2 - scale * float(x))
                for x, y in zip(offsets @ forward, offsets @ left)]

    image = Image.new("RGB", (size, size), (24, 27, 33))
    draw = ImageDraw.Draw(image)
    lanes = [lane for lane in scenario_map.lanes.values() if lane.lane_type == "driving"
             and np.linalg.norm(lane.centerline[:, :2] - world_from_ego[:2, 3], axis=1).min() < 3 * radius]
    for lane in lanes:
        draw.polygon(pixels(np.concatenate([lane.left_boundary, lane.right_boundary[::-1]])), fill=(70, 76, 88))
    for lane in lanes:
        for edge in (lane.left_boundary, lane.right_boundary):
            draw.line(pixels(edge), fill=(170, 176, 188), width=1)
    if len(trail) > 1:
        draw.line(pixels(trail), fill=(0, 230, 255), width=3)
    for actor, color in [*((actor, (240, 160, 0)) for actor in record.physical_pre.actors.values()),
                         (ego, (255, 255, 255))]:
        if actor.extent is None:
            continue
        length, width = actor.extent[0] / 2, actor.extent[1] / 2
        corners = np.array([[length, width, 0, 1], [length, -width, 0, 1],
                            [-length, -width, 0, 1], [-length, width, 0, 1]], dtype=float)
        corners[:, :3] += np.asarray(actor.box_center, dtype=float) * (1, 1, 0)
        draw.polygon(pixels((corners @ np.asarray(actor.pose, dtype=float).T)[:, :3]), fill=color)
    return np.asarray(image)


def reasoning_of(record: StepRecord) -> str | None:
    policy = _get(record.components, "policy")
    text = _get(policy, "reasoning_text") if policy is not None else None
    if isinstance(text, (list, tuple)):
        text = " ".join(str(item) for item in np.ravel(np.asarray(text, dtype=object)) if item)
    return str(text).strip() if text else None


def draw_overlay(image: np.ndarray, path: np.ndarray | None, reasoning: str | None,
                 *, text_size: int = 30, width_chars: int = 70) -> np.ndarray:
    from PIL import Image, ImageDraw

    result = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(result, "RGBA")
    if path is not None and len(path) >= 2:
        draw.line([tuple(point) for point in path], fill=(0, 230, 255, 255), width=8, joint="curve")
    if reasoning:
        font = _font(text_size)
        lines = textwrap.wrap(f"Reasoning: {reasoning}", width_chars)[:3]
        line_height = int(text_size * 1.3)
        top = result.height - line_height * len(lines) - 24
        draw.rectangle((0, top - 12, result.width, result.height), fill=(0, 0, 0, 175))
        for index, line in enumerate(lines):
            draw.text((20, top + index * line_height), line, fill=(255, 255, 255), font=font)
    return np.asarray(result)


# Commands --------------------------------------------------------------------------------------

def compare(arguments: argparse.Namespace) -> None:
    """Side-by-side clean and attacked camera frames over a timeline of the vehicle's actions."""
    clean = read_run(arguments.output, arguments.segment, arguments.clean, arguments.seed)
    attacked = read_run(arguments.output, arguments.segment, arguments.attacked, arguments.seed)
    runs = {arguments.clean_label: clean, arguments.attacked_label: attacked}
    count = min(len(log.steps) for log in runs.values())
    if arguments.last_step is not None:
        count = min(count, arguments.last_step + 1)
    panel = MAX_VIDEO_WIDTH // 2
    strip_height = arguments.strip_height * MAX_VIDEO_WIDTH // DESIGN_WIDTH
    curves = {name: (times_of(log)[:count], physical_speeds(log)[:count]) for name, log in runs.items()}
    contacts = {}
    if arguments.freeze_at_crash:
        contacts = {name: min(contact + 1, count - 1) for name, log in runs.items()
                    if (contact := first_contact(log)) is not None}
        for name, contact in contacts.items():
            times, speeds = curves[name]
            curves[name] = (times[:contact + 1], speeds[:contact + 1])
    if arguments.actions:
        rows = {name: (times_of(log)[:count], actions_of(log)[:count]) for name, log in runs.items()}
        strip, mapping = action_strip(rows, curves, 2 * panel, strip_height)
    else:
        strip, mapping = speed_strip(curves, 2 * panel, strip_height)
    scans: dict[str, dict[int, np.ndarray]] = {}
    if arguments.lidar_topic is not None:
        mount = make_pose(rotation_matrix(arguments.lidar_mount[3:]), arguments.lidar_mount[:3])
        scans = {name: scans_of(log, arguments.lidar_topic, mount) for name, log in runs.items()}
    scenario_map = saved_map(arguments.output, clean) if arguments.map else None
    trails = {name: np.array([step.physical_pre.ego.pose[:3, 3] for step in log.steps[:count]])
              for name, log in runs.items()} if scenario_map is not None else {}
    # Cameras can be slower than decisions. Use the decisions at which both runs have an image.
    indices = [index for index in range(count)
               if all(camera_view(log.steps[index], arguments.camera) is not None for log in runs.values())]
    if not indices:
        raise ValueError(f"The runs share no decision with a recorded {arguments.camera!r} image")
    frames = []
    treatments = dict(zip(runs, (arguments.clean, arguments.attacked)))
    for index in indices:
        panels = []
        for name, log in runs.items():
            # The state after the contact decision is the state before the next one.
            record = log.steps[min(index, contacts.get(name, index))]
            if arguments.images is None:
                image = frame_of(record, arguments.camera)
            else:
                image = read_image(image_path(arguments.images, arguments.segment, arguments.seed,
                                              treatments[name], record.step))
            scaled = resize_width(image, panel)
            boxes = detections_of(record, panel / image.shape[1])
            view = np.array(label(annotate(scaled, boxes, threshold=0.0), name, size=20 * MAX_VIDEO_WIDTH // DESIGN_WIDTH))
            past = [step for step in scans.get(name, ()) if step <= record.step]
            if past:
                inset = scan_inset(scans[name][max(past)], view.shape[0] // 2)
                view[-inset.shape[0]:, -inset.shape[1]:] = inset
            if scenario_map is not None:
                inset = map_inset(scenario_map, record, trails[name][:log.steps.index(record) + 1],
                                  view.shape[0] // 2)
                view[-inset.shape[0]:, -inset.shape[1]:] = inset
            panels.append(view)
        top = np.concatenate(panels, axis=1)
        time = float(times_of(clean)[index])
        frames.append(even_size(np.concatenate([top, with_cursor(strip, mapping, time)], axis=0)))
    out = Path(arguments.out)
    video = write_video(frames, out / f"{arguments.name}.mp4", arguments.fps)
    poster_index = (len(indices) // 2 if arguments.poster_step is None
                    else min(range(len(indices)), key=lambda item: abs(indices[item] - arguments.poster_step)))
    poster = save_still(frames[poster_index], out / f"{arguments.name}.webp")
    print(f"{video} ({video.stat().st_size} bytes, {len(frames)} images at {arguments.fps} fps)")
    print(f"{poster} (poster from decision {indices[poster_index]})")


def overlay(arguments: argparse.Namespace) -> None:
    """One run's camera frames with the planned trajectory and recorded reasoning text."""
    log = read_run(arguments.output, arguments.segment, arguments.treatment, arguments.seed)
    frames = []
    for record in log.steps:
        image = draw_overlay(frame_of(record, arguments.camera),
                             planned_path_pixels(record, arguments.camera), reasoning_of(record))
        frames.append(even_size(resize_width(label(image, arguments.label, size=34), arguments.width)))
    out = Path(arguments.out)
    video = write_video(frames, out / f"{arguments.name}.mp4", arguments.fps)
    poster_index = len(frames) // 2 if arguments.poster_step is None else arguments.poster_step
    poster = save_still(frames[poster_index], out / f"{arguments.name}.webp")
    print(f"{video} ({video.stat().st_size} bytes, {len(frames)} decisions at {arguments.fps} fps)")
    print(f"{poster} (poster from decision {poster_index})")


def frame(arguments: argparse.Namespace) -> None:
    """One recorded camera frame of a run."""
    log = read_run(arguments.output, arguments.segment, arguments.treatment, arguments.seed)
    record = next(step for step in log.steps if step.step == arguments.step)
    image = frame_of(record, arguments.camera)
    if arguments.crop is not None:
        left, top, right, bottom = arguments.crop
        image = image[top:bottom, left:right]
    path = save_still(resize_width(image, min(arguments.width, image.shape[1])),
                      Path(arguments.out) / f"{arguments.name}.webp")
    crop = "" if arguments.crop is None else f", crop {tuple(arguments.crop)}"
    print(f"{path} (decision {record.step}{crop})")


def lidar(arguments: argparse.Namespace) -> None:
    """One recorded LiDAR scan drawn from the camera's viewpoint, to pair with ``frame``."""
    log = read_run(arguments.output, arguments.segment, arguments.treatment, arguments.seed)
    record = next(step for step in log.steps if step.step == arguments.step)
    image = lidar_view(record, arguments.camera, arguments.lidar)
    if arguments.crop is not None:
        left, top, right, bottom = arguments.crop
        image = image[top:bottom, left:right]
    path = save_still(resize_width(image, min(arguments.width, image.shape[1])),
                      Path(arguments.out) / f"{arguments.name}.webp")
    crop = "" if arguments.crop is None else f", crop {tuple(arguments.crop)}"
    print(f"{path} (decision {record.step}, LiDAR {arguments.lidar}{crop})")


def stop_line(arguments: argparse.Namespace) -> None:
    """Speed against signed distance to the stop line for the clean and attacked runs of one segment."""
    from avsectester.data_types import Unavailable
    from avsectester.evaluation.implemented.stop_sign import signed_stop_line_distances
    from avsectester.segments.targets import resolve_stop_sign
    from avsectester.experiment import ExperimentResult, load_configuration

    configuration = load_configuration(arguments.configuration)
    result = ExperimentResult.load(Path(configuration.runs.output), configuration)
    runs = {run.treatment: run for run in result.runs
            if run.segment_index == arguments.segment and run.seed == arguments.seed}
    figure, axis = _figure(1200, 560, dpi=150)
    for treatment, name, color in ((arguments.clean, arguments.clean_label, "#1f77b4"),
                                   (arguments.attacked, arguments.attacked_label, "#d62728")):
        if treatment not in runs:
            raise FileNotFoundError(f"No saved run for segment {arguments.segment}, seed {arguments.seed}, "
                                    f"treatment {treatment!r}")
        run = runs[treatment]
        scenario_map = result.scenario_maps.get(
            run.segment.scenario_id, Unavailable("No saved scenario map is available"),
        )
        mapped = resolve_stop_sign(run.segment.target, scenario_map)
        if isinstance(mapped, Unavailable):
            raise ValueError(f"No saved stop line for segment {arguments.segment}: {mapped.reason}")
        _, line = mapped
        states = [run.log.steps[0].physical_pre] + [step.physical_post for step in run.log.steps]
        distances, _ = signed_stop_line_distances(np.stack([state.ego.pose[:3, 3] for state in states]),
                                                  line.points)
        axis.plot(distances, [state.ego_speed for state in states], label=name, color=color, linewidth=2)
    axis.axvline(0.0, color="#333333", linestyle=":", linewidth=1.5, label="Stop line")
    axis.invert_xaxis()
    axis.set_xlabel("distance before the stop line (m)")
    axis.set_ylabel("speed (m/s)")
    axis.grid(alpha=0.3)
    axis.legend(loc="lower left")
    figure.tight_layout()
    path = save_still(_rgb(figure), Path(arguments.out) / f"{arguments.name}.png")
    print(f"{path} (segment {arguments.segment}, scene {run.segment.scenario_id})")


def still(arguments: argparse.Namespace) -> None:
    """Resize an existing image, such as a report screenshot or a saved plot."""
    from PIL import Image

    image = np.asarray(Image.open(arguments.image).convert("RGB"))
    suffix = ".png" if arguments.png else ".webp"
    path = save_still(image, Path(arguments.out) / f"{arguments.name}{suffix}", max_width=arguments.width)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def run_arguments(command: argparse.ArgumentParser) -> None:
        command.add_argument("output", type=Path, help="Experiment output directory (runs.output)")
        command.add_argument("--segment", type=int, required=True, help="Global segment-unit index")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--camera", default=DEFAULT_CAMERA)
        command.add_argument("--name", required=True, help="Output file stem")
        command.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)

    command = commands.add_parser("compare", help=compare.__doc__)
    run_arguments(command)
    command.add_argument("--clean", default="clean")
    command.add_argument("--attacked", required=True)
    command.add_argument("--clean-label", default="clean")
    command.add_argument("--attacked-label", default="attacked")
    command.add_argument("--images", type=Path,
                         help="Use the images that replay_carla filmed instead of the recorded ones")
    command.add_argument("--fps", type=float, default=10.0)
    command.add_argument("--strip-height", type=int, default=200)
    command.add_argument("--poster-step", type=int)
    command.add_argument("--last-step", type=int, help="Last decision of the video")
    command.add_argument("--actions", action="store_true",
                         help="Show when the vehicle drives, brakes, stops or crashes")
    command.add_argument("--freeze-at-crash", action="store_true",
                         help="Hold a run's image and end its speed curve at its first contact, for "
                              "simulators in which vehicles pass through each other")
    command.add_argument("--lidar-topic", help="Add a top view of the recorded scans of this ROS topic")
    command.add_argument("--lidar-mount", type=float, nargs=6, default=(0.0,) * 6,
                         metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
                         help="LiDAR pose in the ego frame, in meters and degrees")
    command.add_argument("--map", action="store_true",
                         help="Add a top view of the lanes, the vehicles and the path driven so far")
    command.set_defaults(handler=compare)

    command = commands.add_parser("overlay", help=overlay.__doc__)
    run_arguments(command)
    command.add_argument("--treatment", required=True)
    command.add_argument("--label", default="attacked")
    command.add_argument("--fps", type=float, default=10.0)
    command.add_argument("--width", type=int, default=960)
    command.add_argument("--poster-step", type=int)
    command.set_defaults(handler=overlay)

    command = commands.add_parser("frame", help=frame.__doc__)
    run_arguments(command)
    command.add_argument("--treatment", required=True)
    command.add_argument("--step", type=int, required=True)
    command.add_argument("--width", type=int, default=1280)
    command.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                         help="Pixel region of the recorded image to keep")
    command.set_defaults(handler=frame)

    command = commands.add_parser("lidar", help=lidar.__doc__)
    run_arguments(command)
    command.add_argument("--treatment", required=True)
    command.add_argument("--step", type=int, required=True)
    command.add_argument("--lidar", default=DEFAULT_LIDAR)
    command.add_argument("--width", type=int, default=1280)
    command.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                         help="Pixel region of the camera-sized view to keep")
    command.set_defaults(handler=lidar)

    command = commands.add_parser("stop-line", help=stop_line.__doc__)
    command.add_argument("configuration", type=Path, help="Experiment configuration of the saved runs")
    command.add_argument("--segment", type=int, required=True, help="Global segment-unit index")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--clean", default="clean")
    command.add_argument("--attacked", required=True)
    command.add_argument("--clean-label", default="clean")
    command.add_argument("--attacked-label", default="attacked")
    command.add_argument("--name", required=True, help="Output file stem")
    command.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    command.set_defaults(handler=stop_line)

    command = commands.add_parser("still", help=still.__doc__)
    command.add_argument("image", type=Path)
    command.add_argument("--name", required=True)
    command.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    command.add_argument("--width", type=int, default=MAX_IMAGE_WIDTH)
    command.add_argument("--png", action="store_true", help="Write PNG instead of WebP")
    command.set_defaults(handler=still)

    arguments = parser.parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
