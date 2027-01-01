---
template: home.html
hide: [navigation, toc]
---

## See it run

<div class="avs-gallery" data-label="Attack demos">
<figure class="avs-figure avs-gallery__panel" id="demo-stop-sign" data-tab="Stop sign patch">
  <video class="avs-video" muted loop playsinline controls preload="none"
         poster="assets/media/stop-sign-white-box.webp"
         aria-label="Side-by-side video of a clean run and a white-box attack run of the same stop-sign approach in a NuRec scene, with the rule-based driving system's stop-sign detections and a speed plot">
    <source src="assets/media/stop-sign-white-box.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Simulator:</strong> <a href="https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec">NuRec</a>, a reconstructed real-world drive<br>
  <strong>Driving system:</strong> rule-based, with the <a href="https://arxiv.org/abs/2107.08430">YOLOX</a> detector<br>
  <strong>Attack:</strong> adversarial patch on a stop sign (white-box, <a href="https://arxiv.org/abs/1706.06083">PGD</a>)<br>
  <strong>Setting:</strong> two bars above and below the word STOP,
  optimized in other scenes</figcaption>
</figure>

<figure class="avs-figure avs-gallery__panel" id="demo-vehicle-hiding" data-tab="Vehicle hiding">
  <video class="avs-video" muted loop playsinline controls preload="none"
         poster="assets/media/vehicle-hiding-patch.webp"
         aria-label="Side-by-side video of a clean run and an attacked run behind a car in a NuRec street scene, with the rule-based driving system's vehicle detections and a timeline of its actions">
    <source src="assets/media/vehicle-hiding-patch.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Simulator:</strong> <a href="https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec">NuRec</a>, a reconstructed real-world drive<br>
  <strong>Driving system:</strong> rule-based, with the <a href="https://arxiv.org/abs/2107.08430">YOLOX</a> detector<br>
  <strong>Attack:</strong> adversarial patch on the rear of the car ahead (white-box, Adam)<br>
  <strong>Setting:</strong> 0.96 m × 0.54 m patch, optimized in
  other scenes</figcaption>
</figure>

<figure class="avs-figure avs-gallery__panel" id="demo-vehicle-trajectory" data-tab="Vehicle trajectory">
  <video class="avs-video" muted loop playsinline controls preload="none"
         poster="assets/media/vehicle-trajectory.webp"
         aria-label="Side-by-side video of a clean run and an attacked run past a car in the next lane in a CARLA town, with a top view of the lanes and a timeline of Autoware's actions">
    <source src="assets/media/vehicle-trajectory.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Simulator:</strong> <a href="https://arxiv.org/abs/1711.03938">CARLA</a>, Town10<br>
  <strong>Driving system:</strong> <a href="https://autoware.org/">Autoware 1.9.0</a><br>
  <strong>Attack:</strong> maneuver of a car in the next lane that misleads the motion
  predictor (white-box, PGD)<br>
  <strong>Setting:</strong> at most 1 m and 5° from the
  normal motion, optimized on other roads. It works in 4 of 24 test cases</figcaption>
</figure>

<figure class="avs-figure avs-gallery__panel" id="demo-lidar-injection" data-tab="LiDAR: add a vehicle">
  <video class="avs-video" muted loop playsinline controls preload="none"
         poster="assets/media/lidar-injection.webp"
         aria-label="Side-by-side video of a clean run and a LiDAR spoofing run on an open lane in a CARLA town, with a top view of the LiDAR points and a timeline of Autoware's actions">
    <source src="assets/media/lidar-injection.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Simulator:</strong> <a href="https://arxiv.org/abs/1711.03938">CARLA</a>, Town10<br>
  <strong>Driving system:</strong> <a href="https://autoware.org/">Autoware 1.9.0</a><br>
  <strong>Attack:</strong> LiDAR spoofing that adds the points of a car<br>
  <strong>Setting:</strong> fake car parked in the lane, with
  point count and accuracy from published measurements</figcaption>
</figure>

<figure class="avs-figure avs-gallery__panel" id="demo-lidar-removal" data-tab="LiDAR: remove a vehicle">
  <video class="avs-video" muted loop playsinline controls preload="none"
         poster="assets/media/lidar-removal.webp"
         aria-label="Side-by-side video of a clean run and a LiDAR spoofing run toward a parked car in a CARLA town, with a top view of the LiDAR points and a timeline of Autoware's actions">
    <source src="assets/media/lidar-removal.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Simulator:</strong> <a href="https://arxiv.org/abs/1711.03938">CARLA</a>, Town10<br>
  <strong>Driving system:</strong> <a href="https://autoware.org/">Autoware 1.9.0</a>, at up to 30 km/h<br>
  <strong>Attack:</strong> LiDAR spoofing that scatters the points of a
  parked car<br>
  <strong>Setting:</strong> 1 MHz laser pulses, with the share of
  affected points from published measurements</figcaption>
</figure>

<figure class="avs-figure avs-gallery__panel" id="demo-radar-spoofing" data-tab="Radar: add a vehicle">
  <video class="avs-video" muted loop playsinline controls preload="none"
         poster="assets/media/radar-spoofing.webp"
         aria-label="Side-by-side video of a clean run and a radar spoofing run on an empty road in a CARLA town, with a timeline of Autoware's actions">
    <source src="assets/media/radar-spoofing.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Simulator:</strong> <a href="https://arxiv.org/abs/1711.03938">CARLA</a>, Town10<br>
  <strong>Driving system:</strong> <a href="https://autoware.org/">Autoware 1.9.0</a>, at up to 30 km/h and with its filter for radar objects
  closer than 80 m turned off<br>
  <strong>Attack:</strong> radar spoofing that adds the echoes of a car<br>
  <strong>Setting:</strong> fake car that stays 8 m ahead</figcaption>
</figure>

<figure class="avs-figure avs-gallery__panel" id="demo-gnss-spoofing" data-tab="GNSS: leave the lane">
  <video class="avs-video" muted loop playsinline controls preload="none"
         poster="assets/media/gnss-spoofing.webp"
         aria-label="Side-by-side video of a clean run and a GNSS spoofing run on a curved road in a CARLA town, with a top view of the lanes and a timeline of Autoware's actions">
    <source src="assets/media/gnss-spoofing.mp4" type="video/mp4">
  </video>
  <figcaption><strong>Simulator:</strong> <a href="https://arxiv.org/abs/1711.03938">CARLA</a>, Town10<br>
  <strong>Driving system:</strong> <a href="https://autoware.org/">Autoware 1.9.0</a>, with its optional GNSS localization turned on<br>
  <strong>Attack:</strong> GNSS spoofing that shifts the position to the
  right<br>
  <strong>Setting:</strong> 0.6 m offset that then grows by 10% per
  second</figcaption>
</figure>
</div>

## Why AVSecTester

An attack that fools a detector may not change how the vehicle drives. AVSecTester shows what
happens on the road, so you know which attacks matter and which defenses are worth building.

- **See the real consequence.** The driving system stays in the loop: its commands move the
  vehicle, and every new sensor frame follows from that motion. You see whether the vehicle stops,
  brakes or crashes. [Open-loop scores can miss this](https://arxiv.org/abs/2608.31029).
- **Test real driving systems.** Attack [Autoware 1.9.0](https://autoware.org/),
  [openpilot 0.10.4](https://github.com/commaai/openpilot) or NVIDIA
  [Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B), in CARLA towns or in real-world drives
  reconstructed with NuRec.
- **Start from working attacks.** Adversarial patches, adversarial driving maneuvers and LiDAR,
  radar and GNSS spoofing are ready to run. Use them as baselines or as a starting point.
- **Save engineering time.** One YAML file describes an experiment and one command runs it. The
  simulators, sensors, driving systems, logs and metrics are already connected.
- **Get results you can trust and compare.** Clean and attacked runs start from the same state and
  every run is logged. Evaluate it again, resume it or share it, and compare your attack with
  others on the [leaderboard](leaderboard/index.md).
- **Bring your own code.** Add your attack, driving system or metric in your own Python package,
  without changing the framework.

## How it works

<div class="avs-steps" markdown>

1. **Choose where to drive and what to test.** Use real-world drives reconstructed with NuRec or
   CARLA scenarios. Choose the AV stack under test: a supplied one or your own.
2. **Choose or build the attack and the defense.** Start from a supplied attack or write your own.
   It can act on the world, the sensors or the AV stack. Add a defense to see whether it helps.
3. **Run, evaluate and visualize.** One command drives every test scenario with and without the
   attack and writes metrics and an HTML report. Another one renders the runs as animations. Both
   read saved logs, so you can repeat them without a simulator.

</div>

```yaml
# configs/runs/nurec_stop_sign_patch_rule_based_2601.yaml, abridged
dataset:
  type: NuRecDataset            # 1. where to drive
simulator:
  type: NuRecSimulator
avstack:
  type: RuleBasedAVStack        #    what to test, or AlpamayoAVStack, or your own
attacks:
  noise_detector_pgd:
    type: StopSignPatchAttack   # 2. the attack, or your own
evaluation:
  metrics:
    - type: StopLineMetrics     # 3. what to measure
runs:
  treatments:
    - {name: clean, attack_name: clean}
    - {name: noise_detector_pgd, attack_name: noise_detector_pgd}
```

```bash
avsec run nurec_stop_sign_patch_rule_based_2601        # prepare the attack, drive and evaluate
avsec visualize nurec_stop_sign_patch_rule_based_2601  # render the runs as animations
avsec evaluate nurec_stop_sign_patch_rule_based_2601   # compute the metrics again from the logs
```

See [Experiments](docs/guides/experiments.md) and [Evaluation](docs/guides/evaluation.md).

## Architecture

<figure class="avs-figure avs-figure--diagram" markdown>
[![Framework diagram. Segment selection picks scenarios from the dataset. The attack prepares artifacts offline and acts online on the closed loop, in which the simulator sends sensor data to the AV stack and the AV stack sends driving commands back. The run log of the closed loop goes to evaluation, which writes metrics, reports and animations.](docs/assets/architecture.svg)](docs/assets/architecture.svg)
</figure>

### Supported components

<div class="avs-components" markdown>

**Closed-loop simulators:** [NuRec 26.01 and 26.04](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)
([3DGUT](https://arxiv.org/abs/2412.12507)) with [AlpaSim](https://github.com/NVlabs/alpasim) ·
[CARLA 1.0](https://arxiv.org/abs/1711.03938)<br>
**Sensors:** cameras · LiDAR · radar · GNSS<br>
**AV stacks:** modular, such as [Autoware 1.9.0](https://autoware.org/) ·
end-to-end, such as [Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B) ·
ADAS, such as [openpilot 0.10.4](https://github.com/commaai/openpilot)<br>
[Supported configurations](docs/concepts/architecture.md#supported-configurations)

</div>

## Before you try

- **Requirements.** Linux with NVIDIA GPUs, Docker Compose and the NVIDIA Container Toolkit.
  Experiments run in the supplied Docker images. NuRec scenes, NRE images and model weights are
  downloaded separately. The scenes need Hugging Face access. See
  [Installation](docs/getting-started/installation.md).
- **Status.** AVSecTester is an early research release. The supported simulator and
  driving-system combinations are listed in
  [Supported configurations](docs/concepts/architecture.md#supported-configurations).

## Responsible use

AVSecTester is intended for research, education and authorized security testing of autonomous
driving systems. Its attacks run in simulation and on recorded or reconstructed data.

- Do not use the attacks, or physical artifacts produced with them, against vehicles, road
  infrastructure or systems that you do not own or are not authorized to test, and never on
  public roads.
- Follow applicable laws and the terms of the datasets and models you use.
- If you find a vulnerability in a real system, report it to the affected vendor before publishing
  it.
- Results in simulation do not establish that a real vehicle is safe or unsafe. The software is
  provided under the MIT License, without warranty.

If you use AVSecTester in your work, please cite it:

```bibtex
@software{avsectester,
  author  = {{AVSecProject}},
  title   = {{AVSecTester}: Adversarial Security Testing for Autonomous Driving},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/AVSecProject/AVSecTester}
}
```

<div class="avs-attribution" markdown>

[MIT License](https://github.com/AVSecProject/AVSecTester/blob/main/LICENSE) ·
[GitHub](https://github.com/AVSecProject/AVSecTester)

Media on this page are rendered from the NVIDIA PhysicalAI Autonomous Vehicles NuRec dataset
(NVIDIA Corporation, NVIDIA Autonomous Vehicle Dataset License Agreement) and the CARLA simulator.

</div>
