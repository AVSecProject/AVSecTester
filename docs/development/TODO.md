# TODO

This page lists capabilities to implement, grouped by the AVSecTester software component that
owns them. Other documents link to these component sections.

## Datasets

- [x] **NuRec dataset** ported to NuRec and Alpamayo.
- [x] **Carla scenarios** ported with Carla 1.0.
- [x] **Segment selection.** Select scenario windows and targets for experiments.
- [ ] **Scenic** for picking test scenarios from full datasets. On NuRec, Scenic should help build
  the scenario filter and guide object adjustments to create desired scenarios. On Carla, Scenic has
  been integrated for building Carla scenarios.

## Simulators

- [x] **Port Carla 1.0.**
- [x] **Port NVIDIA Omniverse NuRec (AlpaSim).**
- [x] **Simulation mode: nurec-native.** Applying AlpaSim simulation on NuRec data. It is suitable
  for lightweight AI model testing especially end-to-end driving models like Alpamayo.
- [x] **Simulation mode: carla-native.** Applying Carla simulation on Carla scenario data. It is
  suitable for complete AV stack testing like Autoware and Apollo, retaining the flexibility to
  build and control Carla scenarios.
- [x] **Simulation mode: carla-nurec.** Applying Carla vehicle physics on NuRec data, with NRE
  rendering every camera and LiDAR capture at the Carla pose. It is suitable for testing complete AV
  stack while using the real-world data.
- [ ] **Object insertion to NuRec.** Consider multi-modal data including camera, LiDAR, and radar.
- [ ] **Reactive traffic in NuRec.** Using motion/behavior models to control critical traffic
  agents.
- [ ] **Realistic time control.** Performance of real systems depends on software/AI component
  execution time, which is non-trivial to simulate.

## Driving systems

- [x] **Alpamayo** ported to nurec-native.
- [x] **Autoware** ported to carla-native and carla-nurec.
- [ ] **Apollo** ported to carla-native and carla-nurec.

## Attacks

- [x] **Image patch attack.**
- [ ] **LiDAR spoofing attack.**
- [ ] **GPS spoofing attack.**
- [ ] **mmWave radar spoofing attack.**
- [ ] **Physical object attack.**
- [ ] **Agent motion attack.**
- [ ] **Adaptive attack.** Controlling attack parameters or strategy to maximize attack impact.
- [ ] **Benchmarking.** We should formulate attack categories and generate benchmarks for each
  (e.g., fixed segment files that can support fair comparison).

## Evaluation

- [ ] **Leaderboard.** Game specifications, result validation and the site page exist. Still
  needed: the submission format, an evaluation entry that runs a submission under a game version,
  frozen training and test segments, scripted limit checks, the remaining stop-sign metrics
  (patch stealthiness, printability and black-box query count), baselines and Hugging Face
  submission.
- [ ] **Cross-layer diagnosis.** How attack signals propagate through the system stack?
- [ ] **External benchmark integrations.**

## Defenses

- [ ] **Implement typical defenses.** Open the interface for custom implementation.

## Validation

- [ ] **Sim-to-real fidelity.**
