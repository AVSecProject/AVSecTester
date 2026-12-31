# Progress

This page tracks the work on the `object_hiding` branch. Last update: 2026-12-31.
Lists use `[x]` for finished work and `[ ]` for open work. The [TODO](TODO.md) page lists the
capabilities planned for the whole framework.

## Reasoning and planning attacks

The attacks train a patch against a camera policy's reasoning text or its planned trajectory.
The [stop-sign patch](../examples/stop-sign-patch.md) and the
[vehicle-hiding patch](../examples/vehicle-hiding-patch.md) support both.

- [x] **Interface.** `PolicyScoring` gives attacks access to reasoning logits, planned positions
  and repeated decisions without naming a driving system. Alpamayo binds all three.
- [x] **Shared optimization.** `avsectester.attacks.optimization.policy` holds the losses, the PGD
  run and the report. Each attack supplies its training decisions, patch rendering and goal.
- [x] **Planning target.** The target follows the recorded route from the ego's own speed.
- [x] **Reasoning refresh.** Planning training repeats the decisions with the current patch.
- [x] **Independence.** A test forbids attack code from importing a driving system. The lane-shift
  attack still imports openpilot scoring and is the one listed exception.
- [x] **Accuracy check.** On one decision with three seeds, planned positions matched the deployed
  Alpamayo within 1 to 2 cm on average over plans of 140 to 157 m. A step along the gradient
  lowered the loss from 2.05 to 1.85.
- [ ] **GPU runs.** None of the four attack and scenario combinations has been trained and driven
  with the shared code. The runs wait for enough GPU memory.
- [ ] **GPU memory.** Activations stay on the GPU. The peak was 38 GB while part of them was still
  moved to the CPU, and the peak without that is not measured. NuRec rendering needs about 5 GB
  more.
- [ ] **Speed.** One planning gradient step took 20 to 25 s with two noise seeds. The cause is not
  known.
- [ ] **Leaderboard sample.** Its stated 46 GB GPU was measured with activations moved to the CPU.

## Vehicle-hiding patch

### Alpamayo on NuRec

- [x] Reasoning attack before the shared code: 6 training decisions, 10 epochs. The mean loss fell
  from 25.0 to 11.0 and had not converged.
- [x] Driving result on 2 test scenes with 1 seed: the reasoning mentioned the vehicle in 80% of
  steps without a patch, 82.5% with the gray patch and 70% with the optimized patch. Speed and
  distance barely changed.
- [ ] Longer training with the shared code.

### Rule-based system on NuRec

- [x] Training scenes: the host was detected in 1 of 20 steps in one scene and in 14 of 20 in the
  other.
- [x] Held-out scenes: the host was still detected in 20 of 20 steps. The patch does not generalize
  from 2 training vehicles.
- [ ] Training with more vehicles.

### Hosted Autoware on CARLA

- [x] Autoware's camera detector receives images and reports the lead vehicle.
- [x] Optimization on the surrogate detector: mean confidence fell from 0.671 to 0.028 over 16
  views.
- [ ] Clean driving run. No Autoware driving run has completed yet. One attempt stopped because the
  start state differed from the prepared reference, and the cause is open.
- [ ] Driving runs with the gray and the optimized patch.

## Known effects of these changes

- The CARLA camera delivered red and blue swapped. This is fixed, so CARLA camera results from
  before the fix are not comparable.
- `PatchAttack` still shows only part of its texture on the default CARLA panel.
- Camera images need a large receive buffer on the host for hosted Autoware. A buffer that is set
  with `sysctl` lasts until the next reboot.

## Checks

- [x] Core tests in the CARLA and NuRec images, `ruff` and `mypy`.
- [ ] ROS tests in the Autoware image and the site build.
