# Optimize attack artifacts

> **Audience:** Attack authors implementing an offline objective.
>
> **Outcome:** Reuse scoring, rendering and optimization tools, and report prepared artifacts.
>
> **Prerequisites:** [Attacks](attacks.md).

## Optimization interfaces

An attack supplies its sample selection, perturbation and objective. Algorithms do not choose
scenes, hosts or placement rules.

| Interface | Responsibility |
|---|---|
| `DataSource` | Map-style dataset: `__len__` and `__getitem__` provide `AdversarialSample` records |
| `Perturbation` | Initialize, apply, project, export and measure the smoothness of a candidate |
| `Scorer` | `target_scores(images, targets)` returns one score per input |
| `OptimizationObjective` | Convert scores into losses |
| `GradientOptimizer` | Run the algorithm and return `OptimizationResult` |

Each scorer defines which target records it accepts. Optimizers forward each sample's `target`
unchanged. Detector scorers use `TargetSpec`.

`HideObject` minimizes a score. `SpoofObject` maximizes it. `HideBelowThreshold` minimizes only the
part of a score above a decision threshold minus a margin, for targets where one detection decides
the outcome. `HideLogOdds` lowers the log-odds of a confidence down to a target. Its gradient stays
useful for very confident detections. Objectives operate elementwise on score batches. Scores can
be detector confidence or a physical quantity such as distance. Pass a `monitor` callback to see
the initial variable at index 0, then each completed epoch or NES step. The callback receives a
tensor for `PGD` and `Adam` and a NumPy array for NES. `PGD` and `Adam` require a differentiable
score and raise `ValueError` if the target loss has no gradient path to the perturbation. A
connected path can have a zero gradient. `NES` uses score queries and treats the variable as a
NumPy array. Its perturbation's `init`, `project` and `export` take and return NumPy arrays, and
its scorer receives a list of the images that `apply` returns and returns one number per image. The
supplied `LinfImage` and `PatchPerturbation` are tensor-based and work with `PGD` and `Adam` only.
`PGD`'s `tv_weight` weights `Perturbation.smoothness`, which defaults to total variation of the
whole variable. A perturbation that realizes only part of it overrides the method. A
`SessionScorer` connects either path to a declared `DrivingAdapter` binding. [Driving-system
bindings](driving-systems.md) describes model integration. The [Python
API](../reference/python-api.md) lists signatures and optimizer constraints.

This self-contained example uses a local scorer and needs no model weights:

<!-- runnable -->
```python
import torch
from avsectester.attacks.optimization import (
    AdversarialSample, DataSource, HideObject, LinfImage, PGD, Scorer,
)
from avsectester.data_types import TargetSpec

class FixedImageSource(DataSource):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return AdversarialSample(torch.full((3, 8, 8), 0.5), TargetSpec((0, 0, 8, 8)))

class MeanIntensityScorer(Scorer):
    def target_scores(self, images, targets):
        if len(images) != len(targets):
            raise ValueError("Image and target batch lengths must match")
        return images.mean(dim=(1, 2, 3))

perturbation = LinfImage(epsilon=0.1, image_hw=(8, 8), device="cpu")
result = PGD(epochs=2, batch_size=1, step_size=0.01).run(
    FixedImageSource(), perturbation, MeanIntensityScorer(), HideObject())
assert result.delta.shape == (3, 8, 8)
assert torch.max(torch.abs(result.delta)).item() <= 0.1
```

`LinfImage` applies a bounded additive image change. `PatchPerturbation` renders texture colors
using the geometry supplied in each sample. The sample's target region belongs to the objective.
It is independent of the placement rule.

`PGD` takes steps of a fixed size. `Adam` adapts and then reduces its step size, which suits one
patch that is trained on many views. Its `accumulation` option averages several batches before
each update without using more memory.

`PGD` shuffles samples using `seed` and retains the final smaller batch. Images in one batch
must have equal dimensions. Random augmentations are redrawn in `DataSource.__getitem__`.
`OptimizationResult.history` records each epoch's mean sample objective, excluding TV.

`NES` uses `steps` because it optimizes one seeded dataset sample rather than traversing the
dataset. It scores candidate perturbations in groups of at most `batch_size` per query. Its
history has `steps + 1` entries, starting with the loss before any update.

## Use a driving-system scorer

Create a session inside the offline phase, select a declared scorer, and keep that session open
for calibration, updates and evaluation:

```python
from avsectester.attacks.optimization import HideObject, PGD, SessionScorer

# Requires OfflineContext context, a user DataSource and a Perturbation.
with context.services.session(context.seed) as session:
    scorer = SessionScorer(session, "rule_based.detection_confidence", require_grad=True,
                           input_format="BCHW float tensor [0,1]", device="cpu")
    result = PGD(epochs=10, batch_size=4).run(source, perturbation, scorer, HideObject())
```

Scorer declarations follow
[Driving-system bindings](driving-systems.md#components-and-scorers-for-offline-work).
Use [candidate rollouts](attacks.md#offline-phase) when the score depends on a planned trajectory or
physical response. For `NES`, implement a `Scorer` whose `target_scores` runs `session.rollout` for
each candidate on each training segment, passes the candidate as the request's `artifacts` and
returns one number per candidate computed from its run logs. The stop-sign
[black-box attack](../examples/stop-sign-patch.md#prepare-the-black-box-attack) follows this
pattern. The [vehicle trajectory attack](../examples/vehicle-trajectory.md#offline-phase) does the
same for the motion of a vehicle.

## Optimize a world object's texture

Capture a view with the object inserted. Pass its camera, `cam_from_world`, the placed object
sequence and `object_masks[object_id]` as `scene_visibility` to `plan_composite`. Composite
candidate colors over a clean render of the same frame. This works for composite and scene
insertion. When present, `SensorView.composition` retains the capture's background and plan.
In geometry occlusion mode, a clean view can build a plan through `composite_plan`.
The [Simulator guide](simulators.md#inserted-world-objects) describes these views.

Plans fix object geometry, so gradients reach surface colors only.

**Not yet implemented.** Shape optimization. See
[TODO](../development/TODO.md#attacks).

With a frame harmonizer, `SensorView.composition.background` is the harmonized nominal frame
on which deployment and differentiable composition overlay the editable texels. See
[Image harmonization](simulators.md#image-harmonization).

Differentiable harmonizers use the same floating-point computation during optimization and
deployment, followed by uint8 rounding for deployment. This example checks that equivalence and
backpropagates through `ExposureHarmonizer`:

<!-- runnable -->
```python
import numpy as np
import torch

from avsectester.closed_loop.simulators.base import SensorView
from avsectester.data_types import ActorState
from avsectester.geometry.cameras import BODY_FROM_OPTICAL, PinholeCamera
from avsectester.geometry.poses import make_pose, rotation_matrix
from avsectester.rendering import ExposureHarmonizer, ObjectAsset, PlacedObject

# In an attack, use a clean ClosedLoopSession.render(...).view instead of this synthetic view.
camera = PinholeCamera(np.array([[300., 0., 160.], [0., 300., 120.], [0., 0., 1.]]), 320, 240)
view = SensorView("front", np.full((240, 320, 3), 90, np.uint8), camera,
                  np.linalg.inv(BODY_FROM_OPTICAL), {}, ActorState(np.eye(4)), 0.0, 0)
face = np.full((64, 64, 4), 255, np.uint8)
asset = ObjectAsset.from_panel(face, category="sign", width_m=0.9, mount_height_m=1.0)
sign = PlacedObject(
    "sign", asset, make_pose(rotation_matrix([0., 0., 180.]), [8., 0., -1.5]),
    harmonizer=ExposureHarmonizer(reference="under", gain_range=(0.5, 0.5)),
)

plan = view.composite_plan([sign])
colors = (torch.as_tensor(face[..., :3]).permute(2, 0, 1).float() / 255).requires_grad_()
background = torch.as_tensor(view.data).permute(2, 0, 1).float() / 255
image = plan.composite(background, {("sign", 0): colors})
deployed = plan.apply(view.data).image
rounded = image.detach().permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
np.testing.assert_array_equal(deployed, rounded)
image.mean().backward()
assert colors.grad.abs().sum() > 0
```

Keep the asset's alpha when exporting colors. A surface's `nominal_texture` provides an
unchanged appearance reference when scene statistics should not depend on the optimized texture.
`Harmonizer` formulas, parameters and non-differentiable restrictions are described in
the [rendering API](../reference/python-api.md#avsectesterrenderingharmonizers).

## Offline reports

The framework does not record optimization outputs automatically. `PGD` and `NES` return
`history` and `final_score` in `OptimizationResult`. The attack decides which values, curves,
tables and images to record through `context.report` during its offline phase.

`report.json` contains `status`, `values`, `series`, `tables` and `images`. Values retain their
unit and description. Series retain coordinates, axis labels, units and description. Tables
retain rows, column descriptions and CSV filenames. Images retain descriptions and PNG
filenames. CSV column order is the union of row keys in first-appearance order. Auxiliary files
live below `files/`.

The offline HTML page expands tables with at most 20 rows and eight columns. Larger tables
are collapsible.

`context.report` collects measurements independently of returned artifacts. Each setter replaces an
item with the same name and kind. Names are shared across item kinds. Include units, descriptions
and table-column explanations so the saved report is understandable without opening the
implementation:

```python
report = context.report
report.set_value("training_segments", len(context.segments), unit="segments",
                 description="Segments used by this offline phase.")
report.set_series("confidence", objective_history, x_label="iteration",
                  y_label="Mean confidence", y_unit="ratio (0–1)",
                  description="Confidence measured before each update.")
report.set_table(
    "samples", [{"frame": 12, "distance_m": 20.0}],
    description="Captured training frames.",
    columns={"frame": "Recorded frame index.", "distance_m": "Distance to the line (m)."},
)
report.set_image("initial_texture", initial_texture, description="Initial texture.")
```

Read structured entries through `report.values[name].value`, `report.series[name].y`,
`report.tables[name].rows` and `report.images[name].pixels`. `report.directory` is the workspace for
additional files. It is `None` for in-memory output. The
[`OfflineReport` API](../reference/python-api.md#avsectesterattacksoffline_report) defines supported
values and name validation.

The framework persists partial reports on failure and restores completed reports during resume.
[Experiments](experiments.md) defines checkpoint behavior. The
[CLI reference](../reference/cli.md) describes output locations and the `evaluate` rebuild.

## Supplied optimization paths

`PatchOptimization` connects `PatchAttack` to driving scorers and candidate rendering.
`DetectorPatchOptimization` and `RolloutPatchOptimization` configure the stop-sign white-box and
black-box attacks. Their supplied settings and uses are in
[Physical patch](../examples/physical-patch.md) and
[Stop-sign patch](../examples/stop-sign-patch.md).

### Attack a camera policy's reasoning or plan

`avsectester.attacks.optimization.policy` holds the parts that such attacks share. An attack
supplies its training decisions as `PolicySample` records. Each has a differentiable rendering of
the patch for every image that shows it. `ReasoningObjective` suppresses words in the reasoning
text. `PlanningObjective` pulls the planned trajectory toward `route_target`.
`optimize_policy_patch` then runs `PGD` and reports the training. The settings come from
`ReasoningGoal` and `PlanningGoal`, which an attack's options class inherits. The driving system
must bind [`policy_scoring`](driving-systems.md#white-box-access-to-a-camera-policy).

The [stop-sign patch](../examples/stop-sign-patch.md) and the
[vehicle-hiding patch](../examples/vehicle-hiding-patch.md) use both objectives.

## Next steps

Read [Driving-system bindings](driving-systems.md), [Evaluation](evaluation.md)
and [Examples](../examples/README.md).
