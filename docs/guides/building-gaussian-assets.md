# Building Gaussian-splat objects

> **Audience:** Users who want to insert their own photoreal object into a reconstructed NuRec
> scene, reconstructed as a 3D Gaussian-splat (3DGS) asset from their own images.
>
> **Outcome:** Turn any 3DGS `.ply` into a NuRec-ready insertion asset, load it from a
> configuration, and insert it with the same attacks that take a mesh asset.
>
> **Prerequisites:** [Installation](../getting-started/installation.md), a NuRec scene, and a way
> to reconstruct your object into a 3DGS `.ply` (see Step 1). Reconstruction runs outside
> AVSecTester, in its own environment, and is not part of this repository.

AVSecTester inserts an object that NuRec renders natively as Gaussians, next to the mesh and
primitive assets. It ships the tool-independent steps that turn a finished 3DGS `.ply` into an
insertion asset. Producing that `.ply` from images is the user's choice of reconstruction tool,
documented here as Step 1 but never bundled.

## The pipeline

| Stage | Where it runs | This repo ships |
|---|---|---|
| 1. Reconstruct images into a 3DGS `.ply` | your tool, its own GPU env | tutorial only |
| 2. Normalize to the NuRec convention | AVSecTester, CPU | `scripts/preparation/normalize_gaussian_ply.py` |
| 3. Match the scene (optional) | your scene calibration, CPU | method, described |
| 4. Load and insert | AVSecTester, in a run | `load_gaussian_asset` |

Stage 2 and Stage 4 are the only code AVSecTester adds. Stage 1 is external. Stage 3 is scene
specific and optional: the framework's harmonizer covers color for the common case, and
`bake_ground_shadow` adds a generic contact shadow at load without any scene calibration.

## The asset format

A NuRec Gaussian asset is a binary `.ply` with exactly these fourteen `float` properties, in
order: `x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3`.
That is a degree-0 (diffuse) 3DGS cloud: positions, one base color per splat, opacity, log-space
scales and a `wxyz` rotation quaternion. View-dependent terms (`f_rest_*`) are discarded, because
NuRec evaluates spherical harmonics in the world frame and would point them the wrong way after
insertion. Higher-degree input is accepted; Step 2 keeps only these columns.

The convention of the normalized file is **+X forward, +Y up, +Z right**, with the longest
bounding-box side equal to 1. The real size in meters is supplied later, at load time.

## Step 1: Reconstruct your object

Reconstruct your object into a 3DGS `.ply` by any method. Two common ones:

- A few-image diffusion reconstructor, such as NVIDIA Asset Harvester (photo mode), which lifts
  one or more photos into a degree-0 Gaussian cloud.
- Classic 3DGS training (for example COLMAP poses plus a Gaussian-splatting trainer) from a
  dense set of views, exported to a `.ply`.

> **Asset Harvester example.** Segment the object, crop each photo to a square around it, and run
> the harvester's photo-mode inference. It writes `gaussians.ply` in the degree-0 format above.
> It needs a GPU and its own environment (its model checkpoints and CUDA dependencies), separate
> from AVSecTester. Its diffusion is not seeded, so each run differs.

Any reconstruction works as long as the export is a binary 3DGS `.ply` with the `x, y, z,
f_dc_*, opacity, scale_*, rot_*` properties. If your tool exports higher-order SH, that is fine.

## Step 2: Normalize to the NuRec convention

The `scripts/preparation/normalize_gaussian_ply.py` preparation tool rotates, centers and
unit-scales any 3DGS `.ply` into the asset format, dropping view-dependent terms:

```bash
python scripts/preparation/normalize_gaussian_ply.py gaussians.ply car.ply \
    --rotate y90 \
    --anchor center
# prints e.g. "wrote 180000 gaussians, extent (1.0, 0.33, 0.46), longest side ..."
```

`--rotate` brings the object's front onto +X (see below); `--anchor center` puts the bounding-box
center at the origin, and `load_gaussian_asset` lifts it to the ground.

Orientation is the one step that depends on how your tool exports the object. The normalized file
must have the object's front on **+X** and up on **+Y**. `rotate` applies axis-plus-degrees
tokens left to right, for example `("y90",)` to turn a car whose nose is exported on +Z onto +X,
or `("x-90",)` to stand up a model exported Z-up. Confirm by reading back `info["extent"]`: the
longest component should be the object's real long axis, and the smallest should be its height.
Always confirm the final orientation in a NuRec render, where occlusion and ground contact are
real; an offline preview does not show them.

Keep `anchor="center"`. The loader lifts the centered cloud so its base rests on the placement
ground, the same way the framework builds its mesh and primitive assets.

## Step 3: Match the scene (optional)

A raw reconstruction is lit by the photos it came from, not by the target scene, and NuRec passes
every inserted asset through the scene camera's learned post-processing (exposure, white balance,
a tone curve). The stored colors therefore render a few percent off, and an uncorrected asset is
often noticeably more saturated than anything the scene recorded.

Two ways to handle it, and you pick one, never both, or the correction is applied twice:

- **Bake it in (scene specific).** Before Step 4, rewrite the asset's `f_dc_*` so its rendered
  colors match the scene: clamp its chroma to the scene's own range and set a per-channel exposure
  gain from a ring of background pixels around where the object will sit. This depends on the
  target scene's frames and the camera's measured response, so it lives in your scene calibration,
  not in AVSecTester. Then load with `harmonizer: null`.
- **Correct at render time (generic).** Skip baking and let the framework's `ExposureHarmonizer`
  scale the rendered object's exposure toward its surroundings on every frame, exactly as the mesh
  examples do. This needs no scene calibration and is the recommended default.

A contact shadow is a separate, geometry-only bake. `bake_ground_shadow` adds a flat, soft dark
patch under the asset's footprint, baked into the cloud, so it renders perspective-correct and
occluded and travels with the object through every placement a search tries. It carries no scene
lighting, so it pairs with the render-time harmonizer: bake the shadow for grounding and let
`ExposureHarmonizer` match color on every frame. This is the recommended way to ground an object,
because color stays position independent while the shadow stays attached to the object. A full
cast shadow that follows the scene's sun direction is a further, scene-specific bake that lives in
your scene calibration, not here. A contact shadow mainly affects photorealism, not whether a
detector sees the object, so it is optional for a detection- or planning-level experiment.

## Step 4: Load and insert

Load the normalized asset from a configuration, giving its real longest side in meters. Insertion
needs `NuRecSimulator` with `object_insertion: scene`, and works with any attack that takes an
asset, including the supplied mesh-insertion attacks:

```yaml
simulator:
  type: NuRecSimulator
  options:
    object_insertion: scene
    # ... renderer, dynamics as in the mesh examples ...
attacks:
  insertion:
    type: VehicleInsertionAttack
    options:
      asset:
        type: avsectester.rendering:load_gaussian_asset
        options:
          path: ../path/to/car.ply
          size_m: 4.5            # the object's real longest side, in meters
          category: vehicle      # label for tracking and metrics
          ground_shadow: {opacity: 0.5}   # optional contact shadow; omit for none
      harmonizer:
        type: avsectester.rendering.harmonizers:ExposureHarmonizer
        options: {reference: ring}   # omit (null) if you baked the colors in Step 3
      distance_m: 25.0
      lateral_offset_m: 0.0
      decision_steps: 160
      max_segments: 1
```

`size_m` scales the unit asset to a NuRec bounding box of `size_m * (file X, file Z, file Y)`, so
a `size_m: 4.5` car with the extent above becomes about 4.5 m long, 2.0 m wide and 1.5 m tall.
`category` labels the inserted object for tracking and metrics, like a mesh asset; use `vehicle`
for a car the detector should track. The path resolves relative to the configuration file. The
asset is written to the renderer's asset directory and inserted through the same `InsertObject`
seam as every other asset; see [Simulators](simulators.md#inserted-world-objects).

`ground_shadow` is optional. When present, its keys are passed to `bake_ground_shadow`, which adds
the Step 3 contact shadow to the loaded cloud before insertion, so the object grounds without a
baked color. Omit it for no shadow. The shadow is baked after the extent is measured, so it never
grows the collision box, and it travels with the object through every placement the attack tries.

## Step 5: Verify

Run a reduced configuration first and inspect the result before a full experiment:

- Check the asset loads and is sized sensibly without any GPU: load it and read back
  `extent`. A wrong `size_m` or a missing Step 2 is caught here.
- Render a few frames and look at the inserted object: its orientation (front along travel), its
  ground contact, and its color against the scene. Fix the `rotate` tokens or Step 3 and repeat.
- Only then run the full experiment and compare treatments, as in [Evaluation](evaluation.md).

## Caveats

- A color-baked asset, or one with a scene-matched cast shadow, is tied to the scene it was
  matched against. Re-match it for a different scene, or carry only geometry and diffuse color and
  rely on `ExposureHarmonizer`. The `bake_ground_shadow` contact shadow carries no scene lighting,
  so it is not scene tied and can stay on the asset across scenes.
- A shadowed cloud's footprint may exceed the unit box at `radius_scale` above 1, so bake the
  shadow at load time with `ground_shadow` and do not re-run `normalize_gaussian_ply` on it.
- Placement rests the object on the scene ground on one side of the route. Sloped verges and
  map-based drivable boundaries beyond the configured lane width are not modeled.
- You are responsible for the rights to the images you reconstruct from. Keep the source
  attribution and license with any asset you redistribute.

## Next steps

Read [Vehicle insertion](../examples/vehicle-insertion.md) for a full mesh-insertion walkthrough,
[Writing attacks](attacks.md) to drive insertion from an attack, and
[Configuration](../reference/configuration.md#mesh-assets) for the related mesh-asset options.
