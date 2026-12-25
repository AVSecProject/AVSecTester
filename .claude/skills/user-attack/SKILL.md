---
name: user-attack
description: Write an attack in a user package and run it on a copy of a supplied configuration.
---

# Write an attack in a user package

Use this skill for an attack that does not ship with the framework. An attack that ships with the
framework follows the add-builtin-component skill.

## Keep the attack platform-agnostic

An attack reaches the rest of the framework only through the general interfaces, so the same attack
and its component config run unchanged on every compatible platform:

- Never import, name or branch on a specific simulator, driving system or platform (for example
  CARLA, NuRec or openpilot). Go through the general interfaces only: the general `Camera`, the
  `session.render` and `session.score` calls, and `plan_composite`. If the attack would need to
  know which platform it is on, the design is wrong.
- Platform adaptation (for example turning a planner `trajectory` into the `actuator` commands a
  physics simulator needs) belongs to the platform's own module, never the attack or its config.
  See the `TrajectoryTracker` embedded in `CarlaNuRecSimulator`
  (`avsectester/closed_loop/simulators/implemented/carla_nurec/simulator.py`).
- If the optimizer only needs the model's output on recorded or rendered frames, use the
  dynamics-free path: `session.render` for frames, `session.score` for gradients, and
  `session.warmup_decision` to warm up a stateful model. The attack then never depends on whether
  the simulator can actuate the model's command.
- If a platform lacks a capability the attack needs, add it to the owning module or report it as a
  limitation. Never work around it from inside the attack.

## Steps

1. Create a package directly below the checkout root, as
   [User packages](../../../docs/getting-started/installation.md#user-packages) describes. Use
   only the public API and leave tracked files unchanged.
2. Implement the entry points in
   [What a user implements](../../../docs/guides/attacks.md#what-a-user-implements). Set
   `target_type` if the attack needs a
   [segment target](../../../docs/guides/attacks.md#use-segment-targets).
3. Choose the offline phase and name it in the report:
   - No offline phase: keep the default `run_offline`, which returns `None`.
   - White-box attack: optimize through a driving-system scorer, as in
     [Optimization](../../../docs/guides/optimization.md#use-a-driving-system-scorer).
   - Black-box attack: score candidates only from their rollouts, built as in
     [Offline phase](../../../docs/guides/attacks.md#offline-phase).

   Score candidates with the metric that evaluates the attack and decide ties explicitly. Record
   the candidates in the [offline report](../../../docs/guides/optimization.md#offline-reports).
   Return artifacts as [Persist artifacts](../../../docs/guides/attacks.md#persist-artifacts)
   describes.
4. Implement the online phase with the actions in
   [Online phase](../../../docs/guides/attacks.md#online-phase).
5. Exercise the runtime with the in-memory components of `tests/fakes.py`, as the runnable
   examples in the [attack guide](../../../docs/guides/attacks.md) do. Run the check in an
   experiment image, as the Compose commands in
   [Offline checks](../../../tests/README.md#offline-checks) run tests.
6. Copy a supplied run configuration whose dataset, simulator, driving system and segment targets
   fit the attack. Choose it from
   [Configurations](../../../docs/examples/README.md#configurations) and keep the copy beside the
   original.
7. In the copy, add the attack under `attacks` with its type path, as in
   [Attack specification](../../../docs/reference/configuration.md#attack-specification). Keep a
   control treatment that differs from the attack treatment only by the attack. A supplied
   control can carry an attack of its own: the stop-sign `clean` treatment inserts an unpatched
   replica sign. Metrics that compare against a reference treatment name it in their options.
   See [Run settings](../../../docs/reference/configuration.md#run-settings).
8. Check that every copied metric applies to the attack. Replace metrics that need something the
   attack does not provide. Put attack-specific metrics in the same package and list them under
   `evaluation.metrics`, as in [Custom metrics](../../../docs/guides/evaluation.md#custom-metrics).
9. Check the copy with the quick-run skill. Start the full run with the run-experiment skill only
   when the user asks for it.
10. Report the attack, whether it is a white-box or black-box attack, every configuration change
    and whether results stay comparable with the supplied configuration.
