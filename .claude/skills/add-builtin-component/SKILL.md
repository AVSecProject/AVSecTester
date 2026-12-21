---
name: add-builtin-component
description: Add an attack, dataset, simulator, driving system, selector or metric to AVSecTester.
---

# Add a built-in component

Use this skill only when the task asks to change AVSecTester itself. Otherwise implement the
component in a [user package](../../../docs/getting-started/installation.md#user-packages).
[Add a component](../../../docs/development/contributing.md#add-a-component) defines where a
built-in goes and which files outside `implemented/` it may change.

## Interfaces

| Component | Interface |
|---|---|
| Attack | [What a user implements](../../../docs/guides/attacks.md#what-a-user-implements) |
| Dataset | [`Dataset` interface](../../../docs/guides/datasets.md#dataset-interface) |
| Simulator | [Write a custom simulator](../../../docs/guides/simulators.md#write-a-custom-simulator) |
| Driving system | [Use a custom driving system](../../../docs/guides/driving-systems.md#use-a-custom-driving-system) |
| Selector | [Implement a selector](../../../docs/guides/segments.md#implement-a-selector) |
| Metric | [Custom metrics](../../../docs/guides/evaluation.md#custom-metrics) |

Some components have one more rule:

- An attack follows the
  [attack directory rules](../../../avsectester/attacks/implemented/README.md).
- A dataset's `ScenarioStart.kind` must appear in `dataset_kinds` of every simulator that should
  accept it.
- A driving system needs a `DrivingAdapter` binding when offline work uses its components or
  scorers. See
  [adapters](../../../docs/guides/driving-systems.md#components-and-scorers-for-offline-work).
- A metric goes where its scope puts it, as
  [Add a component](../../../docs/development/contributing.md#add-a-component) describes.

## Steps

1. Implement the interface under the component's `implemented/` package.
2. Add a short type name or an optional-dependency entry only as
   [Add a component](../../../docs/development/contributing.md#add-a-component) allows. List a
   new short name in
   [Component short names](../../../docs/reference/configuration.md#component-short-names).
3. Add tests as [Writing tests](../../../tests/README.md#writing-tests) describes.
4. Document the behavior in the owner that the
   [documentation rules](../../../docs/development/contributing.md#documentation-rules) name. A
   new dataset, simulator or driving system also updates
   [Supported configurations](../../../docs/concepts/architecture.md#supported-configurations).
   A new supplied configuration joins
   [Configurations](../../../docs/examples/README.md#configurations).
5. Regenerate the API reference with the command in
   [Development tools](../../../scripts/README.md#development-tools).
6. Run the run-ci-checks skill.
