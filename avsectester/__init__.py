"""Adversarial testing for autonomous driving, organized by internal dependency layer.

* ``geometry``, ``validation``, ``type_paths``, ``structured_arrays`` and ``serialization``
  provide geometry, validation, type-path imports, structured arrays and record snapshots.
* ``data_types`` contains shared observations, commands, states, detections and data targets.
* ``datasets``, ``maps`` and ``rendering`` provide source data, semantic maps and object rendering.
* ``closed_loop.simulators`` and ``closed_loop.avstacks`` export their interfaces. Concrete
  simulators and driving systems live in ``implemented`` subpackages. Their ``base`` modules own
  the simulator/runtime and AVStack/ObservationPipeline contracts. ``closed_loop`` also provides
  hooks, environments, Docker lifecycle, timing and ROS transport. Configure driving
  components and scorers through ``closed_loop.avstacks.driving_adapter``.
* ``segments`` defines scenario windows, generic targets and segment files.
* ``attacks`` defines attack interfaces and reusable insertion and optimization tools.
* ``runlog`` records and reads closed-loop traces.
* ``execution`` owns the runner, isolated services, attack dispatch and frame-data cache.
* ``selection`` selects scenario segments before experiments run.
* ``evaluation`` computes metrics and formats reports and visualizations from recorded data.
* ``attacks.implemented`` composes those interfaces and tools into concrete attacks.
* ``experiment`` loads configuration, prepares attacks and executes treatment comparisons.
* ``cli`` exposes experiment execution and analysis commands.

Each component package exports its contracts, and the framework's concrete components live in
its ``implemented`` subpackage. Internal imports point to the same or a lower layer. The sole
upward type-only reference is from the Attack interface to the execution services supplied to
its user callbacks. Optional native and model dependencies retain their lazy imports in the
adapters that use them.
"""

__version__ = "0.2.0"
'Framework package version.'


__all__ = [
    '__version__',
]
