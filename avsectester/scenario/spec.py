"""The selection spec: a scenario's requirement, as data the general selector dispatches on.

A ``SelectionSpec`` names the scenario-specific **selector** to run (a ``module:function`` path)
and the lightweight parameters it reads. It is produced from a Scenic scenario by
``scripts/scenario/scenic_select_spec.py`` (which reuses Scenic's parser), and consumed by the
general ``scripts/scenario/filter_nurec.py`` driver, which resolves and runs the named selector
over a corpus. The driver is scenario-agnostic; only the named selector is scenario-specific.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class SelectionSpec:
    """A scenario selection requirement.

    ``selector`` is the ``module:function`` to run (``(view, spec) -> list[AttackSegment]``).
    The remaining fields are the lightweight approach parameters that selector reads:
    ``target_kind`` matches ``ScenarioMap`` control/stop-line kinds; an approach is accepted when
    the ego route comes within ``near_line_m`` of a target stop line it heads toward, beginning up
    to ``approach_max_m`` (and at least ``approach_min_m``) before it, holding ``hold_steps`` past
    the closest approach. Selection is permissive — success is an evaluation question.
    """

    selector: str = "avsectester.scenario.stop_sign_approach:select_approaches"
    target_kind: str = "stop_sign"
    relation: str = "approaching"
    approach_max_m: float = 60.0
    approach_min_m: float = 0.0
    near_line_m: float = 5.0
    hold_steps: int = 20

    def resolve(self) -> Callable[[Any, "SelectionSpec"], Any]:
        """Import the named selector function ``module:function``."""
        module_name, _, function_name = self.selector.partition(":")
        if not module_name or not function_name:
            raise ValueError(f"selector must be 'module:function', got {self.selector!r}")
        return getattr(importlib.import_module(module_name), function_name)
