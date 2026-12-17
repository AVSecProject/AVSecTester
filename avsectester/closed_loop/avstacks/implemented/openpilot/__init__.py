"""comma.ai openpilot as an in-process, differentiable end-to-end camera AVStack.

Runs openpilot's real deployed vision + policy models (traced from the shipped ONNX to
TorchScript) in-process. The traced models live under the shared model home
``models/openpilot/`` (git-ignored); build them with
``scripts/preparation/openpilot/trace_models.py`` (or ``bin/install openpilot``).
"""
from __future__ import annotations

from .model import OpenpilotModel
from .stack import OpenpilotAVStack

__all__ = ["OpenpilotAVStack", "OpenpilotModel"]
