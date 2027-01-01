"""Public contracts, algorithms, parameterizations and session scoring for user attacks."""
from .interface import (
    AdversarialSample, DataSource, GradientOptimizer, HideBelowThreshold, HideLogOdds,
    HideObject, OptimizationObjective, OptimizationResult, Perturbation, Scorer, SpoofObject,
)
from .blackbox import NES, ParticleSwarm
from .scorers import SessionScorer


def __getattr__(name: str):
    """Load tensor-based algorithms only when requested by the user."""
    if name in {"PGD", "Adam"}:
        from . import whitebox
        return getattr(whitebox, name)
    if name in {"LinfImage", "PatchPerturbation"}:
        from . import perturbations
        return getattr(perturbations, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    'AdversarialSample',
    'DataSource',
    'GradientOptimizer',
    'HideObject',
    'HideBelowThreshold',
    'HideLogOdds',
    'OptimizationObjective',
    'OptimizationResult',
    'Perturbation',
    'Scorer',
    'SpoofObject',
    'NES',
    'ParticleSwarm',
    'PGD',
    'Adam',
    'LinfImage',
    'PatchPerturbation',
    'SessionScorer',
]
