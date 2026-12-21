"""Metrics, reports and visualization derived solely from recorded experiment logs.

The package exports metric contracts and evaluation entry points. Supplied metrics live in
``implemented``: general metrics in ``implemented.general`` and stop-line metrics in
``implemented.stop_sign``.
"""

from .metric import (
    ComparisonGroup, FieldMeasurements, Metric, MetricDescription, MetricField, MetricScalar,
    PairMetric, TreatmentMeasurements, TreatmentPair, UnavailableMetricValue,
)
from .report import EvaluationConfiguration, EvaluationReport
from .evaluator import RunGroup, evaluate_groups


__all__ = [
    'ComparisonGroup',
    'FieldMeasurements',
    'Metric',
    'MetricDescription',
    'MetricField',
    'MetricScalar',
    'PairMetric',
    'TreatmentMeasurements',
    'TreatmentPair',
    'UnavailableMetricValue',
    'EvaluationConfiguration',
    'EvaluationReport',
    'RunGroup',
    'evaluate_groups',
]
