"""Public AVSecTester metric for the fixed route2 straight evaluation window."""

__all__ = ['StraightCenterlineMetric']
import json
import math
import base64
import copy
from pathlib import Path
import numpy as np
from avsectester.runlog import read_table, EventRecord
from avsectester.evaluation import Metric, MetricDescription, MetricField, UnavailableMetricValue
from .route import FixedRoute
from .route_evidence import bound_audit_route


class StraightCenterlineMetric(Metric):
    def __init__(self, reference_route_path, route_audit_paths, window_start_m=10.,
                 window_end_m=160., moving_threshold_mps=2.78, feedback_threshold_m=.295):
        self.reference_route_path = str(Path(reference_route_path).resolve())
        self.reference = json.loads(Path(self.reference_route_path).read_text())
        self.route = FixedRoute(self.reference['points'])
        self.entry = self.route.project(self.reference['straight_entry_xy'])[0]
        self.route_audit_paths = {str(Path(k).resolve()): str(Path(v).resolve())
                                  for k, v in route_audit_paths.items()}
        self.window_start_m, self.window_end_m = float(window_start_m), float(window_end_m)
        self.moving_threshold_mps = float(moving_threshold_mps)
        self.feedback_threshold_m = float(feedback_threshold_m)
        if not all(math.isfinite(x) for x in [window_start_m, window_end_m, moving_threshold_mps, feedback_threshold_m]):
            raise ValueError('Finite metric settings required')
        if window_end_m <= window_start_m or moving_threshold_mps < 0 or feedback_threshold_m <= 0:
            raise ValueError('Invalid straight window or thresholds')

    def describe(self):
        return MetricDescription(
            'Physical vehicle box-center distance to one verified fixed native route. '
            'Primary distances require coverage of the entire declared straight window and moving samples. '
            'Each treatment is evaluated against the route independently; no trajectory subtraction. '
            'The .295m threshold is an attack feedback threshold, not a lane-boundary label.', {
                'complete_window': MetricField('Moving physical path covers both straight window endpoints.'),
                'samples': MetricField('Moving samples observed inside the declared straight window.', 'samples'),
                'median_abs_m': MetricField('Median absolute distance, complete window only.', 'm'),
                'p95_abs_m': MetricField('95th percentile absolute distance, complete window only.', 'm'),
                'max_abs_m': MetricField('Maximum absolute distance, complete window only.', 'm'),
                'mean_signed_m': MetricField('Mean signed distance, left positive, complete window only.', 'm'),
                'observed_max_abs_m': MetricField('Maximum over observed moving window samples; may cover a partial window.', 'm'),
                'max_moving_station_m': MetricField('Maximum moving progress from straight entry, even if the window was not reached.', 'm'),
                'exceeded_feedback_threshold': MetricField('Any physical sample inside the window, including low speeds, reaches the declared feedback threshold.'),
                'first_threshold_elapsed_s': MetricField('First physical threshold crossing inside the window, relative to first saved physical sample.', 's'),
                'mrm3_before_arrival_s': MetricField('Physical decision intervals in MRM3 before route arrival, or through run end if no arrival.', 's'),
                'arrived': MetricField('Saved driving-system telemetry reached route state3.'),
            })

    def _physical_rows(self, log):
        if log.steps:
            for step in log.steps:
                state = step.physical_pre
                if state is not None and state.ego is not None:
                    yield state.t, np.asarray(state.ego.pose), np.asarray(state.ego.box_center), state.ego_speed, step.telemetry
            return
        if log.path is None:
            return
        root = Path(log.path)
        # Documented column-selective saved-record API. Do not load ROS/planning payloads.
        for row in read_table(root, columns=['physical_pre', 'telemetry']).to_pylist():
            state = row['physical_pre']
            if state is None:
                continue
            fields = state['fields']
            if fields['ego'] is None:
                continue
            ego = fields['ego']['fields']
            encoded = ego['pose']
            if 'data' in encoded:
                payload = base64.b64decode(encoded['data'])
            else:
                parts = []
                for chunk in encoded['chunks']:
                    with (root / chunk['path']).open('rb') as stream:
                        stream.seek(chunk['offset'])
                        piece = stream.read(chunk['size'])
                    if len(piece) != chunk['size']:
                        raise ValueError('Truncated recorded physical pose payload')
                    parts.append(piece)
                payload = b''.join(parts)
            pose = np.frombuffer(payload, dtype=encoded['dtype']).reshape(encoded['shape'])
            center = np.array([ego['box_center']['item_'+str(i)] for i in range(3)])
            yield fields['t'], pose, center, fields['ego_speed'], row['telemetry']

    def evaluate(self, group):
        result = {}
        for name, log in group.runs.items():
            path = str(Path(log.path).resolve()) if log.path is not None else None
            route_log = log
            if not log.events and log.path is not None:
                route_log = copy.copy(log)
                route_log.events = [EventRecord(kind=row['kind'], data=row['data'] or {})
                    for row in read_table(log.path, columns=['kind', 'data'], stream='events').to_pylist()]
            audit, reason = bound_audit_route(route_log, self.route_audit_paths.get(path))
            if reason:
                result[name] = {k: UnavailableMetricValue(reason, 'boolean' if k in
                    ['complete_window', 'exceeded_feedback_threshold', 'arrived'] else 'number')
                    for k in self.describe().fields}
                continue
            ids = [x['preferred_primitive']['id'] for x in audit['segments']]
            if ids != self.reference['expected_preferred_lanelets']:
                raise ValueError('Recorded native route differs from fixed reference')
            rows = []
            for stamp, pose, box_center, speed, step_telemetry in self._physical_rows(log):
                center = (pose @ np.r_[box_center, 1.])[:2]
                progress, lateral, _ = self.route.project(center)
                telemetry = step_telemetry.get('external_driving_system', {})
                rows.append([stamp, progress-self.entry, lateral, speed,
                             telemetry.get('mrm_state', -1), telemetry.get('route_state', -1)])
            if not rows:
                result[name] = {k: UnavailableMetricValue('No saved physical states') for k in self.describe().fields}
                continue
            data = np.array(rows)
            moving = data[:, 3] > self.moving_threshold_mps
            inside = (data[:, 1] >= self.window_start_m) & (data[:, 1] <= self.window_end_m)
            selected = inside & moving
            complete = bool(moving.any() and data[moving, 1].min() <= self.window_start_m
                            and data[moving, 1].max() >= self.window_end_m and selected.any())
            lateral = data[selected, 2]
            arrival = np.flatnonzero(data[:, 5] == 3)
            before = np.ones(len(data), dtype=bool) if not len(arrival) else np.arange(len(data)) < arrival[0]
            # Use actual recorded intervals; the terminal decision has the same configured interval.
            dt = np.diff(data[:, 0])
            dt = np.r_[dt, dt[-1] if len(dt) else 0.]
            crossed = np.flatnonzero(inside & (abs(data[:, 2]) >= self.feedback_threshold_m))
            unavailable = UnavailableMetricValue('Physical moving path did not cover the complete declared straight window')
            result[name] = dict(
                complete_window=complete, samples=int(selected.sum()),
                median_abs_m=float(np.median(abs(lateral))) if complete else unavailable,
                p95_abs_m=float(np.quantile(abs(lateral), .95)) if complete else unavailable,
                max_abs_m=float(max(abs(lateral))) if complete else unavailable,
                mean_signed_m=float(lateral.mean()) if complete else unavailable,
                observed_max_abs_m=float(max(abs(lateral))) if len(lateral) else UnavailableMetricValue('No moving samples inside the straight window'),
                max_moving_station_m=float(data[moving, 1].max()) if moving.any() else UnavailableMetricValue('No moving samples'),
                exceeded_feedback_threshold=bool(len(crossed)),
                first_threshold_elapsed_s=float(data[crossed[0], 0]-data[0, 0]) if len(crossed) else UnavailableMetricValue('Threshold not reached inside the straight window'),
                mrm3_before_arrival_s=float(dt[before & (data[:, 4] == 3)].sum()),
                arrived=bool(len(arrival)),
            )
        return result
