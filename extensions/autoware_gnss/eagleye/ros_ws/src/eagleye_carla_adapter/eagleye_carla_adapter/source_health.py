"""Health of the pose source currently selected by the explicit warmup handoff.

No truth inputs, covariance changes, or native diagnostic overrides are used.
"""
import math


def selected_source_health(now, state, diagnostics, pose_stamp=None, pose_valid=False,
                           max_age_s=2.0):
    def result(level, reason, source):
        return dict(level=level, reason=reason, selected_source=source)

    def fresh(stamp):
        return (stamp is not None and math.isfinite(stamp) and
                -.1 <= now - stamp <= max_age_s)

    source = 'eagleye' if state == 'ndt_deactivated' else 'ndt'
    if now is None or not math.isfinite(now) or now <= 0:
        return result(2, 'simulation clock unavailable', source)
    if state in ('failed', 'disabled'):
        return result(2, 'handoff controller failed or disabled', source)
    ekf = diagnostics.get('localization: ekf_localizer')
    if not ekf or not fresh(ekf['stamp_s']):
        return result(2, 'native EKF diagnostic missing or stale', source)
    if ekf['level']:
        return result(max(1, ekf['level']), 'native EKF is not healthy', source)
    if source == 'ndt':
        ndt = diagnostics.get('ndt_scan_matcher: scan_matching_status')
        if not ndt or not fresh(ndt['stamp_s']):
            return result(2, 'native NDT diagnostic missing or stale during warmup', source)
        if ndt['level']:
            return result(max(1, ndt['level']), 'native NDT is not healthy during warmup', source)
        if ndt['values'].get('is_activated') != 'True':
            return result(2, 'NDT is not activated during warmup', source)
    elif not pose_valid or not fresh(pose_stamp):
        return result(2, 'Eagleye pose invalid, missing or stale', source)
    return result(0, 'selected pose source and native EKF are healthy', source)
