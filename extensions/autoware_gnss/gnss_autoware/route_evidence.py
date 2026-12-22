"""Public saved-run message loading and run-bound native route audit evidence."""

__all__ = ['bound_audit_route', 'native_containers', 'message_evidence']
import hashlib
import json
from pathlib import Path
from avsectester.runlog import RunLog

STATUS_TOPIC='/eagleye_adapter/ndt_handoff_status'
ROUTE_TOPIC='/planning/mission_planning/route'


def native_containers(log):
    names=set()
    for event in getattr(log,'events',()):
        if event.kind=='initialization':
            report=event.data.get('initialization_report',{}).get('external_driving_system',{})
        elif event.kind=='termination':
            report=event.data.get('external_driving_system',{})
        else:continue
        if report.get('container_name'):names.add(report['container_name'])
    return names


def message_evidence(log):
    """Official evaluation supplies metadata-only ROS records; hydrate via public API."""
    selected=[r for r in log.messages if r.topic in (STATUS_TOPIC,ROUTE_TOPIC)]
    if any(r.original is None for r in selected):
        path=getattr(log,'path',None)
        if path is None:return None,'ROS payloads are not loaded and no saved RunLog path is available.'
        saved=RunLog.read(path,load_sensor_data=True)
        if saved.status!=log.status:raise ValueError('Saved RunLog status differs during evaluation')
        selected=[r for r in saved.messages if r.topic in (STATUS_TOPIC,ROUTE_TOPIC)]
    if any(r.original is None for r in selected):
        return None,'Required ROS payloads were not retained in the saved RunLog.'
    return selected,None


def bound_audit_route(log,audit_path):
    if audit_path is None:return None,'No recorded route or run-bound native route audit.'
    path=Path(audit_path)
    if not path.is_file():return None,'Run-bound native route audit file is missing.'
    audit=json.loads(path.read_text())
    if getattr(log,'path',None) is None or Path(audit['run_path']).resolve()!=Path(log.path).resolve():
        raise ValueError('Native route audit belongs to another RunLog path')
    if native_containers(log)!={audit['native_container']}:
        raise ValueError('Native route audit container does not match saved runtime events')
    if audit.get('run_manifest_sha256'):
        actual=hashlib.sha256((Path(log.path)/'manifest.json').read_bytes()).hexdigest()
        if actual!=audit['run_manifest_sha256']:raise ValueError('Native route audit run manifest hash mismatch')
    return audit['route'],None
