"""Run the public CLI and bind observed native route evidence to its single RunLog."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    runs = config["runs"]
    if len(runs["seeds"]) != 1 or len(runs["treatments"]) != 1 or runs.get("repeats", 1) != 1:
        raise ValueError("This launcher requires one seed, treatment and repeat")
    if len(config["dataset"]["options"]["recipes"]) != 1:
        raise ValueError("This launcher requires one recipe")
    external = config["simulator"]["options"]["external_driving_system"]["options"]
    output = Path(runs["output"]).resolve()
    diagnostics = output / "diagnostics"
    audit = diagnostics / "route_audit.json"
    run_path = output / f"runs/segment-00000/seed-{runs['seeds'][0]}" / runs["treatments"][0]["name"]
    metric = next(m for m in config["evaluation"]["metrics"]
                  if m["type"].endswith(":StraightCenterlineMetric"))
    bindings = {str(Path(k).resolve()): str(Path(v).resolve())
                for k, v in metric["options"]["route_audit_paths"].items()}
    if bindings != {str(run_path): str(audit)}:
        raise ValueError("Metric route binding does not match this RunLog and audit path")
    sessions = Path(external["work_directory"]).resolve()
    if args.dry_run:
        print(json.dumps({"public_cli": ["avsectester", "run", str(config_path)],
                          "run_path": str(run_path), "route_audit": str(audit),
                          "native_sessions": str(sessions)}, indent=2))
        return
    diagnostics.mkdir(parents=True, exist_ok=True)
    sessions.mkdir(parents=True, exist_ok=True)
    if any(sessions.iterdir()):
        raise FileExistsError("Use a fresh dedicated native-session directory")
    with (sessions / ".gnss_launcher_owner.json").open("x") as stream:
        json.dump({"uid": os.getuid(), "config": str(config_path)}, stream)
    stop = threading.Event()
    state = {"config": str(config_path), "started_utc": datetime.now(timezone.utc).isoformat(),
             "capture_complete": False}
    observer = Path(__file__).resolve().parents[1] / "eagleye/ros_ws/src/eagleye_carla_adapter/tools/audit_runtime.py"

    def capture():
        with (diagnostics / "route_capture.log").open("x") as log:
            while not stop.is_set():
                for entry in sessions.iterdir():
                    if not re.fullmatch(r"avsectester-autoware-" + str(os.getuid()) + r"-[0-9a-f]{8}", entry.name):
                        continue
                    native_log = entry / "autoware.log"
                    if not native_log.is_file() or "Route set via set_waypoint_route" not in native_log.read_text(errors="replace"):
                        continue
                    try:
                        container = json.loads(subprocess.check_output(
                            ["docker", "inspect", entry.name], text=True))[0]
                        if (container["Config"].get("Labels") or {}).get("avsectester.service-user") != str(os.getuid()):
                            raise ValueError("Native container ownership does not match launcher")
                        if container["Config"]["Image"] != external["image"]:
                            raise ValueError("Native container image differs from configuration")
                        subprocess.run(["docker", "cp", str(observer), entry.name + ":/tmp/gnss_route_observer.py"],
                                       check=True, stdout=log, stderr=subprocess.STDOUT, timeout=15)
                        subprocess.run(["docker", "exec", entry.name, "/bin/bash", "-lc",
                                        "source /opt/autoware/setup.bash; python3 /tmp/gnss_route_observer.py --output /tmp/gnss_route_observer.json"],
                                       check=True, stdout=log, stderr=subprocess.STDOUT, timeout=45)
                        raw = diagnostics / "native_route_observation.json"
                        subprocess.run(["docker", "cp", entry.name + ":/tmp/gnss_route_observer.json", str(raw)],
                                       check=True, stdout=log, stderr=subprocess.STDOUT, timeout=15)
                        route = json.loads(raw.read_text()).get("route", {})
                        if not isinstance(route, dict) or not route.get("segments"):
                            raise ValueError("Native route observation is empty")
                        binding = {"run_path": str(run_path), "native_container": entry.name,
                                   "route": route, "source_sha256": {raw.name: hashlib.sha256(raw.read_bytes()).hexdigest()}}
                        temporary = audit.with_suffix(".tmp")
                        temporary.write_text(json.dumps(binding, indent=2) + "\n")
                        temporary.replace(audit)
                        state.update(capture_complete=True, native_container=entry.name)
                        return
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        state["last_capture_error"] = str(error)
                stop.wait(2)

    thread = threading.Thread(target=capture, daemon=True)
    thread.start()
    child = None
    try:
        with (diagnostics / "cli.log").open("x") as stream:
            child = subprocess.Popen(["avsectester", "run", str(config_path)], stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            code = child.wait()
        state["returncode"] = code
    except BaseException:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            child.wait(timeout=120)
        raise
    finally:
        stop.set()
        thread.join(timeout=80)
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (diagnostics / "launcher_status.json").write_text(json.dumps(state, indent=2) + "\n")
    raise SystemExit(0 if code == 0 and state["capture_complete"] else 1)


if __name__ == "__main__":
    main()
