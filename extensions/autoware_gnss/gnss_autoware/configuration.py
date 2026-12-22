"""Bind portable example inputs and output paths without starting a driving system."""
from copy import deepcopy
from pathlib import Path

import yaml

__all__ = ["prepare_configuration"]


def prepare_configuration(template, *, output_root, assets_directory, autoware_data_directory,
                          dds_directory, image="avsectester-eagleye:gnss", gpu=0,
                          ros_domain_id=99, carla_port=2480, traffic_manager_port=8480):
    """Return a copied configuration with explicit host paths and run-bound route evidence."""
    template = Path(template).resolve()
    config = deepcopy(yaml.safe_load(template.read_text()))
    if not isinstance(config, dict):
        raise ValueError("Expected an experiment mapping")
    for name, value in [("gpu", gpu), ("ros_domain_id", ros_domain_id),
                        ("carla_port", carla_port), ("traffic_manager_port", traffic_manager_port)]:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if gpu < 0 or not 0 <= ros_domain_id <= 232:
        raise ValueError("Invalid GPU or ROS domain")
    if not all(1 <= p <= 65535 for p in [carla_port, traffic_manager_port]):
        raise ValueError("Invalid network port")
    if carla_port == traffic_manager_port:
        raise ValueError("CARLA and traffic manager ports must differ")
    directories = {}
    for key, value in [("assets_directory", assets_directory),
                       ("autoware_data_directory", autoware_data_directory),
                       ("dds_directory", dds_directory)]:
        path = Path(value).resolve()
        if not path.is_dir():
            raise ValueError(f"{key} is not a directory: {path}")
        directories[key] = str(path)
    for filename in ["cyclonedds.xml", "fastdds_profile.xml"]:
        if not (Path(directories["dds_directory"]) / filename).is_file():
            raise ValueError(f"Missing DDS profile: {filename}")
    runs = config["runs"]
    if len(runs["seeds"]) != 1 or len(runs["treatments"]) != 1 or runs.get("repeats", 1) != 1:
        raise ValueError("The example launcher requires one seed, treatment and repeat")
    root = Path(output_root).resolve()
    output = root / template.stem
    runs.update(output=str(output), initialization_cache=str(root / "initialization_cache"))
    attack = next(iter(config["attacks"].values()))["options"]
    attack["reference_route_path"] = str((template.parent / attack["reference_route_path"]).resolve())
    metric = next(m for m in config["evaluation"]["metrics"]
                  if m["type"].endswith(":StraightCenterlineMetric"))
    options = metric["options"]
    options["reference_route_path"] = str(
        (template.parent / options["reference_route_path"]).resolve())
    run_path = output / f"runs/segment-00000/seed-{runs['seeds'][0]}" / runs["treatments"][0]["name"]
    options["route_audit_paths"] = {str(run_path): str(output / "diagnostics/route_audit.json")}
    simulator = config["simulator"]["options"]
    simulator["client"].update(connect_port=carla_port, traffic_manager_port=traffic_manager_port)
    external = simulator["external_driving_system"]["options"]
    external.update(**directories, image=image, gpu=gpu, ros_domain_id=ros_domain_id,
                    work_directory=str(root / "sessions" / template.stem))
    external["launch_arguments"]["eagleye_carla_rpc_port"] = carla_port
    return config
