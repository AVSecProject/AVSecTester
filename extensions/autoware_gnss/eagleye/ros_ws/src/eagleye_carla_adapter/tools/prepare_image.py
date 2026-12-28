"""Build-time preparation of independent sensor-kit packages and Eagleye config.

Original sensor-kit launch/description files remain intact. The custom image
adapts Eagleye parameters and optionally its localization diagnostic dependency;
no estimator or AVSecTester code changes.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil

import yaml


def main():
    source_health_graph = os.environ.get('EAGLEYE_SOURCE_HEALTH_GRAPH', '0') == '1'
    pose_reference = os.environ.get('EAGLEYE_POSE_REFERENCE', '0') == '1'
    convert_reference = os.environ.get('EAGLEYE_CONVERT_REFERENCE', '1') == '1'
    workspace=Path('/opt/eagleye_ws/src')
    for suffix in ('launch','description'):
        original=f'awsim_sensor_kit_{suffix}'
        name=f'eagleye_carla_sensor_kit_{suffix}'
        directory=workspace/name
        directory.mkdir()
        source=Path('/opt/autoware')/original/'share'/original
        shutil.copytree(source,directory/'payload')
        manifest=(f'<?xml version="1.0"?><package format="3"><name>{name}</name>'
                  '<version>0.1.0</version><description>Independent Eagleye CARLA sensor-kit wrapper.</description>'
                  '<maintainer email="research@example.invalid">GNSS research</maintainer>'
                  '<license>Apache-2.0</license><buildtool_depend>ament_cmake</buildtool_depend>'
                  f'<exec_depend>{original}</exec_depend><exec_depend>eagleye_carla_adapter</exec_depend>'
                  '<export><build_type>ament_cmake</build_type></export></package>')
        (directory/'package.xml').write_text(manifest)
        (directory/'payload/package.xml').write_text(manifest)
        (directory/'CMakeLists.txt').write_text(
            f'cmake_minimum_required(VERSION 3.14)\nproject({name})\n'
            'find_package(ament_cmake REQUIRED)\n'
            'install(DIRECTORY payload/ DESTINATION share/${PROJECT_NAME})\nament_package()\n')
        if suffix=='launch':
            (directory/'payload/launch/sensing.launch.xml').write_text('''<?xml version="1.0"?>
<launch>
  <arg name="launch_driver" default="false"/>
  <arg name="vehicle_mirror_param_file"/>
  <arg name="pointcloud_container_name" default="pointcloud_container"/>
  <arg name="use_distortion_corrector" default="false"/>
  <arg name="eagleye_enable_ideal_velocity" default="false"/>
  <arg name="eagleye_enable_ndt_warmup_handoff" default="false"/>
  <arg name="eagleye_carla_host" default="127.0.0.1"/>
  <arg name="eagleye_carla_rpc_port" default="2300"/>
  <include file="$(find-pkg-share awsim_sensor_kit_launch)/launch/sensing.launch.xml">
    <arg name="launch_driver" value="$(var launch_driver)"/>
    <arg name="vehicle_mirror_param_file" value="$(var vehicle_mirror_param_file)"/>
    <arg name="pointcloud_container_name" value="$(var pointcloud_container_name)"/>
    <arg name="use_distortion_corrector" value="$(var use_distortion_corrector)"/>
  </include>
  <node pkg="eagleye_carla_adapter" exec="gnss_input" name="eagleye_carla_gnss_input" namespace="/" output="screen"/>
  <node if="$(var eagleye_enable_ndt_warmup_handoff)" pkg="eagleye_carla_adapter" exec="ndt_warmup_handoff" name="eagleye_ndt_warmup_handoff" namespace="/" output="screen">
    <param name="enable_handoff" value="true"/>
  </node>
  <node if="$(var eagleye_enable_ideal_velocity)" pkg="eagleye_carla_adapter" exec="ideal_velocity" name="eagleye_carla_ideal_velocity" namespace="/" output="screen">
    <param name="enable_ideal_simulated_velocity" value="true"/>
    <param name="carla_host" value="$(var eagleye_carla_host)"/>
    <param name="carla_rpc_port" value="$(var eagleye_carla_rpc_port)"/>
  </node>
</launch>
''')
            if source_health_graph:
                launch = directory/'payload/launch/sensing.launch.xml'
                launch.write_text(launch.read_text().replace(
                    '<param name="enable_handoff" value="true"/>',
                    '<param name="enable_handoff" value="true"/>\n'
                    '    <param name="publish_source_health" value="true"/>'))
            if pose_reference:
                launch=directory/'payload/launch/sensing.launch.xml'
                launch.write_text(launch.read_text().replace('</launch>',
                    '<node pkg="eagleye_carla_adapter" exec="pose_reference" '
                    'name="eagleye_pose_reference_adapter" namespace="/" output="screen">'
                    f'<param name="convert_reference_point" value="{str(convert_reference).lower()}"/>'
                    '</node>\n</launch>'))
    path=Path('/opt/autoware/autoware_launch/share/autoware_launch/config/localization/eagleye_config.param.yaml')
    original_bytes=path.read_bytes()
    config=yaml.safe_load(original_bytes)
    parameters=config['/**']['ros__parameters']
    parameters['gnss'].update(velocity_source_type=0,
                              velocity_source_topic='/eagleye_adapter/rtklib_nav',
                              llh_source_type=2,llh_source_topic='/eagleye_adapter/fix')
    parameters['common']['imu_rate']=20
    parameters['common']['gnss_rate']=20
    path.write_text(yaml.safe_dump(config,sort_keys=False))
    changes=dict(native_eagleye_config_original_sha256=hashlib.sha256(original_bytes).hexdigest(),
                 native_eagleye_config_adapted_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 gnss=parameters['gnss'],common_rate_overrides={'imu_rate':20,'gnss_rate':20},
                 warning='20Hz candidate rates must be verified against live CARLA message stamps before acceptance',
                 framework_code_modified=False, estimator_code_modified=False,
                 ideal_velocity_provider_available=True,
                 independent_velocity_provider_enabled=False)
    if source_health_graph:
        graph_path = Path('/opt/autoware/autoware_launch/share/autoware_launch/'
                          'config/system/diagnostics/autoware-carla.yaml')
        original_graph = graph_path.read_bytes()
        graph = yaml.safe_load(original_graph)
        replacements = 0
        def replace(value):
            nonlocal replacements
            if isinstance(value, dict):
                if value.get('link') == '/autoware/localization/scan_matching_status':
                    value['link'] = '/autoware/localization/selected_pose_source'
                    replacements += 1
                for child in value.values():
                    replace(child)
            elif isinstance(value, list):
                for child in value:
                    replace(child)
        replace(graph)
        if replacements != 1:
            raise ValueError(f'Expected exactly one NDT localization dependency, got {replacements}')
        graph['units'].append(dict(path='/autoware/localization/selected_pose_source',
                                   type='diag',node='eagleye_ndt_warmup_handoff',
                                   name='selected_pose_source',timeout=3.0))
        graph_path.write_text(yaml.safe_dump(graph, sort_keys=False))
        changes['source_health_graph'] = dict(
            enabled=True, original_sha256=hashlib.sha256(original_graph).hexdigest(),
            adapted_sha256=hashlib.sha256(graph_path.read_bytes()).hexdigest(),
            replacements=replacements,
            retained='All native diagnostics, EKF/accuracy checks and thresholds; '
                     'raw NDT status remains in graph, outside the selected-source requirement')
    if pose_reference:
        launch_path=Path('/opt/autoware/tier4_localization_launch/share/tier4_localization_launch/'
                        'launch/pose_twist_estimator/eagleye/eagleye_rt.launch.xml')
        original_launch=launch_path.read_bytes()
        target='<arg name="output_pose" value="$(var output_pose_with_cov_name)"/>'
        text=original_launch.decode()
        if text.count(target)!=1:raise ValueError('Expected one native geo-pose output remap')
        launch_path.write_text(text.replace(target,'<arg name="output_pose" value="/eagleye_adapter/pose_antenna_raw"/>'))
        changes['pose_reference']=dict(enabled=True,
            convert_reference_point=convert_reference,
            raw_topic='/eagleye_adapter/pose_antenna_raw',
            output_topic='/localization/pose_estimator/eagleye/pose_with_covariance/to_relay',
            estimated_attitude_only=True,lever_source='public static TF base_link -> gnss_link',
            covariance=('rigid-point Jacobian propagation; no manual gain tuning' if convert_reference
                        else 'unchanged: startup guard only; no reference conversion'),
            startup_guard='first 5 source-time seconds only; raw poses retained',
            original_launch_sha256=hashlib.sha256(original_launch).hexdigest(),
            adapted_launch_sha256=hashlib.sha256(launch_path.read_bytes()).hexdigest())
    Path('/opt/eagleye_adapter_image_manifest.json').write_text(json.dumps(changes,indent=2))
    print(json.dumps(changes,indent=2))


if __name__=='__main__':
    main()
