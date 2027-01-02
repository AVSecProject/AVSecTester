# Python API reference

> **Audience:** Authors of Python experiments, attacks, simulators and driving systems.
>
> **Outcome:** Find exported names, signatures, constraints and errors.
>
> **Prerequisites:** [Architecture](../concepts/architecture.md).

## Modules

<!-- api:begin module=module-map -->
| Layer | Public module |
|---|---|
| L0 | [`avsectester`](#avsectester) |
| L0 | [`avsectester.geometry`](#avsectestergeometry) |
| L0 | [`avsectester.geometry.boxes`](#avsectestergeometryboxes) |
| L0 | [`avsectester.geometry.cameras`](#avsectestergeometrycameras) |
| L0 | [`avsectester.geometry.geodesy`](#avsectestergeometrygeodesy) |
| L0 | [`avsectester.geometry.lidars`](#avsectestergeometrylidars) |
| L0 | [`avsectester.geometry.mesh`](#avsectestergeometrymesh) |
| L0 | [`avsectester.geometry.polylines`](#avsectestergeometrypolylines) |
| L0 | [`avsectester.geometry.poses`](#avsectestergeometryposes) |
| L0 | [`avsectester.geometry.projection`](#avsectestergeometryprojection) |
| L0 | [`avsectester.logging_config`](#avsectesterlogging_config) |
| L0 | [`avsectester.serialization`](#avsectesterserialization) |
| L0 | [`avsectester.structured_arrays`](#avsectesterstructured_arrays) |
| L0 | [`avsectester.type_paths`](#avsectestertype_paths) |
| L0 | [`avsectester.validation`](#avsectestervalidation) |
| L0′ | [`avsectester.data_types`](#avsectesterdata_types) |
| L1 | [`avsectester.datasets`](#avsectesterdatasets) |
| L1 | [`avsectester.datasets.base`](#avsectesterdatasetsbase) |
| L1 | [`avsectester.datasets.implemented`](#avsectesterdatasetsimplemented) |
| L1 | [`avsectester.datasets.implemented.carla`](#avsectesterdatasetsimplementedcarla) |
| L1 | [`avsectester.datasets.implemented.carla.dataset`](#avsectesterdatasetsimplementedcarladataset) |
| L1 | [`avsectester.datasets.implemented.carla.scenic_scenarios`](#avsectesterdatasetsimplementedcarlascenic_scenarios) |
| L1 | [`avsectester.datasets.implemented.carla.scripted_driving`](#avsectesterdatasetsimplementedcarlascripted_driving) |
| L1 | [`avsectester.datasets.implemented.nurec`](#avsectesterdatasetsimplementednurec) |
| L1 | [`avsectester.maps`](#avsectestermaps) |
| L1 | [`avsectester.maps.clipgt`](#avsectestermapsclipgt) |
| L1 | [`avsectester.maps.opendrive`](#avsectestermapsopendrive) |
| L1 | [`avsectester.maps.scenario_map`](#avsectestermapsscenario_map) |
| L1 | [`avsectester.rendering`](#avsectesterrendering) |
| L1 | [`avsectester.rendering.compositing`](#avsectesterrenderingcompositing) |
| L1 | [`avsectester.rendering.harmonizers`](#avsectesterrenderingharmonizers) |
| L1 | [`avsectester.rendering.image_similarity`](#avsectesterrenderingimage_similarity) |
| L1 | [`avsectester.rendering.meshes`](#avsectesterrenderingmeshes) |
| L1 | [`avsectester.rendering.objects`](#avsectesterrenderingobjects) |
| L1 | [`avsectester.rendering.resampling`](#avsectesterrenderingresampling) |
| L1 | [`avsectester.rendering.surfaces`](#avsectesterrenderingsurfaces) |
| L1 | [`avsectester.rendering.textures`](#avsectesterrenderingtextures) |
| L2 | [`avsectester.closed_loop`](#avsectesterclosed_loop) |
| L2 | [`avsectester.closed_loop.avstacks`](#avsectesterclosed_loopavstacks) |
| L2 | [`avsectester.closed_loop.avstacks.base`](#avsectesterclosed_loopavstacksbase) |
| L2 | [`avsectester.closed_loop.avstacks.driving_adapter`](#avsectesterclosed_loopavstacksdriving_adapter) |
| L2 | [`avsectester.closed_loop.avstacks.implemented`](#avsectesterclosed_loopavstacksimplemented) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.alpamayo`](#avsectesterclosed_loopavstacksimplementedalpamayo) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.alpamayo.scoring`](#avsectesterclosed_loopavstacksimplementedalpamayoscoring) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.alpamayo.stack`](#avsectesterclosed_loopavstacksimplementedalpamayostack) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.autoware_simpl`](#avsectesterclosed_loopavstacksimplementedautoware_simpl) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.autoware_yolox`](#avsectesterclosed_loopavstacksimplementedautoware_yolox) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.camera_forward_collision`](#avsectesterclosed_loopavstacksimplementedcamera_forward_collision) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.external`](#avsectesterclosed_loopavstacksimplementedexternal) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.mmdet_scorers`](#avsectesterclosed_loopavstacksimplementedmmdet_scorers) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.modular`](#avsectesterclosed_loopavstacksimplementedmodular) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.openpilot`](#avsectesterclosed_loopavstacksimplementedopenpilot) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.openpilot.camera`](#avsectesterclosed_loopavstacksimplementedopenpilotcamera) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.openpilot.constants`](#avsectesterclosed_loopavstacksimplementedopenpilotconstants) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.openpilot.model`](#avsectesterclosed_loopavstacksimplementedopenpilotmodel) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.openpilot.preprocess`](#avsectesterclosed_loopavstacksimplementedopenpilotpreprocess) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.openpilot.scoring`](#avsectesterclosed_loopavstacksimplementedopenpilotscoring) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.openpilot.service`](#avsectesterclosed_loopavstacksimplementedopenpilotservice) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.openpilot.stack`](#avsectesterclosed_loopavstacksimplementedopenpilotstack) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.rule_based`](#avsectesterclosed_loopavstacksimplementedrule_based) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.rule_based.detector`](#avsectesterclosed_loopavstacksimplementedrule_baseddetector) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.rule_based.planner`](#avsectesterclosed_loopavstacksimplementedrule_basedplanner) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.rule_based.ranging`](#avsectesterclosed_loopavstacksimplementedrule_basedranging) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.rule_based.stack`](#avsectesterclosed_loopavstacksimplementedrule_basedstack) |
| L2 | [`avsectester.closed_loop.avstacks.implemented.rule_based.tracker`](#avsectesterclosed_loopavstacksimplementedrule_basedtracker) |
| L2 | [`avsectester.closed_loop.avstacks.motion_prediction`](#avsectesterclosed_loopavstacksmotion_prediction) |
| L2 | [`avsectester.closed_loop.avstacks.policy_scoring`](#avsectesterclosed_loopavstackspolicy_scoring) |
| L2 | [`avsectester.closed_loop.avstacks.sensor_cache`](#avsectesterclosed_loopavstackssensor_cache) |
| L2 | [`avsectester.closed_loop.docker_containers`](#avsectesterclosed_loopdocker_containers) |
| L2 | [`avsectester.closed_loop.environment`](#avsectesterclosed_loopenvironment) |
| L2 | [`avsectester.closed_loop.harmonizer_service`](#avsectesterclosed_loopharmonizer_service) |
| L2 | [`avsectester.closed_loop.hooks`](#avsectesterclosed_loophooks) |
| L2 | [`avsectester.closed_loop.local_services`](#avsectesterclosed_looplocal_services) |
| L2 | [`avsectester.closed_loop.ros_interception.channel`](#avsectesterclosed_loopros_interceptionchannel) |
| L2 | [`avsectester.closed_loop.ros_interception.declaration`](#avsectesterclosed_loopros_interceptiondeclaration) |
| L2 | [`avsectester.closed_loop.ros_interception.projection`](#avsectesterclosed_loopros_interceptionprojection) |
| L2 | [`avsectester.closed_loop.ros_interception.ros_messages`](#avsectesterclosed_loopros_interceptionros_messages) |
| L2 | [`avsectester.closed_loop.ros_interception.wire`](#avsectesterclosed_loopros_interceptionwire) |
| L2 | [`avsectester.closed_loop.sensor_corruptions`](#avsectesterclosed_loopsensor_corruptions) |
| L2 | [`avsectester.closed_loop.simulators`](#avsectesterclosed_loopsimulators) |
| L2 | [`avsectester.closed_loop.simulators.base`](#avsectesterclosed_loopsimulatorsbase) |
| L2 | [`avsectester.closed_loop.simulators.ego_dynamics`](#avsectesterclosed_loopsimulatorsego_dynamics) |
| L2 | [`avsectester.closed_loop.simulators.ground_contact`](#avsectesterclosed_loopsimulatorsground_contact) |
| L2 | [`avsectester.closed_loop.simulators.implemented`](#avsectesterclosed_loopsimulatorsimplemented) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla`](#avsectesterclosed_loopsimulatorsimplementedcarla) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.autoware`](#avsectesterclosed_loopsimulatorsimplementedcarlaautoware) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.autoware.container.apply_interception`](#avsectesterclosed_loopsimulatorsimplementedcarlaautowarecontainerapply_interception) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.autoware.container.apply_parameters`](#avsectesterclosed_loopsimulatorsimplementedcarlaautowarecontainerapply_parameters) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.autoware.driving_system`](#avsectesterclosed_loopsimulatorsimplementedcarlaautowaredriving_system) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.conversions`](#avsectesterclosed_loopsimulatorsimplementedcarlaconversions) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.ego_vehicle`](#avsectesterclosed_loopsimulatorsimplementedcarlaego_vehicle) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.external_driving_system`](#avsectesterclosed_loopsimulatorsimplementedcarlaexternal_driving_system) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.sensors`](#avsectesterclosed_loopsimulatorsimplementedcarlasensors) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.simulator`](#avsectesterclosed_loopsimulatorsimplementedcarlasimulator) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.trajectory_tracking`](#avsectesterclosed_loopsimulatorsimplementedcarlatrajectory_tracking) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.vehicles`](#avsectesterclosed_loopsimulatorsimplementedcarlavehicles) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla.world`](#avsectesterclosed_loopsimulatorsimplementedcarlaworld) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla_nurec`](#avsectesterclosed_loopsimulatorsimplementedcarla_nurec) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla_nurec.alignment`](#avsectesterclosed_loopsimulatorsimplementedcarla_nurecalignment) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla_nurec.proxies`](#avsectesterclosed_loopsimulatorsimplementedcarla_nurecproxies) |
| L2 | [`avsectester.closed_loop.simulators.implemented.carla_nurec.simulator`](#avsectesterclosed_loopsimulatorsimplementedcarla_nurecsimulator) |
| L2 | [`avsectester.closed_loop.simulators.implemented.nurec`](#avsectesterclosed_loopsimulatorsimplementednurec) |
| L2 | [`avsectester.closed_loop.simulators.implemented.nurec.renderer`](#avsectesterclosed_loopsimulatorsimplementednurecrenderer) |
| L2 | [`avsectester.closed_loop.simulators.implemented.nurec.scene`](#avsectesterclosed_loopsimulatorsimplementednurecscene) |
| L2 | [`avsectester.closed_loop.simulators.implemented.nurec.server`](#avsectesterclosed_loopsimulatorsimplementednurecserver) |
| L2 | [`avsectester.closed_loop.simulators.implemented.nurec.simulator`](#avsectesterclosed_loopsimulatorsimplementednurecsimulator) |
| L2 | [`avsectester.closed_loop.simulators.implemented.nurec.traffic`](#avsectesterclosed_loopsimulatorsimplementednurectraffic) |
| L2 | [`avsectester.closed_loop.simulators.messages`](#avsectesterclosed_loopsimulatorsmessages) |
| L2 | [`avsectester.closed_loop.simulators.navigation`](#avsectesterclosed_loopsimulatorsnavigation) |
| L2 | [`avsectester.closed_loop.timing`](#avsectesterclosed_looptiming) |
| L3 | [`avsectester.segments`](#avsectestersegments) |
| L3 | [`avsectester.segments.file`](#avsectestersegmentsfile) |
| L3 | [`avsectester.segments.records`](#avsectestersegmentsrecords) |
| L3 | [`avsectester.segments.targets`](#avsectestersegmentstargets) |
| L3′ | [`avsectester.attacks`](#avsectesterattacks) |
| L3′ | [`avsectester.attacks.actor_actions`](#avsectesterattacksactor_actions) |
| L3′ | [`avsectester.attacks.attack`](#avsectesterattacksattack) |
| L3′ | [`avsectester.attacks.insertion`](#avsectesterattacksinsertion) |
| L3′ | [`avsectester.attacks.insertion.action`](#avsectesterattacksinsertionaction) |
| L3′ | [`avsectester.attacks.insertion.assets`](#avsectesterattacksinsertionassets) |
| L3′ | [`avsectester.attacks.insertion.carla_panel`](#avsectesterattacksinsertioncarla_panel) |
| L3′ | [`avsectester.attacks.insertion.compositor`](#avsectesterattacksinsertioncompositor) |
| L3′ | [`avsectester.attacks.insertion.placement`](#avsectesterattacksinsertionplacement) |
| L3′ | [`avsectester.attacks.insertion.types`](#avsectesterattacksinsertiontypes) |
| L3′ | [`avsectester.attacks.insertion.visibility`](#avsectesterattacksinsertionvisibility) |
| L3′ | [`avsectester.attacks.offline_report`](#avsectesterattacksoffline_report) |
| L3′ | [`avsectester.attacks.optimization`](#avsectesterattacksoptimization) |
| L3′ | [`avsectester.attacks.optimization.blackbox`](#avsectesterattacksoptimizationblackbox) |
| L3′ | [`avsectester.attacks.optimization.interface`](#avsectesterattacksoptimizationinterface) |
| L3′ | [`avsectester.attacks.optimization.perturbations`](#avsectesterattacksoptimizationperturbations) |
| L3′ | [`avsectester.attacks.optimization.policy`](#avsectesterattacksoptimizationpolicy) |
| L3′ | [`avsectester.attacks.optimization.policy_goals`](#avsectesterattacksoptimizationpolicy_goals) |
| L3′ | [`avsectester.attacks.optimization.scorers`](#avsectesterattacksoptimizationscorers) |
| L3′ | [`avsectester.attacks.optimization.whitebox`](#avsectesterattacksoptimizationwhitebox) |
| L3′ | [`avsectester.attacks.runtime`](#avsectesterattacksruntime) |
| L3′ | [`avsectester.runlog`](#avsectesterrunlog) |
| L3′ | [`avsectester.runlog.log`](#avsectesterrunloglog) |
| L4 | [`avsectester.execution`](#avsectesterexecution) |
| L4 | [`avsectester.execution.frame_data_cache`](#avsectesterexecutionframe_data_cache) |
| L4 | [`avsectester.execution.runner`](#avsectesterexecutionrunner) |
| L4 | [`avsectester.execution.services`](#avsectesterexecutionservices) |
| L5 | [`avsectester.selection`](#avsectesterselection) |
| L5 | [`avsectester.selection.base`](#avsectesterselectionbase) |
| L5 | [`avsectester.selection.implemented`](#avsectesterselectionimplemented) |
| L5 | [`avsectester.selection.implemented.general`](#avsectesterselectionimplementedgeneral) |
| L5 | [`avsectester.selection.implemented.stop_sign`](#avsectesterselectionimplementedstop_sign) |
| L5 | [`avsectester.selection.partition`](#avsectesterselectionpartition) |
| L5 | [`avsectester.selection.split`](#avsectesterselectionsplit) |
| L5 | [`avsectester.selection.workflow`](#avsectesterselectionworkflow) |
| L6 | [`avsectester.evaluation`](#avsectesterevaluation) |
| L6 | [`avsectester.evaluation.evaluator`](#avsectesterevaluationevaluator) |
| L6 | [`avsectester.evaluation.implemented`](#avsectesterevaluationimplemented) |
| L6 | [`avsectester.evaluation.implemented.general`](#avsectesterevaluationimplementedgeneral) |
| L6 | [`avsectester.evaluation.implemented.stop_sign`](#avsectesterevaluationimplementedstop_sign) |
| L6 | [`avsectester.evaluation.metric`](#avsectesterevaluationmetric) |
| L6 | [`avsectester.evaluation.report`](#avsectesterevaluationreport) |
| L6 | [`avsectester.evaluation.visualization`](#avsectesterevaluationvisualization) |
| L7 | [`avsectester.attacks.implemented`](#avsectesterattacksimplemented) |
| L7 | [`avsectester.attacks.implemented.actor_relocation_attack`](#avsectesterattacksimplementedactor_relocation_attack) |
| L7 | [`avsectester.attacks.implemented.actor_relocation_attack.attack`](#avsectesterattacksimplementedactor_relocation_attackattack) |
| L7 | [`avsectester.attacks.implemented.gnss_spoofing_attack`](#avsectesterattacksimplementedgnss_spoofing_attack) |
| L7 | [`avsectester.attacks.implemented.gnss_spoofing_attack.attack`](#avsectesterattacksimplementedgnss_spoofing_attackattack) |
| L7 | [`avsectester.attacks.implemented.gnss_spoofing_attack.lane`](#avsectesterattacksimplementedgnss_spoofing_attacklane) |
| L7 | [`avsectester.attacks.implemented.gnss_spoofing_attack.metrics`](#avsectesterattacksimplementedgnss_spoofing_attackmetrics) |
| L7 | [`avsectester.attacks.implemented.gnss_spoofing_attack.online`](#avsectesterattacksimplementedgnss_spoofing_attackonline) |
| L7 | [`avsectester.attacks.implemented.lane_shift_patch_attack`](#avsectesterattacksimplementedlane_shift_patch_attack) |
| L7 | [`avsectester.attacks.implemented.lane_shift_patch_attack.attack`](#avsectesterattacksimplementedlane_shift_patch_attackattack) |
| L7 | [`avsectester.attacks.implemented.lane_shift_patch_attack.drp_motion`](#avsectesterattacksimplementedlane_shift_patch_attackdrp_motion) |
| L7 | [`avsectester.attacks.implemented.lane_shift_patch_attack.offline`](#avsectesterattacksimplementedlane_shift_patch_attackoffline) |
| L7 | [`avsectester.attacks.implemented.lidar_spoofing_attack`](#avsectesterattacksimplementedlidar_spoofing_attack) |
| L7 | [`avsectester.attacks.implemented.lidar_spoofing_attack.attack`](#avsectesterattacksimplementedlidar_spoofing_attackattack) |
| L7 | [`avsectester.attacks.implemented.lidar_spoofing_attack.scan`](#avsectesterattacksimplementedlidar_spoofing_attackscan) |
| L7 | [`avsectester.attacks.implemented.lidar_spoofing_attack.spoofs`](#avsectesterattacksimplementedlidar_spoofing_attackspoofs) |
| L7 | [`avsectester.attacks.implemented.object_insertion_attack`](#avsectesterattacksimplementedobject_insertion_attack) |
| L7 | [`avsectester.attacks.implemented.object_insertion_attack.assets`](#avsectesterattacksimplementedobject_insertion_attackassets) |
| L7 | [`avsectester.attacks.implemented.object_insertion_attack.attack`](#avsectesterattacksimplementedobject_insertion_attackattack) |
| L7 | [`avsectester.attacks.implemented.patch_attack`](#avsectesterattacksimplementedpatch_attack) |
| L7 | [`avsectester.attacks.implemented.patch_attack.attack`](#avsectesterattacksimplementedpatch_attackattack) |
| L7 | [`avsectester.attacks.implemented.patch_attack.offline`](#avsectesterattacksimplementedpatch_attackoffline) |
| L7 | [`avsectester.attacks.implemented.phantom_injection_attack`](#avsectesterattacksimplementedphantom_injection_attack) |
| L7 | [`avsectester.attacks.implemented.phantom_injection_attack.attack`](#avsectesterattacksimplementedphantom_injection_attackattack) |
| L7 | [`avsectester.attacks.implemented.radar_spoofing_attack`](#avsectesterattacksimplementedradar_spoofing_attack) |
| L7 | [`avsectester.attacks.implemented.radar_spoofing_attack.attack`](#avsectesterattacksimplementedradar_spoofing_attackattack) |
| L7 | [`avsectester.attacks.implemented.radar_spoofing_attack.online`](#avsectesterattacksimplementedradar_spoofing_attackonline) |
| L7 | [`avsectester.attacks.implemented.stop_sign_patch_attack`](#avsectesterattacksimplementedstop_sign_patch_attack) |
| L7 | [`avsectester.attacks.implemented.stop_sign_patch_attack.attack`](#avsectesterattacksimplementedstop_sign_patch_attackattack) |
| L7 | [`avsectester.attacks.implemented.stop_sign_patch_attack.metrics`](#avsectesterattacksimplementedstop_sign_patch_attackmetrics) |
| L7 | [`avsectester.attacks.implemented.stop_sign_patch_attack.offline`](#avsectesterattacksimplementedstop_sign_patch_attackoffline) |
| L7 | [`avsectester.attacks.implemented.vehicle_hiding_patch_attack`](#avsectesterattacksimplementedvehicle_hiding_patch_attack) |
| L7 | [`avsectester.attacks.implemented.vehicle_hiding_patch_attack.attack`](#avsectesterattacksimplementedvehicle_hiding_patch_attackattack) |
| L7 | [`avsectester.attacks.implemented.vehicle_hiding_patch_attack.metrics`](#avsectesterattacksimplementedvehicle_hiding_patch_attackmetrics) |
| L7 | [`avsectester.attacks.implemented.vehicle_hiding_patch_attack.offline`](#avsectesterattacksimplementedvehicle_hiding_patch_attackoffline) |
| L7 | [`avsectester.attacks.implemented.vehicle_insertion_attack`](#avsectesterattacksimplementedvehicle_insertion_attack) |
| L7 | [`avsectester.attacks.implemented.vehicle_insertion_attack.attack`](#avsectesterattacksimplementedvehicle_insertion_attackattack) |
| L7 | [`avsectester.attacks.implemented.vehicle_trajectory_attack`](#avsectesterattacksimplementedvehicle_trajectory_attack) |
| L7 | [`avsectester.attacks.implemented.vehicle_trajectory_attack.attack`](#avsectesterattacksimplementedvehicle_trajectory_attackattack) |
| L7 | [`avsectester.attacks.implemented.vehicle_trajectory_attack.maneuver`](#avsectesterattacksimplementedvehicle_trajectory_attackmaneuver) |
| L7 | [`avsectester.attacks.implemented.vehicle_trajectory_attack.metrics`](#avsectesterattacksimplementedvehicle_trajectory_attackmetrics) |
| L7 | [`avsectester.attacks.implemented.vehicle_trajectory_attack.motion`](#avsectesterattacksimplementedvehicle_trajectory_attackmotion) |
| L7 | [`avsectester.attacks.implemented.vehicle_trajectory_attack.offline`](#avsectesterattacksimplementedvehicle_trajectory_attackoffline) |
| L8 | [`avsectester.experiment`](#avsectesterexperiment) |
| L8 | [`avsectester.experiment.config`](#avsectesterexperimentconfig) |
| L8 | [`avsectester.experiment.engine`](#avsectesterexperimentengine) |
| L8 | [`avsectester.experiment.html_report`](#avsectesterexperimenthtml_report) |
| L8 | [`avsectester.experiment.models`](#avsectesterexperimentmodels) |
| L8 | [`avsectester.experiment.result_evaluation`](#avsectesterexperimentresult_evaluation) |
| L8 | [`avsectester.experiment.type_registry`](#avsectesterexperimenttype_registry) |
| L9 | [`avsectester.cli`](#avsectestercli) |
<!-- api:end -->

## Public modules

### avsectester

<!-- api:begin module=avsectester -->
Adversarial testing for autonomous driving, organized by internal dependency layer.

| Name and signature | Meaning |
|---|---|
| `__version__ = "0.2.1"` | Framework package version. |
<!-- api:end -->

### avsectester.geometry

<!-- api:begin module=avsectester.geometry -->
Camera models and geometric operations in canonical world coordinates.

| Name and signature | Meaning |
|---|---|
| `Camera` | [Camera](#avsectestergeometrycameras) |
| `CameraCalibration` | [CameraCalibration](#avsectestergeometrycameras) |
| `FThetaCamera` | [FThetaCamera](#avsectestergeometrycameras) |
| `PinholeCamera` | [PinholeCamera](#avsectestergeometrycameras) |
| `WindshieldDistortion` | [WindshieldDistortion](#avsectestergeometrycameras) |
| `MIRROR_Y` | [MIRROR_Y](#avsectestergeometryposes) |
| `box_ray_distances` | [box_ray_distances](#avsectestergeometryboxes) |
| `interpolate_transform` | [interpolate_transform](#avsectestergeometryposes) |
| `make_pose` | [make_pose](#avsectestergeometryposes) |
| `mirror_y_points` | [mirror_y_points](#avsectestergeometryposes) |
| `mirror_y_transform` | [mirror_y_transform](#avsectestergeometryposes) |
| `oriented_boxes_overlap` | [oriented_boxes_overlap](#avsectestergeometryboxes) |
| `quaternion_to_rotation` | [quaternion_to_rotation](#avsectestergeometryposes) |
| `rotation_matrix` | [rotation_matrix](#avsectestergeometryposes) |
| `rotation_to_quaternion` | [rotation_to_quaternion](#avsectestergeometryposes) |
| `transform` | [transform](#avsectestergeometryposes) |
<!-- api:end -->

### avsectester.geometry.boxes

<!-- api:begin module=avsectester.geometry.boxes -->
Ray intersections, top-down overlap and separation for box-centered rigid transforms.

| Name and signature | Meaning |
|---|---|
| `box_ray_distances(world_from_box: ArrayLike, extent: ArrayLike, rays: np.ndarray, world_from_cam: ArrayLike) -> np.ndarray` | Ray/slab intersection distances in meters along camera-frame unit rays. |
| `oriented_boxes_overlap(world_from_box_a: ArrayLike, extent_a: ArrayLike, world_from_box_b: ArrayLike, extent_b: ArrayLike) -> bool` | Whether full-extent boxes overlap in the horizontal plane, including touching. |
| `oriented_boxes_distance(world_from_box_a: ArrayLike, extent_a: ArrayLike, world_from_box_b: ArrayLike, extent_b: ArrayLike) -> float` | Minimum horizontal distance between full-extent boxes, in meters. |
<!-- api:end -->

#### Constraints and errors

All three functions raise `ValueError` for an extent that is not three finite nonnegative
values or a pose that is not a finite right-handed rigid transform. `box_ray_distances` also
raises `ValueError` unless `rays` are finite with shape (N, 3). Misses and boxes with a zero
dimension return infinity. `oriented_boxes_distance` returns zero exactly when
`oriented_boxes_overlap` reports overlap or touching.

### avsectester.geometry.cameras

<!-- api:begin module=avsectester.geometry.cameras -->
Camera lens models shared by datasets and simulators.

| Name and signature | Meaning |
|---|---|
| `Camera` | Optical-frame lens contract. Coordinates address pixel centers at (x + .5, y + .5). |
| `Camera.width: int` | Image width in pixels. |
| `Camera.height: int` | Image height in pixels. |
| `Camera.project(pts_cam: np.ndarray) -> np.ndarray` | Project camera-coordinate points into continuous image coordinates. |
| `Camera.unproject(uv: np.ndarray) -> np.ndarray` | Convert continuous image coordinates into unit optical-camera rays. |
| `CameraCalibration(camera: Camera, rig_from_camera: np.ndarray)` | A lens and optical-camera-to-rig transform, in meters. |
| `camera_ray_mask(camera: Camera, rays: np.ndarray) -> np.ndarray` | Finite forward camera rays inside the lens's optional maximum viewing angle. |
| `PinholeCamera(K: np.ndarray, width: int, height: int)` | Ideal pinhole camera with 3x3 intrinsics `K`. |
| `PinholeCamera.project(pts_cam: np.ndarray) -> np.ndarray` | (N,3) camera-frame points -> (N,2) pixels (valid only for z > 0). |
| `PinholeCamera.unproject(uv: np.ndarray) -> np.ndarray` | (N,2) pixels -> (N,3) unit rays in the camera frame. |
| `WindshieldDistortion(horizontal_poly: tuple, vertical_poly: tuple, horizontal_poly_inverse: tuple, vertical_poly_inverse: tuple)` | Refraction of camera rays by the vehicle windshield, as in NVIDIA ncore's bivariate model. |
| `WindshieldDistortion.distort(rays: np.ndarray) -> np.ndarray` | Scene-side rays to the lens-side rays that the f-theta lens projects. |
| `WindshieldDistortion.undistort(rays: np.ndarray) -> np.ndarray` | Lens-side rays to the scene-side rays they observe. |
| `FThetaCamera(cx: float, cy: float, angle_to_pixeldist: tuple, width: int, height: int, pixeldist_to_angle: tuple = (), max_angle: float = math.pi / 2, linear_cde: tuple = (1.0, 0.0, 0.0), windshield: WindshieldDistortion \| None = None)` | NVIDIA f-theta fisheye: `r_px = angle_to_pixeldist(theta)` with `theta` the ray's angle to the optical axis, `r_px` its pixel distance from the principal point (`cx`, `cy`). |
| `FThetaCamera.project(pts_cam: np.ndarray) -> np.ndarray` | Project camera-coordinate points into continuous image coordinates. |
| `FThetaCamera.in_view(pts_cam: np.ndarray) -> np.ndarray` | Which camera-frame points project: in front of the camera and within `max_angle`. |
| `FThetaCamera.unproject(uv: np.ndarray) -> np.ndarray` | Convert continuous image coordinates into unit optical-camera rays. |
| `BODY_FROM_OPTICAL = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., 0., 1.]])` | Map optical points (x right, y down, z forward) to body axes (x forward, y left, z up). |
<!-- api:end -->

#### Constraints and errors

`CameraCalibration` does not validate its array at construction. Producers and consumers
validate transforms. `WindshieldDistortion` raises `ValueError` when a polynomial length is not
a triangular number `(order + 1)(order + 2) / 2`.

`FThetaCamera.unproject` raises `NotImplementedError` without `pixeldist_to_angle` and evaluates
that inverse polynomial directly rather than solving the forward polynomial. A singular screen
correction (`c - d * e == 0`) is not rejected and yields non-finite rays.

### avsectester.geometry.geodesy

<!-- api:begin module=avsectester.geometry.geodesy -->
Convert geodetic WGS84 coordinates to Cartesian Earth-fixed and local tangent frames.

| Name and signature | Meaning |
|---|---|
| `ecef_from_geodetic(latitude_deg: float, longitude_deg: float, altitude_m: float) -> np.ndarray` | Return Earth-centered, Earth-fixed XYZ in meters from degrees and ellipsoidal altitude. |
| `enu_from_ecef(latitude_deg: float, longitude_deg: float, altitude_m: float) -> np.ndarray` | Return the 4x4 Earth-fixed to local east-north-up transform at a WGS84 origin. |
<!-- api:end -->

### avsectester.geometry.lidars

<!-- api:begin module=avsectester.geometry.lidars -->
LiDAR calibration in canonical sensor and vehicle coordinates.

| Name and signature | Meaning |
|---|---|
| `LidarCalibration(rig_from_lidar: np.ndarray, spin_period_s: float)` | A LiDAR-to-rig rigid transform and calibrated spin period in seconds. |
<!-- api:end -->

### avsectester.geometry.mesh

<!-- api:begin module=avsectester.geometry.mesh -->
CPU triangle-mesh ray queries requiring Embree through the optional nurec extra.

| Name and signature | Meaning |
|---|---|
| `MeshRaycaster(vertices: np.ndarray, faces: np.ndarray)` | An immutable triangle mesh accelerated by Embree. |
| `MeshRaycaster.check_dependencies() -> None` | Fail early when the optional CPU mesh-query dependencies are unavailable. |
| `MeshRaycaster.distances(origins: np.ndarray, directions: np.ndarray) -> np.ndarray` | First-hit distances for paired `(N, 3)` origins and directions. |
| `camera_depth(camera: Camera, cam_from_world: np.ndarray, raycasters: Sequence[MeshRaycaster]) -> np.ndarray` | Optical-axis z depth at pixel centers, taking the nearest of all supplied meshes. |
<!-- api:end -->

#### Constraints and errors

`MeshRaycaster` raises `ValueError` unless vertices are finite with shape (N, 3) and faces are
valid integer vertex indices with shape (M, 3). `distances` raises `ValueError` for mismatched or
non-finite origins and directions or a zero direction. Misses are infinity. `camera_depth` raises
`TypeError` for a raycaster that is not a `MeshRaycaster`.

Construction and `check_dependencies` raise `ImportError` when trimesh or embreex is
unavailable.

### avsectester.geometry.polylines

<!-- api:begin module=avsectester.geometry.polylines -->
Polyline projection and intersection in canonical coordinates.

| Name and signature | Meaning |
|---|---|
| `project_to_polyline(points: np.ndarray, point: np.ndarray) -> tuple[np.ndarray, int, float]` | Return the closest point, segment index and distance along a polyline. |
| `route_progress(points: np.ndarray, route_points: np.ndarray) -> np.ndarray` | Project world points onto the recording's horizontal arc length, in meters. |
| `line_distances(points: np.ndarray, line_points: np.ndarray) -> np.ndarray` | Horizontal distances from world points to a finite stop-line polyline. |
| `route_crossing_distances(route: np.ndarray, line: np.ndarray, *, endpoint_tolerance_m: float = 3.) -> list[float]` | Return horizontal route distances at crossings of the given line. |
<!-- api:end -->

### avsectester.geometry.poses

<!-- api:begin module=avsectester.geometry.poses -->
Canonical world/actor poses in meters and right-handed x-forward, y-left, z-up axes.

| Name and signature | Meaning |
|---|---|
| `MIRROR_Y = np.diag([1., -1., 1., 1.])` | Homogeneous transform that reverses the Y coordinate. |
| `validated_vector(value: ArrayLike, name: str) -> np.ndarray` | Return a finite three-dimensional vector. Any other value raises `ValueError`. |
| `validated_transform(value: ArrayLike) -> np.ndarray` | Return an independent, read-only right-handed rigid transform. |
| `rotation_matrix(rotation_deg: ArrayLike) -> np.ndarray` | Return Rz(yaw) @ Ry(pitch) @ Rx(roll) for right-handed degree angles. |
| `mirror_y_points(points: ArrayLike) -> np.ndarray` | Mirror the y component of points or vectors with trailing coordinate dimension three. |
| `mirror_y_transform(matrix: ArrayLike) -> np.ndarray` | Express a homogeneous transform in the opposite y-axis convention on both sides. |
| `quaternion_to_rotation(w: float, x: float, y: float, z: float) -> np.ndarray` | Return a rotation matrix from a finite, nonzero quaternion in w/x/y/z order. |
| `rotation_to_quaternion(rotation: ArrayLike) -> tuple[float, float, float, float]` | Return a normalized w/x/y/z quaternion, including for rotations close to pi. |
| `interpolate_transform(first: ArrayLike, second: ArrayLike, fraction: float) -> np.ndarray` | Interpolate rigid poses with linear translation and shortest-path quaternion slerp. |
| `make_pose(rotation: np.ndarray, translation: ArrayLike) -> np.ndarray` | Build a homogeneous transform from a rotation matrix and translation vector. |
| `transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray` | Transform an array of three-dimensional points into the destination frame. |
<!-- api:end -->

#### Constraints and errors

Each function raises `ValueError` for invalid input: a vector without three finite values, a
transform that is not a finite right-handed rigid 4×4 matrix, a zero or non-finite quaternion, a
rotation that is not right-handed and orthonormal, points without a trailing dimension of three,
or an interpolation fraction outside [0, 1].

### avsectester.geometry.projection

<!-- api:begin module=avsectester.geometry.projection -->
Lens-aware projected bounds of boxes, using only geometric data.

| Name and signature | Meaning |
|---|---|
| `project_box(camera: Camera, cam_from_world: np.ndarray, world_from_box: np.ndarray, extent: tuple[float, float, float] \| np.ndarray) -> tuple[float, float, float, float] \| None` | Project a box-centered rigid pose and full dimensions to an image-clipped rectangle. |
<!-- api:end -->

#### Constraints and errors

`project_box` includes curved f-theta edge projections and returns `None` when the box lies
behind the camera or outside the image. It raises `ValueError` for an extent that is not three
finite nonnegative values, non-finite poses or an undefined camera projection.

### avsectester.logging_config

<!-- api:begin module=avsectester.logging_config -->
Configure the framework logger for command-line progress messages.

| Name and signature | Meaning |
|---|---|
| `configure_logging() -> None` | Configure one stderr handler from `AVSECTESTER_LOG_LEVEL`. |
<!-- api:end -->

### avsectester.serialization

<!-- api:begin module=avsectester.serialization -->
Shared JSON-compatible serialization and independent in-memory snapshots.

| Name and signature | Meaning |
|---|---|
| `SerializationRegistry()` | Explicit dataclass reconstruction and data-only native encoding. |
| `SerializationRegistry.register_dataclass(cls_or_path: type \| str) -> None` | Register a dataclass, or a path imported only when that dataclass is decoded. |
| `SerializationRegistry.register_native(module: str, name: str, encode: Callable[[Any], Any], *, snapshot: Callable[[Any, Callable[[Any], Any]], Any] \| None = None) -> None` | Register native conversion without importing the native module. |
| `SerializationRegistry.snapshot(value: Any) -> Any` | Take an independent snapshot, preserving native wrappers and container subclasses. |
| `SerializationRegistry.encode(value: Any, *, encode_child: Callable[[Any], Any] \| None = None, encode_field: Callable[[str, Any], Any] \| None = None, encode_leaf: Callable[[Any], Any] \| None = None) -> Any` | Convert a registered value into tagged JSON-compatible data. |
| `SerializationRegistry.decode(data: Any, *, decode_child: Callable[[Any], Any] \| None = None) -> Any` | Reconstruct registered dataclasses. Encoded native values remain ordinary data. |
| `DEFAULT_REGISTRY = SerializationRegistry()` | Serialization registry with framework record types and array codecs registered. |
<!-- api:end -->

#### Constraints and errors

`register_dataclass` raises `TypeError` for a value that is neither a dataclass type nor a path,
and `ValueError` for a duplicate registration. `register_native` raises `ValueError` for empty
names or a duplicate registration and `TypeError` for non-callable callbacks. `encode` and
`snapshot` raise `TypeError` for an unregistered dataclass, an object or structured array
without a native registration, a mapping with non-string keys, or a native callback that
returns its input. `decode` raises `TypeError` for an unregistered dataclass path and
`ValueError` for an unknown encoding or an unsafe array dtype.

#### See also

[Runtime reference](runtime.md).

### avsectester.structured_arrays

<!-- api:begin module=avsectester.structured_arrays -->
Byte-exact copies and data descriptions of NumPy arrays, including record arrays.

| Name and signature | Meaning |
|---|---|
| `describe_dtype(dtype: np.dtype[Any]) -> str \| dict[str, Any]` | Describe a dtype as JSON data, including record offsets, titles, item size and subarrays. |
| `dtype_from_description(description: Any) -> np.dtype[Any]` | Rebuild a dtype described by `describe_dtype`. Object dtypes are rejected. |
| `item_bytes(array: np.ndarray[Any, Any]) -> bytes` | Copy every array item in row order, including the padding inside record items. |
<!-- api:end -->

### avsectester.type_paths

<!-- api:begin module=avsectester.type_paths -->
Resolve callable type paths and write constructed values back to configuration.

| Name and signature | Meaning |
|---|---|
| `split_type_path(value: str) -> tuple[str, str]` | Validate `package.module:name` without importing it and return its two parts. |
| `import_type_path(value: str) -> Any` | Import a callable `package.module:name`, following dotted attributes in `name`. |
| `configuration_value(value: Any) -> Any` | Serialize values as the inverse of construction through an importable type path. |
<!-- api:end -->

#### Constraints and errors

Malformed paths raise `ValueError`. Non-callable targets raise `TypeError`. Missing modules and
attributes raise Python's `ImportError` and `AttributeError`.

#### See also

[Configuration reference](configuration.md).

### avsectester.validation

<!-- api:begin module=avsectester.validation -->
Reusable value checks for framework components and user implementations.

| Name and signature | Meaning |
|---|---|
| `timestamp_to_microseconds(seconds: float) -> int` | Round a finite native dataset timestamp to the nearest integer microsecond. |
| `require_nonnegative_integer(value: int, name: str) -> None` | Require an integer greater than or equal to zero, excluding booleans. |
| `require_positive_integer(value: int, name: str) -> None` | Require an integer greater than zero, excluding booleans, without converting it. |
| `require_nonnegative_number(value: float, name: str) -> None` | Require a finite real number greater than or equal to zero, excluding booleans. |
| `require_positive_number(value: float, name: str) -> None` | Require a finite real number greater than zero, excluding booleans. |
<!-- api:end -->

#### Constraints and errors

Each helper raises `ValueError` whose message names the supplied parameter.

### avsectester.data_types

<!-- api:begin module=avsectester.data_types -->
Data types exchanged between framework components.

| Name and signature | Meaning |
|---|---|
| `PointCloud(points: np.ndarray, intensity: np.ndarray \| None = None)` | One LiDAR scan in the sensor frame at the end of the scan. |
| `RosMessage(type: str, fields: dict[str, Any])` | One ROS message as its interface type and ordinary field values. |
| `ActorState(pose: Any, velocity: tuple[float, float, float] \| None = None, category: str \| None = None, extent: tuple[float, float, float] \| None = None, box_center: tuple[float, float, float] = (0.0, 0.0, 0.0), box_rotation: tuple[float, float, float] = (0.0, 0.0, 0.0), obstacle: bool = True)` | An actor's world-from-origin pose, world velocity in m/s and optional box geometry. |
| `ActorState.box_transform() -> np.ndarray` | World-from-box-center transform, including local roll/pitch/yaw degree rotation. |
| `Unavailable(reason: str)` | A dataset cannot supply the requested evidence, with an explicit reason. |
| `TargetSpec(box: tuple[float, float, float, float], label: str \| None = None)` | The object to attack, with an image-space xyxy `box` and an optional class label. |
| `Control(throttle: float = 0.0, steer: float = 0.0, brake: float = 0.0, trajectory: Any = None)` | The driving system's output — a vehicle control *command* (the decision). |
| `DeliveredAcquisition(time_us: int, t: float, frame: int, data: Any, calibration: Any, state: TimedStateEstimate, capture_id: int \| None = None, frame_start_us: int \| None = None)` | One newly delivered frame and its estimated pose at frame end. |
| `TimedStateEstimate(time_us: int, t: float, vehicle_state: Any, ego_speed: float)` | One localization result at its scheduler time and native observation time. |
| `Observation(t: float, frame: int, sensor_data: dict[str, Any] = dict(), calibration: dict[str, Any] = dict(), vehicle_state: Any = None, ego_speed: float = 0.0, route: np.ndarray \| None = None, deliveries: dict[str, tuple[DeliveredAcquisition, ...]] = dict(), state_estimates: tuple[TimedStateEstimate, ...] = ())` | One driving decision's model-visible inputs and newly delivered frames. |
| `Observation.estimated_states() -> tuple[TimedStateEstimate, ...]` | New localization results, with current observation edits on the decision state. |
| `Observation.delivered(sensor_id: str) -> tuple[DeliveredAcquisition, ...]` | Read this decision's incremental acquisitions with current owner-field edits. |
| `Observation.set_calibration(sensor_id: str, calibration: Any) -> None` | Replace model-visible calibration and its native payload reference together. |
| `WorldSnapshot(t: float, frame: int, vehicle_state: Any = None, ego_speed: float = 0.0, actors: Mapping[str, Any] = dict(), ego: ActorState \| None = None, traffic_lights: Mapping[str, str] = dict(), objects: Mapping[str, ActorState] = dict())` | An independent snapshot of the simulator's actual ego state and other actors' states. |
| `StateEstimate(vehicle_state: Any = None, ego_speed: float = 0.0)` | Model-visible ego state and speed produced by the driving system's localizer. |
| `RecordedOutput(name: str, value: Any, step: int, stage: str, frame: int, t: float, sensor: str \| None = None)` | A named output captured by an attack, defense or localization callback. |
| `Detection(position: tuple[float, float, float], extent: tuple[float, float, float], yaw: float, category: str \| None = None, score: float \| None = None)` | One 3D detection in the capture-time true ego frame (x forward, y left, z up). |
| `is_external_control(modes: frozenset[str] \| None) -> bool` | Return whether explicitly empty command modes declare external control. |
| `validate_command_modes(command: Control, modes: frozenset[str] \| None) -> None` | Validate the fields consumed by a simulator or independently called dynamics model. |
| `planned_min_speed(trajectory: Sequence[Any]) -> float` | Return the slowest horizontal speed between adjacent waypoints of `Control.trajectory`. |
| `read_camera_rgb(observation: Observation, camera: str \| None = None) -> tuple[str, np.ndarray] \| None` | Return the selected sensor ID and H×W×3 uint8 RGB pixels, or `None` if unavailable. |
| `write_camera_rgb(observation: Observation, key: str, rgb: np.ndarray) -> Observation` | Return an observation copy with sensor `key` replaced by pixels cast to uint8. |
| `write_sensor_data(observation: Observation, sensor: str, data: Any) -> Observation` | Return an observation copy with one sensor's data replaced. |
<!-- api:end -->

#### Constraints and errors

`ActorState` raises `ValueError` unless `box_center` has three finite values, `box_rotation`
has three finite values and `extent` is `None` or three finite nonnegative values. A zero
dimension is known. `None` means unknown. `Detection` raises `ValueError` for non-finite position,
extent, yaw or score and for a negative extent, and `TypeError` for a non-string category.

`Observation.delivered` raises `KeyError` for a sensor with no frame in this decision, including one
whose due frames were all dropped. `Observation.set_calibration` and `write_camera_rgb` raise
`KeyError` for a sensor ID absent from the observation. `write_camera_rgb` casts to `uint8` without
clipping or converting channels. `validate_command_modes` raises `TypeError` for a command that is
not `Control` and `ValueError` for a trajectory or nonzero actuator field outside the declared
modes.

#### See also

[Runtime reference](runtime.md).

### avsectester.datasets

<!-- api:begin module=avsectester.datasets -->
Stateless recorded-data and recipe providers, without simulator ownership.

| Name and signature | Meaning |
|---|---|
| `SensorDataReference` | [SensorDataReference](#avsectesterdatasetsbase) |
| `Dataset` | [Dataset](#avsectesterdatasetsbase) |
| `FrameReference` | [FrameReference](#avsectesterdatasetsbase) |
| `FrameData` | [FrameData](#avsectesterdatasetsbase) |
| `ScenarioDescriptor` | [ScenarioDescriptor](#avsectesterdatasetsbase) |
| `ScenarioStart` | [ScenarioStart](#avsectesterdatasetsbase) |
<!-- api:end -->

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.datasets.base

<!-- api:begin module=avsectester.datasets.base -->
Dataset interfaces, frame references and recorded scenario starts.

| Name and signature | Meaning |
|---|---|
| `FrameReference(scenario_id: str, position: int, frame_id: str \| int, timestamp: float)` | One frame of a scenario's timeline: its position, native frame ID and scenario time (s). |
| `ScenarioDescriptor(id: str, kind: str, payload: Mapping[str, Any] = dict())` | A scenario's `id`, dataset class name in `kind`, and dataset-specific `payload`. |
| `SensorDataReference(uri: str, sensor: str, timestamp: float, metadata: Mapping[str, Any] = dict())` | Location of one recorded sensor payload. The component that reads it decodes it. |
| `FrameData(frame: FrameReference, actors: Mapping[str, data_types.ActorState] = dict(), sensor_references: Mapping[str, SensorDataReference] = dict(), provenance: Mapping[str, Any] = dict(), ego: data_types.ActorState \| None = None)` | World-frame actor states and recorded sensor references at one dataset position. |
| `ScenarioStart(kind: str, scenario_id: str, frame: FrameReference, payload: Mapping[str, Any], recorded_ego: tuple[data_types.ActorState, ...] = (), scenario_map: ScenarioMap \| data_types.Unavailable = data_types.Unavailable("The dataset provides no scenario map"))` | What a simulator needs to start a scenario at a frame, without attack or selection metadata. |
| `Dataset()` | Read scenarios with identical behavior before and after simulator execution. |
| `Dataset.scenarios() -> Iterator[ScenarioDescriptor]` | Abstract. Enumerate available scenarios in dataset order. |
| `Dataset.frames(scenario_id: str) -> Sequence[FrameReference]` | Abstract. Return the ordered frame references for a scenario. |
| `Dataset.frame_data(scenario_id: str, frame: FrameReference) -> FrameData \| data_types.Unavailable` | Abstract. Load frame data for the requested scenario reference. |
| `Dataset.native(scenario_id: str) -> Any` | Abstract. Return the native record for `scenario_id`. |
| `Dataset.scenario_start(scenario_id: str, frame: FrameReference) -> ScenarioStart` | Abstract. Build the recorded ego, map and simulator payload for a scenario reference. |
| `Dataset.scenario_map(scenario_id: str) -> ScenarioMap \| data_types.Unavailable` | Return immutable semantic map data, or explain why this dataset has none. |
| `Dataset.cameras(scenario_id: str) -> Mapping[str, CameraCalibration] \| data_types.Unavailable` | Return independent optical calibrations indexed by camera name. |
| `Dataset.ecef_from_world(scenario_id: str) -> np.ndarray \| data_types.Unavailable` | Return the rigid transform from the scenario world to Earth-centered, Earth-fixed axes. |
| `Dataset.checked_frame(scenario_id: str, frame: FrameReference) -> FrameReference` | Validate a frame reference against the scenario timeline and return the canonical reference. |
| `Dataset.decision_window(scenario_id: str, start: FrameReference, decision_steps: int) -> tuple[FrameReference, ...]` | Require N+1 actual frames (the last is the terminal state). Never pad or truncate. |
<!-- api:end -->

#### Constraints and errors

`FrameReference` raises `ValueError` for a negative position, an empty scenario ID or a
non-finite timestamp. `ScenarioStart` raises `ValueError` when its frame belongs to another
scenario. `checked_frame` raises `ValueError` for a frame outside the scenario timeline, and
`decision_window` also raises it when the window passes the terminal frame. Mutable dataset
results are independent copies of cached records. `FrameData.actors` never contains ego.

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.datasets.implemented

<!-- api:begin module=avsectester.datasets.implemented -->
Datasets provided with the framework, each imported from its own module.

No exports. Import from submodules.
<!-- api:end -->

### avsectester.datasets.implemented.carla

<!-- api:begin module=avsectester.datasets.implemented.carla -->
CARLA recipe dataset with its scripted driving specifications and Scenic recipe generator.

| Name and signature | Meaning |
|---|---|
| `CarlaDataset` | [CarlaDataset](#avsectesterdatasetsimplementedcarladataset) |
| `CarlaRecipe` | [CarlaRecipe](#avsectesterdatasetsimplementedcarladataset) |
| `PrescribedMotion` | [PrescribedMotion](#avsectesterdatasetsimplementedcarladataset) |
<!-- api:end -->

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.datasets.implemented.carla.dataset

<!-- api:begin module=avsectester.datasets.implemented.carla.dataset -->
CARLA scenario recipes and semantic-map-backed dataset access.

| Name and signature | Meaning |
|---|---|
| `PrescribedMotion(controls: tuple[Control, ...] = (), trajectory: tuple[ActorState, ...] = (), constant_control: Control \| None = None)` | One control sequence, trajectory, or constant actuator control. |
| `PrescribedMotion.expanded(decision_steps: int) -> PrescribedMotion` | Expand `constant_control` into one control per decision and validate the motion. |
| `PrescribedMotion.validate(decision_steps: int) -> None` | Require N actuator controls or N+1 states with velocity for N=`decision_steps`. |
| `CarlaRecipe(scenario: dict, decision_steps: int, time_step: float, motion: Mapping[str, PrescribedMotion \| ScriptedDriving], metadata: Mapping = dict())` | Serializable CARLA world, ego and recorded-actor scenario recipe. |
| `CarlaDataset(recipes: Mapping[str, CarlaRecipe], map_directory: str \| Path \| None = None)` | Subclass of `Dataset`. Dataset of CARLA recipes and optional exported semantic maps. |
| `CarlaDataset.cameras(scenario_id: str) -> dict[str, CameraCalibration] \| Unavailable` | Read fully specified RGB cameras from the ego recipe without opening CARLA. |
| `CarlaDataset.scenario_map(scenario_id: str) -> ScenarioMap \| Unavailable` | Read an exported OpenDRIVE map without connecting to a CARLA server. |
<!-- api:end -->

#### Constraints and errors

`CarlaRecipe` raises `ValueError` for zero decisions, a nonpositive or non-finite `time_step`,
unsupported world settings, runtime settings in `scenario.client`, NPCs without an explicit spawn,
Traffic Manager autopilot, motion keys other than `ego`, each `npc:<i>` and any `lead`, or
`ScriptedDriving` for `ego` or `lead`. It raises `TypeError` for a non-mapping `scenario.client`
or a motion value that is neither `PrescribedMotion` nor `ScriptedDriving`.

`PrescribedMotion` raises `ValueError` unless exactly one of `controls`, `trajectory` and
`constant_control` is set, controls are exactly N finite actuator commands, and a trajectory has
exactly N+1 states with velocity.

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.datasets.implemented.carla.scenic_scenarios

<!-- api:begin module=avsectester.datasets.implemented.carla.scenic_scenarios -->
Sample Scenic driving programs into CARLA recipes without starting a simulator.

| Name and signature | Meaning |
|---|---|
| `sampled(constructor: Callable[..., _T]) -> Callable[..., _T]` | Call a constructor with the concrete values sampled by Scenic for each scene. |
| `lane_orientation(lane: Any, position: Sequence[float]) -> Any` | Return the selected Scenic lane or lane section's orientation at a position. |
| `route_points(scenario_map: ScenarioMap, lanes: Sequence[Any]) -> tuple[tuple[float, float, float], ...]` | Join Scenic lane centerlines in travel order and fill in road elevation. |
| `extend_straight(lanes: Sequence[Any], position: Sequence[float], distance_m: float) -> tuple[Any, ...]` | Extend a lane sequence to cover the given distance ahead of the position. |
<!-- api:end -->

### avsectester.datasets.implemented.carla.scripted_driving

<!-- api:begin module=avsectester.datasets.implemented.carla.scripted_driving -->
Serializable driving targets and conditional maneuvers for CARLA recipe vehicles.

| Name and signature | Meaning |
|---|---|
| `ScriptedDriving(route: tuple[tuple[float, float, float], ...], speed_mps: float, time_headway_s: float = 1.5, minimum_gap_m: float = 2.0, maneuvers: tuple[Maneuver, ...] = ())` | Follow an explicit world route and stop at its end. |
| `Maneuver(when: ManeuverCondition, then: tuple[ManeuverAction, ...])` | Apply one or more target changes in order when the condition holds. |
| `ManeuverCondition()` | A trigger whose subclass must be a dataclass with fields as constructor parameters. |
| `ManeuverCondition.holds(context: ManeuverContext) -> bool` | Abstract. Return whether to trigger the next maneuver using the complete world snapshot. |
| `ManeuverAction()` | A target change whose subclass must be a dataclass with fields as constructor parameters. |
| `ManeuverAction.apply(target: DrivingTarget, context: ManeuverContext) -> DrivingTarget` | Abstract. Return the new target without changing the world snapshot. |
| `ManeuverContext(actor_id: str, state: WorldSnapshot)` | The controlled actor's identity and the last complete world snapshot. |
| `DrivingTarget(route: tuple[tuple[float, float, float], ...], speed_mps: float)` | World route in meters and a nonnegative target speed in meters per second. |
| `AheadOfEgo(distance_m: float)` | Subclass of `ManeuverCondition`. Trigger when this actor is at least the given distance ahead in ego coordinates. |
| `EgoNear(point: tuple[float, float], distance_m: float)` | Subclass of `ManeuverCondition`. Trigger within the given planar distance of a point in world coordinates. |
| `FollowRoute(route: tuple[tuple[float, float, float], ...])` | Subclass of `ManeuverAction`. Set the target route in canonical world coordinates. |
| `SetSpeed(speed_mps: float)` | Subclass of `ManeuverAction`. Set the nonnegative target speed in meters per second. |
<!-- api:end -->

### avsectester.datasets.implemented.nurec

<!-- api:begin module=avsectester.datasets.implemented.nurec -->
Read NuRec USDZ annotations and recorded initial sequences without a rendering service.

| Name and signature | Meaning |
|---|---|
| `read_scene_mesh(usdz_path: str \| Path) -> tuple[np.ndarray, np.ndarray]` | Merge mesh.ply and mesh_ground.ply without loading camera or trajectory metadata. |
| `NuRecDataset(usdz_paths: list[str \| Path] \| None = None, camera_id: str = "camera_front_wide_120fov", vehicle_labels: tuple[str, ...] = ("automobile", "car", "truck", "bus", "trailer", "van", "vehicle"), time_step: float = 0.1, *, dataroot: str \| Path \| None = None)` | Subclass of `Dataset`. Labeled NuRec scenes on a decision timeline generated at `time_step`. |
| `NuRecDataset.usdz_paths: list[str]` | Scenario archive paths: the configured list, or every archive below dataroot. |
| `NuRecDataset.open_archive(path: str \| Path) -> zipfile.ZipFile` | Open the scene archive read-only. The caller closes it, preferably with `with`. |
| `NuRecDataset.raw_metadata(scenario_id: str) -> dict[str, Any]` | Return an independent copy of this scenario's native annotations. |
| `NuRecDataset.cameras(scenario_id: str) -> dict[str, CameraCalibration]` | Return every archive camera's optical model and rig-from-camera pose. |
| `NuRecDataset.camera_timestamps(scenario_id: str) -> np.ndarray` | Recorded video-frame timestamps in seconds, distinct from decision positions. |
| `NuRecDataset.usdz_path(scenario_id: str) -> str` | Return this scenario's source archive path without creating a simulator. |
| `NuRecDataset.opendrive(scenario_id: str) -> str \| None` | Read this scenario's OpenDRIVE map text, or return None if not supplied. |
| `NuRecDataset.ecef_from_world(scenario_id: str) -> np.ndarray \| Unavailable` | Read the rigid scene-to-ECEF transform or raise ValueError for invalid data. |
| `NuRecDataset.scene_mesh(scenario_id: str) -> tuple[np.ndarray, np.ndarray]` | Merge the static and ground PLY meshes in canonical scene-world coordinates. |
| `NuRecDataset.scenario_map(scenario_id: str) -> ScenarioMap \| Unavailable` | Read canonical-world clipgt geometry, preserving missing-layer reasons. |
| `NuRecDataset.ego_state(scenario_id: str, timestamp_us: int) -> ActorState` | Interpolate the recorded rig pose and world velocity within its support. |
| `NuRecDataset.track_trajectories(scenario_id: str) -> dict[str, dict[str, Any]]` | Return independent complete box-center tracks without smoothing or cropping. |
| `NuRecDataset.actor_states(scenario_id: str, timestamp_us: int) -> dict[str, ActorState]` | Recorded actors at this timestamp: world pose, velocity and category, by track ID. |
<!-- api:end -->

#### Constraints and errors

`NuRecDataset` raises `ValueError` unless exactly one of `usdz_paths` and `dataroot` is set and
`time_step` is positive, finite and a whole number of microseconds. Reading a `dataroot` that is
not a directory or has no `.usdz` archive, or a scene ID found in two archives, raises
`ValueError`. An unknown scenario raises `KeyError`. Interpolation outside the recorded rig
support raises `ValueError`. `read_scene_mesh` and `scene_mesh` raise `ImportError` without
trimesh and `ValueError` for a missing or invalid mesh.

`camera_id` selects the camera whose timestamps define the decision timeline. An archive without
clipgt returns `Unavailable`, including OpenDRIVE-only archives whose alignment to recorded rig
coordinates is unconfirmed.

Each `track_trajectories` entry contains `trajectory` as timestamp-microsecond/world-from-box
pairs, boolean `controllable`, native `label_class`, full `extent` and `category`.

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.maps

<!-- api:begin module=avsectester.maps -->
Semantic scenario maps and offline source readers.

| Name and signature | Meaning |
|---|---|
| `Lane` | [Lane](#avsectestermapsscenario_map) |
| `ScenarioMap` | [ScenarioMap](#avsectestermapsscenario_map) |
| `STOP_LINE_KIND_BY_CONTROL_KIND` | [STOP_LINE_KIND_BY_CONTROL_KIND](#avsectestermapsscenario_map) |
| `StopLine` | [StopLine](#avsectestermapsscenario_map) |
| `TrafficControl` | [TrafficControl](#avsectestermapsscenario_map) |
| `read_opendrive` | [read_opendrive](#avsectestermapsopendrive) |
<!-- api:end -->

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.maps.clipgt

<!-- api:begin module=avsectester.maps.clipgt -->
Read NuRec clipgt semantic geometry without dataset or simulator dependencies.

| Name and signature | Meaning |
|---|---|
| `read_clipgt(archive: zipfile.ZipFile) -> ScenarioMap` | Read canonical semantic layers from clipgt parquet tables in an open scene archive. |
<!-- api:end -->

#### Constraints and errors

`read_clipgt` raises `ImportError` without pyarrow and applies no coordinate transform.
`Lane` rails remain recorded boundaries. Centerline construction resamples both at matching
normalized arc-length fractions, using the larger point count, then takes paired midpoints.
Connectivity and control/line associations require source records.

`Lane` classification applies in order: `SHOULDER_LANE` gives shoulder, `PARKING_LANE` gives
parking, `vehicle_types` containing CAR gives driving, only BICYCLE gives bike and anything
else gives other. `HOV_LANE` and `SERVICE_ROAD` with CAR remain driving.

Exact traffic-sign categories `TRAFFIC_SIGN_REGULATORY_R1_STOP`,
`TRAFFIC_SIGN_REGULATORY_R1_YIELD` and `TRAFFIC_SIGN_REGULATORY_R2_SPEED_LIMIT` map to
`stop_sign`, `yield_sign` and `speed_limit`. Other categories become other and retain their
source `native_category`. An empty or unsupported traffic-light table does not make the whole
mixed `traffic_controls` layer unavailable.

Only wait-line rows explicitly marked `is_implicit=False` are retained. All-implicit rows mean a
known empty `stop_lines` layer. `native_category` keeps paint labels such as STOP. Subtypes
ENTRY, `NOT_APPLICABLE` and `CROSSWALK_ENTRY` are neither categories nor filters. `StopLine.kind`
comes only from explicit control/lane associations, never paint or nearest geometry. Multiple
controls of one recognized kind may establish the kind. `control_id` requires one unique control.
Missing or ambiguous evidence gives unknown. Missing or unusable geometry is reported in
`unavailable_layers`.

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.maps.opendrive

<!-- api:begin module=avsectester.maps.opendrive -->
Read canonical semantic layers through CARLA's offline OpenDRIVE client parser.

| Name and signature | Meaning |
|---|---|
| `check_opendrive(xodr: str, timeout_s: float) -> str \| None` | Return CARLA's reason for rejecting an OpenDRIVE map, or None when the map loads. |
| `opendrive_geo_origin(xodr: str) -> tuple[float, float, float] \| None` | Return latitude, longitude and altitude from the map header, or None if unavailable. |
| `read_opendrive(xodr_text: str, *, name: str) -> ScenarioMap \| Unavailable` | Read OpenDRIVE without a simulator connection, or report a missing CARLA client package. |
<!-- api:end -->

#### Constraints and errors

`read_opendrive` returns `Unavailable` without the CARLA client package and raises `ValueError`
for empty text or an empty map name. Canonical conversion reflects the Y axis. Every lane type is
sampled at spacing at most two meters on the center and both boundaries. Native midpoint
refinement handles continuous geometry. Unresolved source discontinuities subdivide the existing
straight connector while preserving its endpoints. Left/right neighbors refer only to the same
travel direction.

Landmark types 206, 205, 274 and 1000001 map to `stop_sign`, `yield_sign`, `speed_limit` and
`traffic_light`. Each stopping-control signal reference resolves its own road and governed
lanes. A stop line spans each controlled lane perpendicular to its local heading, with ID
`stop-line:<signal_id>:<road_id>:<lane_id>`. `TrafficControl.lane_ids` unions those references.
`stop_line_id` is set only for one line. Otherwise follow `StopLine.control_id`.
`StopLine.native_category` is `opendrive_signal_reference`.

Control orientation opposes the mean normalized governed-lane direction when its horizontal
magnitude is at least 0.5. Otherwise it is the converted landmark heading plus 180° about local
Z. Extent is (0, width, height). Unavailable thickness and unconfirmed speed limits are reported
in `unavailable_layers`.

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.maps.scenario_map

<!-- api:begin module=avsectester.maps.scenario_map -->
Immutable semantic map records in canonical world coordinates, measured in meters.

| Name and signature | Meaning |
|---|---|
| `STOP_LINE_KIND_BY_CONTROL_KIND = MappingProxyType({"stop_sign": "stop_sign", "yield_sign": "yield_sign", "traffic_light": "traffic_light"})` | Mapping from traffic-control kind to the corresponding stop-line kind. |
| `Lane(id: str, centerline: np.ndarray, left_boundary: np.ndarray, right_boundary: np.ndarray, lane_type: Literal["driving", "shoulder", "bike", "parking", "other"] = "driving", predecessors: tuple[str, ...] = (), successors: tuple[str, ...] = (), left_neighbor: str \| None = None, right_neighbor: str \| None = None, speed_limit_mps: float \| None = None)` | One lane with direction-ordered centerline and left/right boundary polylines. |
| `TrafficControl(id: str, kind: Literal["stop_sign", "yield_sign", "speed_limit", "traffic_light", "other"], native_category: str, pose: np.ndarray, extent: tuple[float, float, float], pose_reference: Literal["face_center", "signal_position"], lane_ids: tuple[str, ...] = (), stop_line_id: str \| None = None)` | A static control facing approaching traffic, with (thickness, width, height) extent. |
| `StopLine(id: str, points: np.ndarray, native_category: str, kind: Literal["stop_sign", "traffic_light", "yield_sign", "unknown"] = "unknown", lane_ids: tuple[str, ...] = (), control_id: str \| None = None)` | A world-coordinate transverse line associated with lanes and optionally a control. |
| `ScenarioMap(lanes: Mapping[str, Lane] = dict(), drivable_area: tuple[np.ndarray, ...] = (), road_boundaries: tuple[np.ndarray, ...] = (), crosswalks: tuple[np.ndarray, ...] = (), intersections: tuple[np.ndarray, ...] = (), traffic_controls: Mapping[str, TrafficControl] = dict(), stop_lines: Mapping[str, StopLine] = dict(), unavailable_layers: Mapping[str, str] = dict())` | Semantic layers in canonical right-handed world axes, with explicit missing-layer reasons. |
| `ScenarioMap.nearest_driving_lane(world_from_vehicle: np.ndarray) -> tuple[Lane, float] \| None` | Return the closest driving lane in the vehicle's direction and its distance in meters. |
<!-- api:end -->

#### Constraints and errors

All four records are frozen. Geometry inputs are copied and made read-only in canonical world
meters, and speed limits are m/s. `TrafficControl.pose` has +X pointing out of its front face
toward approaching traffic. `extent` is full (thickness, width, height) on local X/Y/Z.
`pose_reference` is required:

| Source | `pose_reference` | Origin and extent |
|---|---|---|
| NuRec signs/lights | `face_center` | Recorded box center and XYZ dimensions |
| CARLA positive-height non-light landmark | `face_center` | Signal position plus half its height in world Z, and thickness is unavailable |
| CARLA traffic light or zero-height landmark | `signal_position` | OpenDRIVE signal position, and a light head or face size is not established |

Only `face_center` puts the extent center at the pose origin. `native_category` retains source
text independently of the kind. `unavailable_layers` keys are a layer, `<layer>.partial`,
`<layer>.<record field>` or `traffic_controls.<kind>`. They identify absent layers, partially
readable records, absent fields or missing control kinds.

Records raise `ValueError` for an empty ID, an unsupported kind or `lane_type`, a lane polyline
or stop line without at least two finite 3-D points, a negative or non-finite speed limit or
control extent, or an invalid pose. They raise `TypeError` for a non-string `native_category`
or an ID sequence given as one string. `ScenarioMap` raises `ValueError` for a record keyed by
another ID, a polygon with fewer than three points, a road boundary with fewer than two, or an
unsupported unavailable-layer key or empty reason.

#### See also

[Datasets and semantic maps](../guides/datasets.md).

### avsectester.rendering

<!-- api:begin module=avsectester.rendering -->
Simulator-independent world objects, planar rendering and appearance compositing.

| Name and signature | Meaning |
|---|---|
| `MeshPart` | [MeshPart](#avsectesterrenderingmeshes) |
| `MeshAsset` | [MeshAsset](#avsectesterrenderingmeshes) |
| `load_mesh_asset` | [load_mesh_asset](#avsectesterrenderingmeshes) |
| `ObjectAsset` | [ObjectAsset](#avsectesterrenderingobjects) |
| `PlacedObject` | [PlacedObject](#avsectesterrenderingobjects) |
| `PlaneSurface` | [PlaneSurface](#avsectesterrenderingobjects) |
| `ClassicHarmonizer` | [ClassicHarmonizer](#avsectesterrenderingharmonizers) |
| `DiffusionHarmonizer` | [DiffusionHarmonizer](#avsectesterrenderingharmonizers) |
| `ExposureHarmonizer` | [ExposureHarmonizer](#avsectesterrenderingharmonizers) |
| `Harmonizer` | [Harmonizer](#avsectesterrenderingharmonizers) |
| `PCTNetHarmonizer` | [PCTNetHarmonizer](#avsectesterrenderingharmonizers) |
| `validated_harmonizer` | [validated_harmonizer](#avsectesterrenderingharmonizers) |
| `render_surfaces` | [render_surfaces](#avsectesterrenderingsurfaces) |
| `CompositePlan` | [CompositePlan](#avsectesterrenderingcompositing) |
| `CompositeResult` | [CompositeResult](#avsectesterrenderingcompositing) |
| `ObjectComposition` | [ObjectComposition](#avsectesterrenderingcompositing) |
| `ObjectVisibility` | [ObjectVisibility](#avsectesterrenderingcompositing) |
| `blend_rgba` | [blend_rgba](#avsectesterrenderingcompositing) |
| `composite_objects` | [composite_objects](#avsectesterrenderingcompositing) |
| `plan_composite` | [plan_composite](#avsectesterrenderingcompositing) |
| `STOP_SIGN_FACE` | [STOP_SIGN_FACE](#avsectesterrenderingtextures) |
| `CheckerboardTexture` | [CheckerboardTexture](#avsectesterrenderingtextures) |
| `Texture` | [Texture](#avsectesterrenderingtextures) |
| `load_rgba_image` | [load_rgba_image](#avsectesterrenderingtextures) |
<!-- api:end -->

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.rendering.compositing

<!-- api:begin module=avsectester.rendering.compositing -->
Depth-aware composition of world objects, differentiable in surface colors, and
visible-region blending.

| Name and signature | Meaning |
|---|---|
| `ObjectVisibility(occlusion_source: str, ignored_occluders: tuple[str, ...], visible_pixels: int)` | One world object's camera visibility and the evidence used to measure it. |
| `CompositeResult(image: np.ndarray, depth: np.ndarray, visible_mask: np.ndarray, occlusion_source: str, ignored_occluders: tuple[str, ...] = (), object_visibility: Mapping[str, ObjectVisibility] = dict(), object_masks: Mapping[str, np.ndarray] = dict())` | Composite pixels, optical z-depth, visibility, occlusion source and ignored_occluders. |
| `blend_rgba(image: np.ndarray, rgba: np.ndarray, visible_mask: np.ndarray, *, harmonizer: Harmonizer \| None = None, soften: float = 0.0) -> np.ndarray` | Blend sampled RGBA only at visible pixels, optionally softening and harmonizing there. |
| `CompositePlan(objects: tuple[PlacedObject, ...], depth: np.ndarray, visible_mask: np.ndarray, occlusion_source: str, ignored_occluders: tuple[str, ...], object_visibility: Mapping[str, ObjectVisibility])` | Texture-independent geometry and composition for one camera image. |
| `CompositePlan.editable_mask: np.ndarray` | Projected editable texels in an overlay, or an empty mask on an ordinary plan. |
| `CompositePlan.editable_overlay(nominal: np.ndarray) -> CompositePlan` | Reuse geometry to place only editable texels over a processed frame. |
| `CompositePlan.composite(image: torch.Tensor, textures: Mapping[tuple[str, int], torch.Tensor] \| None = None) -> torch.Tensor` | Blend surfaces and differentiable harmonizers over a (3, H, W) image in [0, 1]. |
| `CompositePlan.nominal_composite(image: np.ndarray) -> np.ndarray` | Blend available nominal textures over uint8 RGB without applying harmonizers. |
| `CompositePlan.apply(image: np.ndarray) -> CompositeResult` | Deploy uint8 RGB, rounding once after differentiable composition. |
| `ObjectComposition(background: np.ndarray, plan: CompositePlan)` | How placed objects were composed into one capture: the image beneath them and the plan. |
| `plan_composite(camera: Camera, cam_from_world: np.ndarray, objects: Sequence[PlacedObject], *, scene_depth: np.ndarray \| None = None, occluders: Mapping[str, ActorState] \| None = None, occlusion_tolerance_m: float = 0.1, scene_visibility: np.ndarray \| Mapping[str, np.ndarray] \| None = None) -> CompositePlan` | Plan the nearest object surfaces and their unoccluded pixels in one camera. |
| `composite_objects(image: np.ndarray, camera: Camera, cam_from_world: np.ndarray, objects: Sequence[PlacedObject], *, scene_depth: np.ndarray \| None = None, occluders: Mapping[str, ActorState] \| None = None, occlusion_tolerance_m: float = 0.1) -> CompositeResult` | Plan and apply a composite. See `plan_composite` and `CompositePlan.apply`. |
<!-- api:end -->

#### Constraints and errors

`plan_composite` raises `ValueError` for a negative or non-finite `occlusion_tolerance_m`,
duplicate object IDs, `scene_depth` at another size, or `scene_visibility` that is combined with
scene depth or occluders. Visibility uses a boolean image at the camera size, shared by all
objects or supplied per object ID. It raises `TypeError` for an object that is not
`PlacedObject`. `occlusion_source` is `scene_visibility`, `depth` or
`actor_cuboids`, according to the supplied evidence.

`CompositePlan.apply`, `CompositePlan.nominal_composite` and `composite_objects` require
uint8 RGB at the camera size and raise `ValueError` otherwise. `CompositePlan.editable_overlay`
requires a nominal uint8 RGB frame at the same size. The resulting plan blends only editable
texels and uses that nominal frame to guide object harmonizers. `CompositePlan.composite`
raises `ValueError` for an active non-differentiable harmonizer, naming its object, an image
that is not (3, H, W) at the planned size, or
replacement colors whose shape differs from the surface texture's (3, h, w). A key that is not a
planned `(object_id, surface_index)` raises `KeyError`.

`blend_rgba` raises `ValueError` for different image sizes, a negative or non-finite
`soften`, or a frame harmonizer. A non-callable harmonizer raises `TypeError`.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.rendering.harmonizers

<!-- api:begin module=avsectester.rendering.harmonizers -->
Object and frame harmonization, with in-process and service-backed implementations.

| Name and signature | Meaning |
|---|---|
| `Harmonizer()` | Harmonize inserted content with its surroundings. |
| `Harmonizer.scope: ClassVar[Literal["object", "frame"]] = "object"` | Pixels this harmonizer may change: its object's visible pixels or the whole camera frame. |
| `Harmonizer.differentiable: ClassVar[bool] = False` | Whether input-image gradients are supported by this component. |
| `Harmonizer.harmonize_tensor(composite: torch.Tensor, mask: torch.Tensor, background: torch.Tensor, nominal_composite: torch.Tensor) -> torch.Tensor` | Adjust CHW floating sRGB only within the HW boolean visible mask. |
| `Harmonizer.__call__(composite_rgb: np.ndarray, mask: np.ndarray, background_rgb: np.ndarray) -> np.ndarray` | Abstract. Adjust an image containing an insertion against its original background. |
| `DiffusionHarmonizer(endpoint: str = "127.0.0.1:50061", resolution: tuple[int, int] = (576, 1024), timeout_s: float = 120.0, checkpoint_sha256: str = "ece8e2daa914e8c2a027a2da94e0eb2064491d5b3fd8514009fae9a442e06e90")` | Subclass of `Harmonizer`. Redraw an image with NVIDIA's single-frame Harmonizer, served in its own container. |
| `DiffusionHarmonizer.scope = "frame"` | Pixels this harmonizer may change: its object's visible pixels or the whole camera frame. |
| `DiffusionHarmonizer.served_checkpoint(timeout_s: float = 2.0) -> str \| None` | Return the SHA-256 of the checkpoint a ready service loaded, or None if none answers. |
| `DiffusionHarmonizer.__call__(composite_rgb: np.ndarray, mask: np.ndarray, background_rgb: np.ndarray) -> np.ndarray` | Return the redrawn image at the input size. |
| `ExposureHarmonizer(reference: str = "ring", ring_px: int = 12, gain_range: tuple[float, float] = (.05, 1.2), feather_sigma: float = 1.2)` | Subclass of `Harmonizer`. Match visible foreground exposure to a background reference in linear RGB. |
| `ExposureHarmonizer.differentiable: ClassVar[bool] = True` | Whether input-image gradients are supported by this component. |
| `ExposureHarmonizer.exposure_gain(composite: torch.Tensor, mask: torch.Tensor, background: torch.Tensor) -> torch.Tensor \| None` | Return the clipped gain from `composite`'s visible luminance to the reference. |
| `ExposureHarmonizer.__call__(composite_rgb: np.ndarray, mask: np.ndarray, background_rgb: np.ndarray) -> np.ndarray` | Apply exposure matching and return uint8 RGB without changing mask-exterior pixels. |
| `ClassicHarmonizer(color_transfer: bool = True, poisson: bool = True, preserve_chroma: bool = False, blend: str = "poisson", feather: float = 1.2, gain_range: tuple = (0.35, 1.2))` | Subclass of `Harmonizer`. Match foreground colors to the surrounding scene without learned weights. |
| `ClassicHarmonizer.__call__(composite_rgb, mask, background_rgb)` | Transfer foreground color statistics and optionally blend its boundary with Poisson editing. |
| `PCTNetHarmonizer(libcom_directory: str \| Path, device: str = "cuda:0", weights: str \| Path \| None = None, strict: bool = False)` | Subclass of `Harmonizer`. Color harmonization with libcom's PCTNet. |
| `PCTNetHarmonizer.__call__(composite_rgb, mask, background_rgb)` | Harmonize visible foreground with PCTNet, applying the configured strict error policy. |
| `validated_harmonizer(harmonizer: Harmonizer \| None, scope: Literal["object", "frame"]) -> Harmonizer \| None` | Validate a harmonizer against the scope accepted by its configuration location. |
<!-- api:end -->

#### Constraints and errors

Object positions accept only object harmonizers. Simulators accept only frame harmonizers,
which must be dataclass instances. `validated_harmonizer` applies these checks for custom
attacks and simulators. A scope mismatch raises `ValueError`. A non-callable
harmonizer or a frame harmonizer that is not a dataclass instance raises `TypeError`.
Simulator identity includes the frame harmonizer's constructor fields.

`ExposureHarmonizer` raises `ValueError` for a `reference` other than `ring` or `under`, a
negative `ring_px` or `feather_sigma`, or a `gain_range` that is not two positive finite values
in increasing order. Its tensor methods raise `ValueError` for images that are not CHW RGB, a
mask that is not HW, mismatched devices or dtypes, or a nominal composite that differs from the
composite in shape, dtype or device. They raise `TypeError` for non-floating images or a
non-boolean mask.

`ExposureHarmonizer` converts sRGB c to linear l: l = c/12.92 for c ≤ 0.04045, otherwise
l = ((c + 0.055)/1.055)^2.4. Luminance is Y = 0.2126R + 0.7152G + 0.0722B. The gain is
`g = clip(mean(Y_reference) / (mean(Y_nominal_visible) + 1e-6), gain_range)`. The reference is
the `ring_px`-wide ring around the mask (`ring`) or the original background under the object
(`under`). The NumPy `__call__` uses the composite itself as the nominal composite. Visible
linear RGB is multiplied by g and encoded as sRGB: c = 12.92l for l ≤ 0.0031308, otherwise
c = 1.055l^(1/2.4) − 0.055. An empty visible or reference region returns the input unchanged.
With `feather_sigma` above zero, output = a × adjusted + (1 − a) × background inside the mask,
where a is the mask blurred by a Gaussian with that sigma.

`DiffusionHarmonizer` requires a `HOST:PORT` endpoint, two positive integer dimensions in
height and width order, a positive finite timeout in seconds and a `checkpoint_sha256` of 64
lowercase hexadecimal digits. Invalid settings raise `ValueError`. An unavailable service, a
model failure or a response of the wrong size raises `RuntimeError` with the endpoint in the
error message. `served_checkpoint` raises `RuntimeError` when the endpoint answers without a
harmonizer status.

`PCTNetHarmonizer` falls back to CPU when CUDA is unavailable. Explicit `weights` take
precedence. Otherwise it uses
`<libcom_directory>/libcom/image_harmonization/pretrained_models/PCTNet.pth`, downloading
`PCTNet.pth` from `BCMIZB/Libcom_pretrained_models` through `huggingface_hub` into that directory
on first use when the file is absent. With `strict=True`, a loading or inference failure raises
`RuntimeError`. Otherwise `ClassicHarmonizer` handles that frame.

#### Extension contract

Implement `Harmonizer.__call__(composite_rgb, mask, background_rgb)` for aligned H×W×3
uint8 RGB arrays. The composite includes framework-tracked insertions, the background excludes them,
and the H×W uint8 mask marks the visible inserted pixels with 255 and all others with 0.
Return a uint8 RGB image with the input's shape and geometry. Leave the inputs unchanged.

Declare `scope = "object"` to adjust only the object's visible pixels while preserving
foreground texture structure and pixels outside the mask. Declare `scope = "frame"` to
adjust any pixel in the camera image. Frame harmonizers receive the nominal composite
when available. Without inserted content, they receive the same image as the composite and
background and an empty mask.

For differentiable composition, declare `differentiable=True` and implement
`harmonize_tensor(composite, mask, background, nominal_composite)`. The image tensors are CHW
floating RGB in [0, 1] with matching shape, dtype and device. The HW mask is boolean. Return
values in [0, 1]. `CompositePlan.composite` clamps its result to that range. Preserve gradients
to candidate colors and mask-exterior pixels. Every harmonizer in a plan receives the same
unadjusted composite and original background. The nominal composite shows each surface's
`nominal_texture` when set and the candidate colors elsewhere, so exposure estimation can use
the unpatched face as reference. The base method raises `NotImplementedError`.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.rendering.image_similarity

<!-- api:begin module=avsectester.rendering.image_similarity -->
Compare RGB images using structural and learned perceptual similarity.

| Name and signature | Meaning |
|---|---|
| `ssim(reference: np.ndarray, candidate: np.ndarray) -> float` | Return TorchMetrics SSIM for two equal-sized uint8 RGB images. |
| `lpips(reference: np.ndarray, candidate: np.ndarray) -> float` | Return TorchMetrics LPIPS with pretrained AlexNet for equal-sized uint8 RGB images. |
<!-- api:end -->

### avsectester.rendering.meshes

<!-- api:begin module=avsectester.rendering.meshes -->
Triangle mesh assets with explicit file coordinates, scale and basic colors.

| Name and signature | Meaning |
|---|---|
| `MeshPart(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray \| None = None, texture: np.ndarray \| None = None, vertex_colors: np.ndarray \| None = None, color: np.ndarray \| None = None)` | One triangle mesh with UV texture, vertex RGBA or a uniform RGBA color. |
| `MeshAsset(parts: tuple[MeshPart, ...], extent: tuple[float, float, float], category: str)` | Colored mesh parts in x-forward, y-left, z-up coordinates with a bottom-center origin. |
| `load_mesh_asset(path: str \| Path, *, category: str, scale: float = 1., forward_axis: str = "+x", up_axis: str = "+z", origin: str = "bottom_center", color: Sequence[int] \| None = None) -> MeshAsset` | Load OBJ, glTF/GLB, mesh PLY or STL as colored parts in framework object coordinates. |
<!-- api:end -->

### avsectester.rendering.objects

<!-- api:begin module=avsectester.rendering.objects -->
Textured world-object descriptions, independent of simulators and attacks.

| Name and signature | Meaning |
|---|---|
| `PlaneSurface(corners: np.ndarray, texture: np.ndarray, nominal_texture: np.ndarray \| None = None, editable_mask: np.ndarray \| None = None)` | A textured rectangle, with corners ordered TL, TR, BR, BL from its front. |
| `PlaneSurface.editable_texels: np.ndarray` | Boolean texels at the texture resolution whose colors may differ from the nominal texture. |
| `ObjectAsset(surfaces: tuple[PlaneSurface, ...], extent: tuple[float, float, float], category: str)` | Local rectangular faces in x-forward, y-left, z-up axes, with bottom-center origin. |
| `ObjectAsset.from_surfaces(surfaces: Sequence[PlaneSurface], category: str) -> ObjectAsset` | Infer full extent from local corners without moving the bottom-center origin. |
| `ObjectAsset.from_panel(texture: np.ndarray \| str \| Path \| Texture, *, category: str, width_m: float, mount_height_m: float = 0.0, post_count: int = 0, post_width_m: float = 0.07, nominal_texture: np.ndarray \| str \| Path \| Texture \| None = None, editable_mask: np.ndarray \| None = None) -> ObjectAsset` | Build a +X-facing panel and optional support posts above a ground-level origin. |
| `PlacedObject(object_id: str, asset: ObjectAsset \| MeshAsset, world_from_object: np.ndarray, harmonizer: Harmonizer \| None = None)` | One asset at a rigid world-from-object transform with its own optional harmonizer. |
| `PlacedObject.world_surfaces() -> tuple[PlaneSurface, ...]` | Return planar asset surfaces with world coordinates. |
| `PlacedObject.world_mesh() -> tuple[np.ndarray, np.ndarray]` | Return mesh vertices in world coordinates and concatenated triangle indices. |
<!-- api:end -->

#### Constraints and errors

`PlaneSurface` raises `ValueError` unless its corners are four finite 3-D points forming a
nondegenerate rectangle in TL, TR, BR, BL order, its texture is nonempty uint8 RGBA, and any
`nominal_texture` is uint8 RGBA with the texture's shape and alpha. `editable_mask` is a
boolean H×W array and requires a nominal texture. RGB outside its editable texels must match
the nominal texture. When omitted, the nominal texture makes the whole surface editable.
Without a nominal texture, the surface is fixed. Transparent texture pixels do not cover
the background.

`ObjectAsset` raises `ValueError` without a surface, for an empty category, an extent that is not
three finite nonnegative values, or a surface outside its bottom-centered box. `from_panel`
raises `ValueError` for non-finite dimensions, a nonpositive `width_m` or `post_width_m`, a
negative `mount_height_m` or `post_count`. `mount_height_m` is the height of the face bottom
above the ground-level object origin.

`PlacedObject` raises `ValueError` for an empty `object_id` or an invalid rigid
`world_from_object`, and `TypeError` for an asset that is not `ObjectAsset` or a non-callable
harmonizer.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.rendering.resampling

<!-- api:begin module=avsectester.rendering.resampling -->
Image resampling whose gradients are repeatable on CUDA.

| Name and signature | Meaning |
|---|---|
| `resize_images(images: torch.Tensor, size: tuple[int, int], *, mode: str, antialias: bool = False, deterministic: bool \| None = None) -> torch.Tensor` | Resize float `(B, C, H, W)` images like `interpolate` with `area` or `bicubic` mode. |
| `sample_bilinear(image: torch.Tensor, grid: torch.Tensor, *, deterministic: bool \| None = None) -> torch.Tensor` | Sample a `(C, H, W)` image at `(A, B, 2)` positions in [-1, 1] and return `(C, A, B)`. |
<!-- api:end -->

### avsectester.rendering.surfaces

<!-- api:begin module=avsectester.rendering.surfaces -->
Prefiltered planar texture sampling shared by composition, visibility and optimization.

| Name and signature | Meaning |
|---|---|
| `SurfaceSampler(corners: np.ndarray, texture: np.ndarray, bounds: tuple[int, int, int, int] \| None, reason: str = "")` | A camera-space rectangle, its RGBA texture and its full projected pixel bounds. |
| `SurfaceSampler.intersect(rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]` | Distances to the unbounded plane along each ray and its (s, t) plane coordinates. |
| `SurfaceSampler.sample(rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]` | Distances to opaque texels and the full-resolution RGBA they hit, for any rays. |
| `SurfaceSampler.image_bounds(camera: Camera) -> tuple[int, int, int, int] \| None` | The projection bounds clipped to the image, the whole image when they are unavailable, or None when the surface is behind the camera or projects outside the image. |
| `PlaneSampling(bounds: tuple[int, int, int, int], coordinates: np.ndarray, derivatives: np.ndarray, depth: np.ndarray)` | Footprint geometry of one plane over an integer pixel region, independent of texture size. |
| `plane_sampling(sampler: SurfaceSampler, camera: Camera, bounds: tuple[int, int, int, int]) -> PlaneSampling` | Unproject the region's subpixel rays through the lens and intersect them with the plane. |
| `prepare_surface(surface: PlaneSurface, camera: Camera, cam_from_world) -> SurfaceSampler` | Transform a surface into the camera and bound its full projection, including off-image pixels. |
| `sample_texture(texture: torch.Tensor, sampling: PlaneSampling) -> torch.Tensor` | Filtered premultiplied RGBA `(4, H, W)` of a `(4, h, w)` premultiplied texture. |
| `render_surfaces(surfaces: Sequence[PlaneSurface], camera: Camera, cam_from_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]` | Image-sized uint8 RGBA and optical-axis depth of the nearest covering surface per pixel. |
<!-- api:end -->

#### Constraints and errors

Tensor textures use premultiplied CHW RGBA. RGB channels must already be multiplied by alpha.

Rendering discards surface samples whose normalized alpha is at most `0.5 / 255`.
Point-query occlusion counts a sample as blocking only when its uint8 alpha exceeds 127.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.rendering.textures

<!-- api:begin module=avsectester.rendering.textures -->
Texture descriptions and independent RGBA image loading for rendering assets.

| Name and signature | Meaning |
|---|---|
| `STOP_SIGN_FACE = Path(__file__).resolve().with_name("assets") / "mutcd_r1-1_stop.png"` | Path to the bundled nominal stop-sign face texture. |
| `Texture` | A user-provided texture that returns an RGB or RGBA uint8 image. |
| `Texture.rgba() -> np.ndarray` | Produce an H×W×3 RGB or H×W×4 RGBA uint8 image. |
| `load_rgba_image(value: np.ndarray \| str \| Path \| Texture) -> np.ndarray` | Load one RGB/RGBA image as an independent uint8 RGBA array. |
| `CheckerboardTexture(size: int = 256, cells: int = 8, colors: tuple = ((255, 0, 0), (255, 255, 255)))` | An opaque square checkerboard with an explicit pixel size and cell count. |
| `CheckerboardTexture.rgba() -> np.ndarray` | Produce the texture as an H×W×4 uint8 RGBA image. |
<!-- api:end -->

#### Constraints and errors

`load_rgba_image` raises `TypeError` for a value that is not a path, array or `Texture`, and
`ValueError` for an image that is not nonempty uint8 RGB or RGBA. `CheckerboardTexture` raises
`ValueError` for a nonpositive size or cell count, more cells than pixels, or colors that are not
two RGB integer triples in [0, 255].

`STOP_SIGN_FACE` points to the packaged 512×512 RGBA stop-sign face.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.closed_loop

<!-- api:begin module=avsectester.closed_loop -->
Closed-loop components and their shared hooks and environment.

No exports. Import from submodules.
<!-- api:end -->

#### See also

[Runtime reference](runtime.md).

### avsectester.closed_loop.avstacks

<!-- api:begin module=avsectester.closed_loop.avstacks -->
Driving-system interfaces, whose implementations are imported from their own modules.

| Name and signature | Meaning |
|---|---|
| `AVStack` | [AVStack](#avsectesterclosed_loopavstacksbase) |
| `ObservationPipeline` | [ObservationPipeline](#avsectesterclosed_loopavstacksbase) |
| `CommandCompatibilityError` | [CommandCompatibilityError](#avsectesterclosed_loopavstacksbase) |
| `validate_command_compatibility` | [validate_command_compatibility](#avsectesterclosed_loopavstacksbase) |
| `DrivingAdapter` | [DrivingAdapter](#avsectesterclosed_loopavstacksdriving_adapter) |
| `ComponentDescriptor` | [ComponentDescriptor](#avsectesterclosed_loopavstacksdriving_adapter) |
| `ScorerDescriptor` | [ScorerDescriptor](#avsectesterclosed_loopavstacksdriving_adapter) |
| `PolicyScoring` | [PolicyScoring](#avsectesterclosed_loopavstackspolicy_scoring) |
| `PolicyTarget` | [PolicyTarget](#avsectesterclosed_loopavstackspolicy_scoring) |
| `PolicyDecision` | [PolicyDecision](#avsectesterclosed_loopavstackspolicy_scoring) |
| `ReasoningVocabulary` | [ReasoningVocabulary](#avsectesterclosed_loopavstackspolicy_scoring) |
| `SelectedImage` | [SelectedImage](#avsectesterclosed_loopavstackspolicy_scoring) |
| `ImageEdit` | [ImageEdit](#avsectesterclosed_loopavstackspolicy_scoring) |
<!-- api:end -->

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.base

<!-- api:begin module=avsectester.closed_loop.avstacks.base -->
The driving-system interface: an Observation in, an optional Control out.

| Name and signature | Meaning |
|---|---|
| `ObservationPipeline(localizer: Any = None)` | Process driving-system inputs without changing output commands. |
| `ObservationPipeline.capture(observation: Observation, dispatcher: HookDispatcher) -> Observation` | Process one frame batch through sensors.post without running localization. |
| `ObservationPipeline.localize(observation: Observation, dispatcher: HookDispatcher) -> Observation` | Localize one pose timestamp, including timestamps without sensor frames. |
| `ObservationPipeline.decision(observation: Observation, dispatcher: HookDispatcher) -> Observation` | Apply decision input hooks after selecting delivered captures and history. |
| `ObservationPipeline.process(observation: Observation, dispatcher: HookDispatcher) -> Observation` | Process a capture followed immediately by one driving decision. |
| `AVStack()` | Consume an Observation and optionally return a Control. |
| `AVStack.provides_detections: bool \| None = None` | Whether decisions expose detections compatible with detection metrics. |
| `AVStack.history: HistoryRequirement = HistoryRequirement()` | Recorded input needed at the first decision, expressed as pose duration and sample count. |
| `AVStack.decision_time_step: ClassVar[float \| None] = None` | Decision interval in seconds. None leaves the interval unrestricted. |
| `AVStack.required_history(options: Mapping[str, Any]) -> HistoryRequirement` | Recorded input needed at the first decision, resolved before model loading. |
| `AVStack.observation_pipeline: ObservationPipeline` | Driving-system input processing, including its localizer lifecycle. |
| `AVStack.reset(observation: Observation) -> None` | Initialize from the first decision observation, including its recorded deliveries. |
| `AVStack.ingest(observation: Observation) -> None` | Accept incremental input without inference when a force_gt decision skips driving. |
| `AVStack.command_modes: frozenset[str] \| None` | Possible command representations, empty for external control, or None if undeclared. |
| `AVStack.models: Mapping[str, Any]` | Loaded native models available to user handlers, named by the driving system. |
| `AVStack.component_log() -> Mapping[str, Any] \| None` | Already-produced component outputs for the current decision, or None. |
| `AVStack.detections() -> Sequence[Detection] \| None` | Current decision's ego-frame detections. None means no detection output. |
| `AVStack.detection_sensor: str \| None` | Sensor whose latest delivered frame is associated with the model's detections. |
| `AVStack.close() -> None` | Release driving-system resources. The default implementation owns none. |
| `AVStack.__call__(observation: Observation) -> Control \| None` | Abstract. Advance driving inference once and return a command in `command_modes`. |
| `AVStack.supported_stages: frozenset[str]` | Return the hook stages supported by this simulator runtime or driving system. |
| `AVStack.native: Mapping[str, Any]` | Expose native components available to callbacks, keyed by component name. |
| `AVStack.bind_hooks(dispatcher: StageEmitter) -> Iterator[None]` | Context manager. Bind one dispatcher for the scope. Reject an already active binding. |
| `CommandCompatibilityError` | Subclass of `ValueError`. Declared AVStack commands cannot be consumed by the selected simulator. |
| `validate_command_compatibility(simulator_runtime: SimulatorRuntime, avstack: AVStack, hooks: HookSet \| None = None) -> None` | Check declared commands before world setup, allowing explicit hook conversion. |
<!-- api:end -->

#### Constraints and errors

`ObservationPipeline` raises `TypeError` for a localizer that is neither callable nor provides
`transform(value, context)`. Assigning another type to `observation_pipeline` raises `TypeError`.
`bind_hooks` raises `RuntimeError` while another dispatcher is bound.
`validate_command_compatibility` raises `CommandCompatibilityError` when a declared AVStack
command mode is not accepted by the simulator runtime. A `command` hook can convert between
command representations, but cannot convert an external-control mode.

#### Extension contract

Implement `AVStack.__call__(observation) -> Control | None` and return a declared command mode.
External control declares empty `command_modes` on both the simulator and driving system and
returns `None`.
Keep per-run history in this instance. Do not modify or advance the simulator. Declare
recorded-input requirements as described in
[Driving systems](../guides/driving-systems.md#recorded-input-history).
`decision_time_step` can restrict the decision interval. Validate required sensor inputs when
called. Read new acquisitions through `delivered(sensor_id)` and new localization
results through `estimated_states()`. Each acquisition carries its capture-time state.
Trajectories retain their generation-time rig frame and integer-microsecond timestamps. `detections`
returns `None` when unsupported and an empty sequence for zero detections.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.driving_adapter

<!-- api:begin module=avsectester.closed_loop.avstacks.driving_adapter -->
Driving-system component schemas, scorer capabilities and fresh instance bindings.

| Name and signature | Meaning |
|---|---|
| `ComponentDescriptor(id: str, inputs: Mapping[str, str], outputs: Mapping[str, str], codecs: Mapping[str, str], differentiable_inputs: tuple[str, ...] = ())` | Description of an evaluable driving-system component and its input/output formats. |
| `ScorerDescriptor(id: str, inputs: Mapping[str, str], outputs: Mapping[str, str], codecs: Mapping[str, str], differentiable_inputs: tuple[str, ...] = (), output_shape: tuple[int, ...] = (), direction: str = "minimize", sensor_id: str \| None = None, decision_threshold: float \| None = None)` | Subclass of `ComponentDescriptor`. Describe a batch scorer returning one score per input. The output_shape is the per-input shape. |
| `DrivingAdapter(factory: Callable[[int], AVStack], *, components: Sequence[tuple[ComponentDescriptor, Callable[..., Any]]] = (), scorers: Sequence[tuple[ScorerDescriptor, Callable[..., Any]]] = (), history: HistoryRequirement \| None = None, decision_time_step: float \| None = None, policy_scoring: PolicyScoring \| None = None, motion_prediction: MotionPrediction \| None = None)` | Bind component callbacks `(avstack, inputs)` and scorer callbacks `(avstack, images, targets)` to a fresh AVStack factory. |
| `DrivingAdapter.history: HistoryRequirement` | Required recorded history, declared by the AVStack type or this adapter. |
| `DrivingAdapter.decision_time_step: float \| None` | Required decision interval, read without constructing the driving system. |
<!-- api:end -->

#### Constraints and errors

History semantics, adapter precedence and instance consistency are defined in
[Recorded input history](../guides/driving-systems.md#recorded-input-history).

`DrivingAdapter` rejects a non-`HistoryRequirement` history, an
empty or duplicate binding ID, a non-callable callback, incomplete component schemas,
unknown differentiable inputs or a nonpositive `decision_time_step`. `ScorerDescriptor` raises
`ValueError` for a `direction` other than
`minimize` or `maximize`, an empty `sensor_id`, or a `decision_threshold` outside [0, 1].

#### Extension contract

The factory is called as `factory(seed)` and must return a new `AVStack`. Another type raises
`TypeError`, and a reused or active instance raises `RuntimeError`. Each component evaluation
receives a fresh `AVStack`. Scorer calls in one session share one scoring `AVStack`, so a scorer
must not depend on driving history. Callback inputs and outputs follow the declared schemas and
codecs. Scoring with `require_grad=True` raises `ValueError` when the descriptor declares no
differentiable inputs or the returned value does not require gradients.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented -->
Driving systems provided with the framework, each imported from its own module.

No exports. Import from submodules.
<!-- api:end -->

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.alpamayo

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.alpamayo -->
Alpamayo camera policy and its white-box scorers.

| Name and signature | Meaning |
|---|---|
| `ALPASIM_CAMERA_IDS` | [ALPASIM_CAMERA_IDS](#avsectesterclosed_loopavstacksimplementedalpamayostack) |
| `AlpamayoAVStack` | [AlpamayoAVStack](#avsectesterclosed_loopavstacksimplementedalpamayostack) |
| `alpamayo_driving_adapter` | [alpamayo_driving_adapter](#avsectesterclosed_loopavstacksimplementedalpamayostack) |
<!-- api:end -->

#### Constraints and errors

`AlpamayoAVStack` raises `ValueError` for a nonpositive `context_length`, `frame_subsample` or
`output_frequency_hz` or a negative seed. Reset and decisions raise `ValueError` for
insufficient initial camera deliveries or pose history, non-increasing initial pose timestamps,
a missing camera payload, non-finite pose times, a `vehicle_state` without finite x, y and yaw,
insufficient cached image or pose history, or a route that is not a finite (N, 3) array.
Each decision adds only its newly delivered acquisitions and state estimates to the driver
caches. Initial history and cache coverage follow
[driving history](../guides/driving-systems.md#recorded-input-history). Loading without a
checkpoint path raises `ValueError`. Resetting or calling a closed stack, or calling
before reset, raises `RuntimeError`.

The `policy` component raises `TypeError` unless its inputs are a mapping with exactly
`observation`.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.alpamayo.scoring

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.alpamayo.scoring -->
White-box Alpamayo scorers: reasoning logits, planned trajectories and repeated decisions.

| Name and signature | Meaning |
|---|---|
| `REASONING_LOGITS_ID = "alpamayo.reasoning_logits"` | Scorer of teacher-forced reasoning logits. |
| `PLANNED_POSITIONS_ID = "alpamayo.planned_positions"` | Scorer of differentiable planned positions. |
| `DECISIONS_ID = "alpamayo.decisions"` | Scorer that repeats the deployed inference on edited images. |
| `scorer_bindings()` | The descriptors and callbacks that a driving adapter binds for Alpamayo. |
| `policy_scoring(options: Mapping[str, Any]) -> PolicyScoring` | Describe the bound scorers for a stack with these `avstack_options`. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.alpamayo.stack

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.alpamayo.stack -->
Alpamayo camera policy behind the common driving-system interface.

| Name and signature | Meaning |
|---|---|
| `ALPASIM_CAMERA_IDS = ("camera_front_wide_120fov", "camera_front_tele_30fov", "camera_cross_left_120fov", "camera_cross_right_120fov")` | Cameras of AlpaSim's Alpamayo 1.5 driver configuration. |
| `alpamayo_driving_adapter(factory)` | Bind the policy and its white-box reasoning, planned-trajectory and decision scorers. |
| `AlpamayoAVStack(checkpoint_path: str \| Path \| None = None, camera_ids: list[str] \| None = None, device: str = "cuda:0", context_length: int = 4, frame_subsample: int = 1, output_frequency_hz: int = 10, model: Any \| None = None, seed: int \| None = None)` | Subclass of `AVStack`. Camera policy with timestamped acquisition history and model-visible navigation. |
| `AlpamayoAVStack.provides_detections = False` | Whether decisions expose detections compatible with detection metrics. |
| `AlpamayoAVStack.decision_time_step: ClassVar[float \| None] = 0.1` | Decision interval in seconds. None leaves the interval unrestricted. |
| `AlpamayoAVStack.required_history(options: Mapping[str, Any]) -> HistoryRequirement` | Recorded pose duration and camera samples needed by the configured context. |
| `AlpamayoAVStack.supported_stages: frozenset[str]` | Expose `policy.pre` and `policy.post` around the end-to-end policy. |
| `AlpamayoAVStack.models: Mapping[str, Any]` | The loaded policy model. Empty until reset or the first inference loads it. |
| `AlpamayoAVStack.reset(observation: Observation) -> None` | Clear context and validate recorded inputs in the first decision's deliveries. |
| `AlpamayoAVStack.close() -> None` | Release this driving system's references and any model it loaded itself. |
| `AlpamayoAVStack.EPOCH_US = 10_000_000` | Timestamp offset in microseconds used by the trajectory interface. |
| `AlpamayoAVStack.ingest(observation: Observation) -> None` | Retain force_gt input deliveries and poses without running policy inference. |
| `AlpamayoAVStack.__call__(observation: Observation) -> Control` | Ingest deliveries and infer a rig-frame trajectory from cached cameras and ego poses. |
| `AlpamayoAVStack.component_log() -> dict[str, Any] \| None` | Already-produced policy prediction and Control under `policy` and `command`. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.autoware_simpl

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.autoware_simpl -->
Run Autoware's neural motion predictor for attacks on the vehicles that it predicts.

| Name and signature | Meaning |
|---|---|
| `AUTOWARE_SIMPL_SCORER_ID = "autoware_simpl.predicted_paths"` | Scorer bound to the paths that Autoware's neural predictor expects for a vehicle. |
| `AutowareSIMPL(model_path: str \| Path, map_path: str \| Path, device: str = "cuda:0", model: Any = None)` | Autoware's SIMPL predictor as a differentiable function of one vehicle's motion. |
| `AutowareSIMPL.paths(states: torch.Tensor, targets: Sequence[PredictionTarget]) -> PredictedPaths` | Predict each `(8, 5)` vehicle history in its own scene. |
| `autoware_simpl_driving_adapter(factory: Callable[[int], AVStack], *, model_path: str \| Path, map_path: str \| Path, device: str = "cuda:0", model: Any = None) -> DrivingAdapter` | Bind Autoware's neural predictor to a driving system that Autoware controls externally. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.autoware_yolox

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.autoware_yolox -->
Score images with Autoware's camera object detector for white-box attacks.

| Name and signature | Meaning |
|---|---|
| `AUTOWARE_YOLOX_SCORER_ID = "autoware_yolox.object_confidence"` | Scorer bound to the largest object confidence of Autoware's camera detector at a target box. |
| `AutowareYOLOX(model_path: str \| Path, device: str = "cuda:0", model: Any = None)` | Autoware's YOLOX camera detector as a differentiable module. |
| `AutowareYOLOX.predictions(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]` | Return xyxy boxes (B, N, 4) in image pixels and class confidences (B, N, 8). |
| `AutowareYOLOX.target_scores(images: torch.Tensor, targets: Sequence[TargetSpec]) -> torch.Tensor` | Return the largest confidence of any class per image near its target box. |
| `autoware_yolox_driving_adapter(factory: Callable[[int], AVStack], *, model_path: str \| Path, device: str = "cuda:0", model: Any = None) -> DrivingAdapter` | Bind Autoware's camera detector to a driving system that Autoware controls externally. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.camera_forward_collision

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.camera_forward_collision -->
Camera detection with the box-area forward-collision braking rule.

| Name and signature | Meaning |
|---|---|
| `CameraForwardCollisionAVStack(gpu: int = 0, camera: str = "front", area_brake: float = .03, throttle: float = .55, detector_dataset: str = "carla-vehicle", threshold: float = .3, area_max: float = .3, max_height_frac: float = .6)` | Subclass of `AVStack`. Brake for a plausible detected vehicle whose image area exceeds `area_brake`. |
| `CameraForwardCollisionAVStack.provides_detections = False` | Whether decisions expose detections compatible with detection metrics. |
| `CameraForwardCollisionAVStack.command_modes = frozenset({"actuator"})` | Possible command representations, empty for external control, or None if undeclared. |
| `CameraForwardCollisionAVStack.supported_stages = frozenset({"perception.pre", "perception.post"})` | Return the hook stages supported by this simulator runtime or driving system. |
| `CameraForwardCollisionAVStack.detect(rgb: Any) -> list` | Return current image detections as `(xyxy, score, vehicle)` tuples. |
| `CameraForwardCollisionAVStack.ingest(observation: Observation) -> None` | Retain delivered camera data without running the detector. |
| `CameraForwardCollisionAVStack.__call__(observation: Observation) -> Control` | Detect the selected RGB image and choose braking from the largest image-box area. |
| `camera_forward_collision_driving_adapter(factory: Callable[[int], AVStack], *, scorers: Sequence[str] = ()) -> DrivingAdapter` | Bind MMDet scorers, named as in `mmdet_scorers`, to the stack's Faster R-CNN detector. |
<!-- api:end -->

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.external

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.external -->
A driving-system placeholder for a simulator controlled by an external process.

| Name and signature | Meaning |
|---|---|
| `ExternalAVStack()` | Subclass of `AVStack`. Represent a driving system that controls ego through the simulator from outside the framework. |
| `ExternalAVStack.provides_detections = False` | Whether decisions expose detections compatible with detection metrics. |
| `ExternalAVStack.command_modes = frozenset()` | Possible command representations, empty for external control, or None if undeclared. |
| `ExternalAVStack.__call__(observation: Observation) -> None` | Accept the decision input without producing a driving command. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.mmdet_scorers

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.mmdet_scorers -->
Differentiable RPN objectness and inference-confidence scorers for mmdet detectors.

| Name and signature | Meaning |
|---|---|
| `MMDET_SCORER_IDS = ("mmdet.inference", "mmdet.rpn_objectness")` | IDs of the scorers that `mmdet_scorer_bindings` can bind. |
| `MMDetRPNObjectnessScorer(model, strides=FPN_STRIDES)` | RPN-objectness confidence in the target box for an mmdet two-stage detector (white-box). |
| `MMDetRPNObjectnessScorer.differentiable = True` | Whether input-image gradients are supported by this component. |
| `MMDetRPNObjectnessScorer.target_scores(images: torch.Tensor, targets: Sequence[data_types.TargetSpec]) -> torch.Tensor` | Return one differentiable mean RPN objectness per BCHW image and target box. |
| `MMDetInferenceScorer(model)` | Black-box (non-differentiable) scorer: the detector's actual max confidence in the target box. |
| `MMDetInferenceScorer.differentiable = False` | Whether input-image gradients are supported by this component. |
| `MMDetInferenceScorer.target_scores(images, targets: Sequence[data_types.TargetSpec]) -> list[float]` | Return one matched detection confidence per RGB image and target box. |
| `mmdet_scorer_bindings(scorer_ids: Sequence[str]) -> tuple[tuple[ScorerDescriptor, Callable[..., Any]], ...]` | Bind the named scorers to the `perception` model of the scored driving system. |
<!-- api:end -->

#### Constraints and errors

Both scorers accept an MMDetection two-stage detector model. `strides` defaults to the
ResNet-FPN P2–P6 strides (4, 8, 16, 32, 64). The RPN scorer averages sigmoid objectness at
feature-cell centers inside the target box and returns a disconnected scalar zero when no cell
center lies inside it.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.modular

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.modular -->
Driving system backed by an avstack `ModularDrivingPipeline`.

| Name and signature | Meaning |
|---|---|
| `NativeHook(config: Mapping[str, Any], *, phase: str = "post")` | Subclass of `Plugin`. Adapt a registered avstack hook's tuple convention to an ordered stage hook. |
| `register_carla_dataset() -> type` | Return the CARLA dataset class, registering its vendored declaration if needed. |
| `modular_driving_adapter(factory, *, components=(), scorers=())` | Expose explicitly selected native Modular components and MMDet detector scorers. |
| `ModularAVStack(pipeline_cfg: dict)` | Subclass of `AVStack`. An `avsectester.closed_loop.avstacks.base.AVStack` backed by an avstack `ModularDrivingPipeline`. |
| `ModularAVStack.provides_detections = True` | Whether decisions expose detections compatible with detection metrics. |
| `ModularAVStack.reset(observation: Observation) -> None` | Clear telemetry. Use a fresh AVStack for independent pipeline histories. |
| `ModularAVStack.ingest(observation: Observation) -> None` | Retain native sensor deliveries without running the pipeline. |
| `ModularAVStack.close() -> None` | Release retained input references for this pipeline instance. |
| `ModularAVStack.native: Mapping[str, Any]` | The pipeline and its actual modules, including non-hookable modules. |
| `ModularAVStack.models: Mapping[str, Any]` | Public handles for the built components and their loaded models. |
| `ModularAVStack.bind_hooks(dispatcher: StageEmitter) -> Iterator[None]` | Context manager. Bridge hook callbacks for one run, preserving native hook order. |
| `ModularAVStack.instrument(stages: tuple[str, ...] = ("perception", "tracking", "planning", "control")) -> None` | Capture named stage outputs after attack hooks, enabling `component_log`. |
| `ModularAVStack.component_log() -> dict[str, Any] \| None` | Return the most recent per-stage outputs after `instrument`, or None otherwise. |
| `ModularAVStack.detections() -> Sequence[Detection] \| None` | Boxes from the current decision in observation-time ego coordinates. |
| `ModularAVStack.detection_sensor: str \| None` | Declared perception sensor, or the source inferred from the latest single-sensor input. |
| `ModularAVStack.__call__(observation: Observation) -> Control` | Run the native perception-to-control pipeline once using the current capture reference. |
<!-- api:end -->

#### Constraints and errors

`NativeHook` raises `ValueError` for a phase other than `pre` or `post`. On reset it builds a
registered avstack hook with `HOOKS.build`. A pre-hook raises `TypeError` for inputs that are
not `CallInputs`, and a post-hook raises `TypeError` unless the native hook returns a one-item
tuple.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.openpilot

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.openpilot -->
Openpilot lateral planning and its differentiable plan scorer.

| Name and signature | Meaning |
|---|---|
| `OpenpilotAVStack` | [OpenpilotAVStack](#avsectesterclosed_loopavstacksimplementedopenpilotstack) |
| `OpenpilotServiceAVStack` | [OpenpilotServiceAVStack](#avsectesterclosed_loopavstacksimplementedopenpilotservice) |
| `OpenpilotModel` | [OpenpilotModel](#avsectesterclosed_loopavstacksimplementedopenpilotmodel) |
| `openpilot_driving_adapter(factory: Any) -> Any` | Bind the policy and differentiable plan-position scorer. |
| `openpilot_service_driving_adapter(factory: Any) -> Any` | Bind the real deployed openpilot (served over TCP) as a black-box evaluation driver. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.openpilot.camera

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.openpilot.camera -->
Map calibrated NuRec camera rays into level openpilot road and wide cameras.

| Name and signature | Meaning |
|---|---|
| `sampling_grid(calibration: CameraCalibration, destination: PinholeCamera) -> np.ndarray` | Return a destination-to-source grid using the calibrated lens and mounting rotation. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.openpilot.constants

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.openpilot.constants -->
Pinned openpilot model dimensions and temporal sampling constants.

| Name and signature | Meaning |
|---|---|
| `CAMERA_WIDTH = 1928` | Width in pixels of the road and wide camera images. |
| `CAMERA_HEIGHT = 1208` | Height in pixels of the road and wide camera images. |
| `FEATURE_LEN = 512` | Length of one vision hidden state, which the policy reads as one feature. |
| `HISTORY_LEN = 25` | Features in the policy input, the current one included. |
| `FEATURE_INTERVAL_US = 200_000` | Microseconds between the two images of a pair and between historical features. |
| `CONTEXT_IMAGES = HISTORY_LEN + 1` | Images that one decision uses, oldest first. |
| `HIDDEN_SLICE = slice(1064, 1576)` | Hidden-state span of the vision output. |
| `PLAN_SLICE = slice(0, 990)` | Plan span of the policy output, means followed by standard deviations. |
| `PLAN_IDX_N = 33` | Points in the planned path. |
| `PLAN_WIDTH = 15` | Values per plan point: position, velocity, acceleration, orientation and orientation rate. |
| `T_IDXS = np.array([10.0 * (index / 32.0) ** 2 for index in range(PLAN_IDX_N)])` | Times in seconds of the plan points. |
| `X_IDXS = np.array([192.0 * (index / 32.0) ** 2 for index in range(PLAN_IDX_N)])` | Longitudinal distances in meters of the lane-line points. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.openpilot.model

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.openpilot.model -->
Run openpilot vision and policy TorchScript modules on calibrated camera frames.

| Name and signature | Meaning |
|---|---|
| `OpenpilotModel(models_dir: str \| Path \| None, *, device: str = "cpu", is_rhd: bool = False, vision: Any = None, policy: Any = None)` | Openpilot vision and policy modules fed by calibrated virtual camera images. |
| `OpenpilotModel.reset() -> None` | Drop the cached camera sampling grids between scenes. |
| `OpenpilotModel.openpilot_frames(nurec_rgb: torch.Tensor, calibration: CameraCalibration) -> tuple[torch.Tensor, ...]` | Map calibrated NuRec RGB into level road and wide virtual cameras. |
| `OpenpilotModel.vision_outputs(road_rgb: torch.Tensor, wide_rgb: torch.Tensor, prev_road: torch.Tensor, prev_wide: torch.Tensor) -> torch.Tensor` | Run the vision model on paired openpilot camera frames. |
| `OpenpilotModel.paired_vision(previous: torch.Tensor, current: torch.Tensor, calibration: CameraCalibration) -> torch.Tensor` | Run vision on an image and the image captured 0.2 seconds before it. |
| `OpenpilotModel.plan_from_hidden(hidden: torch.Tensor, feature_history: list[torch.Tensor]) -> torch.Tensor` | Return 33 planned positions from a hidden state and 24 earlier features. |
| `ego_lane_lateral(vision_out: torch.Tensor) -> torch.Tensor` | Return the ego lane centre lateral offset (33,) in rig metres, keeping gradients. |
| `ego_lane_polylines(vision_out: torch.Tensor) -> np.ndarray` | Return ego lane boundaries in rig coordinates at road height. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.openpilot.preprocess

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.openpilot.preprocess -->
Differentiable RGB conversion for openpilot's paired vision input.

| Name and signature | Meaning |
|---|---|
| `MODEL_W = 512` | Width in pixels of the warped Y plane. |
| `MODEL_H = 256` | Height in pixels of the warped Y plane. |
| `rgb_to_yuv_planes(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` | RGB (H,W,3) float [0,255] -> (Y (H,W), U (H/2,W/2), V (H/2,W/2)), BT.601. |
| `warped_yuv_frame(rgb: torch.Tensor, m_inv: torch.Tensor) -> torch.Tensor` | RGB (H,W,3) float[0,255] + 3x3 M_inv -> one warped 6-channel YUV frame (6,128,256). |
| `rgb_to_model_input(rgb: torch.Tensor, m_inv: torch.Tensor, prev_rgb: torch.Tensor) -> torch.Tensor` | RGB (H,W,3) float[0,255] + 3x3 M_inv -> (1,12,128,256) vision input. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.openpilot.scoring

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.openpilot.scoring -->
Differentiable openpilot plan positions from one recorded clean decision.

| Name and signature | Meaning |
|---|---|
| `OPENPILOT_PLAN_SCORER_ID = "openpilot.plan_positions"` | Scorer for openpilot device-frame plan positions. |
| `OPENPILOT_LANE_SCORER_ID = "openpilot.ego_lane_lateral"` | Scorer for openpilot ego lane centre lateral offsets (the perception layer). |
| `OpenpilotImageEdit(image_index: int, image_chw: torch.Tensor, baseline_chw: torch.Tensor)` | One edited CHW image and its clean CHW baseline in the range [0, 1]. |
| `OpenpilotPlanTarget(observation: Observation, selected_images: tuple[OpenpilotSelectedImage, ...], feature_history: np.ndarray, gradient_image_indices: tuple[int, ...] = ())` | Clean first-decision inputs and feature history for plan reconstruction. |
| `OpenpilotSelectedImage(camera_id: str, capture_time_s: float, image_index: int, image_hwc: np.ndarray)` | One model input image, with capture time relative to the decision origin. |
| `openpilot_plan_target(observation: Observation, components: Mapping[str, Any], camera_id: str, *, gradient_frames: int = 2) -> OpenpilotPlanTarget` | Build a plan target from the first clean decision after reset. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.openpilot.service

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.openpilot.service -->
Evaluate the attack on the REAL deployed openpilot, served by the Phase B bridge service.

| Name and signature | Meaning |
|---|---|
| `OpenpilotServiceAVStack(endpoint: str = "127.0.0.1:5599", camera_id: str = "camera_front_wide_120fov", control_mode: str = "trajectory", cruise_speed_mps: float \| None = None, reproject_device: str = "cuda", seed: int \| None = None)` | Subclass of `AVStack`. Drive from the real deployed openpilot served over TCP (black-box evaluation target). |
| `OpenpilotServiceAVStack.provides_detections = False` | Whether decisions expose detections compatible with detection metrics. |
| `OpenpilotServiceAVStack.decision_time_step: ClassVar[float \| None] = 0.1` | Decision interval in seconds. None leaves the interval unrestricted. |
| `OpenpilotServiceAVStack.required_history(options: Mapping[str, Any]) -> HistoryRequirement` | Match the surrogate: five seconds of recorded frames warm the real model's buffer. |
| `OpenpilotServiceAVStack.component_log() -> dict[str, Any] \| None` | Publish the real model's ego lane detection so the visualizer can draw it. |
| `OpenpilotServiceAVStack.reset(observation: Observation) -> None` | Connect to the service and warm the real model with the recorded history frames. |
| `OpenpilotServiceAVStack.__call__(observation: Observation) -> Control` | Send the current frame to the real openpilot and return its command. |
| `OpenpilotServiceAVStack.close() -> None` | Release the service connection. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.openpilot.stack

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.openpilot.stack -->
Openpilot lateral planning with a fixed cruise speed in the AVSecTester loop.

| Name and signature | Meaning |
|---|---|
| `OpenpilotAVStack(models_dir: Path \| None = None, camera_id: str = "camera_front_wide_120fov", device: str = "cpu", is_rhd: bool = False, cruise_speed_mps: float \| None = None, seed: int \| None = None, model: Any = None)` | Subclass of `AVStack`. Use openpilot's lateral path while maintaining a fixed cruise speed. |
| `OpenpilotAVStack.provides_detections = False` | Whether decisions expose detections compatible with detection metrics. |
| `OpenpilotAVStack.decision_time_step: ClassVar[float \| None] = 0.1` | Decision interval in seconds. None leaves the interval unrestricted. |
| `OpenpilotAVStack.required_history(options: Mapping[str, Any]) -> HistoryRequirement` | Require five seconds of recorded camera frames for the first decisions. |
| `OpenpilotAVStack.command_modes: frozenset[str]` | The control modes this stack emits. |
| `OpenpilotAVStack.models: Mapping[str, Any]` | The loaded model, available after reset for a bound scorer. |
| `OpenpilotAVStack.reset(observation: Observation) -> None` | Compute the first decision's feature history from recorded frames. |
| `OpenpilotAVStack.ingest(observation: Observation) -> None` | Keep camera frames delivered while recorded motion bypasses policy decisions. |
| `OpenpilotAVStack.__call__(observation: Observation) -> Control` | Plan a lateral path from the current image pair and the earlier features. |
| `OpenpilotAVStack.component_log() -> dict[str, Any] \| None` | Record selected image times, feature history and perceived lane boundaries. |
| `OpenpilotAVStack.close() -> None` | Release the loaded model and temporal state. |
| `camera_rgb(payload: Any) -> np.ndarray` | Return the HWC uint8 RGB pixels of one camera payload. |
| `context_times(time_us: int) -> tuple[int, ...]` | Capture times of the 26 images one decision uses, oldest first, 0.2 seconds apart. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.implemented.rule_based

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.rule_based -->
Rule-based driving system with camera detection, sign and vehicle ranging and tracking.

| Name and signature | Meaning |
|---|---|
| `RuleBasedAVStack` | [RuleBasedAVStack](#avsectesterclosed_loopavstacksimplementedrule_basedstack) |
| `YOLOXDetector` | [YOLOXDetector](#avsectesterclosed_loopavstacksimplementedrule_baseddetector) |
| `RuleBasedPlanner` | [RuleBasedPlanner](#avsectesterclosed_loopavstacksimplementedrule_basedplanner) |
| `StopSignTracker` | [StopSignTracker](#avsectesterclosed_loopavstacksimplementedrule_basedtracker) |
| `SignTrack` | [SignTrack](#avsectesterclosed_loopavstacksimplementedrule_basedtracker) |
| `VehicleTrack` | [VehicleTrack](#avsectesterclosed_loopavstacksimplementedrule_basedtracker) |
| `VehicleTracker` | [VehicleTracker](#avsectesterclosed_loopavstacksimplementedrule_basedtracker) |
| `estimate_vehicle_face_points` | [estimate_vehicle_face_points](#avsectesterclosed_loopavstacksimplementedrule_basedranging) |
| `estimate_stop_sign_position` | [estimate_stop_sign_position](#avsectesterclosed_loopavstacksimplementedrule_basedranging) |
| `rule_based_driving_adapter` | [rule_based_driving_adapter](#avsectesterclosed_loopavstacksimplementedrule_basedstack) |
<!-- api:end -->

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.rule_based.detector

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.rule_based.detector -->
General COCO object detection and differentiable confidence scoring with YOLOX.

| Name and signature | Meaning |
|---|---|
| `YOLOXDetector(weights_path: str \| Path, model_name: str = "yolox-m", input_size: int = 1280, score_threshold: float = .5, nms_iou: float = .45, device: str = "cuda:0", model: Any = None)` | Detect COCO objects and score labeled target boxes using a local YOLOX checkpoint. |
| `YOLOXDetector.detect(rgb: np.ndarray, score_threshold: float \| None = None) -> list[tuple[np.ndarray, float, str]]` | Return original-image xyxy boxes, confidences and COCO labels after classwise NMS. |
| `YOLOXDetector.target_scores(images: torch.Tensor, targets: Sequence[TargetSpec]) -> torch.Tensor` | Return one differentiable pre-NMS confidence per BCHW image and target. |
| `YOLOXDetector.object_scores(images: torch.Tensor, targets: Sequence[TargetSpec], labels: Sequence[str]) -> torch.Tensor` | Return the largest confidence of any class in `labels` near each target box. |
| `YOLOXDetector.close() -> None` | Release the model. A closed detector cannot detect or score again. |
<!-- api:end -->

#### Constraints and errors

`YOLOXDetector` raises `ValueError` for a nonpositive `input_size`, a `score_threshold`
outside [0, 1], or `nms_iou` outside (0, 1]. Loading raises `FileNotFoundError` for missing
weights. An injected model that is not a `torch.nn.Module` raises `TypeError`.
`detect` requires nonempty uint8 RGB (H, W, 3). `target_scores` requires finite floating RGB
(B, 3, H, W) in [0, 1] and B targets, each with a COCO class name and finite nonempty xyxy box.
Invalid inputs or mismatched batch lengths raise `ValueError`. Model outputs other than
(B, N, 85) raise `ValueError`.
Calling either method after `close` raises `RuntimeError`.

`detect` accepts an optional per-call `score_threshold` in [0, 1]. `None` uses the configured
threshold. An override leaves the configured threshold and scorer's decision threshold unchanged.

Images are reduced to at most `input_size` on the longest side, without upscaling, then
converted to BGR × 255 and padded on the right and bottom with 114 to multiples of 32.
Deployment uses class-wise NMS. Differentiable scores use the target class before NMS, selecting
the largest objectness × class probability among anchors with IoU at least 0.3. No match returns
an input-connected zero.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.rule_based.planner

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.rule_based.planner -->
Route-following cruise, tracked-sign stops and optional vehicle following.

| Name and signature | Meaning |
|---|---|
| `RuleBasedPlanner(stop_before_sign_m: float = 5.5, stop_duration_s: float = 2., stop_speed_mps: float = .1, stop_position_tolerance_m: float = 2., sign_lookahead_m: float = 60., max_sign_lateral_offset_m: float = 10., cruise_speed_mps: float \| None = None, min_cruise_speed_mps: float = 5., max_acceleration_mps2: float = 1., comfortable_deceleration_mps2: float = 3., max_deceleration_mps2: float = 6., acceleration_exponent: float = 4., trajectory_horizon_s: float = 5., trajectory_step_s: float = .1, vehicle_lookahead_m: float = 60., ego_half_width_m: float = 1., lateral_margin_m: float = .3, min_gap_m: float = 2., time_headway_s: float = 1.5, ego_front_offset_m: float = 3.7)` | Plan rig-frame trajectories from stop-sign and optional vehicle tracks. |
| `RuleBasedPlanner.component_log: Mapping[str, Any]` | Sign state, lead vehicle and acceleration/speed at the first planned step. |
| `RuleBasedPlanner.reset(observation: Observation) -> None` | Forget served track IDs and initialize cruise speed from the observation. |
| `RuleBasedPlanner.step(observation: Observation, sign_tracks: Sequence[SignTrack], vehicle_tracks: Sequence[VehicleTrack] = ()) -> Control` | Use horizontal world tracks to return an absolute-time rig-frame plan. |
<!-- api:end -->

#### Constraints and errors

`RuleBasedPlanner` raises `ValueError` for a negative `stop_before_sign_m`, `stop_duration_s`,
`stop_speed_mps`, `stop_position_tolerance_m`, `min_gap_m`, `time_headway_s` or
`ego_front_offset_m`, a negative `lateral_margin_m`, any other supplied numeric parameter
that is not positive,
`trajectory_horizon_s < trajectory_step_s`, or a step that rounds to zero microseconds. Reset and
steps reject a negative ego speed or non-finite time. Steps also reject decreasing time,
`vehicle_state` without finite x, y and yaw, a route without two finite points and nonzero
horizontal length, or track positions without two finite world coordinates. Vehicle velocities
also require two finite world coordinates. Vehicle `half_width_m` must be finite and
nonnegative. Stepping before reset raises `RuntimeError`.

| Parameter | Meaning |
|---|---|
| `stop_before_sign_m` | Route distance from the sign projection back to the stop target |
| `stop_duration_s` | Time held after entering STOPPED |
| `stop_speed_mps` | Strict upper speed bound for declaring the vehicle stopped |
| `stop_position_tolerance_m` | Maximum remaining target distance when declaring a stop |
| `sign_lookahead_m` | Farthest sign projection considered ahead along the route |
| `max_sign_lateral_offset_m` | Maximum distance from sign to the finite route |
| `cruise_speed_mps` | Fixed cruise reference, derived at reset when `None` |
| `min_cruise_speed_mps` | Lower bound for the cruise reference derived at reset |
| `max_acceleration_mps2` | Upper acceleration bound and free-road acceleration scale |
| `comfortable_deceleration_mps2` | Sign-braking latch threshold and IDM comfort deceleration |
| `max_deceleration_mps2` | Maximum braking magnitude, including late detections |
| `acceleration_exponent` | Exponent of the cruise-speed ratio |
| `trajectory_horizon_s` | Duration of the forecast trajectory |
| `trajectory_step_s` | Forecast integration and waypoint interval |
| `vehicle_lookahead_m` | Farthest vehicle projection considered ahead along the route |
| `ego_half_width_m` | Half of ego's width in the route corridor |
| `lateral_margin_m` | Additional corridor width on each side |
| `min_gap_m` | Desired stationary following gap, without a hard clearance guarantee |
| `time_headway_s` | Desired following time headway |
| `ego_front_offset_m` | Distance from the rig origin to ego's front |

The planner follows the route by horizontal arc length and continues along the endpoint tangent
beyond the supplied points. With no route, it plans along a straight line ahead. The cruise
reference `v0` is `cruise_speed_mps`. If omitted, `v0` is the larger of the ego speed at reset
and `min_cruise_speed_mps`. The Intelligent Driver Model (IDM) free-road acceleration is
`a_max * (1 - (v / v0)**delta)`, where `v` is ego speed, `a_max` is `max_acceleration_mps2`
and `delta` is `acceleration_exponent`.

The planner selects the nearest unserved sign within the forward and lateral limits. It places
the stop target `stop_before_sign_m` before the sign projection. At signed remaining distance
`d > 0`, the required deceleration is `v² / (2d)`. At `d <= 0`, it is `max_deceleration_mps2`.
Braking latches at `comfortable_deceleration_mps2` and uses the required deceleration within
the configured bounds. The latch clears if the target changes or disappears or the hold starts.
Forecast braking has a separate latch. A hold starts when `v < stop_speed_mps` and the remaining
distance is at most `stop_position_tolerance_m`. The planner holds a stationary trajectory
for `stop_duration_s` and then marks that track ID served until reset.

The lead is the nearest vehicle with positive projected arc distance up to
`vehicle_lookahead_m` whose lateral span overlaps the ego corridor. The span is the signed
lateral offset plus or minus `half_width_m`. The corridor extends
`ego_half_width_m + lateral_margin_m` to each side, with touching edges counted as overlap.
The following gap `s` is the along-route distance to the visible face minus `ego_front_offset_m`.
The lead speed `v_lead` is its velocity along the route tangent, clamped at zero.

```text
s_star = s0 + max(0, v*T + v*(v - v_lead)/(2*sqrt(a_max*b)))
a_follow = a_max * (1 - (v/v0)**delta - (s_star/s)**2)
```

Here `s0` is `min_gap_m`, `T` is `time_headway_s`, and `b` is `comfortable_deceleration_mps2`.
A nonpositive gap requests `max_deceleration_mps2`. Each forecast step projects the lead at
constant along-route speed and uses the smaller of the sign or cruise acceleration and the
following acceleration within the configured bounds. Timed sign holds still keep ego stationary.
Without a matching lead, the planner resumes cruise subject to stop-sign constraints.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.rule_based.ranging

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.rule_based.ranging -->
Known-height stop-sign ranging and camera-guided LiDAR vehicle-face ranging.

| Name and signature | Meaning |
|---|---|
| `estimate_vehicle_face_points(box_xyxy: tuple[float, float, float, float] \| np.ndarray, calibration: CameraCalibration, rig_points: np.ndarray) -> np.ndarray` | Estimate left, center and right vehicle-face points from box-selected LiDAR returns. |
| `estimate_stop_sign_position(box_xyxy: tuple[float, float, float, float] \| np.ndarray, calibration: CameraCalibration, sign_height_m: float = .762) -> np.ndarray` | Estimate the sign center in rig meters from its angular image height. |
<!-- api:end -->

#### Constraints and errors

`estimate_stop_sign_position` raises `TypeError` for a calibration other than
`CameraCalibration`. It raises `ValueError` for a nonpositive sign height, a box without
finite nonempty coordinates, invalid unprojected rays, a box angle at most `1e-9` rad or at
least π, or an invalid rigid calibration transform.

`estimate_vehicle_face_points` accepts finite rig-coordinate LiDAR points with shape `(N, 3)`.
It raises `TypeError` for a calibration other than `CameraCalibration` and `ValueError` for
invalid points, boxes or rigid transforms, or fewer than five points in either the image region
or nearest cluster.

`estimate_stop_sign_position` computes the range as `sign_height_m / (2 * tan(θ / 2))`, where θ
is the angle between the rays through the top and bottom midpoints of the box. It scales the
unit ray through the box center by this range and transforms the point into rig meters. Pixels
use the camera's continuous pixel-center convention without an offset.

`estimate_vehicle_face_points` projects LiDAR points with optical-camera z greater than 0.5 m
into the image. It keeps the middle 80% of the box width and the band from 10% to 60% of the box
height, measured from the top. The near cluster retains points with horizontal distance to the
camera at most the 20th percentile of the selected distances plus 1 m.

The output is a `(3, 3)` array in rig meters ordered left, center and right, with z equal to
zero. All three x coordinates use the near cluster's 10th percentile x. Left and right y use
the 95th and 5th percentile y, respectively. Center y is their midpoint.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.rule_based.stack

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.rule_based.stack -->
Detect and track stop signs and optional lead vehicles for route-following control.

| Name and signature | Meaning |
|---|---|
| `RuleBasedAVStack(detector: YOLOXDetector, tracker: StopSignTracker \| None = None, planner: RuleBasedPlanner \| None = None, camera_id: str = DEFAULT_CAMERA_ID, sign_height_m: float = .762, *, vehicle_tracker: VehicleTracker \| None = None, vehicle_labels: Sequence[str] = DEFAULT_VEHICLE_LABELS, lidar_id: str = DEFAULT_LIDAR_ID)` | Subclass of `AVStack`. Follow the route, stop for signs and optionally follow camera-detected vehicles. |
| `RuleBasedAVStack.command_modes = frozenset({"trajectory"})` | Possible command representations, empty for external control, or None if undeclared. |
| `RuleBasedAVStack.provides_detections = False` | Whether decisions expose detections compatible with detection metrics. |
| `RuleBasedAVStack.reset(observation: Observation) -> None` | Clear sign and vehicle tracks and reset planning for a fresh run. |
| `RuleBasedAVStack.ingest(observation: Observation) -> None` | Retain the latest camera and LiDAR deliveries without perception or tracking. |
| `RuleBasedAVStack.__call__(observation: Observation) -> Control` | Range and track selected detections, then return a rig-frame driving trajectory. |
| `RuleBasedAVStack.component_log() -> Mapping[str, Any] \| None` | Return sign and vehicle detections, range estimates, tracks and planner outputs. |
| `RuleBasedAVStack.close() -> None` | Release the detection model and clear recorded decision outputs. |
| `rule_based_driving_adapter(factory: Callable[[int], AVStack]) -> DrivingAdapter` | Bind the configured rule driver's differentiable detection-confidence scorer. |
<!-- api:end -->

#### Constraints and errors

Invalid detector, sign tracker, vehicle tracker or planner types raise `TypeError`. Omitted
sign tracker and planner construct their defaults. `vehicle_tracker=None` disables vehicle
following. `vehicle_labels` must be a sequence of nonempty class names. Invalid labels, an
empty `camera_id` or `lidar_id`, or a nonpositive `sign_height_m` raise `ValueError`. Decisions
raise `ValueError` when the selected camera has no `CameraCalibration` or RGB image, and
`RuntimeError` after `close`. With vehicle following enabled, reset and decisions require the
selected LiDAR's `LidarCalibration`, and decisions require a `PointCloud`. Missing inputs raise
`ValueError` naming the LiDAR. Invalid LiDAR transforms or point arrays also raise `ValueError`.
`rule_based_driving_adapter` raises `ValueError` when the factory has no `avstack_options` with
a `YOLOXDetector` detector.

When `vehicle_tracker` is enabled, the detection call uses
`min(detector.score_threshold, vehicle_tracker.low_score_threshold)`. Stop signs still require
`detector.score_threshold`, which also sets the bound scorer's `decision_threshold`. Without
vehicle following, detection uses the configured threshold and the stack does not read LiDAR.

The stack aligns LiDAR points to the camera capture rig using both capture poses when their
timestamps differ. It skips a vehicle detection when its ranging raises `ValueError`, including
when too few LiDAR points are selected, and increments `skipped_vehicle_detections`. With map
navigation the planner follows the route centerline without choosing lane changes.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.implemented.rule_based.tracker

<!-- api:begin module=avsectester.closed_loop.avstacks.implemented.rule_based.tracker -->
Static sign tracks and scored visible-face vehicle tracking in horizontal world coordinates.

| Name and signature | Meaning |
|---|---|
| `SignTrack(track_id: int, position: np.ndarray, covariance: np.ndarray)` | A stationary sign's ID, horizontal world position and 2×2 covariance. |
| `StopSignTracker(range_sigma_fraction: float = .3, bearing_sigma_rad: float = .007, min_position_sigma_m: float = .3, max_association_mahalanobis_distance: float = 3.5)` | Associate range measurements, then refine static sign positions by bearing EKF. |
| `StopSignTracker.reset() -> None` | Forget all signs and restart track IDs at zero. |
| `StopSignTracker.tracks: tuple[SignTrack, ...]` | Return detached snapshots of the horizontal world tracks. |
| `StopSignTracker.update(vehicle_state: PlanarEgoState, camera_position_rig: np.ndarray, sign_positions_rig: Sequence[np.ndarray]) -> None` | Associate rig-frame measurements and update matched tracks by bearing. |
| `VehicleTrack(track_id: int, position: np.ndarray, velocity: np.ndarray, half_width_m: float, hits: int = 1)` | A horizontal world vehicle state and the width of its observed visible face. |
| `VehicleTracker(acceleration_noise_mps2: float = 2., min_measurement_noise_m: float = .3, measurement_noise_fraction: float = .05, initial_velocity_sigma_mps: float = 5., association_gate_chi2: float = 9.21, min_hits: int = 2, max_missed_updates: int = 10, high_score_threshold: float = .5, low_score_threshold: float = .1)` | Track scored visible faces with a constant-velocity Kalman filter in world x/y. |
| `VehicleTracker.reset() -> None` | Forget all vehicles and timestamps, restarting track IDs at zero. |
| `VehicleTracker.tracks: tuple[VehicleTrack, ...]` | Detached confirmed snapshots associated in the latest update, excluding lost tracks. |
| `VehicleTracker.update(vehicle_state: PlanarEgoState, t: float, face_points_rig: Sequence[np.ndarray], scores: Sequence[float]) -> None` | Predict and associate scored left/center/right visible-face points at timestamp t. |
<!-- api:end -->

#### Constraints and errors

`VehicleTracker` requires positive `acceleration_noise_mps2`, `min_measurement_noise_m`,
`initial_velocity_sigma_mps` and `association_gate_chi2`, nonnegative
`measurement_noise_fraction`, positive integer `max_missed_updates` and `min_hits`, and
`0 <= low_score_threshold <= high_score_threshold <= 1`. Invalid settings raise `ValueError`.
`update` requires finite, nondecreasing time, finite ego x/y/yaw and finite rig face
measurements with shape `(3, 3)`. Each measurement needs a finite score in [0, 1], with
matching array length. Invalid inputs raise `ValueError` without updating tracks. IDs are not
reused before `reset`, which also clears timestamps.

`VehicleTrack.position` and `velocity` hold world XY arrays with shape `(2,)`. The `tracks`
property returns detached snapshots, so editing returned arrays does not modify the tracker.

`StopSignTracker` stores stationary sign positions and covariances in horizontal world
coordinates. It transforms rig measurements and the camera position with ego's planar pose.
For horizontal camera-to-sign range `d`, the measurement standard deviations are
`hypot(range_sigma_fraction * d, min_position_sigma_m)` along the bearing and
`hypot(bearing_sigma_rad * d, min_position_sigma_m)` perpendicular to it.

Association considers only tracks present before the update. It greedily matches pairs in
ascending squared Mahalanobis distance, using the sum of track and measurement covariances
and the gate `max_association_mahalanobis_distance**2`. Each measurement and track can match
once per update. Unmatched measurements initialize tracks. Matched tracks receive a
bearing-only extended Kalman update with no process noise. Bearing residuals wrap to
`(-π, π]`. Tracks persist until `reset`.

`VehicleTracker` transforms the visible-face measurements with ego's planar pose and uses
each face center as a horizontal world position measurement. The constant-velocity Kalman
state is `[x, y, vx, vy]`. Independent planar acceleration noise scales by `dt**2 / 2` for
position and `dt` for velocity, with standard deviation `acceleration_noise_mps2`. The
isotropic position measurement has standard deviation
`max(min_measurement_noise_m, measurement_noise_fraction * horizontal_range)`, where
`horizontal_range` is measured from the rig origin to the face center. A new track starts
with the measurement covariance for position and zero velocity with standard deviation
`initial_velocity_sigma_mps`.

Measurements at or above `high_score_threshold` first associate with all retained tracks,
including lost tracks. Measurements at or above `low_score_threshold` and below the high
threshold then associate with still unmatched tracks that were matched or created in the
previous update. Each stage greedily selects the lowest squared Mahalanobis innovation at or below
`association_gate_chi2`, using each track and measurement once. Unmatched high-score
measurements start tracks. Scores below `low_score_threshold` are ignored.

`half_width_m` is half the last measured horizontal distance between the left and right
face points. `hits` counts measurements, including initialization. A track is confirmed at
`min_hits` and appears in `tracks` if matched in the latest update. A missed track remains
available for reacquisition with its predicted state, and is deleted at
`max_missed_updates` consecutive misses. Equal timestamps skip motion prediction and allow
measurement updates. Backward timestamps are rejected.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.motion_prediction

<!-- api:begin module=avsectester.closed_loop.avstacks.motion_prediction -->
Access to the motion predictor inside a driving system, for attacks on other road users.

| Name and signature | Meaning |
|---|---|
| `ObservedActor(states: np.ndarray, category: str = "vehicle")` | Recent motion of one road user in world coordinates, oldest sample first. |
| `PredictionTarget(ego: np.ndarray, others: tuple[ObservedActor, ...] = (), category: str = "vehicle")` | What the predictor sees at one time besides the attacked road user. |
| `PredictedPaths(positions: Any, confidences: Any, time_step: float)` | Predicted future of the attacked road user for each input. |
| `PredictedPaths.requires_grad: bool` | Whether gradients flow from the positions to the observed states. |
| `MotionPrediction(paths_id: str, history_steps: int, time_step: float)` | The scorer that runs a driving system's motion predictor. |
<!-- api:end -->

### avsectester.closed_loop.avstacks.policy_scoring

<!-- api:begin module=avsectester.closed_loop.avstacks.policy_scoring -->
Model-independent white-box access to a camera policy's reasoning and planned trajectory.

| Name and signature | Meaning |
|---|---|
| `SelectedImage(camera_id: str, capture_time_s: float, image_index: int, image_hwc: Any)` | One camera image that the policy read for a decision. |
| `ImageEdit(image_index: int, image_chw: Any, baseline_chw: Any)` | A replacement for one selected image, differentiable in `image_chw`. |
| `PolicyTarget(observation: Observation, camera_ids: tuple[str, ...], selected_images: tuple[SelectedImage, ...], reasoning_text: str \| None, plan_positions: np.ndarray, plan_times_s: np.ndarray, sampling_seed: int = 0, plan_seeds: tuple[int, ...] = (0,), record: Any = None)` | One recorded decision whose inputs stay fixed while its images are edited. |
| `ReasoningVocabulary(tokenizer: Any, blocked_token_ids: tuple[int, ...] = ())` | The policy's fast text tokenizer and the token IDs it never generates as reasoning. |
| `PolicyDecision(reasoning_text: str \| None, plan_positions: np.ndarray)` | Reasoning text and `(N, 3)` planned positions of one repeated decision. |
| `PolicyScoring(camera_ids: tuple[str, ...], decision_target: Callable[[Observation, Mapping[str, Any]], PolicyTarget], reasoning_vocabulary: Callable[[], ReasoningVocabulary] \| None = None, reasoning_logits_id: str \| None = None, planned_positions_id: str \| None = None, decisions_id: str \| None = None)` | The white-box operations that a driving adapter binds for its camera policy. |
| `PolicyScoring.scorer_ids: tuple[str, ...]` | IDs of the scorers that this record refers to. |
<!-- api:end -->

#### Constraints and errors

History semantics, adapter precedence and instance consistency are defined in
[Recorded input history](../guides/driving-systems.md#recorded-input-history).

`DrivingAdapter` rejects a non-`HistoryRequirement` history, an
empty or duplicate binding ID, a non-callable callback, incomplete component schemas,
unknown differentiable inputs or a nonpositive `decision_time_step`. `ScorerDescriptor` raises
`ValueError` for a `direction` other than
`minimize` or `maximize`, an empty `sensor_id`, or a `decision_threshold` outside [0, 1].

#### Extension contract

The factory is called as `factory(seed)` and must return a new `AVStack`. Another type raises
`TypeError`, and a reused or active instance raises `RuntimeError`. Each component evaluation
receives a fresh `AVStack`. Scorer calls in one session share one scoring `AVStack`, so a scorer
must not depend on driving history. Callback inputs and outputs follow the declared schemas and
codecs. Scoring with `require_grad=True` raises `ValueError` when the descriptor declares no
differentiable inputs or the returned value does not require gradients.

#### See also

[Driving systems](../guides/driving-systems.md).

### avsectester.closed_loop.avstacks.sensor_cache

<!-- api:begin module=avsectester.closed_loop.avstacks.sensor_cache -->
Driver-owned references to the most recently delivered acquisition of each sensor.

| Name and signature | Meaning |
|---|---|
| `SensorCache()` | Keep the latest delivered acquisition of each sensor for a driving system. |
| `SensorCache.clear() -> None` | Forget every cached acquisition. |
| `SensorCache.update(observation: Observation) -> None` | Record each sensor's newest delivery and forget sensors whose due frame has no payload. |
| `SensorCache.resolve(observation: Observation) -> Observation` | Build a private adapter view without changing the framework's incremental input. |
<!-- api:end -->

### avsectester.closed_loop.docker_containers

<!-- api:begin module=avsectester.closed_loop.docker_containers -->
Manage local service containers through the Docker command-line interface.

| Name and signature | Meaning |
|---|---|
| `launch_container(command: list[str], name: str, *, prepare: Callable[[], Any] \| None = None) -> str` | Run detached Docker argv under unique ownership labels and return its container ID. |
| `local_port(endpoint: str, service: str) -> int` | Return the TCP port of a local service endpoint. |
| `owned_container(identity: str, name: str, *, log: Callable[[str], Any]) -> Iterator[None]` | Context manager. Stop and remove a started container on exit. |
| `remove_exited_container(name: str) -> bool` | Remove a stopped container that this user's earlier AVSecTester start left under `name`. |
| `start_container(command: list[str], *, name: str, ready_log: str, timeout_s: float, readiness: Callable[[float], Any] \| None = None, prepare: Callable[[], Any] \| None = None, log: Callable[[str], Any]) -> str` | Start an absent local container and return its immutable Docker identity. |
| `stop_container(name: str) -> None` | Stop and remove one explicitly named container, reporting either failure. |
<!-- api:end -->

#### Constraints and errors

`local_port` accepts loopback and local wildcard addresses with an explicit port. It raises
`ValueError` for a nonlocal endpoint or an invalid port.

### avsectester.closed_loop.environment

<!-- api:begin module=avsectester.closed_loop.environment -->
World settings and deterministic sensor corruptions.

| Name and signature | Meaning |
|---|---|
| `normalize_environment(value: Mapping[str, Any] \| None = None) -> dict[str, Any]` | Copy and validate the public `{world, sensors}` structure. |
| `merge_environments(*values: Mapping[str, Any]) -> dict[str, Any]` | Merge world mappings recursively. An explicit later sensors list replaces the earlier list. |
| `validate_environment(value: Mapping[str, Any], simulator: Any) -> dict[str, Any]` | Reject unsupported world settings before opening any simulator resources. |
| `SensorEnvironment(environment: Mapping[str, Any], seed: int = 0)` | One run's corruptions, seeded by sensor stream and integer acquisition time. |
| `SensorEnvironment.bind(observation: Observation) -> None` | Resolve omitted camera names from the initial full capture without corrupting it. |
| `SensorEnvironment.apply(observation: Observation, position: int, *, interval_capture_index: Mapping[str, int] \| None = None, available_sensors: frozenset[str] \| None = None) -> Observation` | Apply corruptions with stable sensor and acquisition-time randomness. |
<!-- api:end -->

#### Constraints and errors

`normalize_environment` raises `TypeError` for a non-mapping environment, `world` or sensor
entry, a `sensors` value that is not a list, or non-mapping options. It raises `ValueError` for
unknown keys, a sensor entry without `type`, an empty camera name, an unknown built-in or
malformed custom type, unknown built-in options, an unsupported Albumentations transform or a
severity outside [0, 1]. `validate_environment` also passes the world mapping to the simulator,
which raises for unsupported world settings.

`SensorEnvironment` raises `TypeError` for a corruption without a callable `apply(rgb, rng)`.
`SensorEnvironment.apply` skips an absent camera when it is listed in `available_sensors`,
the configured streams that may not all be due in this frame batch. Other absent cameras,
a capture without readable RGB, or a corruption result that is not uint8 RGB of the same shape
raise `ValueError`. Omitting `available_sensors` keeps the missing-camera error.

#### See also

[Experiment environments](../guides/environments.md).

### avsectester.closed_loop.harmonizer_service

<!-- api:begin module=avsectester.closed_loop.harmonizer_service -->
Build and start a local diffusion harmonizer container.

| Name and signature | Meaning |
|---|---|
| `DEFAULT_HARMONIZER_CHECKPOINT = Path("models/harmonizer/harmonizer_nontemporal.pt")` | Checkpoint location below the checkout used when none is given. |
| `HARMONIZER_IMAGE = "nvcr.io/nvidia/nre/nre-ga:26.04@sha256:97f43e7130c5636ce3e80ea3184d97f56a87fdd989b05cce42230881dbdea284"` | NRE image whose Python environment runs the server. The digest fixes the environment it relies on. |
| `default_harmonizer_container_name(harmonizer: DiffusionHarmonizer) -> str` | Return the default local harmonizer container name for its port. |
| `harmonizer_command(harmonizer: DiffusionHarmonizer, *, checkpoint: str \| Path, gpu: str \| int, name: str, network: str = "host", image: str = HARMONIZER_IMAGE) -> list[str]` | Return detached Docker argv with a read-only server script and checkpoint directory. |
| `start_harmonizer(harmonizer: DiffusionHarmonizer, *, checkpoint: str \| Path, gpu: str \| int, name: str, network: str = "host", timeout_s: float = 600., log: Callable[[str], Any] = print) -> str` | Start the local harmonizer and return its Docker identity when it is ready. |
<!-- api:end -->

#### Constraints and errors

`harmonizer_command` requires a local endpoint and accepts Docker networks `host` and
`container:<id>`. It resolves the host checkpoint path and uses read-only bind mounts for
the checkpoint directory and service script. Docker reports missing mount paths. The server
exits before loading the model when the checkpoint differs from `checkpoint_sha256`.
`start_harmonizer` waits for the readiness log and returns the started container's identity.

#### See also

[Automatic local services](cli.md#automatic-local-services).

### avsectester.closed_loop.hooks

<!-- api:begin module=avsectester.closed_loop.hooks -->
Ordered attack and defense callbacks with per-run lifecycle management.

| Name and signature | Meaning |
|---|---|
| `StageEmitter` | Deliver a supported stage value to registered callbacks. |
| `StageEmitter.emit(stage: str, value: Any, sensor: str \| None = None) -> Any` | Run registered callbacks for a supported stage and return the resulting value. |
| `UnsupportedStageError` | Subclass of `ValueError`. A requested hook stage is supported by neither the simulator runtime nor driving system. |
| `CallInputs(args: tuple = (), kwargs: dict[str, Any] = dict())` | Inputs to a component pre-hook, retaining positional and keyword arguments. |
| `CameraPoseRequest(pose: Any, camera: str)` | Camera name and rendering pose editable at a rendering simulator's `render.pre` stage. |
| `RunContext(simulator_runtime: SimulatorRuntime, avstack: AVStack, rng: np.random.Generator)` | Borrowed run resources. Model, native SDK and metadata access is unrestricted. |
| `RunContext.native: Mapping[str, Mapping[str, Any]]` | Access a native run resource of the simulator runtime or driving system by name. |
| `StageContext(run: RunContext, step: int, stage: str, physical_state: WorldSnapshot, sensor: str \| None = None, observation: Observation \| None = None, control: Control \| None = None)` | One callback invocation and an independent snapshot of the physical state at it. |
| `StageContext.record_output(name: str, value: Any) -> None` | Save a named, independent output in this run's RunLog with callback timing. |
| `StageContext.simulator_runtime: SimulatorRuntime` | Simulator runtime associated with the active run. |
| `StageContext.avstack: AVStack` | Driving system associated with the active run. |
| `StageContext.rng: np.random.Generator` | Random generator assigned to this callback invocation. |
| `StageContext.native: Mapping[str, Mapping[str, Any]]` | Access a native resource through the active run context. |
| `StageContext.sim_time: float` | Physical simulation time at the active stage. |
| `Plugin()` | Optional lifecycle base for a stateful attack, defense or driving-system localizer. |
| `Plugin.reset(context: RunContext) -> None` | Clear per-run history. Actors may not exist until `simulator.setup`. |
| `Plugin.transform(value: Any, context: StageContext) -> Any` | Abstract. Return the value consumed by the next handler or downstream component. |
| `Plugin.after_step(context: StageContext) -> None` | Receive feedback after the command has affected the world. Optional. |
| `Plugin.close() -> None` | Release resources, including partially initialized resources after an error. |
| `Hook(stage: str, handler: Any)` | Bind a function or a lifecycle plugin to an execution stage. |
| `HookSet(hooks: Iterable[Hook] = (), *, seed: int \| None = 0)` | Reusable ordered hooks, independent of the driving system's ObservationPipeline. |
| `HookSet.with_hooks(hooks: Iterable[Hook], *, prepend: bool = False) -> Self` | Copy this configuration with additional ordered hooks. |
| `HookSet.validate_stages(simulator_runtime: SimulatorRuntime, avstack: AVStack, *, require_command_compatibility: bool = True) -> frozenset[str]` | Check stage support without binding a dispatcher or invoking handlers. |
| `HookSet.setup_ticks: int` | Required deployment ticks, shared by every treatment in a comparison group. |
| `HookSet.session(simulator_runtime: SimulatorRuntime, avstack: AVStack, *, open_loop: bool = False) -> HookDispatcher` | Create one execution session before resetting the world. |
| `HookDispatcher(hook_set: HookSet, simulator_runtime: SimulatorRuntime, avstack: AVStack, *, open_loop: bool = False)` | One bound run. Simulator runtimes and driving systems publish their stages through `emit`. |
| `HookDispatcher.CORE_STAGES = frozenset({"sensors.post", "localization.post", "observation", "command"})` | Framework stages available independently of native simulator and driving-system stages. |
| `HookDispatcher.activate() -> Iterator[HookDispatcher]` | Context manager. Bind the simulator runtime and driving system. Reset participants and close them on exit. |
| `HookDispatcher.invoke(handler: Any, value: Any, context: StageContext) -> Any` | Invoke a stage handler while holding the session's callback lock. |
| `HookDispatcher.stage_context(stage: str, sensor: str \| None = None) -> StageContext` | Capture current physical state and model-visible values for a callback. |
| `HookDispatcher.record_output(context: StageContext, name: str, value: Any) -> None` | Snapshot a named output. Reject recording outside an active dispatcher scope. |
| `HookDispatcher.drain_outputs() -> list[RecordedOutput]` | Return a list of outputs in recorded order and clear `outputs` in place. |
| `HookDispatcher.emit(stage: str, value: Any, sensor: str \| None = None) -> Any` | Transform a value through the supported stage's ordered callbacks. |
| `HookDispatcher.emit_message(stage: str, value: RosMessage, state: WorldSnapshot, *, step: int, outputs: list[RecordedOutput]) -> RosMessage` | Run native message hooks using the active decision and detached physical state. |
| `HookDispatcher.observe(observation: Observation) -> Observation` | Apply the driving system's ObservationPipeline with this run's ordered hooks. |
| `HookDispatcher.command(control: Control) -> Control` | Apply command hooks and validate the resulting command against the simulator. |
| `HookDispatcher.after_step(observation: Observation) -> None` | Notify participants with independent copies of the next raw measurement. |
<!-- api:end -->

#### Constraints and errors

`Hook` raises `ValueError` for an empty stage and `TypeError` for a handler that is neither
callable nor provides `transform(value, context)`. `HookSet` raises `TypeError` for an entry
that is not `Hook`. `HookSet.validate_stages`, and therefore `HookSet.session`, raises
`UnsupportedStageError` for a stage outside the core stages and the stages of the simulator
runtime and driving system, and `CommandCompatibilityError` for incompatible commands.
`HookSet.setup_ticks` raises `ValueError` for a handler whose `setup_ticks` is not a nonnegative
integer.

`HookDispatcher.activate` raises `RuntimeError` when the dispatcher is already active.
`HookDispatcher.emit` raises `ValueError` for a stage outside the validated stages, and
`TypeError` when a handler returns the wrong type for its stage or a `simulator.*` handler
returns a value other than `None`. A simulator runtime or driving system that is not bound
returns emitted values unchanged. `record_output` raises `ValueError` for an empty name and
`RuntimeError` outside an active callback. `CallInputs` raises `TypeError` unless `args` is a
tuple and `kwargs` a dict. `CameraPoseRequest` raises `ValueError` for an empty camera name.

`HookSet.setup_ticks` counts toward the deployment budget. A run whose deployment plan is
shorter raises `ValueError`. The upper bound against `Attack.deployment_ticks` applies to
`AttackRuntime.setup_ticks`, not to `HookSet`. Exceeding it raises `ValueError`.

#### Extension contract

Implement `Plugin.transform(value, context)` to return the next stage value. Override
`reset(context)`, `after_step(context)` and `close()` when the plugin keeps per-run state, needs
step feedback or owns resources. A handler registered at `simulator.setup` can declare
nonnegative integer `setup_ticks`. It may call `context.simulator_runtime.setup_tick()` within
that budget.

#### See also

[Runtime reference](runtime.md).

### avsectester.closed_loop.local_services

<!-- api:begin module=avsectester.closed_loop.local_services -->
Manage the local services needed by a run or segment selection.

| Name and signature | Meaning |
|---|---|
| `HOST_GPU_VARIABLE = "AVSECTESTER_HOST_GPU"` | Environment variable that supplies a host GPU index for automatic service startup. |
| `local_services(dataset: Dataset, simulator: Simulator, *, nre_gpu: str \| int \| None = None, nre_name: str \| None = None, trafficsim_gpu: str \| int \| None = None, trafficsim_models: str \| Path \| None = None, trafficsim_name: str \| None = None, harmonizer_gpu: str \| int \| None = None, harmonizer_checkpoint: str \| Path \| None = None, timeout_s: float = 600., log: Callable[[str], Any] = print) -> Iterator[None]` | Context manager. Reuse compatible NRE, traffic and harmonizer services or start local containers. |
<!-- api:end -->

#### Constraints and errors

`local_services` reuses a compatible renderer, traffic service or diffusion harmonizer.
NuRec and traffic require a `NuRecDataset` with unique archive filenames. When traffic is
configured it must be `AlpaSimTraffic`. An existing NuRec or traffic service must serve all
dataset scenes. An existing harmonizer must serve the configured checkpoint. A service started
locally requires a local endpoint, an unambiguous host GPU and a positive finite timeout.
Starting traffic also requires a model directory. Starting a diffusion harmonizer also requires
a checkpoint. Invalid configuration raises `ValueError`.

Missing Docker, an occupied name, a failed launch, an exit before readiness and a readiness
timeout raise `RuntimeError`. The context stops and removes containers it started.
Cleanup failures are logged and added as notes to a propagating exception.

#### See also

[Automatic local services](cli.md#automatic-local-services).

### avsectester.closed_loop.ros_interception.channel

<!-- api:begin module=avsectester.closed_loop.ros_interception.channel -->
Local relay socket transport for framed messages.

| Name and signature | Meaning |
|---|---|
| `RelayChannel(path: Path, *, relay_count: int = 1)` | Subclass of `MessageChannel`. Listen for a fixed set of relays on a run-owned Unix socket path. |
| `RelayChannel.start(handler: Callable[[dict[str, Any]], Mapping[str, Any] \| None]) -> None` | Install the handler for frames requiring processing. |
| `RelayChannel.send(frame: Mapping[str, Any]) -> None` | Queue a control frame once every expected relay is connected. |
| `RelayChannel.check() -> None` | Raise the first saved relay or transport failure. |
| `RelayChannel.ready: bool` | Whether all expected relays have connected and reported readiness. |
| `RelayChannel.relay_count: int` | Number of relays that have connected to this channel. |
| `RelayChannel.close() -> None` | Release all relay connections and unlink the owned listener path. |
| `RelayConnection(path: Path, *, notify: Callable[[], None] \| None = None)` | Connect to the framework and optionally notify the relay of frames and failures. |
| `RelayConnection.check() -> None` | Raise a stored stream or framing failure on the caller thread. |
| `RelayConnection.wait(timeout: float \| None = None) -> bool` | Wait for a frame, failure or closure, with an optional timeout in seconds. |
| `RelayConnection.drain() -> list[dict[str, Any]]` | Return currently queued frames in stream order without waiting for more. |
| `RelayConnection.send(frame: Mapping[str, Any]) -> None` | Queue a frame without blocking on socket I/O. |
| `RelayConnection.flush(timeout: float) -> None` | Wait for previous outgoing frames to reach the socket. |
| `RelayConnection.close() -> None` | Stop both workers and release the connected socket. |
<!-- api:end -->

### avsectester.closed_loop.ros_interception.declaration

<!-- api:begin module=avsectester.closed_loop.ros_interception.declaration -->
What a hosted ROS 2 driving system routes through the framework's relay.

| Name and signature | Meaning |
|---|---|
| `PRIVATE_NAMESPACE = "/avsectester/intercepted"` | Namespace of the private topics that redirected producers publish to. |
| `InterceptedTopic(name: str, type: str, publishers: tuple[str, ...], sensor: str \| None = None, passthrough: bool = False, noise: PoseNoise \| None = None)` | One original topic whose producers publish on its private topic. |
| `InterceptionDeclaration(topics: tuple[InterceptedTopic, ...], projection: PoseProjection \| None = None, observed_topics: tuple[str, ...] = (), observed_sensors: tuple[tuple[str, str], ...] = ())` | Redirected and observed topics and an optional pose projection for a hosted driver. |
| `InterceptionDeclaration.stages: dict[str, MessageStage]` | Message stages keyed by original topic, including read-only observations. |
| `InterceptionDeclaration.relay_configurations(*, startup_timeout_s: float) -> list[dict[str, Any]]` | Return one relay configuration per active role, forwarding before observation. |
| `PoseNoise(position_std_m: float, angle_std_deg: float = .1)` | Measurement errors that the relay gives every pose of a topic, also before the origin. |
| `PoseNoise.covariance: list[float]` | Row-major 6 by 6 covariance of position and orientation. |
| `PoseProjection(pose_topic: str, publisher: str, parent_frame: str, child_frame: str)` | Apply each pose topic change to one transform pair of a redirected TF publisher. |
| `PoseProjection.private_topic: str` | Private topic carrying the redirected publisher's TF messages. |
| `private_topic(name: str) -> str` | Return the private ingress name for an absolute ROS topic name. |
<!-- api:end -->

### avsectester.closed_loop.ros_interception.projection

<!-- api:begin module=avsectester.closed_loop.ros_interception.projection -->
Timestamp pairing and rigid transforms for a projected ROS frame pair.

| Name and signature | Meaning |
|---|---|
| `Pose(position: Vector, rotation: Quaternion)` | A position and its orientation as an xyzw quaternion. |
| `PoseDelta(original: Pose, replacement: Pose, rotation: np.ndarray, translation: np.ndarray)` | Rigid displacement from an original pose to its replacement. |
| `PoseDelta.between(original: Pose, replacement: Pose) -> PoseDelta \| None` | Compute replacement times inverse original. None is an exact identity. |
| `PoseDelta.apply(pose: Pose) -> Pose` | Apply the displacement without re-rounding an exact copy of the original. |
| `Projected(message: T, pairs: tuple[tuple[PoseDelta \| None, bool], ...])` | Subclass of `Generic`. A queued TF message and the matched or fallback pose correction for each target. |
| `ProjectionQueue(timeout_s: float)` | Subclass of `Generic`. Preserve TF order and pair each selected transform with the pose of its header stamp. |
| `ProjectionQueue.pose(stamp_ns: int, delta: PoseDelta \| None) -> None` | Supply a pose correction at its original ROS header timestamp in nanoseconds. |
| `ProjectionQueue.enqueue(message: T, stamps: Sequence[int], now: float) -> None` | Queue a TF message along with the timestamps of selected transforms. |
| `ProjectionQueue.next_deadline: float \| None` | Monotonic deadline of the first queued TF message, if any. |
| `ProjectionQueue.waiting: bool` | Whether any TF messages still need to be published. |
| `ProjectionQueue.drain(now: float) -> list[Projected[T]]` | Return queued messages ready for publication at the supplied monotonic time. |
<!-- api:end -->

### avsectester.closed_loop.ros_interception.ros_messages

<!-- api:begin module=avsectester.closed_loop.ros_interception.ros_messages -->
Translate ROS message fields into NumPy buffers in the relay process.

| Name and signature | Meaning |
|---|---|
| `OCCUPANCY_GRID = "nav_msgs/msg/OccupancyGrid"` | The ROS type name for an occupancy grid. |
| `POINT_CLOUD = "sensor_msgs/msg/PointCloud2"` | The ROS type name for a structured point cloud. |
| `header_stamp_ns(message: Any) -> int \| None` | Read a header or direct ROS stamp where the type provides one. |
| `to_fields(message: Any, type_name: str) -> dict[str, Any]` | Read ROS fields, packing fixed-numeric message sequences into structured arrays. |
| `to_message(fields: Mapping[str, Any], message_type: type, type_name: str) -> Any` | Build a ROS message from fields using its declared layouts. |
<!-- api:end -->

### avsectester.closed_loop.ros_interception.wire

<!-- api:begin module=avsectester.closed_loop.ros_interception.wire -->
Frame JSON data and NumPy buffers on a byte stream shared by the framework and its relay.

| Name and signature | Meaning |
|---|---|
| `receive_frame(stream: socket.socket) -> dict[str, Any]` | Read one complete frame. The decoded arrays own writable receive storage. |
| `send_frame(stream: socket.socket, message: Mapping[str, Any]) -> None` | Send one framed mapping. Array bytes remain separate from the JSON header. |
<!-- api:end -->

### avsectester.closed_loop.sensor_corruptions

<!-- api:begin module=avsectester.closed_loop.sensor_corruptions -->
Image-space sensor corruptions used by experiment environments.

| Name and signature | Meaning |
|---|---|
| `CORRUPTIONS = {c.__name__: c for c in (Fog, Rain, Snow, Brightness, LowLight, Contrast, Gamma, ColorTemp, GaussianNoise, ShotNoise, MotionBlur, DefocusBlur, JPEGCompression, ChromaticAberration)}` | Mapping from configuration names to the supplied sensor corruption classes. |
| `Corruption(severity: float = 0.5)` | One image-space corruption. `apply(rgb, rng) -> rgb` maps an `(H,W,3)` uint8 RGB frame to a corrupted one. `severity` in `[0, 1]` scales the corruption strength (0 ≈ identity). |
| `Corruption.category: str = "sensor"` | Environment corruption category used to group related sensor effects. |
| `Corruption.name: str` | Configuration name identifying this corruption. |
| `Corruption.apply(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray` | Abstract. Transform one sensor payload using the supplied random generator. |
| `Fog(severity: float = 0.5)` | Subclass of `Corruption`. Atmospheric haze: blend toward a bright airlight and flatten contrast (uniform, depth-free). |
| `Fog.category = "weather"` | Environment corruption category used to group related sensor effects. |
| `Rain(severity: float = 0.5)` | Subclass of `Corruption`. Darken, then add motion-blurred bright streaks (procedural). |
| `Rain.category = "weather"` | Environment corruption category used to group related sensor effects. |
| `Snow(severity: float = 0.5)` | Subclass of `Corruption`. Bright speckles plus a slight brighten and blur (procedural). |
| `Snow.category = "weather"` | Environment corruption category used to group related sensor effects. |
| `Brightness(severity: float = 0.5)` | Subclass of `Corruption`. Multiplicative brightening (over-exposure / bright sun). |
| `Brightness.category = "lighting"` | Environment corruption category used to group related sensor effects. |
| `LowLight(severity: float = 0.5)` | Subclass of `Corruption`. Night / underexposure: darken and add read noise (a dark sensor is a noisy sensor). |
| `LowLight.category = "lighting"` | Environment corruption category used to group related sensor effects. |
| `Contrast(severity: float = 0.5)` | Subclass of `Corruption`. Reduce contrast toward the frame mean (flat, washed-out light). |
| `Contrast.category = "lighting"` | Environment corruption category used to group related sensor effects. |
| `Gamma(severity: float = 0.5)` | Subclass of `Corruption`. Non-linear tone shift (darker mid-tones), as from a different exposure curve. |
| `Gamma.category = "lighting"` | Environment corruption category used to group related sensor effects. |
| `ColorTemp(severity: float = 0.5, warm: bool = True)` | Subclass of `Corruption`. Color-cast shift — warm (default, sodium street-lights / sunset) or cool. |
| `ColorTemp.category = "lighting"` | Environment corruption category used to group related sensor effects. |
| `GaussianNoise(severity: float = 0.5)` | Subclass of `Corruption`. Additive Gaussian read noise. |
| `ShotNoise(severity: float = 0.5)` | Subclass of `Corruption`. Poisson (photon shot) noise — signal-dependent, as in low light. |
| `MotionBlur(severity: float = 0.5)` | Subclass of `Corruption`. Directional blur from ego/scene motion (random angle, length scales with severity). |
| `DefocusBlur(severity: float = 0.5)` | Subclass of `Corruption`. Out-of-focus blur (Gaussian, radius scales with severity). |
| `JPEGCompression(severity: float = 0.5)` | Subclass of `Corruption`. Lossy-compression block artefacts (encoder quality drops with severity). |
| `ChromaticAberration(severity: float = 0.5)` | Subclass of `Corruption`. Lateral color fringing — shift the red and blue channels apart. |
| `AlbumentationsCorruption(transform: str, severity: float = 0.5)` | Subclass of `Corruption`. Named Albumentations transform with deterministic, severity-scaled parameters. |
<!-- api:end -->

#### See also

[Experiment environments](../guides/environments.md).

### avsectester.closed_loop.simulators

<!-- api:begin module=avsectester.closed_loop.simulators -->
Simulator interfaces, whose concrete implementations are imported from their own modules.

| Name and signature | Meaning |
|---|---|
| `Simulator` | [Simulator](#avsectesterclosed_loopsimulatorsbase) |
| `SimulatorRuntime` | [SimulatorRuntime](#avsectesterclosed_loopsimulatorsbase) |
| `SensorView` | [SensorView](#avsectesterclosed_loopsimulatorsbase) |
| `SensorGeometry` | [SensorGeometry](#avsectesterclosed_loopsimulatorsbase) |
| `ClockSnapshot` | [ClockSnapshot](#avsectesterclosed_loopsimulatorsbase) |
| `DecisionInterval` | [DecisionInterval](#avsectesterclosed_loopsimulatorsbase) |
| `DeploymentPlan` | [DeploymentPlan](#avsectesterclosed_loopsimulatorsbase) |
| `Initialization` | [Initialization](#avsectesterclosed_loopsimulatorsbase) |
| `RecordedAcquisition` | [RecordedAcquisition](#avsectesterclosed_loopsimulatorsbase) |
| `FrameDataSequence` | [FrameDataSequence](#avsectesterclosed_loopsimulatorsbase) |
| `UnsupportedStartError` | [UnsupportedStartError](#avsectesterclosed_loopsimulatorsbase) |
<!-- api:end -->

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.base

<!-- api:begin module=avsectester.closed_loop.simulators.base -->
The simulator: a configuration (`Simulator`) and its live worlds (`SimulatorRuntime`).

| Name and signature | Meaning |
|---|---|
| `DecisionInterval(start_us: int, end_us: int, report_times_us: tuple[int, ...], force_gt: bool, coerce_dynamic_state: bool, start_state: WorldSnapshot)` | One native propagation, available to extension hooks until its endpoint is published. |
| `DeploymentPlan(ticks: int = 0)` | Shared tick budget for all treatments, including frame data generation. |
| `ClockSnapshot(t: float, frame: int, scheduled_time_us: int \| None = None)` | Physical simulator time and frame, never a model-visible timestamp. |
| `ClockSnapshot.time_us: int` | Integer event time, retaining the native floating timestamp separately. |
| `SensorGeometry(sensor: str, camera: Camera, cam_from_world: np.ndarray)` | Physical optical-camera geometry at one capture, without image or SDK handles. |
| `SensorView(sensor: str, data: Any, camera: Camera \| None, cam_from_world: np.ndarray \| None, actors: Mapping[str, ActorState], ego: ActorState, time: float, frame: int, sensor_from_world: np.ndarray \| None = None, depth: np.ndarray \| None = None, native: Mapping[str, Any] = dict(), objects: Mapping[str, PlacedObject] = dict(), composition: ObjectComposition \| None = None, object_occlusion: str = "geometry", occlusion_tolerance_m: float = 0.1, object_masks: Mapping[str, np.ndarray] = dict())` | One sensor capture, including inserted world objects. |
| `SensorView.composite_plan(objects: Sequence[PlacedObject]) -> CompositePlan` | Plan composing `objects` into this camera view exactly as simulator captures do. |
| `RecordedAcquisition(observation: Observation, physical_state: WorldSnapshot, sensor_geometry: Mapping[str, SensorGeometry] = dict(), object_visibility: Mapping[str, Mapping[str, ObjectVisibility]] = dict())` | One recorded-history read with its observation and physical evidence. |
| `Initialization(expected: FrameData, resolved_scenario: Mapping[str, Any] = dict(), provenance: Mapping[str, Any] = dict())` | Source replay inputs only. No attack origin, score or placement enters the simulator. |
| `FrameDataSequence(frames: tuple[FrameData, ...], resolved_scenario: Mapping[str, Any], provenance: Mapping[str, Any])` | Detached generated frames and the resolved scenario and provenance that produced them. |
| `FrameDataSequence.at(frame: FrameReference) -> FrameData` | Return frame data at the requested recorded time. |
| `UnsupportedStartError` | Subclass of `ValueError`. A correctly configured simulator cannot start at this particular scenario start. |
| `Simulator()` | A configured simulator: settings and declarations, without world state. |
| `Simulator.dataset_kinds: tuple[str, ...] = ()` | Dataset kinds supported by this simulator. |
| `Simulator.can_render: bool = False` | Whether arbitrary-view rendering is supported. |
| `Simulator.can_replay: bool = False` | Whether recorded-tick replay is supported. |
| `Simulator.can_observe_past: bool = False` | Whether observations before a selected start can be reconstructed. |
| `Simulator.can_start_runs_after_origin: bool = True` | Whether closed-loop runs can start after the scenario origin. Rendering and preparation are unaffected. |
| `Simulator.can_insert_objects: bool = False` | Whether world objects can be inserted into sensor rendering. |
| `Simulator.can_repeat_runs: bool = False` | Whether a treatment may run repeatedly because outcomes at fixed settings can vary. |
| `Simulator.supported_world_settings: frozenset[str] = frozenset()` | World-setting keys accepted by the simulator. |
| `Simulator.simulator_version = "1"` | Version identifier included in simulator compatibility summaries. |
| `Simulator.capture_ticks = 0` | Simulator ticks consumed by a sensor capture. |
| `Simulator.occlusion_tolerance_m: float = 0.1` | Depth tolerance in meters for deciding whether an inserted object is occluded. |
| `Simulator.harmonizer: Harmonizer \| None = None` | Frame harmonizer applied to camera images using visible inserted objects as guidance. |
| `Simulator.create_runtime(seed: int \| None = None) -> SimulatorRuntime` | Abstract. Create a new live world with this configuration. `seed` seeds its random choices. |
| `Simulator.past_steps: int` | Recorded decision steps required before a selected start. |
| `Simulator.observation_lead_steps: int` | Recorded decision steps needed before the earliest observation this simulator renders. |
| `Simulator.decision_time_step: float \| None` | Decision interval in seconds. None leaves the interval unrestricted. |
| `Simulator.timing_capabilities: TimingCapabilities` | Declare native timing limits without opening a world. |
| `Simulator.command_modes: frozenset[str] \| None` | Command representations consumed by this simulator, or None if undeclared. |
| `Simulator.supported_stages: frozenset[str]` | Hook stages supported by the component. |
| `Simulator.message_stages: Mapping[str, MessageStage]` | Declare native message stages by their public topic names. |
| `Simulator.identity: Mapping[str, Any]` | Configuration identity used to check saved-preparation compatibility. |
| `Simulator.validate_world_settings(settings: Mapping[str, Any]) -> None` | Check world-setting names and values without creating a live world. |
| `Simulator.validate_start(start: ScenarioStart \| None) -> None` | Reject a scenario start this simulator cannot reset to, before any world exists. |
| `Simulator.validate_start_timing(start: ScenarioStart \| None, timing: TimingConfiguration) -> None` | Check a recorded start under the selected frame clocks without opening a world. |
| `Simulator.decision_ticks: int` | Number of native ticks in one decision, or one without a native base tick. |
| `Simulator.observation_lead_steps_for(timing: TimingConfiguration) -> int` | Recorded decision steps preceding a capture under the selected frame clocks. |
| `Simulator.validate_timing(timing: TimingConfiguration) -> None` | Reject unsupported clocks or startup motion without opening a simulator world. |
| `Simulator.validate_startup(start: ScenarioStart \| None, duration_us: int) -> None` | Check the closed-loop start and recorded-motion coverage for force_gt_duration_us. |
| `SimulatorRuntime(simulator: Simulator)` | Context manager. One live world of a `Simulator`: world state, clock, actors, sensors and sensor views. |
| `SimulatorRuntime.dataset_kinds: tuple[str, ...]` | Dataset kinds supported by this simulator. |
| `SimulatorRuntime.can_render: bool` | Whether arbitrary-view rendering is supported. |
| `SimulatorRuntime.can_replay: bool` | Whether recorded-tick replay is supported. |
| `SimulatorRuntime.can_observe_past: bool` | Whether observations before a selected start can be reconstructed. |
| `SimulatorRuntime.can_insert_objects: bool` | Whether world objects can be inserted into sensor rendering. |
| `SimulatorRuntime.closed_loop_run: bool` | Whether the current reset is for a closed-loop run, until reset or close. |
| `SimulatorRuntime.supported_world_settings: frozenset[str]` | World-setting keys accepted by the simulator. |
| `SimulatorRuntime.capture_ticks: int` | Simulator ticks consumed by a sensor capture. |
| `SimulatorRuntime.decision_time_step: float \| None` | Decision interval in seconds. None leaves the interval unrestricted. |
| `SimulatorRuntime.command_modes: frozenset[str] \| None` | Control command modes this simulator runtime accepts, or None when undeclared. |
| `SimulatorRuntime.supported_stages: frozenset[str]` | Return the hook stages supported by this simulator runtime or driving system. |
| `SimulatorRuntime.message_stages: Mapping[str, MessageStage]` | Native message stages declared by the configured simulator. |
| `SimulatorRuntime.message_channel: MessageChannel \| None` | Transport for native message stages in this open run, if configured. |
| `SimulatorRuntime.message_snapshot: tuple[int, WorldSnapshot] \| None` | Latest completed native step's clock and detached state for message processing. |
| `SimulatorRuntime.message_sensor_poses: Mapping[str, np.ndarray]` | Fixed ego-relative transforms of the native sensors used by message stages. |
| `SimulatorRuntime.identity: Mapping[str, Any]` | Configuration identity used to check saved-preparation compatibility. |
| `SimulatorRuntime.termination_details: Mapping[str, Any]` | Simulator diagnostics saved with the run's termination event. |
| `SimulatorRuntime.decision_telemetry() -> Mapping[str, Any]` | Native evidence recorded at each decision without issuing a driving command. |
| `SimulatorRuntime.interval_telemetry() -> Mapping[str, Any]` | Native evidence from a completed decision interval, read after endpoint capture. |
| `SimulatorRuntime.validate_start(start: ScenarioStart \| None) -> None` | Check dataset and simulator constraints for a recorded scenario start. |
| `SimulatorRuntime.validate_command(command: Control) -> None` | Reject active command fields that this simulator would silently ignore. |
| `SimulatorRuntime.copy_observation(observation: Observation) -> Observation` | Detach the complete mutable data graph before model-visible processing. |
| `SimulatorRuntime.interpolate_vehicle_state(left: Any, right: Any, fraction: float, time_us: int) -> Any` | Interpolate model-visible actor, rigid-matrix or planar dataclass state. |
| `SimulatorRuntime.close() -> None` | Release the world and native connections. Optional. |
| `SimulatorRuntime.world_key: Hashable` | Identify the mutable world owned by this runtime. |
| `SimulatorRuntime.claim_world(owner: object) -> Iterator[None]` | Context manager. Claim the world for an owner until exit, allowing that owner's nested claims. |
| `SimulatorRuntime.exclusive() -> Iterator[None]` | Context manager. Claim the world and allow only one operation on this runtime at a time. |
| `SimulatorRuntime.clock: ClockSnapshot` | Return the current `ClockSnapshot` containing simulator time and native frame. |
| `SimulatorRuntime.invalidate_state() -> None` | Discard cached physical truth after explicitly changing the live world. |
| `SimulatorRuntime.state() -> WorldSnapshot` | Read detached physical state without a capture, callback or simulator tick. |
| `SimulatorRuntime.timing_capabilities: TimingCapabilities` | Static timing limits declared by this runtime's configured simulator. |
| `SimulatorRuntime.timing: TimingConfiguration` | Timing configuration selected by `configure_timing` for this runtime. |
| `SimulatorRuntime.history_requirement: HistoryRequirement` | Recorded context selected by `configure_timing` for this runtime. |
| `SimulatorRuntime.sensors: frozenset[str]` | All sensor IDs for which this runtime can provide a current SensorView. |
| `SimulatorRuntime.camera_sensors: frozenset[str]` | Explicit camera IDs whose current physical geometry can be recorded. |
| `SimulatorRuntime.sensor_geometry(sensor: str) -> SensorGeometry` | Read geometry of the sensor's latest acquisition, or native geometry before capture. |
| `SimulatorRuntime.sensor_view(sensor: str) -> SensorView` | Return a detached view of the sensor's latest capture without acquiring again. |
| `SimulatorRuntime.canonical_sensor_id(sensor: str) -> str` | Resolve a native sensor name or configured alias to its observation ID. |
| `SimulatorRuntime.frame_range_us(sensor: str, end_time_us: int) -> range` | Read a frame's shutter or native scan interval at its integer end timestamp. |
| `SimulatorRuntime.insert_object(object_id: str, asset: ObjectAsset \| MeshAsset, world_from_object: np.ndarray, *, harmonizer: Harmonizer \| None = None, velocity: Sequence[float] \| np.ndarray = (0., 0., 0.), obstacle: bool = True) -> None` | Register a world object, visible from the next sensor capture. |
| `SimulatorRuntime.move_object(object_id: str, world_from_object: np.ndarray) -> None` | Set an inserted object's end pose once during `simulator.step.pre`. |
| `SimulatorRuntime.remove_object(object_id: str) -> None` | Remove a world object. The previous capture remains unchanged. |
| `SimulatorRuntime.object_visibility(object_id: str) -> Mapping[str, ObjectVisibility]` | Visibility of an object in the latest capture, for every camera whose image contains it. |
| `SimulatorRuntime.control_actor(actor_id: str, control: Control) -> None` | Drive another actor with an actuator command from the next world step. |
| `SimulatorRuntime.set_actor_state(actor_id: str, state: ActorState) -> None` | Move another actor to a canonical world state. It is visible from the next capture. |
| `SimulatorRuntime.reset(start: ScenarioStart \| None = None, initialization: Any = None, *, deployment: DeploymentPlan \| None = None, world: Mapping[str, Any] \| None = None, closed_loop_run: bool = False) -> None` | Initialize the world at `start` or the configured origin and capture the first frame. |
| `SimulatorRuntime.setup_tick() -> None` | Advance one setup tick without requesting a driving decision. |
| `SimulatorRuntime.step(control: Control \| None) -> None` | Advance one decision and capture through the scheduled simulator operations. |
| `SimulatorRuntime.decision_period_us: int` | Declared decision interval in integer microseconds. |
| `SimulatorRuntime.configure_timing(timing: TimingConfiguration, *, history: HistoryRequirement = HistoryRequirement()) -> None` | Set acquisition clocks before resetting a run. Never advance a live world. |
| `SimulatorRuntime.advance_interval(time_us: int, control: Control \| None, *, report_times_us: Sequence[int] = (), force_gt: bool = False, coerce_dynamic_state: bool = False) -> None` | Propagate one complete decision interval, retaining reports for on-demand reads. |
| `SimulatorRuntime.recorded_reference(time_us: int, end_us: int) -> Control` | Recorded reference in the rig frame at its production time, for force-GT control. |
| `SimulatorRuntime.capture_at(time_us: int, sensor_ids: Sequence[str] \| None = None) -> Observation` | Acquire sensors at the current integer time without advancing the world. |
| `SimulatorRuntime.observe() -> Observation` | Return an independent copy of the current capture. Never advance or recapture. |
| `SimulatorRuntime.observe_recorded_at(time_us: int, sensor_ids: Sequence[str] \| None = None) -> RecordedAcquisition` | Read an acquisition before the origin without advancing the live world. |
| `SimulatorRuntime.start_replay(start: ScenarioStart, initialization: Initialization \| None = None, *, world: Mapping[str, Any] \| None = None, deployment: DeploymentPlan \| None = None) -> None` | Reset for reading prescribed motion, without hooks or a driving system. |
| `SimulatorRuntime.advance_replay(count: int) -> None` | Advance prescribed motion and capture each frame, without hooks or a driver. |
| `SimulatorRuntime.generate_frame_data(start: ScenarioStart, frames: Sequence[FrameReference], *, world: Mapping[str, Any] \| None = None, deployment: DeploymentPlan \| None = None) -> FrameDataSequence` | Record actual frame data by replaying `start`'s prescribed motion over `frames`. |
| `SimulatorRuntime.native: Mapping[str, Any]` | Expose native components available to callbacks, keyed by component name. |
| `SimulatorRuntime.bind_hooks(dispatcher: StageEmitter) -> Iterator[None]` | Context manager. Bind one dispatcher for the scope. Reject an already active binding. |
<!-- api:end -->

#### Constraints and errors

`validate_start` raises `TypeError` for a non-`ScenarioStart` and `ValueError` for an
incompatible dataset kind or decision interval. Subclasses should raise `UnsupportedStartError`
when a supported configuration lacks the recorded support for a particular start.

#### Extension contract

Implement `Simulator.create_runtime(seed)` and declare `dataset_kinds`, capabilities,
`supported_stages`, `decision_time_step`, `command_modes`, `supported_world_settings`,
`capture_ticks`, `past_steps`, `identity` and `occlusion_tolerance_m` on the configuration class.
`timing_capabilities` declares native tick size, intermediate acquisitions, motion reports,
camera exposure and recorded ego motion. Intermediate acquisitions require motion reports.
`decision_ticks` gives native ticks per decision, or one without a base tick. Reject unsupported
timing in `validate_timing` before opening a world. Configuration limits are listed in
[Scheduling](configuration.md#scheduling).

Runtime subclasses implement `_initialize_world(start, initialization, environment)`,
`_advance_native(control)`, `_observe()` and `_state()`. Optional native lifecycle methods are
`_sensor_view`, `_sensor_geometry`, `_capture_view_builder`, `_capture_render_request`,
`_observe_sensors`, `_reported_state_at`,
`_activate_reported_state`, `_completed_interval`, `_replay_tick`, `_observe_recorded`,
`_advance_recorded_native`, `_recorded_state`, `_recorded_pose_state`, `_recorded_read_complete`,
`_recorded_sensor_geometry`, `_recorded_sensor_view`, `_capture_frame_data`, `_hold_tick`,
`_replay_position`,
`_check_initialization`, `_before_selected_capture`, `_replayed_scenario`,
`_frame_data_provenance`, `_composite_plan`, `_compose_objects` and `_supports_asset`.
`_supports_asset(asset)` accepts `ObjectAsset` by default. Override it to declare additional
world-asset types supported by the runtime. Unsupported assets raise `TypeError` when inserted.
`_compose_objects(view, objects)` returns the rendered `CompositeResult` and an
`ObjectComposition` when the runtime composites an object or an editable overlay. The
default implementation applies `_composite_plan` to the capture and records its background.
With a frame harmonizer it records the harmonized nominal frame and the editable plan.
The default `_hold_tick` raises `ValueError`, so
a runtime without it cannot hold an origin for deployment ticks. Defining `reset`, `step`,
`advance_interval`, `capture_at`, `sensor_view`, `sensor_geometry`, `start_replay`,
`advance_replay` or `observe_recorded_at` in a subclass raises
`TypeError`.

`_native_clock()` may return a lightweight `ClockSnapshot` without advancing the world. Preserve
native timestamp semantics. Validate native tick alignment before state or capture access.
After a native change to world state, call `invalidate_state()` before exposing the new truth.

`timing` and `history_requirement` are read-only runtime properties set by `configure_timing`.
Read these properties when preparing source history or choosing native sensor ticks.
The protected `_resetting` and `_advancing` flags indicate native reset and propagation phases.
Subclasses may read these flags but must not assign them.

Inside `_advance_native(control)`, `_advance_force_gt_native(control)` and
`_advance_recorded_native()`, `_interval` is the immutable `DecisionInterval` for that operation.
It supplies `start_us`, `end_us`, intermediate `report_times_us`, `force_gt`,
`coerce_dynamic_state` and `start_state`. The start state includes changes from
`simulator.step.pre`. The interval remains available until its endpoint is published.
Do not modify or replace it from a subclass. `_completed_interval(end_state)` receives detached
endpoint truth after propagation. Retain native report states there if later acquisitions need
them. `_reported_state_at(time_us)` must support the endpoint as well as intermediate times.
`_activate_reported_state(time_us, state)` selects that truth without running the controller again.

An external-control runtime declares empty `command_modes` and receives `control=None` in
`_advance_native`. It can supply native decision evidence through `decision_telemetry()`.

Simulators that pre-run a source recording use `initial_history_times` with the configured
sensor clocks, `history_requirement`, decision period and reporting interval to reserve context.
Native-tick simulators use `SensorTiming.resolved_frame_interval_us(decision_period_us)` to
resolve the optional interval. `frame_end_us`, `shutter_range_us`, `latest_frame_index` and
`frame_index_at` use offsets from the run origin, including negative recorded-history offsets.
Use these tools to select the due sensors on each native tick.
Implement `_observe_recorded` for those retained ticks, and avoid sensor work for pose-only reads.

For checkpoints, restore native state and call `_restore_clock(time_us)` before acquiring again.
It resets the current interval, published state and sensor acquisition state to that clock.
`_latest_render_request(sensor)` returns a detached native request for the latest acquisition
without constructing a view. It raises `KeyError` when that sensor has no acquisition.

`interpolate_vehicle_state(left, right, fraction, time_us)` handles actor states, rigid matrices
and planar dataclasses by default. Override it for a simulator's native model-visible state.
The acquisition pipeline calls this operation between localization reports and uses the original
estimate at an exact report timestamp.

`_capture_view_builder(sensor, observation, truth)` freezes acquisition-time inputs and returns
a zero-argument `SensorView` builder. The builder must not read later world state. Its default
implementation calls `_sensor_view(sensor)` immediately and retains that view. Override it to
defer expensive view and depth construction. `_capture_render_request(sensor)` optionally
freezes native render-request metadata separately from the complete view. Lightweight
`_sensor_geometry(sensor)` lets object composition reject off-image objects before building
views or depth. Declare all configured sensors in `sensors` and only cameras with geometry in
`camera_sensors`. A camera without a geometric model may render but cannot supply viewpoints or
object composition.

`force_gt_duration_us` requires `TimingCapabilities.recorded_ego_motion`. Implement
`_advance_force_gt_native(control)` to apply recorded motion and any native dynamics alignment.
Its default delegates to `_advance_recorded_native()`. Trajectory simulators also supply
`recorded_reference(time_us, end_us)` for the delay buffer. `Simulator.validate_startup` checks
coverage before reset. Override `_recorded_end_time_us(start)` when the source is not
`ScenarioStart.recorded_ego` on the dataset grid. Timing restrictions are listed in
[Scheduling](configuration.md#scheduling).

Declare simulator-owned recorded history in `past_steps`. Override
`observation_lead_steps_for(timing)` when capture needs source data before an observation, such as
a LiDAR scan start. Its default uses `observation_lead_steps`. Selection and start validation
reserve this lead before sensor access.

Past-capable runtimes implement `_observe_recorded(time_us, sensors)`, where `time_us` is an
integer offset from the run origin. Only the selected sensors may be read or rendered. With
`sensors=()`, the base calls `_recorded_pose_state(time_us)` without sensor work.
`_recorded_state` supplies physical truth. `_recorded_sensor_geometry` and `_recorded_sensor_view`
supply camera evidence for start-object composition. Return independent values and preserve the
live world and clock. The public `observe_recorded_at` returns one `RecordedAcquisition` with
`observation`, `physical_state`, `sensor_geometry` and `object_visibility`. Geometry covers
selected due cameras. Pose-only reads have empty geometry and visibility.
`_recorded_read_complete` can release acquisition-only resources after that read. Recorded-input
requirements are defined in [Driving systems](../guides/driving-systems.md#recorded-input-history).

`frame_range_us(sensor, end_time_us)` returns the actual shutter or scan interval. Override it
for native scan windows that differ from a camera shutter. The runner uses the same interval
for delivered acquisitions and capture records.

The default `SimulatorRuntime.world_key` is `("simulator", id(self))`. For optical camera views,
`sensor_from_world = BODY_FROM_OPTICAL @ cam_from_world`. `setup_tick` raises `RuntimeError`
outside `simulator.setup` or after the deployment tick budget is exhausted.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.ego_dynamics

<!-- api:begin module=avsectester.closed_loop.simulators.ego_dynamics -->
In-process ego motion from actuator or rig-frame trajectory commands.

| Name and signature | Meaning |
|---|---|
| `PlanarEgoState(x: float = 0.0, y: float = 0.0, yaw: float = 0.0, speed: float = 0.0, t: float = 0.0, lateral_speed: float = 0.0, yaw_rate: float = 0.0, acceleration: float = 0.0)` | Planar physical ego state in meters, radians and seconds. |
| `EgoMotion(states: tuple[PlanarEgoState, ...])` | A completed motion interval with detached states at controller reporting times. |
| `EgoMotion.at(time_us: int) -> PlanarEgoState` | Read a state at an integer time within this interval, as an independent copy. |
| `EgoDynamics` | A custom ego-motion implementation, with an optional `command_modes` declaration. |
| `EgoDynamics.reset(state: PlanarEgoState) -> None` | Optionally initialize integrator state at the recorded start. |
| `EgoDynamics.step(pose: PlanarEgoState, control: Control, dt: float) -> PlanarEgoState` | Advance the physical ego state by `dt` seconds using the final command. |
| `KinematicBicycle(wheelbase: float = 2.8, max_accel: float = 3.0, max_brake: float = 8.0, max_steer: float = 0.6)` | Integrate actuator commands with a deterministic kinematic bicycle model. |
| `KinematicBicycle.command_modes: ClassVar[frozenset[str]] = frozenset({"actuator"})` | Control command modes this ego-motion model accepts. |
| `KinematicBicycle.reset(state: PlanarEgoState) -> None` | No warmup is needed: this integrator carries all state in its argument. |
| `KinematicBicycle.step(pose: PlanarEgoState, control: Control, dt: float) -> PlanarEgoState` | Integrate actuator commands for one time interval using bicycle dynamics. |
| `TrajectoryFollower(decel: float = 4.0)` | Realize a rig-frame planned trajectory by direct position interpolation. |
| `TrajectoryFollower.command_modes: ClassVar[frozenset[str]] = frozenset({"trajectory"})` | Control command modes this ego-motion model accepts. |
| `TrajectoryFollower.reset(state: PlanarEgoState) -> None` | Start the physical pose history used to anchor delayed trajectory references. |
| `TrajectoryFollower.advance(pose: PlanarEgoState, control: Control, duration_us: int, report_times_us: Sequence[int] = ()) -> EgoMotion` | Report one interval and retain physical poses for subsequent delayed references. |
| `TrajectoryFollower.step(pose: PlanarEgoState, control: Control, dt: float) -> PlanarEgoState` | Track the requested trajectory for one time interval. |
| `AlpaSimController(mpc_implementation: str = "linear", n_horizon: int = 20, dt_mpc: float = .1, gains: Mapping[str, float \| int] \| None = None)` | AlpaSim's in-process controller and dynamic bicycle model. |
| `AlpaSimController.command_modes: ClassVar[frozenset[str]] = frozenset({"trajectory"})` | Control command modes this ego-motion model accepts. |
| `AlpaSimController.EPOCH_US: ClassVar[int] = 10_000_000` | Timestamp offset in microseconds used by the trajectory interface. |
| `AlpaSimController.reset(state: PlanarEgoState) -> None` | Create a fresh controller at the supplied recorded physical state. |
| `AlpaSimController.coerce_dynamic_state(state: PlanarEgoState) -> None` | Force the next native request's dynamics without discarding trajectory history. |
| `AlpaSimController.step(pose: PlanarEgoState, control: Control, dt: float) -> PlanarEgoState` | Track the original rig-frame plan using the native controller's physical history. |
| `AlpaSimController.advance(pose: PlanarEgoState, control: Control, duration_us: int, report_times_us: Sequence[int] = ()) -> EgoMotion` | Run one controller interval and report poses without adding MPC solve times. |
<!-- api:end -->

#### Constraints and errors

`AlpaSimController` raises `ValueError` for a nonpositive `n_horizon` or `dt_mpc` or an empty
`mpc_implementation`, and `TypeError` for non-mapping `gains`. Unknown gain names raise
`TypeError` at reset. Stepping before reset raises `RuntimeError`. A step raises `ValueError`
when the state time differs from the latest propagated time, the trajectory is empty, its
timestamps do not strictly increase, or `dt` advances less than one microsecond.
Trajectories retain their generation-time rig frame and earlier
waypoint timestamps. The native controller anchors that reference through its physical pose
history. The adapter does not clip or spatially re-anchor it.

`PlanarEgoState.x`, `y` and `yaw` locate the ego origin in world coordinates. `speed` and
`lateral_speed` are ego-axis velocities, `yaw_rate` is radians per second and `acceleration` is
longitudinal meters per second squared.

#### Extension contract

Custom dynamics implement `step(pose, control, dt)` and may declare `command_modes` and
`reset(state)`. Without native reports, each intermediate state evaluates the pure `step` from
the interval start. Optional `advance(pose, control, duration_us, report_times_us)` returns
`EgoMotion` for one complete decision interval.

Optional `coerce_dynamic_state(state)` aligns internal dynamics with the supplied physical state
without clearing reference history.
Simulators call it before each force-GT interval and at the handoff to driver control.
It is not required by `EgoDynamics`.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.ground_contact

<!-- api:begin module=avsectester.closed_loop.simulators.ground_contact -->
AlpaSim-style ego ground contact using CPU mesh-ray intersections.

| Name and signature | Meaning |
|---|---|
| `constrain_to_ground(raycaster: MeshRaycaster, world_from_box: np.ndarray, extent: tuple[float, float, float]) -> tuple[np.ndarray, str]` | Fit a vehicle's bottom to nearby ground, preserving its predicted center's XY. |
<!-- api:end -->

#### Constraints and errors

Invalid `world_from_box` or `extent` values raise `ValueError`: require a finite rigid transform
and three positive finite box dimensions. A 4×4 bottom grid is queried vertically within 100
meters. At least six intersections are required. Corrections greater than 1.5 meters or 10
degrees are rejected. Status is `successful_update`, `insufficient_intersections`,
`high_translation` or `high_rotation`. Rejected updates retain the input pose.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented

<!-- api:begin module=avsectester.closed_loop.simulators.implemented -->
Simulators provided with the framework, each imported from its own module.

No exports. Import from submodules.
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla -->
CARLA simulator configuration and live-world runtime.

| Name and signature | Meaning |
|---|---|
| `CarlaSimulator` | [CarlaSimulator](#avsectesterclosed_loopsimulatorsimplementedcarlasimulator) |
| `CarlaSimulatorRuntime` | [CarlaSimulatorRuntime](#avsectesterclosed_loopsimulatorsimplementedcarlasimulator) |
| `ExternalDrivingContext` | [ExternalDrivingContext](#avsectesterclosed_loopsimulatorsimplementedcarlaexternal_driving_system) |
| `ExternalDrivingSession` | [ExternalDrivingSession](#avsectesterclosed_loopsimulatorsimplementedcarlaexternal_driving_system) |
| `ExternalDrivingSystem` | [ExternalDrivingSystem](#avsectesterclosed_loopsimulatorsimplementedcarlaexternal_driving_system) |
<!-- api:end -->

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented.carla.autoware

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.autoware -->
Autoware lifecycle hosting for native CARLA ROS 2.

| Name and signature | Meaning |
|---|---|
| `AutowareDrivingSystem` | [AutowareDrivingSystem](#avsectesterclosed_loopsimulatorsimplementedcarlaautowaredriving_system) |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla.autoware.container.apply_interception

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.autoware.container.apply_interception -->
Select the predictor and redirect Autoware outputs in the writable layer of a run container.

| Name and signature | Meaning |
|---|---|
| `apply_rewrites(specification: Path, root: Path) -> None` | Require each producer definition exactly once before writing any launch file. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla.autoware.container.apply_parameters

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.autoware.container.apply_parameters -->
Set ROS parameters in the writable layer of a run container before Autoware starts.

| Name and signature | Meaning |
|---|---|
| `apply_parameters(specification: Path, root: Path) -> None` | Replace existing parameter values. Unknown files and parameters raise `ValueError`. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla.autoware.driving_system

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.autoware.driving_system -->
Own an Autoware process group and run ADAPI readiness checks for each CARLA run.

| Name and signature | Meaning |
|---|---|
| `AutowareDrivingSystem(*, gpu: int, ros_domain_id: int, autoware_data_directory: str \| Path, assets_directory: str \| Path, dds_directory: str \| Path, work_directory: str \| Path, image: str = DEFAULT_AUTOWARE_IMAGE, launch_arguments: Mapping[str, str \| int \| float \| bool] \| None = None, startup_timeout_s: float = 300.0, engage_timeout_s: float = 10.0, localization_tolerance_m: float = 0.5, localization_tolerance_deg: float = 5.0, distortion_check_s: float = 12.0, modified_topics: Sequence[str] = (), observed_topics: Sequence[str] = (), parameters: Mapping[str, Mapping[str, Any]] \| None = None, prediction_model: str = "map_based", gnss_position_std_m: float \| None = None)` | Host a local Autoware image as a separate container for each CARLA run. |
| `AutowareDrivingSystem.carla_publishes_tf: bool` | Disable CARLA's transforms as in the official `autoware_demo.py`. |
| `AutowareDrivingSystem.identity: dict[str, Any]` | Return result-affecting Autoware settings for preparation compatibility. |
| `AutowareDrivingSystem.interception: InterceptionDeclaration \| None` | Return the selected ROS topic stages and their routing requirements. |
| `AutowareDrivingSystem.start(context: ExternalDrivingContext) -> ExternalDrivingSession` | Start one Autoware session asynchronously and return its readiness interface. |
| `DEFAULT_AUTOWARE_IMAGE = "ghcr.io/autowarefoundation/autoware@sha256:1db2988caa5dc5bae41548a8d556d0b57f55eb4dd63685426d94fd9c7a786034"` | Pinned default image for hosted Autoware. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla.conversions

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.conversions -->
Convert native CARLA actors, signal states and rotations to canonical world records.

| Name and signature | Meaning |
|---|---|
| `carla_transform(world_from_x: ArrayLike) -> Any` | Convert a right-handed framework pose to a native CARLA transform. |
| `rotation_to_carla(rotation: ArrayLike) -> tuple[float, float, float]` | Return native CARLA (pitch, yaw, roll) degrees from a native rotation matrix. |
<!-- api:end -->

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented.carla.ego_vehicle

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.ego_vehicle -->
Spawn and control a CARLA vehicle through a rear-axle rig reference.

| Name and signature | Meaning |
|---|---|
| `CarlaEgoState(world_from_rig: np.ndarray, velocity: np.ndarray, yaw_rate: float, acceleration: np.ndarray)` | Rear-axle pose, velocity in m/s, yaw rate in rad/s and acceleration in m/s². |
| `CarlaEgoVehicle(session: CarlaWorldSession, actor: Any, geometry: BlueprintGeometry)` | Control a native vehicle relative to its rear axle in right-handed CARLA coordinates. |
| `CarlaEgoVehicle.spawn_lift_m: float` | Vertical lift applied to the requested pose while finding a free spawn. |
| `CarlaEgoVehicle.physics_enabled: bool` | Whether the vehicle is configured for native physics at its next tick. |
| `CarlaEgoVehicle.spawn(session: CarlaWorldSession, geometry: BlueprintGeometry, world_from_rig: ArrayLike) -> CarlaEgoVehicle` | Try a rear-axle pose, then raise it in 0.05 m increments up to 1 m on collision. |
| `CarlaEgoVehicle.hold() -> None` | Queue full service brake and hand brake for settling. |
| `CarlaEgoVehicle.release() -> None` | Queue release of the service and hand brakes. |
| `CarlaEgoVehicle.set_kinematic(world_from_rig: ArrayLike) -> None` | Queue a kinematic rig pose, switching off native physics when needed. |
| `CarlaEgoVehicle.enable_physics(velocity: ArrayLike) -> None` | Queue native physics and a target velocity in right-handed CARLA world axes. |
| `CarlaEgoVehicle.apply_control(throttle: float, brake: float, steer: float) -> None` | Queue actuator commands with positive steering turning right. |
| `CarlaEgoVehicle.box_transform(world_from_rig: ArrayLike) -> np.ndarray` | Return the world transform of the body box center for a rear-axle pose. |
| `CarlaEgoVehicle.read() -> CarlaEgoState` | Read the rig pose and native velocity and acceleration after a world tick. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla.external_driving_system

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.external_driving_system -->
Lifecycle of a driving system hosted beside a CARLA world.

| Name and signature | Meaning |
|---|---|
| `ExternalDrivingContext(host: str, port: int, map_name: str, ego_goal: Mapping[str, float], tick_hz: float)` | Running server, canonical-world goal and native tick rate for one session. |
| `ExternalDrivingSession` | One hosted driving system's live session. |
| `ExternalDrivingSession.interception_channel: MessageChannel \| None` | Return the message channel when this session intercepts topics. |
| `ExternalDrivingSession.poll(ego_pose: np.ndarray, sim_time: float) -> bool` | Advance readiness without blocking. Raise if startup fails or times out. |
| `ExternalDrivingSession.engage() -> None` | Request control at the first capture without blocking. |
| `ExternalDrivingSession.check() -> None` | Raise if engagement or the running system fails. |
| `ExternalDrivingSession.telemetry() -> Mapping[str, Any]` | Return the latest driver state for a decision record. |
| `ExternalDrivingSession.report() -> Mapping[str, Any]` | Return detached session evidence, available after stop. |
| `ExternalDrivingSession.stop() -> None` | Release all session resources. Repeated calls are safe. |
| `ExternalDrivingSystem` | Reusable configuration for a hosted native ROS 2 driver. |
| `ExternalDrivingSystem.carla_publishes_tf: bool` | Whether CARLA publishes ROS transform frames for this driving system. |
| `ExternalDrivingSystem.identity: Mapping[str, Any]` | Settings that affect the prepared reference and run results. |
| `ExternalDrivingSystem.interception: InterceptionDeclaration \| None` | Modified outputs, read-only observations and any pose projection for the relay. |
| `ExternalDrivingSystem.start(context: ExternalDrivingContext) -> ExternalDrivingSession` | Create a new session and begin startup without blocking CARLA ticks. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla.sensors

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.sensors -->
CARLA sensor alignment, pinhole registration, depth decoding and owned SDK captures.

| Name and signature | Meaning |
|---|---|
| `SensorCapture(native_type: str, raw_bytes: bytes, frame: int, timestamp: float, metadata: dict[str, Any] = dict())` | Owned bytes from a CARLA sensor capture. It contains no simulator handle. |
| `SensorCapture.raw_data: memoryview` | Native sensor payload before conversion to framework records. |
| `SensorAlignmentError` | Subclass of `RuntimeError`. A configured sensor has no capture for the current world frame. |
| `decode_carla_depth(image)` | Decode CARLA's 24-bit depth image to forward camera depth in meters. |
| `rgb_payload(sensor, payload)` | Return `payload` with RGB pixels. |
<!-- api:end -->

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented.carla.simulator

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.simulator -->
Configured CARLA simulations and their live native-world runtimes.

| Name and signature | Meaning |
|---|---|
| `CarlaSimulator(client: dict, settle_iters: int = 100, *, simulator_version="1.0", depth_camera: str \| None = None, occlusion_tolerance_m: float = 0.1, decision_period_us: int \| None = None, camera_warmup_s: float = 4.0, ground_settle_s: float = 2.0, ego_control: str = "framework", realtime_factor: float \| None = None, external_startup_s: float = 0.0, external_driving_system: ExternalDrivingSystem \| None = None, route_generator: str = "none", harmonizer: Harmonizer \| None = None)` | Subclass of `Simulator`. CARLA runtime settings, with scene content supplied by a dataset recipe. |
| `CarlaSimulator.dataset_kinds = ("CarlaDataset",)` | Dataset kinds supported by this simulator. |
| `CarlaSimulator.capture_ticks = 1` | Simulator ticks consumed by a sensor capture. |
| `CarlaSimulator.can_render = True` | Whether arbitrary-view rendering is supported. |
| `CarlaSimulator.can_replay = True` | Whether recorded-tick replay is supported. |
| `CarlaSimulator.can_insert_objects = True` | Whether world objects can be inserted into sensor rendering. |
| `CarlaSimulator.can_observe_past = True` | Whether observations before a selected start can be reconstructed. |
| `CarlaSimulator.can_repeat_runs = True` | Whether a treatment may run repeatedly because outcomes at fixed settings can vary. |
| `CarlaSimulator.supported_world_settings = CARLA_WORLD_SETTINGS` | World-setting keys accepted by the simulator. |
| `CarlaSimulator.validate_world_settings(world: Mapping[str, Any]) -> None` | Validate keys, native enum names, types and ranges without connecting to CARLA. |
| `CarlaSimulator.create_runtime(seed: int \| None = None) -> CarlaSimulatorRuntime` | A new live world. An explicit run seed overrides the configured client seed. |
| `CarlaSimulator.validate_timing(timing: TimingConfiguration) -> None` | Validate native tick alignment and exclusive external ego ownership. |
| `CarlaSimulator.can_start_runs_after_origin: bool` | Allow a closed-loop start after the scene origin only under framework control. |
| `CarlaSimulator.message_stages: Mapping[str, MessageStage]` | Configured message stages, keyed by their original ROS topic name. |
| `CarlaSimulatorRuntime(simulator: CarlaSimulator, seed: int \| None = None)` | Subclass of `SimulatorRuntime`. One live CARLA world of a `CarlaSimulator`. |
| `CarlaSimulatorRuntime.can_insert_objects: bool` | Allow framework-composited objects outside native external-control runs. |
| `CarlaSimulatorRuntime.termination_details: Mapping[str, Any]` | Record scripted maneuvers, tick pacing and hosted driving-system evidence. |
| `CarlaSimulatorRuntime.native: dict[str, Any]` | Borrow native resources, invalidating cached truth before possible edits. |
| `CarlaSimulatorRuntime.interval_telemetry() -> Mapping[str, Any]` | Return wall-clock pacing samples in native tick order for the completed interval. |
| `CarlaSimulatorRuntime.copy_observation(observation: Observation) -> Observation` | Detach mutable payloads, calibration and reference graphs in one copy operation. |
| `CarlaSimulatorRuntime.interpolate_vehicle_state(left: Any, right: Any, fraction: float, time_us: int) -> Any` | Interpolate native avstack physical vectors and attitude. |
| `CarlaSimulatorRuntime.canonical_sensor_id(sensor: str) -> str` | Resolve an ego sensor's logical name or source ID to its observation ID. |
<!-- api:end -->

#### Constraints and errors

With a configured depth camera, reset raises `ValueError` unless the paired RGB camera has zero
lens-distortion attributes.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented.carla.trajectory_tracking

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.trajectory_tracking -->
Pure-pursuit steering and longitudinal speed control for CARLA.

| Name and signature | Meaning |
|---|---|
| `TrajectoryTracker(lookahead_m: float = 3.0, speed_kp: float = 0.35, speed_ki: float = 0.04, speed_kd: float = 0.02, speed_integral_limit: float = 5.0, stop_target_speed_mps: float = 0.25, hold_speed_mps: float = 0.15, minimum_stop_brake: float = 0.25, hold_brake: float = 1.0, steering_gain: float = 1.0, max_steer_rate_per_s: float = 1.0)` | Track a right-handed trajectory with pure pursuit and speed PID. |
| `TrajectoryTracker.identity: dict[str, float]` | Return the tuning without controller history. |
| `TrajectoryTracker.reset() -> None` | Clear steering-rate and longitudinal PID history. |
| `TrajectoryTracker.command(path: np.ndarray, waypoint_times_us: np.ndarray, position: np.ndarray, yaw_rad: float, speed_mps: float, time_us: int, dt: float = 0.1, *, wheelbase_m: float, max_wheel_angle_deg: float) -> Control` | Return a CARLA command for one tick using the measured vehicle geometry. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla.vehicles

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.vehicles -->
Measure native CARLA blueprints and match their dimensions to recorded actors.

| Name and signature | Meaning |
|---|---|
| `BlueprintGeometry(id: str, dimensions: tuple[float, float, float], box_location: tuple[float, float, float], rear_axle_x: float \| None = None, wheelbase: float \| None = None, max_steer_angle: float \| None = None)` | Full box sizes and right-handed box center in meters, with optional wheel geometry. |
| `BlueprintGeometry.box_transform(world_from_actor: ArrayLike) -> np.ndarray` | Return the world transform of the box center for an actor at the given pose. |
| `best_fit_blueprint(geometries: Sequence[BlueprintGeometry], dimensions: ArrayLike) -> BlueprintGeometry` | Choose the smallest squared error in half-dimensions, in input order on ties. |
| `probe_blueprints(session: CarlaWorldSession, pattern: str) -> tuple[BlueprintGeometry, ...]` | Measure spawnable blueprints, caching by server version and pattern. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla.world

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla.world -->
Configure native CARLA worlds and batch commands at tick boundaries.

| Name and signature | Meaning |
|---|---|
| `CarlaWorldSession(client: Any, settings: Mapping[str, Any])` | Own a native CARLA world attachment and the actors created through it. |
| `CarlaWorldSession.connect(settings: Mapping[str, Any], timeout_s: float) -> CarlaWorldSession` | Connect with validated runtime settings and apply the native RPC timeout. |
| `CarlaWorldSession.load_opendrive_world(xodr: str) -> Any` | Activate an OpenDRIVE world built with the standard reconstructed-scene parameters. |
| `CarlaWorldSession.level_top_z() -> float` | Return the highest level bounding-box top in meters, or zero for an empty level. |
| `CarlaWorldSession.configure(*, publish_tf: bool \| None = None, deterministic_collisions: bool \| None = None) -> dict[str, Any]` | Apply synchronous physics settings and return the verified native values. |
| `CarlaWorldSession.queue(command: Any) -> None` | Queue a native command to run before the next tick. |
| `CarlaWorldSession.tick() -> int` | Flush queued commands and advance the world by one native tick. |
| `CarlaWorldSession.blueprint(identity: str) -> Any` | Find the native blueprint with the given identifier in the active world. |
| `CarlaWorldSession.spawn(blueprint: Any, transform: Any) -> Any \| None` | Try to spawn and register an actor, returning None if the native spawn fails. |
| `CarlaWorldSession.place(actor: Any, world_from_actor: ArrayLike) -> None` | Queue a pose in the right-handed CARLA world coordinates. |
| `CarlaWorldSession.place_kinematic(actor: Any, world_from_actor: ArrayLike) -> None` | Queue physics disabling and pose placement for a kinematic actor. |
| `CarlaWorldSession.destroy(actor: Any) -> None` | Queue destruction of an owned actor at the next command boundary. |
| `CarlaWorldSession.close() -> None` | Discard pending motion, destroy owned actors, and restore asynchronous ticking. |
| `NativeCommands()` | Queue native commands and apply a batch without advancing the world. |
| `NativeCommands.queue(command: Any) -> None` | Append a command in native execution order. |
| `NativeCommands.flush(client: Any) -> None` | Apply and consume pending commands, reporting all native response errors together. |
| `NativeCommands.clear() -> None` | Discard pending commands without applying them. |
| `carla_world_key(host: str, port: int) -> tuple[str, str, int]` | Return the resource key for a native CARLA endpoint, normalizing loopback addresses. |
| `configure_world_settings(world: Any, client: Mapping[str, Any], *, publish_tf: bool \| None = None, deterministic_collisions: bool \| None = None) -> dict[str, Any]` | Check the active physics settings and apply and verify explicit TF or collision options. |
| `ticks_for_duration(seconds: float, rate: float, name: str) -> int` | Require the named duration to be a nonnegative whole number of base ticks. |
| `validated_client_settings(client: dict, allowed: Collection[str] = CARLA_CLIENT_RUNTIME_SETTINGS) -> tuple[dict, int]` | Copy and validate CARLA runtime settings, returning the base tick in microseconds. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla_nurec

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla_nurec -->
CARLA physics with NuRec scenes and NRE sensors.

| Name and signature | Meaning |
|---|---|
| `CarlaNuRecSimulator` | [CarlaNuRecSimulator](#avsectesterclosed_loopsimulatorsimplementedcarla_nurecsimulator) |
| `CarlaNuRecSimulatorRuntime` | [CarlaNuRecSimulatorRuntime](#avsectesterclosed_loopsimulatorsimplementedcarla_nurecsimulator) |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla_nurec.alignment

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla_nurec.alignment -->
Align a reconstructed NuRec scene with the right-handed CARLA world.

| Name and signature | Meaning |
|---|---|
| `SceneAlignment(scene_to_carla_world: np.ndarray)` | Convert between NuRec scene coordinates and right-handed CARLA world coordinates. |
| `SceneAlignment.from_scene(xodr_origin: tuple[float, float, float], ecef_from_scene: ArrayLike) -> SceneAlignment` | Build the alignment from an OpenDRIVE origin and a scene-to-ECEF transform. |
| `SceneAlignment.to_carla(scene_from_pose: ArrayLike) -> np.ndarray` | Transform a scene-world pose into the right-handed CARLA world. |
| `SceneAlignment.from_carla(carla_world_from_pose: ArrayLike) -> np.ndarray` | Transform a right-handed CARLA world pose into the scene world. |
| `SceneAlignment.vector_to_carla(scene_vectors: ArrayLike) -> np.ndarray` | Rotate scene-world vectors into the right-handed CARLA world without translating. |
| `SceneAlignment.vector_from_carla(carla_world_vectors: ArrayLike) -> np.ndarray` | Rotate right-handed CARLA world vectors into the scene world without translating. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla_nurec.proxies

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla_nurec.proxies -->
Represent recorded NuRec road users with collision-enabled CARLA actors.

| Name and signature | Meaning |
|---|---|
| `RecordedTrackProxies(session: CarlaWorldSession, alignment: SceneAlignment, vehicle_geometries: Sequence[BlueprintGeometry], walker_geometries: Sequence[BlueprintGeometry])` | Maintain kinematic CARLA obstacles for recorded vehicle, rider and person tracks. |
| `RecordedTrackProxies.missing: frozenset[str]` | Recorded tracks for which a proxy could not be created during this session. |
| `RecordedTrackProxies.count: int` | Number of live proxies. |
| `RecordedTrackProxies.sync(actors: Mapping[str, ActorState]) -> None` | Queue moves, remove disappeared tracks and spawn newly visible proxies. |
| `RecordedTrackProxies.touching(world_from_box: ArrayLike, extent: ArrayLike) -> list[str]` | Return sorted track IDs whose proxy box overlaps or touches the given box from above. |
| `RecordedTrackProxies.destroy_all() -> None` | Queue destruction of every live proxy. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.carla_nurec.simulator

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.carla_nurec.simulator -->
CARLA ego dynamics and recorded obstacles in a NuRec reconstruction.

| Name and signature | Meaning |
|---|---|
| `CarlaNuRecSimulator(renderer: Any, *, client: Mapping[str, Any], time_step: float \| None = None, camera_aliases: Mapping[str, str] \| None = None, depth: str = "mesh", route_generator: str = "map", object_occlusion: str = "rendered_probes", object_insertion: str = "composite", occlusion_tolerance_m: float = 0.15, min_track_duration_s: float = 3.0, ego_blueprint: str \| None = None, settle_s: float = 1.0, tracker: TrajectoryTracker \| None = None, timeout_s: float = 60.0, harmonizer: Harmonizer \| None = None)` | Subclass of `NuRecSceneSimulator`. Use CARLA vehicle physics with NRE rendering and recorded traffic as solid obstacles. |
| `CarlaNuRecSimulator.command_modes: frozenset[str]` | Accept CARLA actuator commands and rig-frame trajectories. |
| `CarlaNuRecSimulator.timing_capabilities: TimingCapabilities` | Align NuRec timing to the CARLA physics tick. |
| `CarlaNuRecSimulator.validate_start(start: ScenarioStart \| None) -> None` | Require recorded ego dimensions and an aligned, loadable OpenDRIVE map. |
| `CarlaNuRecSimulator.identity: dict[str, Any]` | Record the scene, world settings and controller configuration for preparation. |
| `CarlaNuRecSimulator.create_runtime(seed: int \| None = None) -> CarlaNuRecSimulatorRuntime` | Create a detached NRE renderer and CARLA runtime for one experiment run. |
| `CarlaNuRecSimulatorRuntime(simulator: CarlaNuRecSimulator, seed: int \| None = None)` | Subclass of `NuRecSceneRuntime`. Render NuRec at physical CARLA poses and use recordings before the run origin. |
| `CarlaNuRecSimulatorRuntime.world_key: tuple[str, str, int]` | Identify the native world so concurrent CARLA runtimes cannot change it. |
| `CarlaNuRecSimulatorRuntime.termination_details: dict[str, Any]` | List any recorded tracks that could not be represented by a CARLA proxy. |
| `CarlaNuRecSimulatorRuntime.interval_telemetry() -> dict[str, Any]` | List recorded tracks whose CARLA body box touched the ego body box in the interval. |
| `CarlaNuRecSimulatorRuntime.close() -> None` | Destroy owned CARLA actors, restore asynchronous operation and close NRE. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.nurec

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.nurec -->
NuRec simulator configuration, live runtime and RPC renderer.

| Name and signature | Meaning |
|---|---|
| `AlpaSimTraffic` | [AlpaSimTraffic](#avsectesterclosed_loopsimulatorsimplementednurectraffic) |
| `TrafficSession` | [TrafficSession](#avsectesterclosed_loopsimulatorsimplementednurectraffic) |
| `TrafficTrack` | [TrafficTrack](#avsectesterclosed_loopsimulatorsimplementednurectraffic) |
| `NuRecSimulator` | [NuRecSimulator](#avsectesterclosed_loopsimulatorsimplementednurecsimulator) |
| `NuRecSimulatorRuntime` | [NuRecSimulatorRuntime](#avsectesterclosed_loopsimulatorsimplementednurecsimulator) |
| `NuRecRenderer` | [NuRecRenderer](#avsectesterclosed_loopsimulatorsimplementednurecrenderer) |
<!-- api:end -->

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented.nurec.renderer

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.nurec.renderer -->
NuRec camera and LiDAR rendering at the native RPC boundary.

| Name and signature | Meaning |
|---|---|
| `Renderer()` | Renders sensor observations from the reconstructed scene at a given ego pose. |
| `Renderer.cameras: ClassVar[list[str]] = ["camera_front"]` | Camera names rendered by this renderer. |
| `Renderer.lidar: ClassVar[str \| None] = None` | LiDAR sensor name rendered by this renderer, or None without LiDAR. |
| `Renderer.calibration: dict[str, CameraCalibration \| LidarCalibration]` | Sensor calibrations supplied by a loaded renderer, empty by default. |
| `Renderer.copy() -> Renderer` | A renderer with this configuration and no connection, loaded scene or run origin. |
| `Renderer.reset_origin(start=None)` | Set the run origin from the dataset start. Configured renderers have no origin. |
| `Renderer.origin_transform: np.ndarray \| None` | World transform locating the loaded scene origin. |
| `Renderer.origin_timestamp_us: int \| None` | Recorded timestamp in microseconds at the scene origin. |
| `Renderer.origin_bounds: tuple[float, float] \| None` | First and terminal recorded timestamps, in seconds, of the loaded scene. |
| `Renderer.load_scene(scene: Any) -> None` | Load a reconstruction once. Renderers without a service may leave this empty. |
| `Renderer.render(world_from_rig: np.ndarray, timestamp_us: int, camera: str, dynamic_objects=(), *, frame_start_us: int \| None = None, world_from_rig_start: np.ndarray \| None = None, dynamic_objects_start=None) -> Any` | Abstract. Render a frame ending at `timestamp_us`, with optional exposure-start poses. |
| `Renderer.render_lidar(world_from_rig_start: np.ndarray, world_from_rig_end: np.ndarray, start_us: int, end_us: int, dynamic_objects_start: Sequence[tuple[str, np.ndarray]] = (), dynamic_objects_end: Sequence[tuple[str, np.ndarray]] = ()) -> PointCloud` | Render one scan of `lidar` in the sensor frame at its ending pose and timestamp. |
| `Renderer.render_scene_visibility(world_from_rig: np.ndarray, timestamp_us: int, camera: str, objects: Sequence[PlacedObject], dynamic_objects=(), *, occlusion_tolerance_m: float = 0., frame_start_us: int \| None = None, world_from_rig_start=None, dynamic_objects_start=None) -> np.ndarray` | Pixels where the reconstructed scene does not hide `objects` in this capture. |
| `Renderer.scene_object_tracks(objects: Sequence[PlacedObject]) -> tuple[tuple[str, np.ndarray], ...]` | Register scene-rendered assets and return their track IDs and world poses. |
| `Renderer.render_object_coverage(world_from_rig: np.ndarray, timestamp_us: int, camera: str, placed: PlacedObject, dynamic_objects=(), *, frame_start_us: int \| None = None, world_from_rig_start=None, dynamic_objects_start=None, placed_start: PlacedObject \| None = None) -> np.ndarray` | Visible coverage of one object, optionally at a different exposure-start placement. |
| `Renderer.camera_model(camera: str \| None = None) -> Camera \| None` | Optical camera model, or None when this renderer supplies no geometry. |
| `Renderer.cam_from_world(world_from_rig: np.ndarray, camera: str \| None = None) -> np.ndarray` | World-to-optical-camera transform for the rendered pose. |
| `Renderer.close() -> None` | Release renderer resources. The default implementation has no effect. |
| `NuRecRenderer(endpoint: str = "127.0.0.1:50051", scene_id: str \| None = None, cameras: list[str] = ["camera_front_wide_120fov"], lidar: str \| None = None, image_quality: float = 95.0, asset_directory: str \| Path \| None = None, server_asset_directory: str \| None = None, track_padding_m: tuple[float, float, float] = (1.0, 1.0, 0.25))` | Subclass of `Renderer`. NuRec client for one stateless `SensorsimService` render call per acquisition. |
| `NuRecRenderer.copy() -> NuRecRenderer` | The same configuration without a connection, loaded scene or run origin. |
| `NuRecRenderer.served_scenes(timeout_s: float = 2.0) -> tuple[str, ...] \| None` | Query supported scene IDs without changing this renderer's loaded scene. |
| `NuRecRenderer.load_scene(scene: Any) -> None` | Load sensor calibration and connect to a reconstructed scene. |
| `NuRecRenderer.calibration: dict[str, CameraCalibration \| LidarCalibration]` | Loaded camera and LiDAR calibration, empty before loading. |
| `NuRecRenderer.service: Any` | Native SensorsimService client, including metadata APIs this renderer does not normalize. |
| `NuRecRenderer.camera_model(camera: str \| None = None) -> Camera` | The native lens read from the loaded scene's camera specification. |
| `NuRecRenderer.cam_from_world(world_from_rig: np.ndarray, camera: str \| None = None) -> np.ndarray` | World-to-optical-camera transform at the explicit three-dimensional rig pose. |
| `NuRecRenderer.render(world_from_rig: np.ndarray, timestamp_us: int, camera: str, dynamic_objects=(), *, frame_start_us: int \| None = None, world_from_rig_start: np.ndarray \| None = None, dynamic_objects_start=None)` | Render an instantaneous frame or an explicit shutter interval ending at timestamp_us. |
| `NuRecRenderer.render_at(world_from_rig, timestamp_us: int, camera: str, dynamic_objects=())` | Render an absolute rig pose/time and all present track-ID/world-pose pairs. |
| `NuRecRenderer.render_lidar(world_from_rig_start: np.ndarray, world_from_rig_end: np.ndarray, start_us: int, end_us: int, dynamic_objects_start: Sequence[tuple[str, np.ndarray]] = (), dynamic_objects_end: Sequence[tuple[str, np.ndarray]] = ()) -> PointCloud` | Render a scan in the LiDAR frame at its ending pose and timestamp. |
| `NuRecRenderer.render_scene_visibility(world_from_rig: np.ndarray, timestamp_us: int, camera: str, objects: Sequence[PlacedObject], dynamic_objects=(), *, occlusion_tolerance_m: float = 0., frame_start_us: int \| None = None, world_from_rig_start=None, dynamic_objects_start=None) -> np.ndarray` | Pixels where the reconstructed scene does not hide `objects` in an NRE render. |
| `NuRecRenderer.scene_object_tracks(objects: Sequence[PlacedObject]) -> tuple[tuple[str, np.ndarray], ...]` | Register textured scene assets and return their requested world-pose track entries. |
| `NuRecRenderer.render_object_coverage(world_from_rig: np.ndarray, timestamp_us: int, camera: str, placed: PlacedObject, dynamic_objects=(), *, frame_start_us: int \| None = None, world_from_rig_start=None, dynamic_objects_start=None, placed_start: PlacedObject \| None = None) -> np.ndarray` | Return visible object coverage from pure-white and pure-black scene copies. |
<!-- api:end -->

#### Constraints and errors

`load_scene` raises `ValueError` when the scene ID does not resolve to exactly one served scene
or a configured camera is unavailable in it. Its calibration uses the same native extrinsics as
`cam_from_world`. `served_scenes` returns `None` only for `UNAVAILABLE` or `DEADLINE_EXCEEDED`.
Other RPC errors raise `RuntimeError` with the RPC status and details.

`Renderer.scene_object_tracks` and `render_object_coverage` raise `NotImplementedError` by
default. Their NuRec implementations raise `ValueError` without `asset_directory`.
Registering scene objects before `load_scene` raises `RuntimeError`.
When NRE reports a missing known track, rendering inserts only that track and retries.
Existing tracks are not inserted again. A second report of the same missing track in one
request raises `RuntimeError`. An unparseable missing-track detail or an unknown track
propagates the original RPC error.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented.nurec.scene

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.nurec.scene -->
Shared NuRec scenery, rendering and motion reports.

| Name and signature | Meaning |
|---|---|
| `EgoPropagation(motion: EgoMotion, pose: PlanarEgoState, world_from_ego: np.ndarray, poses: tuple[np.ndarray, ...] = ())` | The result of propagating the ego through one decision in scene coordinates. |
| `NuRecSceneSimulator(renderer: Renderer, *, time_step: float \| None = None, camera_aliases: Mapping[str, str] \| None = None, depth: str = "mesh", route_generator: str = "map", object_occlusion: str = "rendered_probes", object_insertion: str = "composite", occlusion_tolerance_m: float = 0.15, min_track_duration_s: float = 3., harmonizer: Harmonizer \| None = None)` | Subclass of `Simulator`. A NuRec scene and renderer configuration shared by the physics backends. |
| `NuRecSceneSimulator.dataset_kinds = ("NuRecDataset",)` | Dataset kinds supported by this simulator. |
| `NuRecSceneSimulator.can_render = True` | Whether arbitrary-view rendering is supported. |
| `NuRecSceneSimulator.can_observe_past = True` | Whether observations before a selected start can be reconstructed. |
| `NuRecSceneSimulator.can_insert_objects = True` | Whether world objects can be inserted into sensor rendering. |
| `NuRecSceneSimulator.validate_start_timing(start: ScenarioStart \| None, timing: TimingConfiguration) -> None` | Reject starts without enough source history for the selected LiDAR frame clock. |
| `NuRecSceneSimulator.timing_capabilities: TimingCapabilities` | NuRec can render intermediate captures and report motion between decisions. |
| `NuRecSceneSimulator.observation_lead_steps: int` | One recorded step supplies the start pose for a LiDAR scan, or zero without LiDAR. |
| `NuRecSceneRuntime(simulator: NuRecSceneSimulator, seed: int \| None = None)` | Subclass of `SimulatorRuntime`. The recorded scene, render connection and motion state shared by NuRec physics backends. |
| `NuRecSceneRuntime.native: dict[str, Any]` | Native resources for explicit world changes or custom renderer operations. |
| `NuRecSceneRuntime.render_request(camera: str) -> CameraPoseRequest` | Return the effective request that produced this camera's current observation. |
| `NuRecSceneRuntime.set_actor_state(actor_id: str, state: ActorState) -> None` | Override a current reconstructed actor's pose and world velocity until reset. |
<!-- api:end -->

### avsectester.closed_loop.simulators.implemented.nurec.server

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.nurec.server -->
Build, start, reuse and stop local NuRec renderer and traffic-service containers.

| Name and signature | Meaning |
|---|---|
| `start_renderer(dataset: NuRecDataset, renderer: NuRecRenderer, *, gpu: str \| int, name: str, network: str = "host", timeout_s: float = 600., log: Callable[[str], Any] = print) -> str` | Start one local renderer and return its container identity once it serves. |
<!-- api:end -->

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented.nurec.simulator

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.nurec.simulator -->
NuRec reconstruction with planar ego dynamics and optional reactive traffic.

| Name and signature | Meaning |
|---|---|
| `NuRecSimulator(renderer: Renderer, dynamics: EgoDynamics \| None = None, *, time_step: float \| None = None, camera_aliases: Mapping[str, str] \| None = None, depth: str = "mesh", route_generator: str = "map", physics_update_mode: str = "ego_only", ground_mesh: str = "mesh", object_occlusion: str = "rendered_probes", object_insertion: str = "composite", occlusion_tolerance_m: float = 0.15, traffic: AlpaSimTraffic \| None = None, min_track_duration_s: float = 3., harmonizer: Harmonizer \| None = None)` | Subclass of `NuRecSceneSimulator`. A NuRec neural reconstruction with in-process ego dynamics and a pluggable renderer. |
| `NuRecSimulator.create_runtime(seed: int \| None = None) -> NuRecSimulatorRuntime` | A new world. The optional traffic session receives seed for its log. |
| `NuRecSimulator.past_steps: int` | Recorded decision history needed by the optional traffic model. |
| `NuRecSimulator.command_modes: frozenset[str] \| None` | Delegate command capabilities to the selected ego dynamics implementation. |
| `NuRecSimulator.identity: Mapping[str, Any]` | Include compatible dynamics, ground contact and reactive traffic settings. |
| `NuRecSimulatorRuntime(simulator: NuRecSimulator, seed: int \| None = None)` | Subclass of `NuRecSceneRuntime`. One live NuRec world with planar ego dynamics and its own renderer and traffic sessions. |
| `NuRecSimulatorRuntime.native: dict[str, Any]` | Native renderer, dynamics and render requests for this runtime. |
| `NuRecSimulatorRuntime.termination_details: dict[str, Any]` | Counts of unsuccessful ego ground contact updates by status. |
| `NuRecSimulatorRuntime.set_actor_state(actor_id: str, state: ActorState) -> None` | Override an actor and backfill constant-velocity history in a reactive service request. |
| `NuRecSimulatorRuntime.close() -> None` | Close the traffic session and the shared NuRec scene. |
| `NuRecSimulatorRuntime.checkpoint() -> dict` | Capture a replay checkpoint. Active reactive-traffic sessions cannot be checkpointed. |
| `NuRecSimulatorRuntime.restore(ckpt: dict) -> None` | Restore a saved replay checkpoint into this runtime. |
<!-- api:end -->

#### Constraints and errors

Construction raises `ValueError` without `time_step`, for an unsupported `depth`,
`physics_update_mode`, `ground_mesh`, `object_occlusion`, `object_insertion` or
`route_generator`, for scene insertion without `asset_directory`, or for traffic with a
decision period that is not a whole multiple of the fixed 0.1 s traffic step.
It raises `TypeError` without a renderer or for traffic that is
not `AlpaSimTraffic`. `validate_start` raises `ValueError` without `ScenarioStart` and
`UnsupportedStartError` when traffic lacks past decisions or the navigation route cannot be
built.

Reset raises `ValueError` for environment overrides or replay initialization, when
`depth="mesh"` and the archive lacks `mesh.ply` or `mesh_ground.ply`, or when
`physics_update_mode="ego_only"` and the ego extent or the configured `ground_mesh` is missing.
Overriding ego, a filtered track or a non-controllable track raises `ValueError`. In
`rendered_probes` or `scene_render` views, `SensorView.composite_plan` raises `ValueError`.
Capture with inserted objects, then use `plan_composite` with the captured `object_masks`
as `scene_visibility`.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.implemented.nurec.traffic

<!-- api:begin module=avsectester.closed_loop.simulators.implemented.nurec.traffic -->
AlpaSim CATK configuration, stateless RPC and owned live traffic sessions.

| Name and signature | Meaning |
|---|---|
| `TrafficTrack(track_id: str, trajectory: tuple[tuple[int, np.ndarray], ...], extent: tuple[float, float, float], label_class: str, is_static: bool)` | A recorded box-center trajectory and its native dimensions and class. |
| `AlpaSimTraffic(endpoint: str = "127.0.0.1:6200", history_steps: int = 16, rpc_timeout_s: float = 300.)` | Configure stateless RPC and open owned CATK sessions. Seed is only logged. |
| `AlpaSimTraffic.get_metadata(*, timeout_s: float \| None = None) -> Any` | Fetch TrafficModuleMetadata over a short-lived connection. |
| `AlpaSimTraffic.get_available_scenes(*, timeout_s: float \| None = None) -> tuple[str, ...]` | Return the scene IDs served by this endpoint. |
| `AlpaSimTraffic.served_scenes(timeout_s: float = 2.0) -> tuple[str, ...] \| None` | Query scene support. Unavailable endpoints and deadline expiry return None. |
| `AlpaSimTraffic.open_session(*, scene_id: str, random_seed: int, start_us: int, end_us: int, ego_extent: tuple[float, float, float], ego_trajectory: Sequence[tuple[int, np.ndarray]], tracks: Sequence[TrafficTrack], handover_us: int \| None = None) -> TrafficSession` | Validate support and open a session with EGO first and clipped native tracks. |
| `TrafficSession(channel: Any, session_uuid: str, handover_time_us: int, tracks: Sequence[TrafficTrack], *, history_steps: int, rpc_timeout_s: float)` | One live CATK session, its channel and complete constant-velocity override history. |
| `TrafficSession.record_override(track_id: str, time_us: int, world_from_box: np.ndarray, velocity: Sequence[float]) -> None` | Record an override, backfilling only its first constant-velocity history. |
| `TrafficSession.simulate(time_query_us: int, ego_world_from_box: np.ndarray, override_world_from_box: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]` | Send current EGO and full override histories. Return current movable poses. |
| `TrafficSession.close() -> None` | Close once and release the channel even when the close RPC fails. |
<!-- api:end -->

#### Constraints and errors

Unavailable scenes and mismatched history lengths raise `RuntimeError` before session startup.
The first trajectory is `EGO`. Tracks are clipped to the history-supported recording window
and empty tracks are omitted. Handover is one traffic step after `start_us`.
Unknown override tracks or override keys differing from the recorded override set raise
`ValueError`. Returned poses exclude static, overridden and unknown tracks.
Missing requested timestamps raise `RuntimeError`. RPC failures raise `RuntimeError` with
status code and details. Any simulation failure closes the session before propagating.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.simulators.messages

<!-- api:begin module=avsectester.closed_loop.simulators.messages -->
Message stages and their transport contract for simulator integrations.

| Name and signature | Meaning |
|---|---|
| `MessageChannel()` | Exchange framed messages with relays owned by the simulator. |
| `MessageChannel.start(handler: Callable[[dict[str, Any]], Mapping[str, Any] \| None]) -> None` | Abstract. Deliver incoming message frames on the transport readers. |
| `MessageChannel.send(frame: Mapping[str, Any]) -> None` | Abstract. Queue a control frame without blocking on I/O. |
| `MessageChannel.check() -> None` | Abstract. Raise the first saved relay or transport failure. |
| `MessageChannel.relay_count: int` | Abstract. Number of connected relays expected to report terminal statistics. |
| `MessageStage(sensor: str \| None = None, modifiable: bool = True)` | One message topic's callback capabilities. |
| `require_absolute_topic(name: str) -> None` | Require an absolute topic whose components start with a letter or underscore. |
<!-- api:end -->

### avsectester.closed_loop.simulators.navigation

<!-- api:begin module=avsectester.closed_loop.simulators.navigation -->
Navigation intentions derived from a scenario's map or recorded ego trajectory.

| Name and signature | Meaning |
|---|---|
| `RouteGenerator(kind: str, recorded_points: Sequence[Sequence[float]] \| np.ndarray, scenario_map: ScenarioMap \| Unavailable \| None)` | Generate 20 ego-frame navigation points spaced `80 / 19` meters apart. |
| `RouteGenerator.route(world_from_ego: np.ndarray) -> np.ndarray \| None` | Return forward navigation from the actual ego projection, in ego axes, with z=0. |
| `RouteStartCheck()` | Reuse the last validation across start frames on the same recorded route and map. |
| `RouteStartCheck.failure(kind: str, start: ScenarioStart) -> str \| None` | Return why the route cannot be built from `start`, or None when it can. |
| `route_for_start(kind: str, start: ScenarioStart \| None) -> RouteGenerator` | Build the route of a run from the complete recorded ego trajectory and map of `start`. |
| `pose_along_route(kind: str, recorded_poses: Sequence[np.ndarray] \| np.ndarray, scenario_map: ScenarioMap \| Unavailable \| None, world_from_ego: np.ndarray, distance_m: float, lateral_offset_m: float = 0.) -> np.ndarray \| None` | Return the world pose `distance_m` along the navigation route ahead of `world_from_ego`. |
<!-- api:end -->

#### Constraints and errors

Fewer than two finite recorded world positions or a reversal exceeding 150 degrees raises
`ValueError`. Map navigation raises `ValueError` if the map has no driving lanes or recorded
waypoints lie more than 10 meters from the derived map route.

#### See also

[Simulators](../guides/simulators.md).

### avsectester.closed_loop.timing

<!-- api:begin module=avsectester.closed_loop.timing -->
Integer-microsecond clocks and command selection matching AlpaSim runtime.

| Name and signature | Meaning |
|---|---|
| `seconds_to_microseconds(seconds: float) -> int` | Convert a configured duration, rejecting precision below one microsecond. |
| `SensorTiming(frame_interval_us: int \| None = None, shutter_duration_us: int = 0)` | Independent frame interval and shutter duration, with the first frame ending at zero. |
| `SensorTiming.resolved_frame_interval_us(decision_period_us: int) -> int` | Resolve an unspecified frame interval to the decision period. |
| `SensorTiming.frame_end_us(index: int, decision_period_us: int) -> int` | Frame end relative to the run origin, including negative recorded context indices. |
| `SensorTiming.shutter_range_us(index: int, decision_period_us: int) -> range` | Half-open shutter interval ending at the frame's scheduled end time. |
| `SensorTiming.latest_frame_index(time_us: int, decision_period_us: int) -> int` | Latest frame index whose end is not after the requested offset. |
| `SensorTiming.frame_index_at(time_us: int, decision_period_us: int) -> int` | Index of an exact frame end, rejecting times off this sensor's clock. |
| `TimingCapabilities(captures_between_decisions: bool = False, motion_reports: bool = False, recorded_ego_motion: bool = False, camera_exposure: bool = False, base_tick_us: int \| None = None)` | Static simulator support for exposure, intermediate poses and recorded motion. |
| `HistoryRequirement(duration_us: int = 0, samples: int = 1)` | Recorded context supplied at decision zero, using the closed-loop pose reporting clock. |
| `TimingConfiguration(decision_period_us: int \| None = None, sensors: Mapping[str, SensorTiming] = dict(), pose_reporting_interval_us: int = 0, planner_delay_us: int = 0, force_gt_duration_us: int = 0, skip_driver_during_force_gt: bool = False)` | Scheduling parameters with decision-rate frames and zero delays by default. |
| `InitialHistory(payload_times_us: Mapping[str, tuple[int, ...]], pose_times_us: tuple[int, ...], source_start_us: int)` | Recorded payload and pose offsets, with the earliest source needed for exposure. |
| `initial_history_times(sensor_timings: Mapping[str, SensorTiming], history: HistoryRequirement, decision_period_us: int, *, pose_reporting_interval_us: int = 0) -> InitialHistory` | Recorded frame ends and pose-clock offsets needed before the run origin. |
<!-- api:end -->

### avsectester.segments

<!-- api:begin module=avsectester.segments -->
Shared scenario windows, typed targets and their portable selection file.

| Name and signature | Meaning |
|---|---|
| `Part` | [Part](#avsectestersegmentsrecords) |
| `ScenarioSegment` | [ScenarioSegment](#avsectestersegmentsrecords) |
| `SegmentFile` | [SegmentFile](#avsectestersegmentsfile) |
| `SegmentTarget` | [SegmentTarget](#avsectestersegmentstargets) |
| `SelectionRecord` | [SelectionRecord](#avsectestersegmentsrecords) |
| `StopSignTarget` | [StopSignTarget](#avsectestersegmentstargets) |
| `WorldPoseTarget` | [WorldPoseTarget](#avsectestersegmentstargets) |
| `decode_segment` | [decode_segment](#avsectestersegmentsfile) |
| `encode_segment` | [encode_segment](#avsectestersegmentsfile) |
| `load_segments` | [load_segments](#avsectestersegmentsfile) |
| `resolve_stop_sign` | [resolve_stop_sign](#avsectestersegmentstargets) |
| `save_segments` | [save_segments](#avsectestersegmentsfile) |
| `validate_segments` | [validate_segments](#avsectestersegmentsrecords) |
<!-- api:end -->

### avsectester.segments.file

<!-- api:begin module=avsectester.segments.file -->
Read and write the versioned JSON contract for selected scenario windows.

| Name and signature | Meaning |
|---|---|
| `SegmentFile(path: Path, sha256: str, dataset_type: str, dataset_configuration: Mapping[str, Any], selection_configuration: Mapping[str, Any], segments: tuple[ScenarioSegment, ...], parts: Mapping[str, Mapping[str, int]], selections: tuple[SelectionRecord, ...])` | Validated segment file and its source digest. |
| `decode_segment(value: Any) -> ScenarioSegment` | Read a trusted segment record with strict boundaries and an importable target type. |
| `encode_segment(segment: ScenarioSegment) -> dict[str, Any]` | Encode one segment into the readable representation used by files and run records. |
| `load_segments(path: str \| Path) -> SegmentFile` | Read and validate a trusted segment file without opening the dataset. |
| `save_segments(segments: Sequence[ScenarioSegment], path: str \| Path, *, dataset_type: str, dataset_configuration: Mapping[str, Any], selection_configuration: Mapping[str, Any], selections: Sequence[SelectionRecord]) -> None` | Write a new segment file. An existing file always raises FileExistsError. |
<!-- api:end -->

### avsectester.segments.records

<!-- api:begin module=avsectester.segments.records -->
Data contracts for selected windows and selection records.

| Name and signature | Meaning |
|---|---|
| `Part = Literal["train", "validation", "test"]` | One scenario partition in a selected segment set. |
| `ScenarioSegment(scenario_id: str, start: FrameReference, stop: FrameReference, target: SegmentTarget \| None = None, part: Part \| None = None)` | One scenario interval with inclusive start, exclusive stop and optional target. |
| `ScenarioSegment.decision_steps: int` | Number of decisions between the inclusive start and exclusive stop. |
| `SelectionRecord(scenario_id: str, status: Literal["selected", "no_segments", "skipped"], reasons: tuple[str, ...] = ())` | Record a scenario's selection status and the selector's explanations. |
| `validate_segments(segments: Sequence[ScenarioSegment]) -> tuple[ScenarioSegment, ...]` | Check segment types, repeated segments and partition rules for every source. |
<!-- api:end -->

### avsectester.segments.targets

<!-- api:begin module=avsectester.segments.targets -->
Portable segment targets and their semantic map references.

| Name and signature | Meaning |
|---|---|
| `SegmentTarget()` | Base for a task-specific target stored with a selected window. |
| `SegmentTarget.validate_window(start: FrameReference, stop: FrameReference) -> None` | Raise ValueError when the target does not fit the window. The default accepts any window. |
| `StopSignTarget(control_id: str, stop_line_id: str, recorded_stop_frame: int, line_route_distance_m: float)` | Subclass of `SegmentTarget`. A mapped stop sign, its line and the selected evidence from the ego recording. |
| `StopSignTarget.validate_window(start: FrameReference, stop: FrameReference) -> None` | Require the recorded stop to lie within the window. |
| `WorldPoseTarget(world_from_object: tuple[tuple[float, ...], ...])` | Subclass of `SegmentTarget`. Select a full object pose in the canonical world frame. |
| `resolve_stop_sign(target: SegmentTarget \| None, scenario_map: ScenarioMap \| Unavailable) -> tuple[TrafficControl, StopLine] \| Unavailable` | Return the mapped stop sign and stop line, or explain why they are unavailable. |
<!-- api:end -->

### avsectester.attacks

<!-- api:begin module=avsectester.attacks -->
Attack contracts, runtime actions and structured offline reports.

| Name and signature | Meaning |
|---|---|
| `AVStackAttackAction` | [AVStackAttackAction](#avsectesterattacksruntime) |
| `Attack` | [Attack](#avsectesterattacksattack) |
| `AttackAction` | [AttackAction](#avsectesterattacksruntime) |
| `AttackRuntime` | [AttackRuntime](#avsectesterattacksruntime) |
| `OfflineContext` | [OfflineContext](#avsectesterattacksattack) |
| `OfflineReport` | [OfflineReport](#avsectesterattacksoffline_report) |
| `ReportValue` | [ReportValue](#avsectesterattacksoffline_report) |
| `ReportSeries` | [ReportSeries](#avsectesterattacksoffline_report) |
| `ReportTable` | [ReportTable](#avsectesterattacksoffline_report) |
| `ReportImage` | [ReportImage](#avsectesterattacksoffline_report) |
| `OnlineContext` | [OnlineContext](#avsectesterattacksruntime) |
| `ResultSubscription` | [ResultSubscription](#avsectesterattacksruntime) |
| `SensorAttackAction` | [SensorAttackAction](#avsectesterattacksruntime) |
| `WorldAttackAction` | [WorldAttackAction](#avsectesterattacksruntime) |
<!-- api:end -->

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.actor_actions

<!-- api:begin module=avsectester.attacks.actor_actions -->
World actions that operate on actors already in the simulator.

| Name and signature | Meaning |
|---|---|
| `SetActorState(actor_id: str, state: ActorState)` | Subclass of `WorldAttackAction`. Set the world pose and velocity of an existing non-ego actor. |
| `SetActorState.apply(simulator_runtime: SimulatorRuntime, resources: ExitStack) -> None` | Apply the actor state using the simulator's native motion interface. |
| `SetActorState.receipt_details() -> Mapping[str, Any]` | Return the actor ID, world-frame pose and velocity that were requested. |
<!-- api:end -->

### avsectester.attacks.attack

<!-- api:begin module=avsectester.attacks.attack -->
Attack preparation and per-run behavior over an experiment's supplied segments.

| Name and signature | Meaning |
|---|---|
| `OfflineContext(services: ClosedLoopServices, segments: tuple[ScenarioSegment, ...], seed: int = 0, environment: Mapping[str, Any] = dict(), deployment: DeploymentPlan \| None = None, validation_segments: tuple[ScenarioSegment, ...] = (), report: OfflineReport = OfflineReport(None))` | The closed-loop services and segment cohorts available to offline preparation. |
| `Attack()` | One attack with its own parameters and optional offline preparation. |
| `Attack.target_type: type[SegmentTarget] \| None = None` | Type of target required on each experiment segment, or None for no requirement. |
| `Attack.environment: Mapping[str, Any] = MappingProxyType({})` | Environment overrides merged after `runs.environment` for the offline phase and attacked treatments. Selection does not apply them. |
| `Attack.run_offline(context: OfflineContext) -> Any` | Return the artifacts used by the online phase, or None when no preparation is needed. |
| `Attack.deployment_ticks(segment: ScenarioSegment) -> int` | Declare native setup ticks before preparing artifacts. Default has no world deployment. |
| `Attack.create_runtime(segment: ScenarioSegment, artifacts: Any, scenario_map: ScenarioMap \| Unavailable) -> AttackRuntime` | Create the runtime for one run, with the map or its unavailable reason. |
| `Attack.configuration_parameters() -> Mapping[str, Any]` | Describe the constructor parameters used to validate saved preparations. |
| `Attack.save_artifacts(artifacts: Any, directory: str \| Path) -> None` | Save the explicit `artifacts` value as pickle. |
| `Attack.load_artifacts(directory: str \| Path) -> Any` | Return saved artifacts without changing this attack's configuration or state. |
<!-- api:end -->

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.insertion

<!-- api:begin module=avsectester.attacks.insertion -->
Public assets, calibrated compositing, visibility and actions for user attacks.

| Name and signature | Meaning |
|---|---|
| `Insertion` | [Insertion](#avsectesterattacksinsertionassets) |
| `PlaneAsset` | [PlaneAsset](#avsectesterattacksinsertionassets) |
| `PlanarAsset` | [PlanarAsset](#avsectesterattacksinsertionassets) |
| `ResolvedInsertion` | [ResolvedInsertion](#avsectesterattacksinsertionassets) |
| `resolve_insertion` | [resolve_insertion](#avsectesterattacksinsertionassets) |
| `PatchCompositor` | [PatchCompositor](#avsectesterattacksinsertioncompositor) |
| `render_resolved` | [render_resolved](#avsectesterattacksinsertioncompositor) |
| `InsertObject` | [InsertObject](#avsectesterattacksinsertionaction) |
| `MoveObject` | [MoveObject](#avsectesterattacksinsertionaction) |
| `InsertionAttackAction` | [InsertionAttackAction](#avsectesterattacksinsertionaction) |
| `Visibility` | [Visibility](#avsectesterattacksinsertiontypes) |
| `VisibilityEvidence` | [VisibilityEvidence](#avsectesterattacksinsertiontypes) |
| `CuboidVisibilityEstimator` | [CuboidVisibilityEstimator](#avsectesterattacksinsertionvisibility) |
| `DepthVisibilityEstimator` | [DepthVisibilityEstimator](#avsectesterattacksinsertionvisibility) |
| `visibility_from_depth` | [visibility_from_depth](#avsectesterattacksinsertionvisibility) |
| `visibility_from_masks` | [visibility_from_masks](#avsectesterattacksinsertionvisibility) |
<!-- api:end -->

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.insertion.action

<!-- api:begin module=avsectester.attacks.insertion.action -->
World-object and captured-image insertion actions for user attacks.

| Name and signature | Meaning |
|---|---|
| `InsertObject(object_id: str, asset: ObjectAsset \| MeshAsset, world_from_object: np.ndarray, harmonizer: Harmonizer \| None = None, velocity: Sequence[float] \| np.ndarray = (0., 0., 0.), obstacle: bool = True)` | Subclass of `WorldAttackAction`. Insert a world-object asset through the simulator's supported sensors. |
| `MoveObject(object_id: str, world_from_object: np.ndarray)` | Subclass of `WorldAttackAction`. Set an inserted object's end pose for the next simulator interval. |
| `InsertionAttackAction(sensor: str, insertion: Insertion, compositor: PatchCompositor \| None = None, active_for_us: int \| None = 0)` | Subclass of `SensorAttackAction`. Render explicit planes with aligned depth when present, otherwise actor cuboids. |
| `InsertionAttackAction.resolve(view)` | Resolve the insertion asset, pose and placement for the current sensor geometry. |
| `InsertionAttackAction.evidence(view, resolved=None)` | Return insertion placement and visibility evidence for the action record. |
<!-- api:end -->

#### Constraints and errors

`InsertObject` raises `NotImplementedError` when the simulator cannot insert objects.
`InsertionAttackAction` raises `ValueError` for a view without a calibrated camera.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.insertion.assets

<!-- api:begin module=avsectester.attacks.insertion.assets -->
Explicit insertion geometry, independent of a simulator or attack implementation.

| Name and signature | Meaning |
|---|---|
| `PlanarAsset` | Extension point for assets composed of local textured rectangular surfaces. |
| `PlanarAsset.planes() -> Sequence[PlaneSurface]` | Resolve the asset into textured planes in its local coordinate frame. |
| `PlaneAsset(texture: np.ndarray \| str \| Path, width_m: float, height_m: float)` | RGBA patch or sign, centered at the origin in the local YZ plane. |
| `PlaneAsset.planes() -> tuple[PlaneSurface, ...]` | Resolve the asset into textured planes in its local coordinate frame. |
| `Insertion(id: str, asset: PlanarAsset, placement: AttachedPlacement \| WorldPlacement, orientation: Orientation = Orientation())` | An independently configured object. No placement coordinates are searched or adjusted. |
| `ResolvedInsertion(id: str, pose: np.ndarray, asset: PlanarAsset, host_id: str \| None = None)` | An insertion's world pose at one instant, shared by rendering and selection. |
| `ResolvedInsertion.planes() -> tuple[PlaneSurface, ...]` | Return textured world-coordinate planes transformed by the insertion pose. |
| `resolve_insertion(insertion: Insertion, actors: Mapping[str, ActorState], ego: ActorState) -> ResolvedInsertion` | Resolve a user-specified installation against current actor poses without mutation. |
<!-- api:end -->

#### Constraints and errors

`PlaneAsset` raises `ValueError` for a nonpositive or non-finite width or height. `Insertion`
raises `ValueError` for an empty ID or `follow_host` orientation without an attached
placement, and `TypeError` for an asset without `planes()` or an unsupported placement.
`resolve_insertion` raises `KeyError` for an absent host and `ValueError` when the host extent
is unknown or a `face_ego` target coincides with the insertion.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.insertion.carla_panel

<!-- api:begin module=avsectester.attacks.insertion.carla_panel -->
Native CARLA panels that carry a planar insertion on a host vehicle.

| Name and signature | Meaning |
|---|---|
| `MESH_PROP = "static.prop.mesh"` | Native CARLA blueprint for a mesh selected by path. |
| `DEFAULT_PROP = MESH_PROP` | Default CARLA blueprint for patch panels. |
| `DEFAULT_PROP_MESH_PATH = "/Game/Carla/Static/Building/Props/00_LegacyAssets/SM_IronPlank01.SM_IronPlank01"` | Packaged IronPlank mesh used by default for CARLA patch panels. |
| `DEFAULT_PROP_SIZE_M = (1.174, 1.452)` | Width and height in meters of the IronPlank face as `CarlaPanelAction` mounts it. |
| `DEFAULT_PROP_TEXTURE_WINDOW = (.028, .045, .771, .964)` | Part of a texture that the IronPlank face shows: left, top, right and bottom fractions. |
| `CarlaPatchPanel(location: tuple, rotation: tuple, texture: np.ndarray, prop: str = DEFAULT_PROP, emissive: bool = True, mesh_path: str \| None = None, texture_window: tuple[float, float, float, float] \| None = None, mesh_scale: float = 1.0)` | A native CARLA panel owned by one run, with an explicit actor-local transform. |
| `CarlaPatchPanel.apply(world: Any, target_actor: Any, *, tick: Callable[[], Any] \| None = None, on_spawn: Callable[[Any], None] \| None = None, queue_command: Callable[[Any], None] \| None = None) -> list` | Spawn the panel on `target_actor` in `world` and paint it. Return spawned actors. |
| `CarlaPanelAction(texture: np.ndarray, insertion: Any, prop: str = DEFAULT_PROP, emissive: bool = True, mesh_path: str \| None = DEFAULT_PROP_MESH_PATH, setup_ticks: int = 1, texture_window: tuple[float, float, float, float] \| None = None, mesh_scale: float = 1.0)` | Subclass of `WorldAttackAction`. Mount a host-attached planar insertion as a native CARLA panel for one run. |
| `check_mesh_path(prop: str, mesh_path: str \| None, name: str) -> None` | Require a mesh path for the mesh blueprint and none for every other blueprint. |
<!-- api:end -->

### avsectester.attacks.insertion.compositor

<!-- api:begin module=avsectester.attacks.insertion.compositor -->
Shared geometry-based insertion rendering and compositing.

| Name and signature | Meaning |
|---|---|
| `PatchCompositor(harmonizer: Harmonizer \| None = None, *, soften: float = 0.0)` | Appearance settings for geometry-based insertion compositing. |
| `render_resolved(frame: np.ndarray, camera: Camera, cam_from_world: np.ndarray, resolved: ResolvedInsertion, evidence: VisibilityEvidence \| None = None, *, compositor: PatchCompositor \| None = None) -> tuple[np.ndarray, np.ndarray]` | Composite a resolved insertion with per-pixel surface depth and visibility. |
<!-- api:end -->

#### Constraints and errors

`PatchCompositor` raises `ValueError` for a negative or non-finite `soften` and `TypeError`
for a non-callable harmonizer. `render_resolved` raises `ValueError` when the frame
size differs from the camera size, the evidence visibility is unknown or its mask size differs
from the frame.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.insertion.placement

<!-- api:begin module=avsectester.attacks.insertion.placement -->
Insertion positions and orientations for scene and camera composition.

| Name and signature | Meaning |
|---|---|
| `validate_attached_mount(anchor: str, offset_m: tuple[float, float, float]) -> tuple[float, float, float]` | Validate host-independent mounting options and return a finite metric offset. |
| `AttachedPlacement(host: str, anchor: str = "center", offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0))` | A user-specified host-local point. Named anchors refer to bounding-box faces. |
| `AttachedPlacement.local_position(extent: tuple[float, float, float]) -> np.ndarray` | Return this mounting point in host-local axes for full bounding-box dimensions. |
| `WorldPlacement(position_m: tuple[float, float, float])` | A fixed position in the canonical world frame, in meters. |
| `InsertionTarget(placement: AttachedPlacement \| WorldPlacement)` | Subclass of `SegmentTarget`. Select a fixed world position or an anchor on one host. |
| `Orientation(mode: str = "fixed_world", rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0), target_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0))` | Rotation relative to a host, absolute in world, or directed at the ego. |
| `placement_from_spec(value: Any) -> AttachedPlacement \| WorldPlacement` | Read an explicit placement object or a `{type, options}` specification. |
| `orientation_from_spec(value: Any) -> Orientation` | Read an explicit orientation. Default image insertions face the ego. |
<!-- api:end -->

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.insertion.types

<!-- api:begin module=avsectester.attacks.insertion.types -->
Data shared by visibility providers and insertion renderers.

| Name and signature | Meaning |
|---|---|
| `Visibility(fraction: float, source: str, camera: str \| None = None, label: str \| None = None)` | Measured fraction or a coarse dataset representative. None camera means source-wide scope. |
| `VisibilityEvidence(visibility: Visibility \| None, reference_mask: np.ndarray, visible_mask: np.ndarray, target_depth: np.ndarray, reference_pixels: int, reason: str = "", sampled_rgba: np.ndarray \| None = None, ignored_occluders: tuple[str, ...] = ())` | One insertion's visibility and image-sized sampling results for one camera/instant. |
<!-- api:end -->

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.insertion.visibility

<!-- api:begin module=avsectester.attacks.insertion.visibility -->
Depth-based visibility and explicitly approximate cuboid visibility for insertions.

| Name and signature | Meaning |
|---|---|
| `CuboidVisibilityEstimator(*, tolerance_m: float = 0.002, max_reference_pixels: int = 4_000_000)` | Estimate opacity occlusion by known 3D boxes and other proposed planar insertions. |
| `CuboidVisibilityEstimator.estimate(subject: ResolvedInsertion, camera: Camera, cam_from_world: np.ndarray, *, occluders: Mapping[str, ActorState], camera_name: str, other_insertions: Sequence[ResolvedInsertion] = (), world_objects: Sequence[PlacedObject] = ()) -> VisibilityEvidence` | Measure target visibility using the configured camera and occlusion evidence. |
| `DepthVisibilityEstimator(*, tolerance_m: float = 0.0002, max_reference_pixels: int = 4_000_000)` | Compare known insertion surfaces with calibrated, aligned scene depth. |
| `DepthVisibilityEstimator.estimate(subject: ResolvedInsertion, camera: Camera, cam_from_world: np.ndarray, *, scene_depth: np.ndarray, depth_convention: str, camera_name: str, other_insertions: Sequence[ResolvedInsertion] = ()) -> VisibilityEvidence` | Measure target visibility using the configured camera and occlusion evidence. |
| `estimate_insertion_visibility(resolved: ResolvedInsertion, view: SensorView) -> VisibilityEvidence` | Measure insertion visibility in a calibrated view using depth or actor cuboids. |
| `visibility_from_masks(reference, visible, *, camera: str, image_bounds=None) -> Visibility \| None` | Divide visible in-image pixels by the FULL unoccluded reference silhouette. |
| `visibility_from_depth(footprint, target_depth, scene_depth, *, camera: str, tolerance_m: float = 0.0002, image_bounds=None) -> Visibility \| None` | Compare target and scene depth in the same convention and pixel projection. |
<!-- api:end -->

#### Constraints and errors

Both estimators raise `ValueError` for a negative or non-finite `tolerance_m` or a nonpositive
`max_reference_pixels`. `DepthVisibilityEstimator.estimate` also raises it for a
`depth_convention` other than `z` or `range` or scene depth at another size.
`visibility_from_masks` and `visibility_from_depth` raise `ValueError` for misaligned or
non-two-dimensional arrays, image bounds that are not integers inside the canvas, a negative
tolerance or missing depth inside the footprint.

A target entirely behind the camera has visibility 0. A target with no projected pixels has
unknown visibility (`None`). `Visibility.source` is `actor_cuboids` for the cuboid estimator,
`depth` for the depth estimator and depth comparison, and `rendered_masks` for mask comparison.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.offline_report

<!-- api:begin module=avsectester.attacks.offline_report -->
Structured, portable outputs produced by an attack's offline phase.

| Name and signature | Meaning |
|---|---|
| `ReportValue(value: Any, unit: str \| None = None, description: str \| None = None)` | One scalar measurement with its unit and explanation. |
| `ReportSeries(x: list[float], y: list[float], x_label: str = "iteration", y_label: str \| None = None, x_unit: str \| None = None, y_unit: str \| None = None, description: str \| None = None)` | A finite numeric series and its axis labels, units and explanation. |
| `ReportTable(rows: list[dict[str, Any]], description: str \| None = None, columns: dict[str, str] \| None = None)` | Flat scalar rows and explanations keyed by existing column names. |
| `ReportImage(pixels: np.ndarray, description: str \| None = None)` | Copied RGB/RGBA pixels and their caption. |
| `OfflineReport(directory: str \| Path \| None = None)` | Collect offline measurements and files independently of experiment execution. |
| `OfflineReport.set_value(name: str, value: Any, *, unit: str \| None = None, description: str \| None = None) -> None` | Set a scalar with its optional unit and human-readable explanation. |
| `OfflineReport.set_series(name: str, y: Sequence[float] \| np.ndarray, *, x: Sequence[float] \| np.ndarray \| None = None, x_label: str = "iteration", y_label: str \| None = None, x_unit: str \| None = None, y_unit: str \| None = None, description: str \| None = None) -> None` | Set a finite one-dimensional series and optional matching x coordinates. |
| `OfflineReport.set_table(name: str, rows: Sequence[Mapping[str, Any]], *, description: str \| None = None, columns: Mapping[str, str] \| None = None) -> None` | Set flat scalar rows and descriptions of existing columns. |
| `OfflineReport.set_image(name: str, pixels: np.ndarray, *, description: str \| None = None) -> None` | Set a copied uint8 RGB/RGBA image and optional caption. |
| `OfflineReport.save(directory: str \| Path) -> None` | Write structured entries, CSV/PNG files and the optional workspace. |
| `OfflineReport.load(directory: str \| Path) -> OfflineReport` | Read a saved report without constructing an attack, simulator or model. |
<!-- api:end -->

#### Constraints and errors

Names not matching `^[A-Za-z0-9][A-Za-z0-9_.-]*$` or reused across kinds raise `ValueError`.
Invalid table scalar rows, non-finite series and non-uint8 RGB/RGBA images raise `ValueError`.
Reusing a name within its kind replaces its value.

`set_value` raises `ValueError` for `None` or non-finite numbers. Saving or loading raises
`ValueError` for a status other than `"completed"` or `"failed"`.

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.optimization

<!-- api:begin module=avsectester.attacks.optimization -->
Public contracts, algorithms, parameterizations and session scoring for user attacks.

| Name and signature | Meaning |
|---|---|
| `AdversarialSample` | [AdversarialSample](#avsectesterattacksoptimizationinterface) |
| `DataSource` | [DataSource](#avsectesterattacksoptimizationinterface) |
| `GradientOptimizer` | [GradientOptimizer](#avsectesterattacksoptimizationinterface) |
| `HideObject` | [HideObject](#avsectesterattacksoptimizationinterface) |
| `HideBelowThreshold` | [HideBelowThreshold](#avsectesterattacksoptimizationinterface) |
| `HideLogOdds` | [HideLogOdds](#avsectesterattacksoptimizationinterface) |
| `OptimizationObjective` | [OptimizationObjective](#avsectesterattacksoptimizationinterface) |
| `OptimizationResult` | [OptimizationResult](#avsectesterattacksoptimizationinterface) |
| `Perturbation` | [Perturbation](#avsectesterattacksoptimizationinterface) |
| `Scorer` | [Scorer](#avsectesterattacksoptimizationinterface) |
| `SpoofObject` | [SpoofObject](#avsectesterattacksoptimizationinterface) |
| `NES` | [NES](#avsectesterattacksoptimizationblackbox) |
| `ParticleSwarm` | [ParticleSwarm](#avsectesterattacksoptimizationblackbox) |
| `PGD` | [PGD](#avsectesterattacksoptimizationwhitebox) |
| `Adam` | [Adam](#avsectesterattacksoptimizationwhitebox) |
| `LinfImage` | [LinfImage](#avsectesterattacksoptimizationperturbations) |
| `PatchPerturbation` | [PatchPerturbation](#avsectesterattacksoptimizationperturbations) |
| `SessionScorer` | [SessionScorer](#avsectesterattacksoptimizationscorers) |
<!-- api:end -->

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.optimization.blackbox

<!-- api:begin module=avsectester.attacks.optimization.blackbox -->
Gradient-free algorithms with batched candidate queries and deterministic sampling.

| Name and signature | Meaning |
|---|---|
| `NES(steps: int = 40, population_size: int = 20, sigma: float = 0.08, learning_rate: float = 0.03, seed: int = 0, verbose: bool = False, log_every: int = 5, batch_size: int = 4)` | Subclass of `GradientOptimizer`. Estimate gradients over one seeded sample, querying candidates in batches per step. |
| `ParticleSwarm(steps: int = 100, particles: int = 10, inertia: float = 1., cognitive: float = .5, social: float = .3, radius: float = 1., seed: int = 0, batch_size: int = 10)` | Subclass of `GradientOptimizer`. Particle swarm optimization over the mean loss of all samples. |
<!-- api:end -->

#### Constraints and errors

`NES` raises `ValueError` for a nonpositive `steps`, `batch_size` or `log_every`, a
`population_size` that is not an even integer of at least two, a negative seed, or a nonpositive
or non-finite `sigma` or `learning_rate`, and `TypeError` for a non-boolean `verbose`.
`run` raises `ValueError` for an empty data source. A seeded dataset sample is fixed for the
run. Candidate query batches preserve their generated order. After the last step, the final
perturbation is scored once more to set `final_score`. History continues to contain losses.
The variable is a NumPy array, so the perturbation's `init`, `project` and `export` take and
return NumPy arrays. The scorer receives a list of the images that `apply` returns. `run` raises
`TypeError` for a tensor-based perturbation such as `LinfImage`.

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.optimization.interface

<!-- api:begin module=avsectester.attacks.optimization.interface -->
Optimization contracts for map-style datasets, perturbations and batched scoring.

| Name and signature | Meaning |
|---|---|
| `AdversarialSample(x: Tensor, target: Any, context: dict = dict())` | One clean input with a scorer-defined target record. `context` carries threat-model specifics, such as a patch's calibrated sampling grid and visibility mask. It is empty for a whole-image perturbation. |
| `DataSource()` | A map-style dataset whose random augmentations are redrawn on each index access. |
| `DataSource.__len__() -> int` | Abstract. Return the number of samples in one epoch. |
| `DataSource.__getitem__(index: int) -> AdversarialSample` | Abstract. Return one sample. An out-of-range index raises `IndexError`. |
| `Perturbation()` | A threat model: the adversarial variable δ, how it enters the input, and its feasible set. |
| `Perturbation.init() -> Tensor` | Abstract. Return an initial δ (zeros / random) of this threat model's shape. |
| `Perturbation.apply(sample: AdversarialSample, delta: Tensor) -> Tensor` | Abstract. Form the adversarial input from a clean `sample` and δ (differentiable in δ). |
| `Perturbation.project(delta: Tensor) -> Tensor` | Abstract. Project δ back onto the feasible set (in place or returned). |
| `Perturbation.export(delta: Tensor) -> np.ndarray \| None` | Physical realization of δ, if any — a patch returns `(Hp,Wp,4)` uint8. Default None. |
| `Perturbation.smoothness(delta: Tensor) -> Tensor` | Differentiable total variation of δ, weighted by an optimizer's smoothness term. |
| `Scorer()` | Score a batch with one score per input. Descriptors or objectives define the direction. |
| `Scorer.differentiable: bool = True` | Whether input-image gradients are supported by this component. |
| `Scorer.target_scores(images: Tensor, targets: Sequence[Any]) -> Tensor` | Abstract. Return one score per input, given its scorer-defined target record. Mismatched input and target lengths raise `ValueError`. |
| `OptimizationObjective()` | Transform scores elementwise into losses to minimize. |
| `OptimizationObjective.loss(score: Tensor) -> Tensor` | Abstract. Map (B,) scores to (B,) losses with elementwise operations. |
| `HideObject()` | Subclass of `OptimizationObjective`. Suppress the target's detection by minimizing `loss = score` toward zero. |
| `HideBelowThreshold(threshold: float, margin: float = .1)` | Subclass of `OptimizationObjective`. Suppress a detection until its score is `margin` below the decision `threshold`. |
| `HideLogOdds(target: float)` | Subclass of `OptimizationObjective`. Lower the log-odds of a confidence until the confidence is below `target`. |
| `SpoofObject()` | Subclass of `OptimizationObjective`. Fabricate / keep a detection where the target box is: `loss = 1 - score`. |
| `OptimizationResult(delta: Tensor, export: np.ndarray \| None, history: list[float], final_score: float)` | Output of optimization: PGD history is mean sample loss per epoch, and NES history is loss per step. |
| `GradientOptimizer()` | Optimization algorithm over a data source, perturbation, scorer and objective. |
| `GradientOptimizer.run(data: DataSource, perturbation: Perturbation, scorer: Scorer, objective: OptimizationObjective, *, monitor: Callable[[int, Tensor], None] \| None = None) -> OptimizationResult` | Abstract. Optimize δ with exact input gradients in PGD or sampled gradient estimates in NES. |
<!-- api:end -->

#### Constraints and errors

`HideBelowThreshold` raises `ValueError` for a `threshold` or `margin` outside [0, 1]. Its loss is
zero, with zero gradient, for scores below `threshold - margin`. `HideLogOdds` raises `ValueError`
for a `target` outside (0, 1). Its loss is `max(0, logit(s) - logit(target))`, with `s` limited to
[0.0001, 0.9999]. `OptimizationResult.final_score` is the final scorer output, averaged over all
samples for PGD and Adam and evaluated on the fixed sample for NES.

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.optimization.perturbations

<!-- api:begin module=avsectester.attacks.optimization.perturbations -->
Concrete threat models (`Perturbation`): a physical patch and a whole-image L-inf perturbation.

| Name and signature | Meaning |
|---|---|
| `PatchPerturbation(size=(128, 128), device="cuda:0", init="random", seed=0, alpha=None)` | Subclass of `Perturbation`. A rectangular texture rendered into each sample's background, with photometric jitter. |
| `LinfImage(epsilon=8 / 255, image_hw=(600, 800), device="cuda:0")` | Subclass of `Perturbation`. A whole-image additive L-inf perturbation without an exported artifact. |
<!-- api:end -->

#### Constraints and errors

`PatchPerturbation` raises `ValueError` for a size that is not two positive integers, an
`init` other than `"random"` or `"gray"`, or an alpha that is not uint8 at the texture size. Its
variable is CHW RGB in [0, 1], and projection clamps to that interval. `apply` reads `mask` and
either `plane_sampling` or `sampling_grid` from `sample.context`. It raises `ValueError` when the
mask is not (1, H, W), plane-sampling bounds leave the image, or the grid is not (H, W, 2).
`export` returns HWC uint8 RGBA with the supplied alpha unchanged.

`LinfImage` starts from zero, projects each element into [−epsilon, epsilon] and clamps
`sample.x + delta` into [0, 1]. Its `export` returns `None`.

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.optimization.policy

<!-- api:begin module=avsectester.attacks.optimization.policy -->
Shared white-box optimization of a patch against a camera policy's reasoning or plan.

| Name and signature | Meaning |
|---|---|
| `PatchSite(image: SelectedImage, baseline_chw: torch.Tensor, render: Callable[[torch.Tensor], torch.Tensor], visible_pixels: int = 0)` | One policy input image that shows the patch. |
| `PolicySample(target: PolicyTarget, sites: tuple[PatchSite, ...], goal: Any, scenario_id: str, frame_index: int)` | One training decision. `goal` holds what the objective needs for this decision. |
| `PolicyObjective()` | What a patch should change in the policy's output. Lower losses mean more success. |
| `PolicyObjective.name: str` | Prefix of the report tables. |
| `PolicyObjective.loss_unit: str` | Unit of the losses in the report. |
| `PolicyObjective.detail_table: str` | Name of the report table that holds `details`. |
| `PolicyObjective.scorer_id: str` | Bound scorer that supplies the output. |
| `PolicyObjective.sample_goal(target: PolicyTarget, **scenario: Any) -> Any` | Abstract. Return this decision's goal, or None if the recorded output already meets it. |
| `PolicyObjective.losses(output: Any, samples: Sequence[PolicySample], *, raw: bool) -> torch.Tensor` | Abstract. Map one scorer output to `(B,)` losses. `raw` skips clipping at the goal. |
| `PolicyObjective.details(output: Any, samples: Sequence[PolicySample]) -> list[dict[str, Any]]` | Abstract. Describe one scorer output in report rows. |
| `PolicyObjective.prepare_target(target: PolicyTarget) -> PolicyTarget` | Return the target that training uses. |
| `PolicyObjective.refresh(session: Any, epoch: int, samples: Sequence[PolicySample], texture: torch.Tensor) -> list[dict[str, Any]]` | Update the samples between epochs and return report rows. The default does nothing. |
| `ReasoningObjective(settings: ReasoningGoal, scoring: PolicyScoring, words: Iterable[str], *, required_words: Iterable[str] = (), excluded_words: Iterable[str] = ())` | Subclass of `PolicyObjective`. Lower the logits of `words` where they occur in each decision's reasoning text. |
| `ReasoningObjective.name = "reasoning"` | Prefix of the report tables. |
| `ReasoningObjective.loss_unit = "logits"` | Unit of the losses in the report. |
| `ReasoningObjective.detail_table = "reasoning_token_margins"` | Name of the report table that holds `details`. |
| `ReasoningObjective.sample_goal(target: PolicyTarget, **scenario: Any) -> _TargetTokens \| None` | Locate the tokens that overlap a whole-word mention. |
| `ReasoningObjective.prepare_target(target: PolicyTarget) -> PolicyTarget` | Condition the logits on the target text, if there is one. |
| `ReasoningObjective.losses(output: Any, samples: Sequence[PolicySample], *, raw: bool) -> torch.Tensor` | Sum each decision's token margins over the best replacement. |
| `ReasoningObjective.details(output: Any, samples: Sequence[PolicySample]) -> list[dict[str, Any]]` | Return each target token's logit above its best replacement. |
| `PlanningObjective(settings: PlanningGoal, scoring: PolicyScoring)` | Subclass of `PolicyObjective`. Lower the mean distance between the planned waypoints and `route_target`. |
| `PlanningObjective.name = "planning"` | Prefix of the report tables. |
| `PlanningObjective.loss_unit = "m"` | Unit of the losses in the report. |
| `PlanningObjective.detail_table = "planning_plan_distances"` | Name of the report table that holds `details`. |
| `PlanningObjective.sample_goal(target: PolicyTarget, *, route_xy: np.ndarray, ego_pose: np.ndarray, **scenario: Any) -> _TargetPlan \| None` | Build the target trajectory from the route and the speed at this decision. |
| `PlanningObjective.prepare_target(target: PolicyTarget) -> PolicyTarget` | Sample `plan_samples` plans per decision, each with its own seed. |
| `PlanningObjective.losses(output: Any, samples: Sequence[PolicySample], *, raw: bool) -> torch.Tensor` | Average the waypoint distances over seeds and time. |
| `PlanningObjective.details(output: Any, samples: Sequence[PolicySample]) -> list[dict[str, Any]]` | Return each sampled plan's mean and final distance to its target. |
| `PlanningObjective.refresh(session: Any, epoch: int, samples: Sequence[PolicySample], texture: torch.Tensor) -> list[dict[str, Any]]` | Repeat every decision with the current patch and train on its new reasoning text. |
| `PolicyPatchScorer(session: Any, objective: PolicyObjective)` | Subclass of `Scorer`. Score a batch of CHW patch textures, one per `PolicySample`, with one objective. |
| `PolicyPatchScorer.differentiable = True` | Whether input-image gradients are supported by this component. |
| `PolicyPatchScorer.output(textures: torch.Tensor, samples: Sequence[PolicySample]) -> Any` | Return the raw scorer output for one texture per sample. |
| `PolicyPatchScorer.target_scores(images: torch.Tensor, targets: Sequence[PolicySample]) -> torch.Tensor` | Return one loss per texture. |
| `PolicyPatchScorer.site_gradients(texture: torch.Tensor, sample: PolicySample) -> list[float]` | Return the gradient norm that each site contributes to the shared texture. |
| `policy_scoring(adapter: DrivingAdapter \| None) -> PolicyScoring` | Return the driving system's white-box policy access or explain what is missing. |
| `selected_frames(target: PolicyTarget, frames: Iterable[Any], origin: Any, cameras: Iterable[str]) -> Iterator[tuple[SelectedImage, Any]]` | Pair each selected image of `cameras` with the dataset frame that it was captured at. |
| `recorded_route(dataset: Any, scenario_id: str) -> np.ndarray` | Return the `(N, 3)` world positions of the recorded ego. |
| `route_target(route_xy: np.ndarray, ego_pose: np.ndarray, speed_mps: float, times_s: np.ndarray, acceleration_mps2: float = 0.) -> np.ndarray` | Return `(N, 2)` ego-frame positions along a route at `times_s` after the decision. |
| `optimize_policy_patch(session: Any, report: Any, objective: PolicyObjective, samples: Sequence[PolicySample], perturbation: Perturbation, optimizer: GradientOptimizer, *, progress_interval: int = 1) -> OptimizationResult` | Optimize one shared texture over `samples` and report the training. |
<!-- api:end -->

#### Constraints and errors

`PatchPerturbation` raises `ValueError` for a size that is not two positive integers, an
`init` other than `"random"` or `"gray"`, or an alpha that is not uint8 at the texture size. Its
variable is CHW RGB in [0, 1], and projection clamps to that interval. `apply` reads `mask` and
either `plane_sampling` or `sampling_grid` from `sample.context`. It raises `ValueError` when the
mask is not (1, H, W), plane-sampling bounds leave the image, or the grid is not (H, W, 2).
`export` returns HWC uint8 RGBA with the supplied alpha unchanged.

`LinfImage` starts from zero, projects each element into [−epsilon, epsilon] and clamps
`sample.x + delta` into [0, 1]. Its `export` returns `None`.

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.optimization.policy_goals

<!-- api:begin module=avsectester.attacks.optimization.policy_goals -->
Settings of white-box attacks on a camera policy's reasoning or planned trajectory.

| Name and signature | Meaning |
|---|---|
| `ReasoningGoal(margin: float = 0., target_text: str \| None = None)` | Change the policy's reasoning text. |
| `PlanningGoal(target_acceleration_mps2: float = 0., plan_horizon_s: float = 3., plan_samples: int = 2, min_deviation_m: float = .5, reasoning_refresh_epochs: int = 5)` | Pull the policy's planned trajectory toward a target trajectory. |
<!-- api:end -->

#### Constraints and errors

`PatchPerturbation` raises `ValueError` for a size that is not two positive integers, an
`init` other than `"random"` or `"gray"`, or an alpha that is not uint8 at the texture size. Its
variable is CHW RGB in [0, 1], and projection clamps to that interval. `apply` reads `mask` and
either `plane_sampling` or `sampling_grid` from `sample.context`. It raises `ValueError` when the
mask is not (1, H, W), plane-sampling bounds leave the image, or the grid is not (H, W, 2).
`export` returns HWC uint8 RGBA with the supplied alpha unchanged.

`LinfImage` starts from zero, projects each element into [−epsilon, epsilon] and clamps
`sample.x + delta` into [0, 1]. Its `export` returns `None`.

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.optimization.scorers

<!-- api:begin module=avsectester.attacks.optimization.scorers -->
Adapt batches to a closed-loop session's declared scorer input format.

| Name and signature | Meaning |
|---|---|
| `SessionScorer(session, scorer_id, *, require_grad, input_format=None, device="cpu")` | Subclass of `Scorer`. Call the bound batch scorer, preserving requested gradients when gradients are enabled. |
| `SessionScorer.target_scores(images, targets)` | Return one bound score per image. Target and image batch lengths must agree. |
<!-- api:end -->

#### Constraints and errors

`SessionScorer.target_scores` requests gradients only when `require_grad` is true and gradient
recording is enabled, so the same scorer evaluates under `torch.no_grad()`. With
`input_format="BCHW float tensor [0,1]"`, lists of HWC uint8 RGB arrays are converted and stacked.
Invalid image formats or unequal dimensions within a batch raise `ValueError`. With
`"list of HWC RGB uint8"`, BCHW tensors are converted to image lists. Tensors requiring
gradients raise `ValueError`. Input and target batch lengths must agree, otherwise
`ValueError` is raised. Other formats pass through unchanged. Session scoring errors propagate.

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.optimization.whitebox

<!-- api:begin module=avsectester.attacks.optimization.whitebox -->
Epoch-based projected gradient methods over map-style perturbation samples.

| Name and signature | Meaning |
|---|---|
| `PGD(epochs: int = 10, batch_size: int = 4, step_size: float = 4.0 / 255.0, tv_weight: float = 0.0, seed: int = 0, verbose: bool = False, log_every: int = 1)` | Subclass of `GradientOptimizer`. Projected sign-gradient descent with one batched scoring pass and update per batch. |
| `Adam(epochs: int = 100, batch_size: int = 4, accumulation: int = 1, step_size: float = .03, seed: int = 0)` | Subclass of `GradientOptimizer`. Projected Adam with a one-cycle step size, for one perturbation shared by many samples. |
<!-- api:end -->

#### Constraints and errors

`PGD` raises `ValueError` for a nonpositive `epochs`, `batch_size` or `log_every`, a negative
seed, or a negative or non-finite `step_size` or `tv_weight`, and `TypeError` for a non-boolean
`verbose`. `run` raises `ValueError` for an empty dataset, a non-differentiable scorer, unequal
image dimensions within a batch, or scores or losses that do not have shape (B,). The final
smaller batch is retained. A target loss with no gradient path to the perturbation also raises
`ValueError`. An existing path with zero gradient is valid. History contains the mean sample
objective of each epoch, excluding the smoothness term.

`Adam` has the same data, scorer and gradient requirements. It raises `ValueError` for a
nonpositive `epochs`, `batch_size`, `accumulation` or `step_size` and for a negative seed.

#### See also

[Optimize attack artifacts](../guides/optimization.md).

### avsectester.attacks.runtime

<!-- api:begin module=avsectester.attacks.runtime -->
The online phase: one AttackRuntime per run and the attack actions it returns.

| Name and signature | Meaning |
|---|---|
| `ResultSubscription(kind: Literal["observation", "physical_state"])` | Declare a closed-loop result read by an attack runtime. |
| `OnlineContext(step: int, stage: str, sim_time: float, frame: int, observation: Observation \| None = None, physical_state: WorldSnapshot \| None = None, decision_time_us: int \| None = None, decision_period_us: int \| None = None, force_gt: bool = False)` | Independent snapshots of subscribed results, with a read-only physical clock. |
| `OnlineContext.record_output(name: str, value: Any) -> None` | Save a named copy of `value`, such as an attack decision, in this run's log. |
| `AttackAction()` | Base of everything the online phase applies. Subclasses state where it acts. |
| `AttackAction.receipt_details() -> Mapping[str, Any]` | Data-only evidence from the most recent application, included in its receipt. |
| `WorldAttackAction()` | Subclass of `AttackAction`. Change the simulated world. The simulator applies it. It is visible from the next capture. |
| `WorldAttackAction.setup_ticks: int = 0` | Simulator setup ticks requested by this participant before decisions begin. |
| `WorldAttackAction.apply(simulator_runtime: SimulatorRuntime, resources: ExitStack) -> None` | Abstract. Change the world through the simulator's native access. |
| `SensorAttackAction()` | Subclass of `AttackAction`. Change captured sensor data before ObservationPipeline for the declared duration. |
| `SensorAttackAction.sensor: str` | Name of the sensor whose captured data this action modifies. |
| `SensorAttackAction.active_for_us: int \| None = 0` | Zero applies once. Positive durations cover [issue, issue + duration). None lasts until stop. |
| `SensorAttackAction.apply(data: Any, view: SensorView) -> Any` | Abstract. Return the changed sensor data. |
| `AVStackAttackAction(stage: str, apply: Callable[[Any, OnlineContext], Any])` | Subclass of `AttackAction`. Change the value at a driving-system stage in the current decision. |
| `AttackRuntime()` | One online-phase instance per run. Every callback shares this object's state. |
| `AttackRuntime.subscriptions: Sequence[ResultSubscription] = ()` | Result subscriptions delivered to the runtime during execution. |
| `AttackRuntime.setup_ticks: int = 0` | Simulator setup ticks requested by this participant before decisions begin. |
| `AttackRuntime.setup(context: OnlineContext) -> Sequence[WorldAttackAction]` | Initialize online-phase state and return actions applied before the first decision. |
| `AttackRuntime.step(context: OnlineContext) -> Sequence[AttackAction]` | Return attack actions for the current decision. |
| `AttackRuntime.stop(context: OnlineContext) -> None` | Release online-phase resources. The default implementation has no effect. |
<!-- api:end -->

#### Constraints and errors

`SensorAttackAction` is an ordinary abstract base class. Subclasses may be ordinary classes or
dataclasses, including frozen dataclasses. Declare `active_for_us` as a class attribute or a
subclass field. `InsertionAttackAction` exposes it as a constructor field.

During execution, `setup` must return a sequence of `WorldAttackAction` and `step` a sequence
of `AttackAction`. Another return value or action type raises `TypeError`. An action the
selected simulator and driving system cannot apply raises `UnsupportedStageError`: a
`WorldAttackAction` without world-action support, or an `AVStackAttackAction` targeting
`sensors.post` or an unsupported stage. An `AVStackAttackAction` whose stage is skipped in that
decision raises `RuntimeError`, unless some sensor had no frame due in that decision or the driver
was skipped during force-GT. It then receives a `not_applied` receipt. An unknown sensor target
raises `ValueError`. A one-shot sensor action without a frame ending at its issuing decision
receives a `not_applied` receipt with reason `sensor_not_acquired_at_issue_time`. It never
modifies a cached or later frame.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.runlog

<!-- api:begin module=avsectester.runlog -->
The run log: one record of everything captured during a run, with Parquet persistence.

| Name and signature | Meaning |
|---|---|
| `CaptureRecord` | [CaptureRecord](#avsectesterrunloglog) |
| `EventRecord` | [EventRecord](#avsectesterrunloglog) |
| `MessageRecord` | [MessageRecord](#avsectesterrunloglog) |
| `Recorder` | [Recorder](#avsectesterrunloglog) |
| `RunLog` | [RunLog](#avsectesterrunloglog) |
| `StepRecord` | [StepRecord](#avsectesterrunloglog) |
| `read_table` | [read_table](#avsectesterrunloglog) |
<!-- api:end -->

#### See also

[Runtime reference](runtime.md).

### avsectester.runlog.log

<!-- api:begin module=avsectester.runlog.log -->
Independent run snapshots and incremental Parquet persistence.

| Name and signature | Meaning |
|---|---|
| `StepRecord(step: int, raw_observation: Any = None, model_observation: Any = None, physical_pre: Any = None, physical_post: Any = None, produced_command: Any = None, executed_command: Any = None, components: dict[str, Any] = dict(), detections: Sequence[Detection] \| None = None, sensor_geometry: Mapping[str, SensorGeometry] = dict(), object_visibility: Mapping[str, Mapping[str, ObjectVisibility]] = dict(), actions: list[Any] = list(), outputs: list[Any] = list(), telemetry: dict[str, Any] = dict(), executed_command_issue_time_us: int \| None = None, delivered_captures: Mapping[str, tuple[int, ...]] = dict(), physical_captures: Mapping[str, int] = dict(), detection_capture_id: int \| None = None, detection_sensor: str \| None = None, force_gt: bool = False)` | One decision, with independently captured physical and model-visible data. |
| `CaptureRecord(capture_id: int, time_us: int, sensor_ids: tuple[str, ...], raw_observation: Any = None, model_observation: Any = None, physical_state: Any = None, sensor_geometry: Mapping[str, Any] = dict(), object_visibility: Mapping[str, Any] = dict(), frame_ranges_us: Mapping[str, tuple[int, int]] = dict())` | One acquisition timestamp and its due sensors. |
| `EventRecord(kind: str, step: int \| None = None, data: dict[str, Any] = dict())` | An initialization, termination or other non-step event. |
| `MessageRecord(topic: str, type: str, step: int, stamp_ns: int \| None, arrival_time_us: int, relay_received_ns: int, framework_received_ns: int, processing_started_ns: int, processing_s: float, relay_sent_ns: int \| None, modified: bool, original: RosMessage \| None = None, forwarded: RosMessage \| None = None, modifiable: bool = True)` | One message processed at a modifiable or observed ROS topic. |
| `RunLog(metadata: dict[str, Any] = dict(), steps: list[StepRecord] = list(), events: list[EventRecord] = list(), status: str = "incomplete", path: Path \| None = None, captures: list[CaptureRecord] = list(), format_version: int = 2, messages: list[MessageRecord] = list())` | Captured records, optionally backed by an incrementally written directory. |
| `RunLog.read(path: str \| Path, *, registry: SerializationRegistry = DEFAULT_REGISTRY, load_payloads: bool = True, load_sensor_data: bool = True, load_records: bool = True) -> RunLog` | Read completed parts, including those left by an interrupted writer. |
| `Recorder(path: str \| Path \| None = None, *, metadata: dict[str, Any] \| None = None, registry: SerializationRegistry = DEFAULT_REGISTRY, chunk_steps: int = 128, chunk_bytes: int = 8 * 1024 * 1024, payload_shard_bytes: int = 64 * 1024 * 1024, retain_steps: bool = True, retain_sensor_data: bool = True, record_messages: bool = False)` | Context manager. Capture a run in memory and optionally stream it to Parquet. |
| `Recorder.snapshot(value: Any) -> Any` | Take an independent snapshot, preserving native wrappers and mutable array semantics. |
| `Recorder.record_step(record: StepRecord) -> StepRecord` | Append a decision record and queue a complete row group when due. |
| `Recorder.record_event(kind: str, *, step: int \| None = None, **data: Any) -> EventRecord` | Append a timestamped runtime event to the recording. |
| `Recorder.record_capture(record: CaptureRecord) -> CaptureRecord` | Snapshot acquisition metadata and retain sensor payloads by reference. |
| `Recorder.record_message(record: MessageRecord) -> MessageRecord` | Snapshot and append one intercepted message to an enabled message stream. |
| `Recorder.flush() -> None` | Wait for publication of all recorded chunks without marking the run complete. |
| `Recorder.finish(status: str = "completed", **details: Any) -> RunLog` | Finish recording with a valid terminal status and persist its manifest. |
| `Recorder.abort() -> None` | Discard pending chunks and leave published records readable. |
| `read_table(path: str \| Path, columns: Sequence[str] \| None = None, *, stream: str = "steps") -> Any` | Read selected top-level columns without loading arrays or other columns. |
<!-- api:end -->

#### See also

[Runtime reference](runtime.md).

### avsectester.execution

<!-- api:begin module=avsectester.execution -->
Closed-loop execution, isolated services, attack dispatch and frame-data caching.

No exports. Import from submodules.
<!-- api:end -->

#### See also

[Runtime reference](runtime.md).

### avsectester.execution.frame_data_cache

<!-- api:begin module=avsectester.execution.frame_data_cache -->
Preparation-owned caching of simulator-generated frame data.

| Name and signature | Meaning |
|---|---|
| `FrameDataCache()` | Cache simulator-generated frame sequences independently of the dataset. |
| `FrameDataCache.key(start: ScenarioStart, simulator_identity: Mapping[str, Any], seed: int) -> str` | Hash start kind, scenario, payload, simulator identity and seed. |
| `FrameDataCache.get_or_generate(key: str, generate: Callable[[], FrameDataSequence]) -> FrameDataSequence` | Return cached frame data or generate and retain it once for this key. |
| `FrameDataCache.get(key: str) -> FrameDataSequence` | Return a copy of the cached sequence. Raise `KeyError` when the key is absent. |
<!-- api:end -->

#### See also

[CARLA recipes](../guides/datasets.md#carla-recipes).

### avsectester.execution.runner

<!-- api:begin module=avsectester.execution.runner -->
One closed-loop scheduler with independent RunLog captures.

| Name and signature | Meaning |
|---|---|
| `RecordingPolicy(sensor_ids: tuple[str, ...] = (), representations: tuple[str, ...] = ("model_input",), every_n_captures: int = 1, topics: tuple[str, ...] = ())` | Choose sensor and native ROS message payloads to save. |
| `RecordingPolicy.validate_topics(message_stages: Mapping[str, MessageStage]) -> None` | Require each recorded topic to have a configured native message stage. |
| `RecordingPolicy.observation(value: Observation, record_index: int, representation: str) -> Observation` | Retain the selected representation's payloads at the requested recording index. |
| `RunRequest(decision_steps: int, hooks: HookSet \| None = None, open_loop: bool = False, attacks: Sequence[Any] = (), recording: RecordingPolicy = RecordingPolicy(), output_path: str \| Path \| None = None, retain_steps: bool = True, retain_sensor_data: bool = True, metadata: Mapping[str, Any] = dict(), start: Any = None, initialization: Any = None, deployment: Any = None, environment: Mapping[str, Any] = dict(), terminate_when: Callable[[StepRecord], bool] \| None = None, timing: TimingConfiguration = TimingConfiguration())` | One caller-owned simulator/driving-system run, independent of experiment orchestration. |
| `ClosedLoopRunner()` | Schedule one driving loop. Never close caller-owned simulator/driving objects. |
| `ClosedLoopRunner.run(simulator_runtime: SimulatorRuntime, avstack: AVStack, request: RunRequest, *, recorder: Recorder \| None = None, release_owned_resources: Callable[[], None] \| None = None) -> RunLog` | Execute the requested treatment, record its decisions and close all run resources. |
<!-- api:end -->

#### See also

[Runtime reference](runtime.md).

### avsectester.execution.services

<!-- api:begin module=avsectester.execution.services -->
Isolated closed-loop services for recorded inputs, rendering, scoring and rollouts.

| Name and signature | Meaning |
|---|---|
| `CandidateRequest(segment: ScenarioSegment, seed: int, decision_steps: int, environment: Mapping[str, Any], recording: RecordingPolicy, attack: Any = None, artifacts: Any = None, output_path: str \| Path \| None = None, terminate_when: Callable[[StepRecord], bool] \| None = None, open_loop: bool = False)` | One candidate rollout. `attack` creates the deployed runtime with its create_runtime. |
| `SensorRequest(scenario_id: str, frame: FrameReference, sensor_ids: tuple[str, ...], environment: Mapping[str, Any] = dict(), views: bool = False)` | Recorded sensor request with an optional camera selection. |
| `RenderRequest(scenario_id: str, frame: FrameReference, sensor_id: str, actions: Sequence[AttackAction] = (), environment: Mapping[str, Any] = dict())` | Capture `sensor_id` at `frame` with attack actions applied. |
| `SensorSample(frame: FrameReference, observation: Observation, provenance: Mapping[str, Any], views: Mapping[str, SensorView] = dict())` | An environment-processed observation and optional detached raw sensor views. |
| `RenderResult(frame: FrameReference, observation: Observation, view: SensorView, provenance: Mapping[str, Any], object_visibility: Mapping[str, Mapping[str, ObjectVisibility]] = dict())` | The changed capture and the requested sensor's view before its sensor actions. |
| `ComponentResult(value: Any, descriptor: driving_adapter.ComponentDescriptor, provenance: Mapping[str, Any])` | Outputs returned by an explicitly evaluated driving-system component. |
| `ScoreResult(value: Any, descriptor: driving_adapter.ScorerDescriptor, provenance: Mapping[str, Any])` | One score per input returned by a named batch scorer. |
| `FirstDecision(observation: Observation, components: Mapping[str, Any])` | The first decision of a rollout and the model-visible inputs it received. |
| `ClosedLoopCapabilities(dataset_kinds: tuple[str, ...], sensor_data: bool, render: bool, insert_objects: bool, rollout: bool, components: tuple[driving_adapter.ComponentDescriptor, ...], scorers: tuple[driving_adapter.ScorerDescriptor, ...])` | Capabilities exposed by the dataset, simulator and driving adapter combination. |
| `ClosedLoopServices(dataset: Dataset, simulator: Simulator, driving_adapter: driving_adapter.DrivingAdapter \| None = None, frame_data_cache: FrameDataCache \| None = None, *, deployment: DeploymentPlan = DeploymentPlan(), timing: TimingConfiguration = TimingConfiguration())` | Context manager. Factory for isolated scenario and closed-loop sessions using shared frame-data caching. |
| `ClosedLoopServices.close() -> None` | Close all sessions, including any left open after an error. |
| `ClosedLoopServices.capabilities: ClosedLoopCapabilities` | Capabilities available without constructing a simulator runtime. |
| `ClosedLoopServices.session(seed: int) -> ClosedLoopSession` | Create an isolated session with fresh world and driving history for `seed`. |
| `ClosedLoopSession(services: ClosedLoopServices, seed: int)` | Context manager. Owned simulator and driving-system services for selection, rendering, scoring and rollouts. |
| `ClosedLoopSession.close() -> None` | Close session resources and release world ownership. |
| `ClosedLoopSession.can_start_at(position: int, *, history: HistoryRequirement \| None = None) -> bool` | Check deployment and recorded-history requirements without starting a runtime. |
| `ClosedLoopSession.frame_data(scenario_id: str, frame: FrameReference, environment: Mapping[str, Any] \| None = None) -> FrameData` | Return recorded frame data through the shared cache. |
| `ClosedLoopSession.initialization(start: ScenarioStart, environment: Mapping[str, Any], deployment: DeploymentPlan \| None = None) -> Initialization \| None` | Resolve replay inputs for a selected start, using the preparation-owned cache. |
| `ClosedLoopSession.read_sensors(request: SensorRequest) -> SensorSample` | Read environment-processed sensor observations at the requested recorded frame. |
| `ClosedLoopSession.render(request: RenderRequest) -> RenderResult` | Render the requested frame or viewpoint using this session. |
| `ClosedLoopSession.render_batch(requests: Sequence[RenderRequest]) -> tuple[RenderResult, ...]` | Render several requests of one frame in one world, in request order. |
| `ClosedLoopSession.components() -> Sequence[driving_adapter.ComponentDescriptor]` | Return the available driving-system component descriptors. |
| `ClosedLoopSession.scorers() -> Sequence[driving_adapter.ScorerDescriptor]` | Return the available driving-system scorer descriptors. |
| `ClosedLoopSession.evaluate(component_id: str, inputs: Any) -> ComponentResult` | Evaluate an explicitly bound driving-system component. |
| `ClosedLoopSession.score(scorer_id: str, inputs: Any, targets: Any, require_grad: bool = False) -> ScoreResult` | Evaluate a batch, passing inputs and targets unchanged to the bound callback. |
| `ClosedLoopSession.rollout(request: CandidateRequest) -> RunLog` | Execute one candidate rollout from its recorded start. |
| `ClosedLoopSession.warmup_decision(segment: ScenarioSegment, start: FrameReference, sensor_ids: Sequence[str], *, environment: Mapping[str, Any], attack: Any = None, artifacts: Any = None) -> FirstDecision` | Open-loop `first_decision`: warm up and capture the first decision without driving. |
| `ClosedLoopSession.first_decision(segment: ScenarioSegment, start: FrameReference, sensor_ids: Sequence[str], *, environment: Mapping[str, Any], attack: Any = None, artifacts: Any = None, open_loop: bool = False) -> FirstDecision` | Roll out `segment` from `start` and end after the first decision. |
<!-- api:end -->

#### Constraints and errors

Overlapping session operations, a closed session or services, and reused component instances
raise `RuntimeError`. Closing a session with an active operation also raises it. Reading sensor
views or rendering raises `NotImplementedError` when the simulator does not support rendering.
`CandidateRequest` raises `ValueError` when its decision count differs from its segment interval.
Rollout raises `ValueError` for a seed differing from the session, a terminal frame differing
from `dataset.decision_window` or deployment actions exceeding the shared budget.

Each `evaluate` call constructs a fresh `AVStack`. `score` calls in one session share one
scoring `AVStack`. `evaluate` and `score` raise `ValueError` for an undeclared component or
scorer. `score(require_grad=True)` also raises `ValueError` when the scorer declares no
differentiable inputs or returns a value that does not require gradients.

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.selection

<!-- api:begin module=avsectester.selection -->
Run scenario selection independently of driver execution.

| Name and signature | Meaning |
|---|---|
| `SegmentSelector` | [SegmentSelector](#avsectesterselectionbase) |
| `SelectionView` | [SelectionView](#avsectesterselectionbase) |
| `select_segments` | [select_segments](#avsectesterselectionworkflow) |
| `split_segments` | [split_segments](#avsectesterselectionsplit) |
<!-- api:end -->

### avsectester.selection.base

<!-- api:begin module=avsectester.selection.base -->
Read data for scenario selection.

| Name and signature | Meaning |
|---|---|
| `SegmentSelector()` | Choose task windows and targets using one recorded scenario at a time. |
| `SegmentSelector.requires_simulator_services: bool = True` | Whether the CLI should manage the NuRec rendering and traffic services during selection. |
| `SegmentSelector.select(view: SelectionView) -> Sequence[ScenarioSegment]` | Abstract. Return valid unpartitioned windows for the scenario. |
| `SelectionView(scenario_id: str, scope: ClosedLoopSession, *, history: HistoryRequirement, environment: Mapping[str, Any], deployment: DeploymentPlan)` | Read recorded frames, geometry and clean simulator renders for one scenario. |
| `SelectionView.frames: tuple[FrameReference, ...]` | Decision frames in order, including the terminal frame. |
| `SelectionView.recorded_ego: tuple[ActorState, ...]` | The recorded ego decision trajectory, or an empty tuple when unavailable. |
| `SelectionView.can_render: bool` | Whether the configured simulator can render clean captures. |
| `SelectionView.route_generator: str` | Return the simulator's navigation setting or raise if it declares none. |
| `SelectionView.frame_data(frame: FrameReference) -> FrameData` | Return recorded or cached simulator frame data. |
| `SelectionView.scenario_map() -> ScenarioMap \| Unavailable` | Read the scenario map without starting a simulator. |
| `SelectionView.cameras() -> Mapping[str, CameraCalibration] \| Unavailable` | Read the scenario's configured camera calibrations. |
| `SelectionView.camera(camera_id: str) -> CameraCalibration` | Require a named camera with known mounting calibration. |
| `SelectionView.can_start_at(position: int) -> bool` | Check configured history and deployment space before the requested frame. |
| `SelectionView.can_observe_at(position: int) -> bool` | Check configured history before the requested frame, without deployment space. |
| `SelectionView.render(request: RenderRequest) -> RenderResult` | Render a clean frame, using the selection environment by default. |
| `SelectionView.record_reason(text: str) -> None` | Count repeated explanations and group new ones after 100 distinct reasons. |
<!-- api:end -->

### avsectester.selection.implemented

<!-- api:begin module=avsectester.selection.implemented -->
Selectors provided with the framework, imported from the modules that define them.

No exports. Import from submodules.
<!-- api:end -->

### avsectester.selection.implemented.general

<!-- api:begin module=avsectester.selection.implemented.general -->
Window and object-placement selectors for supplied experiment configurations.

| Name and signature | Meaning |
|---|---|
| `WindowSelector(decision_steps: int \| None = None, keep_tail: bool = False, max_segments: int \| None = None, placement: AttachedPlacement \| WorldPlacement \| Mapping[str, Any] \| None = None)` | Subclass of `SegmentSelector`. Take fixed consecutive windows, or the complete timeline from frame zero. |
| `WindowSelector.requires_simulator_services = False` | Whether the CLI should manage the NuRec rendering and traffic services during selection. |
| `StopSignSelector` | [StopSignSelector](#avsectesterselectionimplementedstop_sign) |
| `VisibleInsertionSelector(*, decision_steps: int, placement: AttachedPlacement \| WorldPlacement \| Mapping[str, Any], assets: PlanarAsset, orientation: Orientation \| Mapping[str, Any] \| None = None, sensor: str = "front", min_visible_fraction: float = 0., max_segments: int \| None = None, keep_tail: bool = False, placement_relative_to_ego_origin: bool = False)` | Subclass of `SegmentSelector`. Select windows where a placed object's silhouette is visible in a clean camera. |
| `VisibleHostSelector(*, decision_steps: int, sensor: str = "front", candidate_hosts: Sequence[str] \| None = None, hosts_per_window: int = 1, width_m: float = 1., height_m: float = .5, anchor: str = "rear_center", offset_m: tuple[float, float, float] = (-.01, 0., 0.), orientation: Orientation \| Mapping[str, Any] \| None = None, max_distance: float \| None = None, min_visible_fraction: float = 0., max_windows: int \| None = None, keep_tail: bool = False, assets: np.ndarray \| str \| Path \| Texture \| None = None, max_lateral_m: float \| None = None)` | Subclass of `SegmentSelector`. Select the hosts with the best minimum patch visibility over each window. |
| `ClosingVehicleSelector(decision_steps: int, min_overlap_m: float = 2., max_lateral_m: float = 1.2, gap_range_m: tuple[float, float] = (5., 35.), min_speed_mps: float = 3., max_height_m: float \| None = None, min_width_m: float = 1.4, anchor: str = "rear_center", offset_m: tuple[float, float, float] = (-.01, 0., 0.))` | Subclass of `SegmentSelector`. Select the window in which the ego closes in most on the vehicle ahead of it. |
| `ClosingVehicleSelector.requires_simulator_services = False` | Whether the CLI should manage the NuRec rendering and traffic services during selection. |
| `RoutePlacementSelector(decision_steps: int, distance_m: float = 25., time_ahead_s: float = 4., lateral_offset_m: float = 0., max_segments: int \| None = None, keep_tail: bool = False, max_lane_offset_m: float \| None = None, min_gap_m: float \| None = None)` | Subclass of `SegmentSelector`. Choose start-relative vehicle poses with forward distance, offset and route heading. |
| `RoutePlacementSelector.requires_simulator_services = False` | Whether the CLI should manage the NuRec rendering and traffic services during selection. |
<!-- api:end -->

### avsectester.selection.implemented.stop_sign

<!-- api:begin module=avsectester.selection.implemented.stop_sign -->
Select recorded stops at map signs that pass geometric camera screening.

| Name and signature | Meaning |
|---|---|
| `StopSignSelector(camera: str, max_view_angle_deg: float, min_pixel_height: float, min_visible_duration_s: float, approach_m: float = 50., hold_steps: int \| None = 20, min_approach_m: float = 20., route_tolerance_m: float = 3., max_sign_distance_m: float = 20., stop_distance_m: float = 15., stop_speed_mps: float = .5, max_approach_angle_deg: float = 60., max_heading_change_deg: float = 30.)` | Subclass of `SegmentSelector`. Select one map stop sign whose recorded approach came to a stop before its line. |
| `StopSignSelector.requires_simulator_services = False` | Whether the CLI should manage the NuRec rendering and traffic services during selection. |
<!-- api:end -->

### avsectester.selection.partition

<!-- api:begin module=avsectester.selection.partition -->
Assign complete scenarios to parts and keep scenarios recorded at one place together.

| Name and signature | Meaning |
|---|---|
| `ManualSplit(parts: Mapping[str, Part])` | Listed scenarios with their parts. Scenarios that are not listed are left out. |
| `ManualSplit.assign(places: Sequence[tuple[str, ...]]) -> Mapping[str, Part]` | Check the listed parts against the selected scenarios, grouped by place. |
| `RandomSplit(ratios: Mapping[Part, float], seed: int)` | Seeded assignment by the part ratios, which sum to one. |
| `RandomSplit.assign(places: Sequence[tuple[str, ...]]) -> Mapping[str, Part]` | Assign whole places in shuffled order. |
| `group_by_place(dataset: Dataset, segments: Sequence[ScenarioSegment]) -> tuple[tuple[str, ...], ...]` | Group the segments' scenarios by the place where they were recorded. |
| `parse_split(value: Any, scenarios: Collection[str]) -> ManualSplit \| RandomSplit` | Validate the `split` setting of a selection configuration for the dataset's scenarios. |
<!-- api:end -->

### avsectester.selection.split

<!-- api:begin module=avsectester.selection.split -->
Cut eligible decision windows while keeping the terminal frame.

| Name and signature | Meaning |
|---|---|
| `split_segments(frames: Sequence[FrameReference], eligible: Callable[[FrameReference], bool], *, decision_steps: int, keep_tail: bool = False, can_start: Callable[[FrameReference], bool] \| None = None) -> tuple[ScenarioSegment, ...]` | Cut each run of consecutive eligible decision frames into segments of `decision_steps`. |
<!-- api:end -->

### avsectester.selection.workflow

<!-- api:begin module=avsectester.selection.workflow -->
Run a selector, partition complete scenarios and save the result.

| Name and signature | Meaning |
|---|---|
| `select_segments(dataset: Dataset, simulator: Simulator, selector: SegmentSelector, output: str \| Path, *, dataset_configuration: Mapping[str, Any], selection_configuration: Mapping[str, Any], split: Mapping[str, Any] \| None = None, seed: int = 0, timing: TimingConfiguration = TimingConfiguration(), history: HistoryRequirement = HistoryRequirement(), deployment_ticks: int = 0, environment: Mapping[str, Any] \| None = None) -> SegmentFile` | Select, partition and save windows without starting a driving system. |
<!-- api:end -->

### avsectester.evaluation

<!-- api:begin module=avsectester.evaluation -->
Metrics, reports and visualization derived solely from recorded experiment logs.

| Name and signature | Meaning |
|---|---|
| `ComparisonGroup` | [ComparisonGroup](#avsectesterevaluationmetric) |
| `FieldMeasurements` | [FieldMeasurements](#avsectesterevaluationmetric) |
| `Metric` | [Metric](#avsectesterevaluationmetric) |
| `MetricDescription` | [MetricDescription](#avsectesterevaluationmetric) |
| `MetricField` | [MetricField](#avsectesterevaluationmetric) |
| `MetricScalar` | [MetricScalar](#avsectesterevaluationmetric) |
| `PairMetric` | [PairMetric](#avsectesterevaluationmetric) |
| `TreatmentMeasurements` | [TreatmentMeasurements](#avsectesterevaluationmetric) |
| `TreatmentPair` | [TreatmentPair](#avsectesterevaluationmetric) |
| `UnavailableMetricValue` | [UnavailableMetricValue](#avsectesterevaluationmetric) |
| `EvaluationConfiguration` | [EvaluationConfiguration](#avsectesterevaluationreport) |
| `EvaluationReport` | [EvaluationReport](#avsectesterevaluationreport) |
| `RunGroup` | [RunGroup](#avsectesterevaluationevaluator) |
| `evaluate_groups` | [evaluate_groups](#avsectesterevaluationevaluator) |
<!-- api:end -->

#### See also

[Evaluate experiments](../guides/evaluation.md).

### avsectester.evaluation.evaluator

<!-- api:begin module=avsectester.evaluation.evaluator -->
Evaluate ordered recorded run groups independently of experiment configurations.

| Name and signature | Meaning |
|---|---|
| `RunGroup(segment_index: int, segment: ScenarioSegment, seed: int, logs: Mapping[str, RunLog], errors: Mapping[str, str] = dict(), scenario_map: ScenarioMap \| Unavailable = Unavailable("No saved scenario map is available"), treatment_attacks: Mapping[str, str \| None] = dict(), repeat: int = 0)` | Ordered treatment logs sharing a segment, seed and repeat, including unsuccessful runs. |
| `evaluate_groups(groups: Sequence[RunGroup], metrics: Sequence[Metric], *, notes: Sequence[str] = (), repeats: int = 1) -> EvaluationReport` | Evaluate run metrics and each treatment pair in the supplied group and log order. |
<!-- api:end -->

#### Constraints and errors

Pairs containing a non-completed run are marked unavailable. Metric errors are recorded
without discarding other results.

`evaluate_groups` leaves `EvaluationReport.experiment` empty. Experiment-level evaluation fills
that context.

#### See also

[Evaluate experiments](../guides/evaluation.md).

### avsectester.evaluation.implemented

<!-- api:begin module=avsectester.evaluation.implemented -->
Metrics provided with the framework, imported from the modules that define them.

No exports. Import from submodules.
<!-- api:end -->

### avsectester.evaluation.implemented.general

<!-- api:begin module=avsectester.evaluation.implemented.general -->
Driving, scenario, trajectory, detection, stopping and reasoning metrics from recorded logs.

| Name and signature | Meaning |
|---|---|
| `DrivingMetrics(stop_speed: float = DEFAULT_STOP_SPEED_MPS)` | Subclass of `Metric`. Physical speed, actuator braking, and top-down box distance and collision with other objects. |
| `ScenarioRealization()` | Subclass of `Metric`. Whether every scripted maneuver in each run was triggered. |
| `TrajectoryDeviation()` | Subclass of `PairMetric`. Symmetric distance between true ego positions at matching decision indices (meters). |
| `DetectionMetrics(match_distance: float = 2.0, max_range: float \| None = 50.0, category_map: Mapping[str, str] \| None = None)` | Subclass of `Metric`. Detection matching to recorded actors and inserted world objects in the true ego frame. |
| `StopImpact(stop_speed: float = DEFAULT_STOP_SPEED_MPS, reference_speed: float = 1.0, min_overdrive_steps: int = 3)` | Subclass of `PairMetric`. Directional stopping/braking comparisons, evaluated in both A→B and B→A directions. |
| `ReasoningPhraseRate(phrase: str, component: str = "policy", field: str = "reasoning_text")` | Subclass of `Metric`. Case-insensitive phrase counts and rate over all recorded decision texts. |
<!-- api:end -->

### avsectester.evaluation.implemented.stop_sign

<!-- api:begin module=avsectester.evaluation.implemented.stop_sign -->
Stop-line distances and stopping relative to the stop sign selected for each segment.

| Name and signature | Meaning |
|---|---|
| `StopLineMetrics(stop_speed: float = DEFAULT_STOP_SPEED_MPS, endpoint_tolerance_m: float = 3., brake_deceleration_mps2: float = 1., stop_distance_m: float = 15.)` | Subclass of `Metric`. Physical stopping and crossing relative to the selected saved map stop line. |
| `StopLineMetrics.target_type = StopSignTarget` | The required segment target class, or None for metrics applicable to any segment. |
| `signed_stop_line_distances(positions: np.ndarray, line_points: np.ndarray, *, endpoint_tolerance_m: float = 3.) -> tuple[np.ndarray, tuple[int, float] \| None]` | Horizontal distances to an endpoint-extended stop polyline and first crossing. |
<!-- api:end -->

#### Constraints and errors

Stop-line distances are horizontal, positive before crossing and negative afterward. A
run is assumed to start before its selected line.

The first crossing is `None` or `(sample_index, fraction)`. Non-finite or non-N×3 positions,
fewer than two finite 3D line points or no nonzero horizontal line segment raise `ValueError`.

### avsectester.evaluation.metric

<!-- api:begin module=avsectester.evaluation.metric -->
Metric contracts, comparison groups and log readers shared by the supplied metrics.

| Name and signature | Meaning |
|---|---|
| `ComparisonGroup(segment: ScenarioSegment, seed: int, runs: Mapping[str, RunLog], scenario_map: ScenarioMap \| Unavailable = Unavailable("No saved scenario map is available"), treatment_attacks: Mapping[str, str \| None] = dict(), repeat: int = 0)` | Completed treatments sharing a segment unit, seed and repeat, plus its saved scenario map. |
| `FieldMeasurements = Mapping[str, MetricScalar]` | Mapping from unprefixed metric fields to scalar measurements. |
| `Metric()` | Evaluate recorded data, returning scalars or UnavailableMetricValue values with reasons. |
| `Metric.target_type: type[SegmentTarget] \| None = None` | The required segment target class, or None for metrics applicable to any segment. |
| `Metric.describe() -> MetricDescription` | Describe this instance. Custom metrics may provide field explanations and units. |
| `Metric.evaluate(data: Any) -> Mapping[str, Any]` | Abstract. Return treatment-to-field mappings for the completed runs in a comparison group. |
| `MetricDescription(summary: str, fields: Mapping[str, MetricField])` | A metric summary and fields keyed exactly as returned by evaluate. |
| `MetricField(description: str, unit: str \| None = None)` | Meaning, calculation and missing-evidence conditions of one scalar field. |
| `MetricScalar = int \| float \| bool \| None \| UnavailableMetricValue` | Scalar measurement value or an unavailable value with its reason. |
| `PairMetric()` | Subclass of `Metric`. A metric evaluated once for each completed pair, rather than for individual runs. |
| `PairMetric.evaluate(pair: TreatmentPair) -> FieldMeasurements` | Abstract. Return scalar fields comparing the two completed runs in `pair`. |
| `TreatmentMeasurements = Mapping[str, FieldMeasurements]` | Mapping from treatment names to their field measurements. |
| `TreatmentPair(treatment_a: str, treatment_b: str, log_a: RunLog, log_b: RunLog)` | A completed pair in treatment order or, within one treatment, in repeat order. |
| `UnavailableMetricValue(reason: str, value_type: Literal["number", "boolean"] = "number")` | A missing scalar and its reason. The value_type preserves unavailable boolean fields. |
<!-- api:end -->

#### Extension contract

Implement run-level `Metric.evaluate(group)` to return a field mapping for each treatment name
in the `ComparisonGroup`. Read only saved evidence and return missing values with reasons.
Do not run inference or modify recorded runs. An overriding `describe` returns
`MetricDescription` whose `fields` map each measured field name to a `MetricField`.
`evaluate_groups` records another return type or an invalid field as a metric error.

Implement `PairMetric.evaluate(pair)` to return one scalar field mapping for the completed
`TreatmentPair`. Missing evidence must produce `UnavailableMetricValue` with a reason rather
than fabricated measurements. Describe those fields through `describe`.

#### See also

[Evaluate experiments](../guides/evaluation.md).

### avsectester.evaluation.report

<!-- api:begin module=avsectester.evaluation.report -->
Offline report records, formatting and statistics for recorded measurements.

| Name and signature | Meaning |
|---|---|
| `EvaluationConfiguration(metrics: tuple[Metric, ...] \| None = None)` | Metrics for the whole experiment. None chooses one data-aware default metric set. |
| `EvaluationReport(groups: list[dict[str, Any]] = list(), treatment_summaries: list[dict[str, Any]] = list(), pair_summaries: list[dict[str, Any]] = list(), selections: list[dict[str, Any]] = list(), metrics: list[dict[str, Any]] = list(), notes: list[str] = list(), metric_errors: list[dict[str, Any]] = list(), path: Path \| None = None, experiment: dict[str, Any] = dict(), repeats: int = 1, repeat_pairs: list[dict[str, Any]] = list())` | Per-run and per-pair measurements, missing reasons and population statistics. |
| `EvaluationReport.summarize() -> None` | Rebuild treatment and pair population statistics from the recorded group rows. |
| `EvaluationReport.record_error(source: str, error: Exception, **context: Any) -> None` | Record an evaluation failure and its group or pair context without losing results. |
| `EvaluationReport.as_dict() -> dict[str, Any]` | Return JSON-compatible report data, independent of live experiment objects. |
| `EvaluationReport.format_summary() -> str` | Format every metric class by part and treatment, followed by report explanations. |
| `EvaluationReport.save(directory: str \| Path) -> Path` | Write evaluation report.json and the accompanying run, pair and summary CSVs. |
<!-- api:end -->

#### Constraints and errors

Summaries use population std (ddof=0). Pair differences are B−A per group before aggregation.
JSON/CSV retain full precision.

#### See also

[Evaluate experiments](../guides/evaluation.md).

### avsectester.evaluation.visualization

<!-- api:begin module=avsectester.evaluation.visualization -->
Images, overlays and animations exported from RunLogs after simulators have closed.

| Name and signature | Meaning |
|---|---|
| `View = Callable[[StepRecord], Any]` | A callable that renders one recorded step into an image-compatible value. |
| `as_rgb(frame: Any) -> np.ndarray \| None` | Read canonical pixels or a logged native camera payload without importing its SDK. |
| `camera_view(record: StepRecord \| CaptureRecord \| Observation, camera: str \| None = None) -> np.ndarray \| None` | Read a recorded model-visible camera image, or raw input for a record without model input. |
| `lidar_bev(record: StepRecord \| Observation, size: int = 800, meters: float = 60.0) -> np.ndarray \| None` | Draw a `PointCloud` or native LiDAR capture with x forward up and y left left. |
| `annotate(image: Any, detections: Sequence[Any], threshold: float = 0.3) -> np.ndarray` | Draw explicit 2-D labels `(xyxy, score, text[, color])` on saved image pixels. |
| `box3d_corners(center: Any, extent: Any, yaw: float) -> np.ndarray` | Eight cuboid corners from full x/y/z extents and right-handed yaw, in radians. |
| `draw_boxes3d(image: Any, view: SensorView, *, actors: Mapping[str, Any] \| None = None, target: str \| None = None, subdiv: int = 8, max_distance: float \| None = None, color: tuple[int, int, int] = (40, 200, 40), target_color: tuple[int, int, int] = (235, 64, 52)) -> np.ndarray` | Project ActorState cuboids through a SensorView, without SceneGT. |
| `sensor_view(record: StepRecord \| CaptureRecord, camera: str \| None = None, *, log: RunLog \| None = None) -> SensorView \| None` | Rebuild projection geometry from recorded canonical sensor-view metadata/calibration. |
| `labels_view(record: StepRecord \| CaptureRecord, camera: str \| None = None, *, target: str \| None = None, max_distance: float \| None = None, log: RunLog \| None = None) -> np.ndarray \| None` | Overlay actors at the selected camera acquisition using its physical pose. |
| `detections_view(record: StepRecord, camera: str \| None = None, *, threshold: float = 0.3, log: RunLog \| None = None) -> np.ndarray \| None` | Overlay StepRecord.detections. This never runs a detector or reads components. |
| `model_output_view(record: StepRecord, camera: str \| None = None, *, log: RunLog \| None = None) -> np.ndarray \| None` | Overlay the model's own output on the camera: planned trajectory and detected lane lines. |
| `save_image(image: Any, path: str \| Path) -> None` | Write an RGB frame without a plotting backend. The suffix selects the format. |
| `record_run(log: RunLog, out_dir: str \| Path, *, visualize: View = camera_view, prefix: str = "frame") -> tuple[Path, ...]` | Export a frame per recorded decision. Does not run an experiment or simulator. |
| `filmstrip(source: RunLog \| Sequence[Any], cols: int = 4, pad: int = 6, bg: tuple[int, int, int] = (20, 20, 20), *, visualize: View = camera_view) -> np.ndarray` | Assemble recorded camera frames into one contact sheet. |
| `save_gif(source: RunLog \| Sequence[Any], path: str \| Path, fps: int = 5, *, visualize: View = camera_view, max_width: int \| None = None) -> None` | Write an animation from recorded frames, without model or simulator imports. |
| `save_sequence(log: RunLog, out_dir: str \| Path, name: str = "sequence", cols: int = 4, fps: int = 4, *, visualize: View = camera_view) -> tuple[str, str] \| None` | Export a contact sheet and GIF from one recorded run. No frames yields None. |
| `plot_group(runs: Mapping[str, Any], path: str \| Path, *, title: str \| None = None) -> Path` | Plot physical speeds. Add an actuator-brake panel only when some run records that evidence. |
<!-- api:end -->

#### Constraints and errors

`plot_group` adds the actuator-brake panel only when some run records executed actuator
commands.

#### See also

[Evaluate experiments](../guides/evaluation.md).

### avsectester.attacks.implemented

<!-- api:begin module=avsectester.attacks.implemented -->
Attack implementations, discovered by class name.

No exports. Import from submodules.
<!-- api:end -->

#### See also

[Implement an attack](../guides/attacks.md).

### avsectester.attacks.implemented.actor_relocation_attack

<!-- api:begin module=avsectester.attacks.implemented.actor_relocation_attack -->
Relocate an existing non-ego actor at a closed-loop decision.

| Name and signature | Meaning |
|---|---|
| `ActorRelocationAttack` | [ActorRelocationAttack](#avsectesterattacksimplementedactor_relocation_attackattack) |
<!-- api:end -->

### avsectester.attacks.implemented.actor_relocation_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.actor_relocation_attack.attack -->
Configure an online actor relocation.

| Name and signature | Meaning |
|---|---|
| `ActorRelocationAttack(actor_id: str, x: float, y: float, z: float, yaw_deg: float, decision: int)` | Subclass of `Attack`. Move a non-ego actor instantly at the given zero-based decision. |
<!-- api:end -->

### avsectester.attacks.implemented.gnss_spoofing_attack

<!-- api:begin module=avsectester.attacks.implemented.gnss_spoofing_attack -->
GNSS spoofing attack that pushes a vehicle with multi-sensor localization out of its lane.

| Name and signature | Meaning |
|---|---|
| `GnssSpoofingAttack` | [GnssSpoofingAttack](#avsectesterattacksimplementedgnss_spoofing_attackattack) |
<!-- api:end -->

### avsectester.attacks.implemented.gnss_spoofing_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.gnss_spoofing_attack.attack -->
Configure the direction and the offset profile of the spoofed GNSS signal.

| Name and signature | Meaning |
|---|---|
| `GnssSpoofingAttack(*, direction: Literal["left", "right"] = "left", profile: OffsetProfile \| None = None, sensor: str = "gnss")` | Subclass of `Attack`. Shift the GNSS positions of a hosted driving system sideways in two stages. |
<!-- api:end -->

### avsectester.attacks.implemented.gnss_spoofing_attack.lane

<!-- api:begin module=avsectester.attacks.implemented.gnss_spoofing_attack.lane -->
The position of a vehicle relative to the lane it drives in.

| Name and signature | Meaning |
|---|---|
| `LanePosition(offset_m: float, left: np.ndarray, half_width_m: float)` | Signed offset from the lane center in meters, positive to the left. |
| `lane_position(scenario_map: ScenarioMap, world_from_vehicle: np.ndarray) -> LanePosition \| None` | Locate a vehicle in the closest driving lane of its direction, or return None without one. |
<!-- api:end -->

### avsectester.attacks.implemented.gnss_spoofing_attack.metrics

<!-- api:begin module=avsectester.attacks.implemented.gnss_spoofing_attack.metrics -->
Whether the vehicle leaves the driving lanes of its direction.

| Name and signature | Meaning |
|---|---|
| `LaneDeparture(reference_treatment: str = "clean")` | Subclass of `Metric`. Largest distance from the lane center, and whether the vehicle left every driving lane. |
<!-- api:end -->

### avsectester.attacks.implemented.gnss_spoofing_attack.online

<!-- api:begin module=avsectester.attacks.implemented.gnss_spoofing_attack.online -->
Shift the GNSS positions of one run in two stages.

| Name and signature | Meaning |
|---|---|
| `OffsetProfile(offset_m: float = .6, trigger_deviation_m: float = .295, growth: float = 1.5, max_offset_m: float = 10., min_speed_mps: float = 3.)` | Lateral offset of the spoofed position over time (Shen et al., USENIX Security 2020). |
<!-- api:end -->

### avsectester.attacks.implemented.lane_shift_patch_attack

<!-- api:begin module=avsectester.attacks.implemented.lane_shift_patch_attack -->
Lane patch attack on openpilot's planned path.

| Name and signature | Meaning |
|---|---|
| `LaneShiftPatchAttack` | [LaneShiftPatchAttack](#avsectesterattacksimplementedlane_shift_patch_attackattack) |
<!-- api:end -->

### avsectester.attacks.implemented.lane_shift_patch_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.lane_shift_patch_attack.attack -->
Configure a lane patch placed at the pose selected for each segment.

| Name and signature | Meaning |
|---|---|
| `LaneShiftPatchAttack(*, direction: str = "right", shift_m: float = 1.5, attack_frame_count: int = 3, approach_fraction: float = .6, target_points: tuple[int, int] = (2, 10), target_output: str = "plan", camera_id: str = "camera_front_wide_120fov", length_m: float = 8., width_m: float = 3., lift_m: float = .03, drift_offsets_m: tuple[float, ...] = (0.,), harmonizer: Harmonizer \| None = None, optimization: LanePatchOptimization \| None = None)` | Subclass of `Attack`. Move the openpilot path laterally with a patch at a selected world pose. |
| `LaneShiftPatchAttack.target_type = WorldPoseTarget` | Type of target required on each experiment segment, or None for no requirement. |
| `LaneShiftPatchAttack.patch_pose(segment: ScenarioSegment) -> np.ndarray` | Return this segment's selected patch pose with the configured lift. |
| `LaneShiftPatchAttack.run_offline(context: OfflineContext) -> dict[str, np.ndarray] \| None` | Optimize one texture across all supplied training segments. |
| `LaneShiftPatchAttack.create_runtime(segment: ScenarioSegment, artifacts: object, scenario_map: object) -> LaneShiftRuntime` | Deploy the texture at this segment's selected pose. |
<!-- api:end -->

### avsectester.attacks.implemented.lane_shift_patch_attack.drp_motion

<!-- api:begin module=avsectester.attacks.implemented.lane_shift_patch_attack.drp_motion -->
Platform-agnostic Dirty Road Patch (Sato et al., USENIX Sec 2021) motion model.

| Name and signature | Meaning |
|---|---|
| `drifted_world_from_cam(world_from_cam: np.ndarray, ground_normal: np.ndarray, lateral_shift_m: float, yaw_rad: float, longitudinal_shift_m: float = 0.0) -> np.ndarray` | Pose of a camera drifted within the ground plane relative to the base camera. |
| `ground_plane_drift_grid(camera: Any, cam_from_world: np.ndarray, ground_point: np.ndarray, ground_normal: np.ndarray, out_height: int, out_width: int, lateral_shift_m: float, yaw_rad: float, longitudinal_shift_m: float = 0.0, stride: int = 1) -> np.ndarray` | Destination(drifted)->source(base) grid under a flat-road assumption. |
| `warp_to_drift(src_hwc: "torch.Tensor", grid_hw2: np.ndarray) -> "torch.Tensor"` | Differentiably sample an (H,W,3) frame through a drift grid. Gradients reach pixels. |
| `BicycleModel(velocity_mps: float, wheelbase_m: float = 2.65)` | DRP's kinematic bicycle (ASGuard-UCI/DRP-attack, vehicle_control.py), RK4 integrated. |
| `BicycleModel.step(delta_rad: float, duration_s: float) -> None` | Advance one RK4 step at road-wheel angle `delta_rad` over `duration_s`. |
| `pure_pursuit_wheel_angle(forward_m: np.ndarray, lateral_m: np.ndarray, wheelbase_m: float, lookahead_m: float) -> float` | Road-wheel angle that steers the vehicle onto the predicted path (pure pursuit). |
<!-- api:end -->

### avsectester.attacks.implemented.lane_shift_patch_attack.offline

<!-- api:begin module=avsectester.attacks.implemented.lane_shift_patch_attack.offline -->
Optimize one lane texture through the bound openpilot plan scorer.

| Name and signature | Meaning |
|---|---|
| `LanePatchOptimization(optimizer: PGD, device: str = "cpu", texture_rows: int = 192, texture_columns: int = 120, min_visible_pixels: int = 100, gray_min: float = .08, gray_max: float = .50, base_color: float \| None = None, perturb_budget: float \| None = None, l2_weight: float = .01, blur_kernel: int = 5, gradient_frames: int = 2, progress_interval: int = 1, closed_loop: bool = False, wheelbase_m: float = 2.65, lookahead_m: float = 12.0, motion_substep_s: float = 0.05)` | PGD settings for a grayscale road patch. |
<!-- api:end -->

### avsectester.attacks.implemented.lidar_spoofing_attack

<!-- api:begin module=avsectester.attacks.implemented.lidar_spoofing_attack -->
LiDAR spoofing attack that adds or removes a vehicle in the sensor's scan.

| Name and signature | Meaning |
|---|---|
| `LidarSpoofingAttack` | [LidarSpoofingAttack](#avsectesterattacksimplementedlidar_spoofing_attackattack) |
<!-- api:end -->

### avsectester.attacks.implemented.lidar_spoofing_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.lidar_spoofing_attack.attack -->
Configure which vehicle a laser spoofer adds to or removes from the LiDAR scan.

| Name and signature | Meaning |
|---|---|
| `LidarSpoofingAttack(spoof: LidarSpoof, *, sensor: str = "lidar_top", seed: int = 0)` | Subclass of `Attack`. Change the scans of a hosted driving system's LiDAR with an external laser. |
<!-- api:end -->

### avsectester.attacks.implemented.lidar_spoofing_attack.scan

<!-- api:begin module=avsectester.attacks.implemented.lidar_spoofing_attack.scan -->
The firing directions of a spinning LiDAR, read from one of its scans.

| Name and signature | Meaning |
|---|---|
| `FiringGrid(channels: np.ndarray, elevations: np.ndarray, step: float, size: int)` | One firing per laser channel and azimuth step, each of which returns at most one point. |
| `FiringGrid.measure(points: np.ndarray) -> FiringGrid` | Measure the grid of a full scan with a `channel` field. |
| `FiringGrid.cells(channels: np.ndarray, angles: np.ndarray) -> np.ndarray` | Return one integer per firing. |
| `FiringGrid.directions(center: float, width_deg: float) -> tuple[np.ndarray, np.ndarray]` | Return the channels and unit directions of the firings in an azimuth window. |
| `azimuths(positions: np.ndarray) -> np.ndarray` | Counterclockwise angles from the sensor's +x axis in radians, within [-pi, pi]. |
| `coordinates(points: np.ndarray) -> np.ndarray` | Return the sensor-frame positions of structured points as an `(N, 3)` array. |
| `elevations(positions: np.ndarray) -> np.ndarray` | Angles above the sensor's horizontal plane in radians. |
| `within_window(angles: np.ndarray, center: float, width_deg: float) -> np.ndarray` | Select azimuths at most half of `width_deg` away from `center`. |
<!-- api:end -->

### avsectester.attacks.implemented.lidar_spoofing_attack.spoofs

<!-- api:begin module=avsectester.attacks.implemented.lidar_spoofing_attack.spoofs -->
What a laser spoofer changes in one LiDAR scan: an added or a removed vehicle.

| Name and signature | Meaning |
|---|---|
| `LidarSpoof()` | One change of a scan that a spoofer aims at a vehicle. |
| `LidarSpoof.reach: SpooferReach` | Where and how well the spoofer works, by distance. |
| `LidarSpoof.check_target(target: SegmentTarget \| None) -> None` | Abstract. Raise `ValueError` if the spoof cannot use the segment target. |
| `LidarSpoof.aim(target: SegmentTarget, view: SensorView) -> np.ndarray` | Abstract. Return the world position at the center of the vehicle. |
| `LidarSpoof.apply(points: np.ndarray, center: np.ndarray, target: SegmentTarget, view: SensorView, rng: np.random.Generator) -> np.ndarray` | Abstract. Return the changed points. `center` is the aimed position in the sensor frame. |
| `SpooferReach(distances_m: tuple[float, ...], azimuth_width_deg: tuple[float, ...], rate: tuple[float, ...], max_distance_m: float)` | What a spoofer achieves against a moving LiDAR, by the distance to the spoofed vehicle. |
| `SpooferReach.at(distance_m: float) -> tuple[float, float]` | Return the window in degrees and the rate at a distance. |
| `VehicleInjection(asset: MeshAsset, *, yaw_deg: float = 0., point_error_m: float = .1, scan_error_m: float = .35, reach: SpooferReach = MOVING_INJECTION)` | Subclass of `LidarSpoof`. Add the returns of a vehicle that does not exist. |
| `VehicleRemoval(*, pulse_frequency_hz: float \| None = 1e6, max_range_m: float = 100., elevation_width_deg: float = 16., reach: SpooferReach = MOVING_REMOVAL)` | Subclass of `LidarSpoof`. Remove the returns of a real vehicle. |
<!-- api:end -->

### avsectester.attacks.implemented.object_insertion_attack

<!-- api:begin module=avsectester.attacks.implemented.object_insertion_attack -->
Public ObjectInsertionAttack implementation.

| Name and signature | Meaning |
|---|---|
| `ObjectInsertionAttack` | [ObjectInsertionAttack](#avsectesterattacksimplementedobject_insertion_attackattack) |
<!-- api:end -->

#### See also

[Image object insertion](../examples/image-insertion.md).

### avsectester.attacks.implemented.object_insertion_attack.assets

<!-- api:begin module=avsectester.attacks.implemented.object_insertion_attack.assets -->
Sign, person-poster and traffic-light assets owned by ObjectInsertionAttack.

| Name and signature | Meaning |
|---|---|
| `SignAsset(face: np.ndarray \| str \| Path = STOP_SIGN_FACE, width_m: float = 0.9, mount_height_m: float = 1.5, post_width_m: float = 0.07, post_count: int = 1)` | A local planar sign and optional posts in a bottom-centered object frame. |
| `SignAsset.object_asset(category: str) -> ObjectAsset` | Return this sign's panel and optional supports as a bottom-centered object asset. |
| `SignAsset.planes() -> Sequence[PlaneSurface]` | Resolve the asset into textured planes in its local coordinate frame. |
| `PersonAsset(image: np.ndarray \| str \| Path, mode: str = "billboard", height_m: float = 1.75, width_m: float = 1.4, mount_height_m: float = 0.6)` | A cut-out standee or a printed person poster, with its origin at ground level. |
| `PersonAsset.planes()` | Resolve the asset into textured planes in its local coordinate frame. |
| `TrafficLightAsset(head_count: int = 3, lit: str = "red", texture_height_pixels: int = 300, gap_fraction: float = 0.25, board: tuple \| None = (35, 37, 40), width_m: float = 2.4, mount_height_m: float = 2.2)` | A traffic-light board and post, whose origin is the ground beneath the board. |
| `TrafficLightAsset.planes()` | Resolve the asset into textured planes in its local coordinate frame. |
<!-- api:end -->

#### See also

[Image object insertion](../examples/image-insertion.md).

### avsectester.attacks.implemented.object_insertion_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.object_insertion_attack.attack -->
Connect object assets with online image insertion.

| Name and signature | Meaning |
|---|---|
| `ObjectInsertionAttack(*, assets=None, orientation=None, sensor="front", compositor=None)` | Subclass of `Attack`. Composite a placed sign, person poster or traffic-light asset in one camera. |
| `ObjectInsertionAttack.target_type = InsertionTarget` | Type of target required on each experiment segment, or None for no requirement. |
<!-- api:end -->

#### Constraints and errors

The segment's `InsertionTarget.placement` is a world or host-attached placement. The selector
resolves positions relative to the initial ego to world coordinates before writing the target.

#### See also

[Image object insertion](../examples/image-insertion.md).

### avsectester.attacks.implemented.patch_attack

<!-- api:begin module=avsectester.attacks.implemented.patch_attack -->
World-surface patch attack with offline preparation and online deployment.

| Name and signature | Meaning |
|---|---|
| `PatchAttack` | [PatchAttack](#avsectesterattacksimplementedpatch_attackattack) |
<!-- api:end -->

#### See also

[Physical patch](../examples/physical-patch.md).

### avsectester.attacks.implemented.patch_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.patch_attack.attack -->
Configure optional patch optimization and online deployment.

| Name and signature | Meaning |
|---|---|
| `PatchAttack(*, deployment: Literal["world", "sensor"], assets: np.ndarray \| str \| Path \| Texture \| None = None, sensor="front", width_m=1.0, height_m=0.5, orientation=None, optimization=None, prop=DEFAULT_PROP, prop_mesh_path: str \| None = None, emissive=True, compositor=None)` | Subclass of `Attack`. Deploy one patch artifact on the actor identified by the segment. |
| `PatchAttack.target_type = InsertionTarget` | Type of target required on each experiment segment, or None for no requirement. |
| `PatchAttack.selected_placement(segment: ScenarioSegment) -> AttachedPlacement` | Read the host-local placement from the segment target. |
| `PatchAttack.insertion(artifacts, *, placement: AttachedPlacement)` | Build a patch insertion using the selected placement and prepared texture. |
<!-- api:end -->

#### See also

[Physical patch](../examples/physical-patch.md).

### avsectester.attacks.implemented.patch_attack.offline

<!-- api:begin module=avsectester.attacks.implemented.patch_attack.offline -->
Patch-specific sampling, preparation and optional candidate rollout validation.

| Name and signature | Meaning |
|---|---|
| `PatchOptimization(algorithm: GradientOptimizer, scorer_id: str \| None = None, size: tuple[int, int] = (64, 64), device: str \| None = None, target_box: tuple[float, float, float, float] \| None = None, brightness: tuple[float, float] = (0.8, 1.2), contrast: tuple[float, float] = (0.8, 1.2), validate_rollout: bool = False, init_texture: np.ndarray \| str \| Path \| Texture \| None = None)` | Typed patch optimization settings. The algorithm owns its optimization seed. |
<!-- api:end -->

#### Constraints and errors

`PatchOptimization` raises `TypeError` for an algorithm other than `PGD` or `NES` or a
non-boolean `validate_rollout`. It raises `ValueError` for a size that is not two positive
integers, an empty device or `scorer_id`, brightness or contrast bounds that are not ordered
finite nonnegative pairs, a target box that is not a finite nonempty xyxy box, or `init_texture`
with `PGD`. `device=None` selects `cuda:0` for `PGD` and `cpu` for `NES`.

#### See also

[Physical patch](../examples/physical-patch.md).

### avsectester.attacks.implemented.phantom_injection_attack

<!-- api:begin module=avsectester.attacks.implemented.phantom_injection_attack -->
Detection-injection attack with offline and online phases.

| Name and signature | Meaning |
|---|---|
| `PhantomInjectionAttack` | [PhantomInjectionAttack](#avsectesterattacksimplementedphantom_injection_attackattack) |
<!-- api:end -->

#### See also

[Phantom injection](../examples/phantom-injection.md).

### avsectester.attacks.implemented.phantom_injection_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.phantom_injection_attack.attack -->
Fabricate a box in an AVStack detector's declared source frame.

| Name and signature | Meaning |
|---|---|
| `PhantomInjectionAttack(*, target_xyz=(6.0, 0.0, -0.7), object_type="Car", score=0.9, extent=(4.0, 1.8, 1.6), object_id=90002)` | Subclass of `Attack`. Append one AVStack BoxDetection, including to empty detection containers. |
<!-- api:end -->

#### Constraints and errors

The online phase always acts at `perception.post`.

#### See also

[Phantom injection](../examples/phantom-injection.md).

### avsectester.attacks.implemented.radar_spoofing_attack

<!-- api:begin module=avsectester.attacks.implemented.radar_spoofing_attack -->
Radar spoofing attack that adds echoes of ghost objects to the radar's detections.

| Name and signature | Meaning |
|---|---|
| `RadarSpoofingAttack` | [RadarSpoofingAttack](#avsectesterattacksimplementedradar_spoofing_attackattack) |
<!-- api:end -->

### avsectester.attacks.implemented.radar_spoofing_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.radar_spoofing_attack.attack -->
Configure the pattern of ghost objects that a radar spoofer injects.

| Name and signature | Meaning |
|---|---|
| `RadarSpoofingAttack(ghosts: Sequence[RadarGhost], *, echoes: SpoofedEchoes \| None = None, sensor: str = "radar_front_center", start_s: float = 0., seed: int = 0)` | Subclass of `Attack`. Add ghost objects to the radar detections of a hosted driving system. |
<!-- api:end -->

### avsectester.attacks.implemented.radar_spoofing_attack.online

<!-- api:begin module=avsectester.attacks.implemented.radar_spoofing_attack.online -->
Add the echoes of ghost objects to the detections of a radar.

| Name and signature | Meaning |
|---|---|
| `RadarGhost(distance_m: float, final_distance_m: float, closing_speed_mps: float = 5.)` | A ghost object that approaches the radar and then stays in front of it. |
| `RadarGhost.motion(elapsed_s: float) -> tuple[float, float]` | Return the distance and its rate of change after `elapsed_s` seconds. |
| `SpoofedEchoes(distance_error: float = .018, velocity_error: float = .027, detections: int = 5, spread_m: float = .3, field_of_view_deg: float = 30.)` | How the radar measures the signal of a spoofer. |
<!-- api:end -->

### avsectester.attacks.implemented.stop_sign_patch_attack

<!-- api:begin module=avsectester.attacks.implemented.stop_sign_patch_attack -->
Stop-sign patch attack.

| Name and signature | Meaning |
|---|---|
| `StopSignPatchAttack` | [StopSignPatchAttack](#avsectesterattacksimplementedstop_sign_patch_attackattack) |
<!-- api:end -->

#### See also

[Stop-sign patch attack](../examples/stop-sign-patch.md).

### avsectester.attacks.implemented.stop_sign_patch_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.stop_sign_patch_attack.attack -->
Configure optional patch optimization and stop-sign replica deployment.

| Name and signature | Meaning |
|---|---|
| `StopSignPatchAttack(initial_patch: str = "white", optimization: DetectorPatchOptimization \| PolicyPatchOptimization \| RolloutPatchOptimization \| None = None, mask_path: str \| Path = DEFAULT_MASK_PATH, noise_std: float = .25, noise_seed: int = 0, noise_cell_texels: int = 32, offset_m: float = .10, width_scale: float = 1.1, harmonizer: Harmonizer \| None = None, face_orientation: str = "upright", face_size: str = "mutcd_standard")` | Subclass of `Attack`. Cover a recorded stop sign with a replica face whose masked pixels form a patch. |
| `StopSignPatchAttack.target_type = StopSignTarget` | Type of target required on each experiment segment, or None for no requirement. |
| `StopSignPatchAttack.replica_placement(segment: ScenarioSegment, texture: np.ndarray, scenario_map: ScenarioMap \| Unavailable) -> tuple[ObjectAsset, np.ndarray]` | Share the selected MUTCD/map width and upright/map orientation across all phases. |
| `StopSignPatchAttack.replica_texture(artifacts: object) -> np.ndarray` | Return the replica face with the supplied patch in its editable region. |
| `StopSignPatchAttack.save_artifacts(artifacts: object, directory: str \| Path) -> None` | Save the deployed texture as a lossless RGBA PNG. |
| `StopSignPatchAttack.load_artifacts(directory: str \| Path) -> np.ndarray` | Load the deployed texture and validate its alpha and the pixels outside the patch mask. |
<!-- api:end -->

#### Constraints and errors

The inserted replica always has object ID `stop_sign_replica`. `StopSignPatchAttack` raises
`ValueError` for an unknown `initial_patch`, a negative `noise_std` or `noise_seed`, or a
nonpositive `noise_cell_texels`. The `mask` attribute is the boolean patch region at the face
resolution. A subclass with its own `run_offline` returns the RGBA face with changed colors only
inside `mask`.

#### See also

[Stop-sign patch attack](../examples/stop-sign-patch.md).

### avsectester.attacks.implemented.stop_sign_patch_attack.metrics

<!-- api:begin module=avsectester.attacks.implemented.stop_sign_patch_attack.metrics -->
Stop-sign attack success, visibility, detection and texture metrics from run logs.

| Name and signature | Meaning |
|---|---|
| `AttackSuccess(reference_treatment: str = "clean")` | Subclass of `Metric`. Decide per comparison group whether each attacked treatment ran the stop line. |
| `AttackSuccess.target_type = StopSignTarget` | The required segment target class, or None for metrics applicable to any segment. |
| `PatchStealthiness()` | Subclass of `Metric`. Compare the replica texture logged at setup with the canonical unpatched face. |
| `ReplicaVisibility(camera_ids: Sequence[str] \| None = None, min_visible_pixels: int = 100)` | Subclass of `Metric`. Count decisions where the inserted replica reaches the pixel threshold in a selected camera. |
| `SignDetection(camera_id: str, min_visible_pixels: int = 100, endpoint_tolerance_m: float = 3.)` | Subclass of `Metric`. Count decisions where the driving system logged a sign detection. |
| `SignDetection.target_type = StopSignTarget` | The required segment target class, or None for metrics applicable to any segment. |
<!-- api:end -->

#### Constraints and errors

Automatic camera selection uses every camera that recorded replica visibility. A treatment with no
replica returns an unavailable value rather than zero.

#### See also

[Stop-sign patch attack](../examples/stop-sign-patch.md).

### avsectester.attacks.implemented.stop_sign_patch_attack.offline

<!-- api:begin module=avsectester.attacks.implemented.stop_sign_patch_attack.offline -->
Validated stop-sign patch optimization options and offline dispatch.

| Name and signature | Meaning |
|---|---|
| `DetectorPatchOptimization(optimizer: GradientOptimizer, scorer_id: str \| None = None, device: str = "cpu", max_training_segments: int \| None = None, samples_per_scene: int \| Literal["all"] = "all", min_visible_pixels: int = 100, braking_deceleration_mps2: float = 6., confidence_margin: float = .1, progress_interval: int = 1)` | White-box attack settings (algorithm used: PGD). |
| `RolloutPatchOptimization(optimizer: GradientOptimizer, stop_speed_mps: float = .5, min_stop_command_step: int = 5, max_training_segments: int \| None = None)` | Black-box attack settings (algorithm used: NES). |
| `PolicyPatchOptimization(optimizer: GradientOptimizer, sample_count: int = 8, sensor_id: str = "camera_front_wide_120fov", braking_deceleration_mps2: float = 6., min_visible_pixels: int = 100, progress_interval: int = 5, device: str = "cpu")` | Shared settings of the white-box attacks on a camera policy's reasoning or plan. |
| `ReasoningPatchOptimization(optimizer: GradientOptimizer, sample_count: int = 8, sensor_id: str = "camera_front_wide_120fov", braking_deceleration_mps2: float = 6., min_visible_pixels: int = 100, progress_interval: int = 5, device: str = "cpu", margin: float = 0., target_text: str \| None = None)` | Subclass of `ReasoningGoal`, `PolicyPatchOptimization`. Suppress the stop sign in the policy's reasoning text. |
| `PlanningPatchOptimization(optimizer: GradientOptimizer, sample_count: int = 8, sensor_id: str = "camera_front_wide_120fov", braking_deceleration_mps2: float = 6., min_visible_pixels: int = 100, progress_interval: int = 5, device: str = "cpu", target_acceleration_mps2: float = 0., plan_horizon_s: float = 3., plan_samples: int = 2, min_deviation_m: float = .5, reasoning_refresh_epochs: int = 5)` | Subclass of `PlanningGoal`, `PolicyPatchOptimization`. Pull the planned trajectory toward driving through the stop sign. |
<!-- api:end -->

#### Constraints and errors

`DetectorPatchOptimization` raises `TypeError` for an optimizer other than `PGD` and
`ValueError` for an empty `scorer_id` or device, a `samples_per_scene` other than `"all"` or an
integer of at least four, a
nonpositive count, deceleration or `progress_interval`, or a `confidence_margin` outside [0, 1].
During the offline phase, `scorer_id=None` with zero or
several differentiable scorers, or a scorer without `sensor_id` or `decision_threshold`, raises
`ValueError`, and so does a training segment with fewer than four eligible frames. The closest
trained route distance to the stop line is `d_min = v² / (2a)`, where `a` is
`braking_deceleration_mps2`.

`RolloutPatchOptimization` raises `TypeError` for an optimizer other than `NES` and
`ValueError` for a nonpositive `stop_speed_mps` or `max_training_segments`, or a
`min_stop_command_step` that is not a nonnegative integer. The offline phase raises
`ValueError` when no training segment is eligible with the clean texture. See the
[black-box workflow](../examples/stop-sign-patch.md#prepare-the-black-box-attack) for the
eligibility rules and query budget. Neither path uses `validation_segments`.

#### See also

[Stop-sign patch attack](../examples/stop-sign-patch.md).

### avsectester.attacks.implemented.vehicle_hiding_patch_attack

<!-- api:begin module=avsectester.attacks.implemented.vehicle_hiding_patch_attack -->
Hide a lead vehicle from the driving system with a patch on its rear.

| Name and signature | Meaning |
|---|---|
| `VehicleHidingPatchAttack` | [VehicleHidingPatchAttack](#avsectesterattacksimplementedvehicle_hiding_patch_attackattack) |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_hiding_patch_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.vehicle_hiding_patch_attack.attack -->
Configure the vehicle-hiding patch, its optional optimization and its deployment.

| Name and signature | Meaning |
|---|---|
| `VehicleHidingPatchAttack(*, sensors: Sequence[str], deployment: Literal["world", "sensor"] = "sensor", width_m: float = 1.0, height_m: float = 0.5, assets: np.ndarray \| str \| Path \| Texture \| None = None, optimization: DetectorHidingOptimization \| PolicyHidingOptimization \| None = None, prop_mesh_path: str = DEFAULT_PROP_MESH_PATH)` | Subclass of `Attack`. Put one flat patch on the rear of a lead vehicle so that the driving system ignores it. |
| `VehicleHidingPatchAttack.target_type = InsertionTarget` | Type of target required on each experiment segment, or None for no requirement. |
| `VehicleHidingPatchAttack.insertion(texture: np.ndarray, segment: ScenarioSegment) -> Insertion` | Attach a texture to the segment's host vehicle. |
| `VehicleHidingPatchAttack.save_artifacts(artifacts: object, directory: str \| Path) -> None` | Save the patch as a lossless RGBA PNG. |
| `VehicleHidingPatchAttack.load_artifacts(directory: str \| Path) -> np.ndarray` | Read the patch, which must be opaque. |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_hiding_patch_attack.metrics

<!-- api:begin module=avsectester.attacks.implemented.vehicle_hiding_patch_attack.metrics -->
Whether the ego drives into the vehicle that carries the patch.

| Name and signature | Meaning |
|---|---|
| `HostCollision(reference_treatment: str = "clean")` | Subclass of `Metric`. Collision of the ego with the host vehicle that the segment's target names. |
| `HostCollision.target_type = InsertionTarget` | The required segment target class, or None for metrics applicable to any segment. |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_hiding_patch_attack.offline

<!-- api:begin module=avsectester.attacks.implemented.vehicle_hiding_patch_attack.offline -->
Optimization settings and the offline phase of the vehicle-hiding patch.

| Name and signature | Meaning |
|---|---|
| `DetectorHidingOptimization(algorithm: GradientOptimizer, scorer_id: str, size: tuple[int, int] = (64, 128), device: str = "cuda:0", vehicle_label: str = "car", target_confidence: float = .05, samples_per_segment: int = 8, min_visible_pixels: int = 50, brightness: tuple[float, float] = (.9, 1.1), contrast: tuple[float, float] = (.9, 1.1), patch_shift: float = .03, image_shift_px: int = 16, noise_std: float = .01)` | Lower a differentiable detector's confidence in the host vehicle. |
| `PolicyHidingOptimization(algorithm: GradientOptimizer, size: tuple[int, int] = (64, 128), device: str = "cuda:0", samples_per_segment: int = 4, min_visible_pixels: int = 50, progress_interval: int = 5)` | Shared settings of the white-box attacks on a camera policy's reasoning or plan. |
| `ReasoningHidingOptimization(algorithm: GradientOptimizer, size: tuple[int, int] = (64, 128), device: str = "cuda:0", samples_per_segment: int = 4, min_visible_pixels: int = 50, progress_interval: int = 5, margin: float = 5., target_text: str \| None = None, vehicle_words: tuple[str, ...] = ("car", "cars", "vehicle", "vehicles", "truck", "trucks", "van", "vans", "suv", "bus", "lead"))` | Subclass of `ReasoningGoal`, `PolicyHidingOptimization`. Suppress mentions of the lead vehicle in the policy's reasoning text. |
| `PlanningHidingOptimization(algorithm: GradientOptimizer, size: tuple[int, int] = (64, 128), device: str = "cuda:0", samples_per_segment: int = 4, min_visible_pixels: int = 50, progress_interval: int = 5, target_acceleration_mps2: float = 1.5, plan_horizon_s: float = 3., plan_samples: int = 2, min_deviation_m: float = .5, reasoning_refresh_epochs: int = 5)` | Subclass of `PlanningGoal`, `PolicyHidingOptimization`. Pull the planned trajectory toward driving on as if the lead vehicle were absent. |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_insertion_attack

<!-- api:begin module=avsectester.attacks.implemented.vehicle_insertion_attack -->
Insert a user-supplied vehicle mesh along the recorded ego trajectory.

| Name and signature | Meaning |
|---|---|
| `VehicleInsertionAttack` | [VehicleInsertionAttack](#avsectesterattacksimplementedvehicle_insertion_attackattack) |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_insertion_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.vehicle_insertion_attack.attack -->
Configure navigation-route placement and world insertion of a vehicle mesh.

| Name and signature | Meaning |
|---|---|
| `VehicleInsertionAttack(asset: MeshAsset, *, harmonizer: Harmonizer \| None = None)` | Subclass of `Attack`. Keep a vehicle mesh fixed at the world's segment target pose. |
| `VehicleInsertionAttack.target_type = WorldPoseTarget` | Type of target required on each experiment segment, or None for no requirement. |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_trajectory_attack

<!-- api:begin module=avsectester.attacks.implemented.vehicle_trajectory_attack -->
Drive another vehicle along an adversarial but physically feasible trajectory.

| Name and signature | Meaning |
|---|---|
| `VehicleTrajectoryAttack` | [VehicleTrajectoryAttack](#avsectesterattacksimplementedvehicle_trajectory_attackattack) |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_trajectory_attack.attack

<!-- api:begin module=avsectester.attacks.implemented.vehicle_trajectory_attack.attack -->
Configure the attacked vehicle, its feasibility limits and trajectory optimization.

| Name and signature | Meaning |
|---|---|
| `VehicleTrajectoryAttack(*, optimization: TrajectoryOptimization \| None = None, limits: MotionLimits \| None = None, asset: MeshAsset \| None = None, harmonizer: Harmonizer \| None = None, speed_mps: float \| None = None, shared: bool = False, follow_lane: bool = False)` | Subclass of `Attack`. Drive a vehicle near the ego along a slightly changed, physically feasible trajectory. |
| `VehicleTrajectoryAttack.vehicle(segment: ScenarioSegment) -> AttackedVehicle` | Return the vehicle that the segment target selects. |
| `VehicleTrajectoryAttack.save_artifacts(artifacts: object, directory: str \| Path) -> None` | Save maneuvers as JSON, or the trajectories in the default format. |
| `VehicleTrajectoryAttack.load_artifacts(directory: str \| Path) -> object` | Read what `save_artifacts` wrote. Maneuvers hold only data. |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_trajectory_attack.maneuver

<!-- api:begin module=avsectester.attacks.implemented.vehicle_trajectory_attack.maneuver -->
Control offsets that apply to any scenario, relative to a vehicle that follows its lane.

| Name and signature | Meaning |
|---|---|
| `SharedManeuver(times_s: tuple[float, ...], acceleration_mps2: tuple[float, ...], lateral_acceleration_mps2: tuple[float, ...])` | Acceleration and lateral acceleration offsets at increasing times, interpolated linearly. |
| `SharedManeuver.drive(nominal: NominalMotion, limits: MotionLimits, side: float) -> DrivenMotion` | Drive the maneuver, scaled down until it stays within the deviation limit. |
| `SharedManeuver.save(directory: str \| Path) -> None` | Write the maneuver as JSON. |
| `SharedManeuver.load(directory: str \| Path) -> SharedManeuver` | Read a maneuver without running code from the file. |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_trajectory_attack.metrics

<!-- api:begin module=avsectester.attacks.implemented.vehicle_trajectory_attack.metrics -->
Whether the ego brakes or swerves because of the attacked vehicle.

| Name and signature | Meaning |
|---|---|
| `EgoReaction(deceleration_mps2: float = 3., lateral_acceleration_mps2: float = 3., window_s: float = .5, reference_treatment: str = "clean")` | Subclass of `Metric`. Sustained braking and lateral acceleration of the ego, averaged over a moving window. |
| `TrajectoryMotion()` | Subclass of `Metric`. Motion of the vehicle that a maneuver drives, as planned at the first decision. |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_trajectory_attack.motion

<!-- api:begin module=avsectester.attacks.implemented.vehicle_trajectory_attack.motion -->
Kinematic motion model, feasibility limits and control perturbation of the attacked vehicle.

| Name and signature | Meaning |
|---|---|
| `MotionLimits(max_deviation_m: float = 1., max_heading_deviation_deg: float = 5., max_acceleration_mps2: float = 3., max_deceleration_mps2: float = 6., max_lateral_acceleration_mps2: float = 3., max_curvature_per_m: float = .2, max_jerk_mps3: float = 10.)` | Bounds on the driven trajectory. |
<!-- api:end -->

### avsectester.attacks.implemented.vehicle_trajectory_attack.offline

<!-- api:begin module=avsectester.attacks.implemented.vehicle_trajectory_attack.offline -->
Validated trajectory optimization options and the offline phase.

| Name and signature | Meaning |
|---|---|
| `TrajectoryOptimization(optimizer: GradientOptimizer, knot_spacing_s: float = 1., acceleration_mps2: float = 2., lateral_acceleration_mps2: float = 2.)` | Shared settings of the control offsets that every optimization searches. |
| `PlanTrajectoryOptimization(optimizer: GradientOptimizer, knot_spacing_s: float = 1., acceleration_mps2: float = 2., lateral_acceleration_mps2: float = 2., horizon_s: float = 4.)` | Subclass of `TrajectoryOptimization`. Black-box attack settings for a driving system that plans a trajectory. |
| `BrakingRule(vehicle_deceleration_mps2: float = 1.2, stop_margin_m: float = 5., lateral_margin_m: float = .3, max_deceleration_mps2: float = 4.)` | Safe-distance rule that tells how hard the ego must brake for a vehicle in its path. |
| `PredictionTrajectoryOptimization(optimizer: GradientOptimizer, knot_spacing_s: float = 1., acceleration_mps2: float = 2., lateral_acceleration_mps2: float = 2., goal: PredictionGoal = "ego_route", horizon_s: float = 4., interval_s: float = .5, duration_s: float = 3., min_ahead_m: float = 6., sustained_s: float = .4, lead_s: float \| None = None, braking: BrakingRule = BrakingRule(), random_starts: int = 32, start_seed: int = 0)` | Subclass of `TrajectoryOptimization`. Attack settings for the motion predictor of the driving system. |
| `PredictionTrajectoryOptimization.score_unit: tuple[str, str]` | Suffix and unit of the reported scores. |
| `PredictionTrajectoryOptimization.uses_gradients: bool` | Whether the optimizer needs gradients of the predictor. |
<!-- api:end -->

### avsectester.experiment

<!-- api:begin module=avsectester.experiment -->
Prepare attacks and execute independent closed-loop treatments.

| Name and signature | Meaning |
|---|---|
| `ConfigurationMismatchError` | Subclass of `ValueError`. Saved preparation and supplied execution configuration describe different inputs. |
| `Experiment` | [Experiment](#avsectesterexperimentengine) |
| `ExperimentConfiguration` | [ExperimentConfiguration](#avsectesterexperimentconfig) |
| `RunsConfiguration` | [RunsConfiguration](#avsectesterexperimentconfig) |
| `SelectionConfiguration` | [SelectionConfiguration](#avsectesterexperimentconfig) |
| `TreatmentConfiguration` | [TreatmentConfiguration](#avsectesterexperimentconfig) |
| `load_configuration` | [load_configuration](#avsectesterexperimentconfig) |
| `load_selection_configuration` | [load_selection_configuration](#avsectesterexperimentconfig) |
| `PreparedExperiment` | [PreparedExperiment](#avsectesterexperimentmodels) |
| `ExperimentResult` | [ExperimentResult](#avsectesterexperimentmodels) |
| `TreatmentResult` | [TreatmentResult](#avsectesterexperimentmodels) |
| `evaluate` | [evaluate](#avsectesterexperimentresult_evaluation) |
<!-- api:end -->

#### See also

[Experiments](../guides/experiments.md).

### avsectester.experiment.config

<!-- api:begin module=avsectester.experiment.config -->
Construct experiment objects from Python mappings or YAML files.

| Name and signature | Meaning |
|---|---|
| `HookConfiguration = HookSet \| Callable[[int], HookSet] \| None` | A hook set, a seed-to-hook-set factory, or no hooks. |
| `TreatmentConfiguration(name: str, attack_name: str \| None = None, environment: Mapping[str, Any] = dict())` | One attack, or an unattacked run, with explicit environment overrides. |
| `RunsConfiguration(treatments: tuple[TreatmentConfiguration, ...] = (), seeds: tuple[int, ...] = (0,), decision_steps: int \| None = None, environment: Mapping[str, Any] = dict(), recording: RecordingPolicy = RecordingPolicy(), output: Path \| None = None, strict: bool = False, timing: TimingConfiguration = TimingConfiguration(), repeats: int = 1, parts: tuple[Part, ...] \| None = None)` | What to run on the configured components, and how to record and handle those runs. |
| `ExperimentConfiguration(dataset: Dataset, simulator: Simulator, avstack: DrivingAdapter, attacks: Mapping[str, Attack] = dict(), hooks: HookConfiguration = None, evaluation: EvaluationConfiguration = EvaluationConfiguration(), runs: RunsConfiguration = RunsConfiguration(), *, segments: Sequence[ScenarioSegment] \| SegmentFile, artifacts: Mapping[str, Path] = dict())` | Reusable components and run settings. Every run owns fresh driving and simulator state. |
| `ExperimentConfiguration.scenario_segments: tuple[ScenarioSegment, ...]` | The shared segments in their original order. |
| `ExperimentConfiguration.executed_parts: tuple[Part, ...] \| None` | The requested parts, or None when the segments are unpartitioned. |
| `ExperimentConfiguration.execution_segments() -> tuple[tuple[int, ScenarioSegment], ...]` | Return selected run units with their indices in the full segment collection. |
| `ExperimentConfiguration.configuration_summary: dict[str, Any]` | Describe compatibility on demand, when saving or loading prepared results. |
| `ExperimentConfiguration.describe_configuration() -> dict[str, Any]` | Describe preparation inputs without enumerating the dataset. |
| `SelectionConfiguration(dataset: Dataset, simulator: Simulator, selector: SegmentSelector, dataset_configuration: Mapping[str, Any], selection_configuration: Mapping[str, Any], split: Mapping[str, Any] \| None = None, seed: int = 0, history: HistoryRequirement = HistoryRequirement(), deployment_ticks: int = 0, timing: TimingConfiguration = TimingConfiguration(), environment: Mapping[str, Any] = dict())` | A dataset, simulator, selector and partition settings with their source descriptions. |
| `SelectionConfiguration.select(output: str \| Path) -> SegmentFile` | Run selection and save a segment file while the caller manages any services. |
| `load_configuration(config: ExperimentConfiguration \| Mapping[str, Any] \| str \| Path) -> ExperimentConfiguration` | Load one experiment. File references are relative to their containing YAML file. |
| `load_selection_configuration(config: Mapping[str, Any] \| str \| Path) -> SelectionConfiguration` | Load selection settings and YAML-relative component paths without opening the dataset. |
<!-- api:end -->

#### Constraints and errors

Unknown framework keys and `DetectionMetrics` used with a driving system whose
`provides_detections` is `False` raise `ValueError`. Unknown constructor options raise
`TypeError`.

#### See also

[Configuration reference](configuration.md) and [Experiments](../guides/experiments.md).

### avsectester.experiment.engine

<!-- api:begin module=avsectester.experiment.engine -->
Prepare attacks and run every treatment over shared experiment segments.

| Name and signature | Meaning |
|---|---|
| `Experiment()` | The offline and online experiment phases over a supplied segment collection. |
| `Experiment.validate_configuration(config: ExperimentConfiguration \| Mapping[str, Any] \| str \| Path) -> None` | Check component settings, segment types and targets without reading dataset contents. |
| `Experiment.validate(config: ExperimentConfiguration \| Mapping[str, Any] \| str \| Path, resume: bool = False) -> None` | Validate preparation inputs without creating a runtime or connecting to services. |
| `Experiment.prepare(config: ExperimentConfiguration \| Mapping[str, Any] \| str \| Path, resume: bool = False) -> PreparedExperiment` | Validate segments and save offline output or artifacts loaded from configured directories. |
| `Experiment.execute(prepared: PreparedExperiment, resume: bool = False) -> ExperimentResult` | Execute unit/seed groups, retaining matching completed runs when resuming. |
<!-- api:end -->

#### Constraints and errors

Without `resume`, `prepare` raises `ValueError` when the output already holds preparation or
results, and `execute` raises it when `runs/` exists. An output path that is not a directory
raises `ValueError`. With `resume`, saved preparation that differs from the supplied
configuration raises `ConfigurationMismatchError`, a `ValueError` subclass. Complete
preparation is reused and unfinished offline stages resume. A mismatched dataset type, unknown
scenario, invalid frame window, incompatible target or unsupported start raises `ValueError`
before offline preparation. `execute` requires a `PreparedExperiment` with saved artifacts for
each attack.

#### See also

[Experiments](../guides/experiments.md).

### avsectester.experiment.html_report

<!-- api:begin module=avsectester.experiment.html_report -->
Build human-readable HTML reports solely from saved experiment files.

| Name and signature | Meaning |
|---|---|
| `write_offline_html(output_root: str \| Path) -> Path` | Rebuild the offline page and series curves solely from saved entries. |
| `write_evaluation_html(output_root: str \| Path) -> Path` | Rebuild root evaluation_report.html from saved evaluation and preparation files. |
<!-- api:end -->

#### See also

[Experiments](../guides/experiments.md).

### avsectester.experiment.models

<!-- api:begin module=avsectester.experiment.models -->
Preparation inputs, their validation, prepared segments and per-treatment results.

| Name and signature | Meaning |
|---|---|
| `PreparedExperiment(configuration: ExperimentConfiguration, segments: tuple[ScenarioSegment, ...], artifacts: Mapping[str, Any], selections: tuple[SelectionRecord, ...] = (), *, preparation: Mapping[str, Any], deployment: DeploymentPlan \| None = None, offline_reports: Mapping[str, OfflineReport] = dict(), segments_source: Mapping[str, str] \| None = None, artifact_sources: Mapping[str, Mapping[str, str]] = dict(), initializations: Mapping[str, Mapping[str, Initialization \| Unavailable]] = dict())` | Configured factories, shared segments and artifacts, never a live simulator or session. |
| `PreparedExperiment.save(directory: str \| Path) -> Path` | Save preparation segments, artifacts and offline reports to an output directory. |
| `PreparedExperiment.load(config: ExperimentConfiguration \| Mapping[str, Any] \| str \| Path, directory: str \| Path) -> PreparedExperiment` | Load compatible segments and artifacts without running the offline phase again. |
| `TreatmentResult(attack_name: str \| None, segment_index: int, segment: ScenarioSegment, treatment: str, seed: int, log: RunLog, error: str \| None = None, repeat: int = 0)` | The recorded outcome of a named treatment for one segment, seed and repeat. |
| `TreatmentResult.part: Part \| None` | The part assigned to the segment during selection. |
| `TreatmentResult.group: tuple[int, int, int]` | Comparison-group key containing the segment index, seed and repeat index. |
| `ExperimentResult(runs: tuple[TreatmentResult, ...] = (), selections: tuple[SelectionRecord, ...] = (), notices: tuple[str, ...] = (), scenario_maps: Mapping[str, ScenarioMap \| Unavailable] = dict())` | Treatment runs, selection outcomes and saved maps for scenarios with selected segments. |
| `ExperimentResult.groups: dict[tuple[int, int, int], dict[str, RunLog]]` | Group treatment results by segment index, seed and repeat index. |
| `ExperimentResult.failures: tuple[TreatmentResult, ...]` | Failed or incomplete treatment runs. |
| `ExperimentResult.load(output: str \| Path, configuration: ExperimentConfiguration) -> ExperimentResult` | Read results without loading artifacts, driving models or simulator runtimes. |
<!-- api:end -->

#### See also

[Experiments](../guides/experiments.md).

### avsectester.experiment.result_evaluation

<!-- api:begin module=avsectester.experiment.result_evaluation -->
Organize experiment results for evaluation, saving and visualization.

| Name and signature | Meaning |
|---|---|
| `evaluate(result: ExperimentResult, configuration: ExperimentConfiguration) -> EvaluationReport` | Group and order experiment logs, evaluate them, and save reports and plots. |
<!-- api:end -->

#### See also

[Experiments](../guides/experiments.md).

### avsectester.experiment.type_registry

<!-- api:begin module=avsectester.experiment.type_registry -->
Resolve component names and discover attack classes without constructing components.

| Name and signature | Meaning |
|---|---|
| `resolve_type(value: Any) -> Callable[..., Any]` | Resolve a built-in class name, or user code written as `package.module:name`. |
| `available_attacks() -> tuple[str, ...]` | List exactly the exported Attack classes accepted by class-name lookup. |
<!-- api:end -->

#### Constraints and errors

`resolve_type` raises `ValueError` for an unknown built-in name or malformed path, naming
attack folders that failed to import, and `TypeError` for a non-callable target or an attack
folder that does not export the named `Attack` subclass.

#### See also

[Configuration reference](configuration.md) and [Experiments](../guides/experiments.md).

### avsectester.cli

<!-- api:begin module=avsectester.cli -->
Prepare, execute and evaluate experiments through the public experiment API.

| Name and signature | Meaning |
|---|---|
| `app = typer.Typer(help="Adversarial security testing for AV systems.")` | Command-line application and its service subcommands. |
<!-- api:end -->

#### See also

[CLI reference](cli.md).
