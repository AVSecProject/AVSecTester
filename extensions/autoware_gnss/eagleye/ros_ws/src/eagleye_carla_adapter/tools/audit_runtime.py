"""Read-only live ROS graph, parameters, map projection and planned route audit."""
import argparse
import json
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy
from rcl_interfaces.srv import GetParameters
from autoware_planning_msgs.msg import LaneletRoute
from autoware_map_msgs.msg import MapProjectorInfo
from rosidl_runtime_py.convert import message_to_ordereddict


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    rclpy.init()
    node=Node('eagleye_read_only_runtime_audit')
    result={'scope':'read-only graph and configuration audit, not proof of per-message EKF acceptance'}
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(LaneletRoute,'/planning/mission_planning/route',
        lambda m:result.update(route=message_to_ordereddict(m)),qos)
    node.create_subscription(MapProjectorInfo,'/map/map_projector_info',
        lambda m:result.update(map_projector_info=message_to_ordereddict(m)),qos)
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        rclpy.spin_once(node,timeout_sec=.05)
    def describe(info):
        return {'node':info.node_namespace.rstrip('/')+'/'+info.node_name,
                'type':info.topic_type,'gid':list(info.endpoint_gid)}
    topics=['/sensing/gnss/pose_with_covariance','/eagleye_adapter/rtklib_nav',
            '/localization/pose_estimator/eagleye/pose_with_covariance/to_relay',
            '/localization/pose_estimator/pose_with_covariance']
    result['graph']={topic:{'publishers':[describe(i) for i in node.get_publishers_info_by_topic(topic)],
                             'subscribers':[describe(i) for i in node.get_subscriptions_info_by_topic(topic)]}
                      for topic in topics}
    result['parameters']={}
    for name,keys in [('/localization/pose_twist_fusion_filter/ekf_localizer',
                       ['misc.pose_frame_id','pose_measurement.pose_gate_dist',
                        'pose_measurement.pose_additional_delay','pose_measurement.pose_smoothing_steps']),
                      ('/localization/pose_estimator/ndt_scan_matcher',['ndt.regularization.enable'])]:
        client=node.create_client(GetParameters,name+'/get_parameters')
        if not client.wait_for_service(timeout_sec=2):
            result['parameters'][name]={'error':'service unavailable'}
            continue
        request=GetParameters.Request();request.names=keys
        future=client.call_async(request)
        rclpy.spin_until_future_complete(node,future,timeout_sec=3)
        response=future.result() if future.done() else None
        if response is None:
            result['parameters'][name]={'error':'no response'}
        elif len(response.values)!=len(keys):
            result['parameters'][name]={'error':'parameter response length mismatch; values not verified',
                                         'requested':keys,'returned_count':len(response.values)}
        else:
            result['parameters'][name]=dict(zip(keys,[message_to_ordereddict(v) for v in response.values]))
    Path(args.output).write_text(json.dumps(result,indent=2))
    print(json.dumps({'output':args.output,'route_captured':'route' in result,
                      'map_captured':'map_projector_info' in result,'topics':len(result['graph'])}))
    node.destroy_node();rclpy.try_shutdown()


if __name__=='__main__':
    main()
