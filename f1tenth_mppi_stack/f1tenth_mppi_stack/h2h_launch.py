"""ROS launch composition for the car preset."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from .car_profiles import ARGUMENTS, FUSED_POSE, FUSION_NODE, car_config


def car_nodes(a, remappings=None, extra=None, fusion_extra=None):
    """the nodes that run on the car. The simulator's launch file (car_stack:=true) starts the
    same ones with the car's topics remapped to the simulated ones and `extra` parameters."""
    p = car_config(a)
    p.update(extra or {})
    if str(a['dry_run']).lower() == 'true':
        p['drive_topic'] = '/f1tenth_mppi_stack/drive_dry'
    nodes = []
    if str(a['fused_pose']).lower() == 'true':
        fusion = dict(FUSION_NODE, out_topic='/f1tenth_mppi_stack/fused/odom')
        fusion.update(fusion_extra or {})
        if p['odom_topic'] == FUSED_POSE['odom_topic']:
            p['odom_topic'] = fusion['out_topic']
        nodes.append(Node(package='f1tenth_mppi_stack', namespace='f1tenth_mppi_stack', executable='pose_fusion_node', output='screen',
                          parameters=[fusion], remappings=remappings or []))
    nodes.append(Node(package='f1tenth_mppi_stack', namespace='f1tenth_mppi_stack', executable='f1tenth_mppi_controller', output='screen',
                      parameters=[p], remappings=remappings or []))
    return nodes


def _setup(context):
    return car_nodes({name: LaunchConfiguration(name).perform(context) for name, _, _ in ARGUMENTS})


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(name, default_value=default, description=text)
                              for name, default, text in ARGUMENTS] + [OpaqueFunction(function=_setup)])
