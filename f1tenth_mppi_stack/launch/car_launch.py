"""Race 2 baseline using the same modular MPPI node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from f1tenth_mppi_stack.car_profiles import CAR_PARAMETERS


def _setup(context):
    params = dict(CAR_PARAMETERS)
    if LaunchConfiguration('dry_run').perform(context).lower() == 'true':
        params['drive_topic'] = '/f1tenth_mppi_stack/drive_dry'
    return [Node(package='f1tenth_mppi_stack', namespace='f1tenth_mppi_stack',
                 executable='f1tenth_mppi_controller', output='screen', parameters=[params])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('dry_run', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=_setup),
    ])
