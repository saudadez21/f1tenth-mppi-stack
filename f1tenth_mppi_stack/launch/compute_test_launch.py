"""Compute test on the car: the race controller with the head-to-head layer, computing but NOT driving.

    ros2 launch f1tenth_mppi_stack compute_test_launch.py
    ros2 launch f1tenth_mppi_stack compute_test_launch.py odom_topic:=/fused/odom raceline:=<csv> switchback:=<json>

For measuring what the Jetson has left when the camera pipeline (lab 10 perception + opponent EKF)
runs next to the controller. The controller is started with the parameters of car_launch.py and
the head-to-head layer on, but its commands go to /f1tenth_mppi_stack/compute_drive: ackermann_mux does not listen
there, so the car does not move whatever the controller decides (the stuck recovery's reverse
goes to the same topic).

Needs what a race needs: the car stack (LiDAR, VESC), the particle filter with the map (pose on
odom_topic, map on /map) and the raceline csv of that map in waypoints. The car stands; the
controller then computes a full step per pose message, as it does while driving.

What to read (three cases: this alone / + perception + EKF / + OPENBLAS_NUM_THREADS=1):
    - the controller's own log line every 2 s: "control step .. ms, max gap .. ms" and the line
      after it with the time per stage (obs = grid + detour, mppi = the update on the GPU)
    - real_car/<date>/tools/measure_resources.py (CPU per process, GPU, memory) and
      measure_latency.py (age of the camera observations) of the real_car branch

JAX takes most of the GPU memory for itself when it starts, and on the Jetson that memory is the
system's. gpu_mem_fraction (default 0.15) limits it for this node; '' leaves JAX's default.
"""
from f1tenth_mppi_stack.car_profiles import CAR_PARAMETERS

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    lc = lambda k: LaunchConfiguration(k).perform(context)
    p = dict(CAR_PARAMETERS)
    p.update({
        'drive_topic': '/f1tenth_mppi_stack/compute_drive',          # nothing listens here: the car does not move
        'recovery': False,
        'h2h': lc('h2h') == 'true',
        'h2h_lines': lc('switchback'),
        'h2h_log': lc('h2h_log'),
    })
    if lc('odom_topic'):
        p['odom_topic'] = lc('odom_topic')
    if lc('raceline'):
        p['waypoint_file'] = lc('raceline')
    env = {}
    if lc('gpu_mem_fraction'):
        env = {'XLA_PYTHON_CLIENT_PREALLOCATE': 'false', 'XLA_PYTHON_CLIENT_MEM_FRACTION': lc('gpu_mem_fraction')}
    if lc('blas_threads'):
        env['OPENBLAS_NUM_THREADS'] = lc('blas_threads')
    return [Node(package='f1tenth_mppi_stack', namespace='f1tenth_mppi_stack', executable='f1tenth_mppi_controller', output='screen', parameters=[p],
                 additional_env=env)]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('odom_topic', default_value='', description="pose topic ('' = car_launch.py's /pf/pose/odom)"),
        DeclareLaunchArgument('raceline', default_value='', description="raceline csv in waypoints ('' = car_launch.py's)"),
        DeclareLaunchArgument('h2h', default_value='true', description='the head-to-head layer (LiDAR tracker, tactician)'),
        DeclareLaunchArgument('switchback', default_value='', description='late-apex lines json of the map (optional)'),
        DeclareLaunchArgument('h2h_log', default_value='', description='csv path: one line per control step'),
        DeclareLaunchArgument('gpu_mem_fraction', default_value='0.15',
                              description="share of the GPU memory JAX may take ('' = JAX default, most of it)"),
        DeclareLaunchArgument('blas_threads', default_value='1', description="OPENBLAS_NUM_THREADS for the controller ('' = default)"),
        OpaqueFunction(function=_setup),
    ])
