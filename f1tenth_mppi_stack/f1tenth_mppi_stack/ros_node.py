"""ROS integration for the H2H controller."""

from collections import deque
import dataclasses
from functools import partial
import gc
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import ColorRGBA, Float64
from visualization_msgs.msg import Marker, MarkerArray

from . import lines as lines_lib, opponent_tracking as h2h_lib
from .detour import bend_reference, detour_offsets, narrow_gap_ahead
from .jax_solver import (
    _prior_sigma, _simulate_jit, mppi_step, mppi_step_cov, mppi_step_cov_obs,
    mppi_step_h2h, mppi_step_obs, shift_warm_start,
)
from .mppi_config import MPPIConfig
from .obstacle_grid import MapObstacles, obstacle_speed_factor, path_speed_factor, scan_to_grid, strip_grid
from .reference import calc_interpolated_ref_trajectory
from .tactics import Tactician, _smoothstep
from .vehicle_model import yaw_rate
from .waypoints import WAYPOINTS, WAYPOINT_SPACING, detect_columns, load_waypoints


class MPPI(Node):
    """
    Implement Kinematic MPPI on the car
    This is just a template, you are free to implement your own node!
    """
    def __init__(self):
        super().__init__('mppi_node', namespace='f1tenth_mppi_stack')
        # launch/levine_launch.py sets track:=levine, launch/spielberg_launch.py track:=spielberg
        self.declare_parameter('track', 'levine')
        track = self.get_parameter('track').value

        # TODO: create ROS subscribers and publishers
        #       use MPPI as a tracker (similar to pure pursuit)
        # TODO: load the waypoints of `track` from the package's installed waypoints/ folder:
        #       os.path.join(get_package_share_directory('f1tenth_mppi_stack'), 'waypoints', <your csv>)
        #       (ament_index_python.packages). A path like /home/you/... only exists on your laptop.
        # ---- sim or real car: one switch, different defaults (same scheme as the MPC lab) ----
        self.declare_parameter('use_sim', True)  # True = simulator (default, autograder), False = real car
        self.use_sim = bool(self.get_parameter('use_sim').value)
        if self.use_sim:
            default_odom_topic = '/ego_racecar/odom'  # simulator ground-truth odometry (pose + speed)
            default_speed_scale = 1.0                 # full speed profile of the csv
        else:
            default_odom_topic = '/pf/pose/odom'      # particle filter pose on the car
            default_speed_scale = 0.5                 # start at half speed on the car
        self.get_logger().info(f'mode: {"SIM" if self.use_sim else "REAL CAR"}')
        self.declare_parameter('odom_topic', default_odom_topic)
        self.declare_parameter('speed_topic', '/odom')   # real car only: VESC odometry (has the speed)
        self.declare_parameter('drive_topic', '/drive')
        self.declare_parameter('waypoint_file', '')      # '' -> waypoints/<track>.csv
        self.declare_parameter('speed_scale', default_speed_scale)  # scales the speed profile
        self.declare_parameter('max_speed', float(MPPIConfig.MAX_SPEED))  # MPPI speed cap [m/s]
        # steering limit [rad], +- (the real car's servo range can be smaller than the sim's 0.4189)
        self.declare_parameter('max_steer', float(MPPIConfig.MAX_STEER))
        # added: per-side limits [rad, > 0] for a servo whose range is not centered on straight
        # (steering > 0 = left). < 0 = use max_steer for that side
        self.declare_parameter('max_steer_left', -1.0)
        self.declare_parameter('max_steer_right', -1.0)
        self.declare_parameter('num_samples', int(MPPIConfig.T))  # T: lower it if the car's CPU is slow
        # added: how far the rollouts look: horizon steps of dt [s] each (20 x 0.05 = 1.0 s). The local
        # obstacle grid is obs_cells x 5 cm around the car: a rollout beyond it sees no obstacles
        self.declare_parameter('horizon', int(MPPIConfig.H))
        self.declare_parameter('dt', float(MPPIConfig.DT))
        self.declare_parameter('obs_cells', int(MPPIConfig.OBS_CELLS))
        self.declare_parameter('visualize', False)  # rollouts in RViz: debugging / sim video only
        # latency compensation: predict the state forward by the control delay before planning.
        # -1.0 = automatic (measured time of one control step), 0.0 = off, > 0 = fixed delay [s]
        self.declare_parameter('latency_comp', -1.0)
        # True: replay the commands sent during the last latency_comp s; False: hold the last one
        self.declare_parameter('latency_history', False)
        # added: the delay has two parts that are not predicted the same way.
        #   latency_comp  the commands sent in the last latency_comp s have not reached the pose yet: replayed
        #                 in order (the pose's age when the step starts + command -> the car turns)
        #   latency_hold  after that the car keeps the last command until this step's one is out: held for
        #                 latency_hold s more (the time one step takes). -1 = the measured step time
        # 0 (default) = one number for both, as before. With one number, more of it replays commands the
        # pose has already answered: 0.19 -> 0.26 on the car (bag run_1202_124859) doubled the wobble.
        # Measured in the bags of 2026-11-30 / 12-02: fused pose 0.015 s old, pose stamp -> command out
        # 0.084-0.099 s with h2h (0.070 without), command -> servo 0.004 s, servo -> yaw rate like a delay
        # of 0.12-0.15 s (0.07 s + a first-order lag of 0.08-0.10 s)
        self.declare_parameter('latency_hold', 0.0)
        # speed command while accelerating: v + a0 * accel_lead_time (README: v + a0 * DT).
        # The simulator's speed controller is proportional (gain ~4.76 when speeding up), so
        # v + a0*DT only gives ~0.7 m/s^2; 0.21 s (= 1/4.76) gives the planned acceleration.
        self.declare_parameter('accel_lead_time', float(MPPIConfig.DT))
        # added: the same for braking, v + a0 * brake_lead_time (default DT = the original). On the car
        # (wobble_1103_1910) DT turned a planned -1.2 m/s^2 into a command only 0.06 m/s under the speed:
        # measured -0.23 m/s^2, so the car could not slow down for the corners
        self.declare_parameter('brake_lead_time', float(MPPIConfig.DT))
        self.declare_parameter('speed_cmd_predicted', False)   # see where the drive message is built
        self.declare_parameter('steer_rate', 0.0)   # [rad/s] how fast the wheels turn; 0 = at once (latency prediction)
        self.steer_act, self.steer_act_t = None, 0.0
        # added: MPPI weights / sampling as ROS parameters (defaults = MPPIConfig)
        self.declare_parameter('Q', list(MPPIConfig.Q))
        self.declare_parameter('Qf', list(MPPIConfig.Qf))
        self.declare_parameter('R', list(MPPIConfig.R))
        self.declare_parameter('Rd', list(MPPIConfig.Rd))
        self.declare_parameter('lambda', float(MPPIConfig.LAMBDA))
        self.declare_parameter('ess_target', float(MPPIConfig.ESS_TARGET))  # > 0: adaptive lambda
        self.declare_parameter('u_std', list(MPPIConfig.U_STD))
        # added: waypoint direction. 'auto' = the track table (levine -> counter-clockwise, the
        # graded direction), 'keep' = as recorded in the csv, 'ccw' / 'cw' = force
        self.declare_parameter('waypoint_direction', 'auto')
        # added: the curvature speed profile as parameters (defaults = the track table, so the sim and the
        # autograder are unchanged): v = clip(sqrt(a_lat / |kappa|), v_min, v_max), accel / brake <= a_lon,
        # then x speed_scale (so with speed_scale 1 these are what the car gets) [m/s, m/s^2]
        opts = dict(WAYPOINTS.get(track, WAYPOINTS['levine']))
        for k in ('v_min', 'v_max', 'a_lat', 'a_lon'):
            self.declare_parameter(k, float(opts[k]))
            opts[k] = float(self.get_parameter(k).value)

        # ---- waypoints ----
        wp_dir = os.path.join(get_package_share_directory('f1tenth_mppi_stack'), 'waypoints')
        direction = str(self.get_parameter('waypoint_direction').value).lower()
        if direction in ('keep', 'ccw', 'cw'):
            opts['ccw'] = {'keep': None, 'ccw': True, 'cw': False}[direction]
        wp_path = os.path.join(wp_dir, self.get_parameter('waypoint_file').value or f'{track}.csv')
        if not os.path.isfile(wp_path):
            self.get_logger().warn(f'{wp_path} not found, using {opts["fallback"]}')
            wp_path = os.path.join(wp_dir, opts['fallback'])
        x_col, y_col, v_col = detect_columns(wp_path)
        self.waypoints = load_waypoints(wp_path, x_col, y_col, v_col, **opts)
        # added: drive another line of a line set (scripts/make_apex_lines.py) instead of the
        # raceline itself, e.g. the defender's early-apex line, in all corners or in some. For
        # opponents in the simulator: a car that covers the inside of exactly the corner under test.
        self.declare_parameter('line_set', '')        # json in waypoints/ ('' = the waypoint file as it is)
        self.declare_parameter('line_key', 'defend')  # 'defend' (early apex) or 'attack' (late apex)
        self.declare_parameter('line_corners', '')    # 'tight_mid' or 'a,b': only there ('' = every corner)
        if self.get_parameter('line_set').value:
            ls = lines_lib.load_line_set(os.path.join(wp_dir, self.get_parameter('line_set').value))
            d = np.array(ls[self.get_parameter('line_key').value], dtype=float)
            only = [c for c in str(self.get_parameter('line_corners').value).split(',') if c]
            if only:
                s_ls, keep = np.arange(len(d)) * ls['ds'], np.zeros(len(d), dtype=bool)
                for c in ls['corners']:
                    if c['name'] in only:
                        a = min(c['s_defend'], c['s_split'], key=lambda q: (q - c['s_apex']) % (len(d) * ls['ds']))
                        b = max(c['s_end'], c.get('s_defend_end', c['s_end']), key=lambda q: (q - c['s_apex']) % (len(d) * ls['ds']))
                        keep |= (s_ls - a) % (len(d) * ls['ds']) <= (b - a) % (len(d) * ls['ds'])
                d = np.where(keep, d, 0.0)
            self.waypoints = lines_lib.make_waypoints(
                self.waypoints[:, :2], lines_lib.fit_offsets(d, len(self.waypoints)),
                a_lat=opts['a_lat'], a_lon=opts['a_lon'], v_min=opts['v_min'], v_max=opts['v_max'])
            self.get_logger().info(f"line '{self.get_parameter('line_key').value}' of {self.get_parameter('line_set').value}"
                                   f"{' in ' + ', '.join(only) if only else ''}: up to {np.abs(d).max():.2f} m from the raceline")
        self.waypoints[:, 3] *= float(self.get_parameter('speed_scale').value)
        # added: drive one stretch of the lap slower, [from station, to station, factor] (empty =
        # no). For an opponent in the simulator that is slower on the straight before a corner
        # and as fast as the ego in it: the car a faster ego finds itself behind at the braking point.
        self.declare_parameter('slow_zone', [0.0])
        zone = list(self.get_parameter('slow_zone').value)
        if len(zone) == 3:
            n_wp, ds_wp = len(self.waypoints), WAYPOINT_SPACING
            s_wp, lap = np.arange(n_wp) * ds_wp, n_wp * ds_wp
            v = self.waypoints[:, 3]
            v[(s_wp - zone[0]) % lap <= (zone[1] - zone[0]) % lap] *= zone[2]
            for _ in range(2):      # and into / out of it with the acceleration the profile has elsewhere
                for i in range(1, 2 * n_wp):
                    v[i % n_wp] = min(v[i % n_wp], np.sqrt(v[(i - 1) % n_wp] ** 2 + 2.0 * opts['a_lon'] * ds_wp))
                for i in range(2 * n_wp - 2, -1, -1):
                    v[i % n_wp] = min(v[i % n_wp], np.sqrt(v[(i + 1) % n_wp] ** 2 + 2.0 * opts['a_lon'] * ds_wp))
        # added: stand still until this time (unix seconds; 0 = go at once). The simulator's cars
        # get the same value from the launch file and so set off in the same instant, whichever
        # controller was up first.
        self.declare_parameter('start_time', 0.0)
        self.start_time = float(self.get_parameter('start_time').value)
        # ... and again after every /sim/restart (a unix time): the cars have been put back on
        # their start poses and set off at that time plus this node's start_offset [s]. For
        # replaying one corner over and over (scripts/sb_replay.py).
        self.declare_parameter('start_offset', 0.0)
        self.restart_sub = self.create_subscription(Float64, '/sim/restart', self.restart_callback, 1)
        self.get_logger().info(f"loaded {len(self.waypoints)} waypoints from {wp_path} "
                               f"(speed {'from csv' if v_col is not None else 'from curvature'}), "
                               f"v_ref in [{self.waypoints[:, 3].min():.1f}, {self.waypoints[:, 3].max():.1f}] m/s")

        # ---- topics ----
        qos = QoSProfile(depth=1)  # only the newest pose matters
        self.odom_sub = self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.odom_callback, qos)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, self.get_parameter('drive_topic').value, 1)
        self.vis_pub = self.create_publisher(MarkerArray, '~/visualization', 1)
        # real car: the particle filter's odometry has the pose but its speed is ~0,
        # so the speed comes from the VESC odometry. In sim /ego_racecar/odom has both
        # (and the autograder only allows /ego_racecar/odom, /tf, /scan, /initialpose).
        self.measured_speed = None
        if not self.use_sim:
            self.speed_sub = self.create_subscription(
                Odometry, self.get_parameter('speed_topic').value, self.speed_callback, qos)
        # ---- added: safety on the real car. All off by default (simulator, autograder: unchanged) ----
        # deadman: the car only drives while this joy button is held (8 = left trigger on the car's
        # 8BitDo pad, as follow_node). Released, or no /joy message for deadman_timeout: speed 0.
        # The car's ackermann_mux passes /drive without any button, so this is the only one.
        self.declare_parameter('deadman_button', -1)    # -1 = no deadman
        self.declare_parameter('joy_topic', '/joy')
        self.declare_parameter('deadman_timeout', 0.3)  # [s]
        # no pose for this long while driving -> speed 0 is sent until poses come again (0 = off).
        # Without it the last command stays in force when the localization stops.
        self.declare_parameter('pose_timeout', 0.0)     # [s]
        # stand still while the pose is further than this from the raceline (0 = off): a raceline
        # made on another map, or a particle filter that has not been given its start pose
        self.declare_parameter('max_line_dist', 0.0)    # [m]
        self.joy = None           # (time.monotonic() of the newest /joy, deadman button held)
        self.hold_why = ''        # why the car is held at speed 0 right now ('' = it may drive)
        self.pose_lost = False
        self.last_done = None     # time.perf_counter() when the last command was sent
        if int(self.get_parameter('deadman_button').value) >= 0:
            # (queue of ONE, like the pose: with a queue of 10 and a control step that is longer than the
            # 50 ms between two /joy messages, the node reads one message per step and the queue stays
            # full: the button it looks at is 10 messages old. Bags race3_0001-0005, 60-110 ms per
            # step: speed 0 was commanded 0.5-0.7 s after the deadman was released, at up to 6 m/s;
            # the 0.3 s timeout never fires either, since old messages keep arriving.)
            self.joy_sub = self.create_subscription(Joy, self.get_parameter('joy_topic').value, self.joy_callback,
                                                    QoSProfile(depth=1))
            self.get_logger().info(f'deadman: hold joy button {self.get_parameter("deadman_button").value} '
                                   f'({self.get_parameter("joy_topic").value}) to drive')
        if float(self.get_parameter('pose_timeout').value) > 0.0:
            self.watchdog_timer = self.create_timer(0.1, self.watchdog)

        self.config = MPPIConfig()
        self.U = jnp.zeros((self.config.H, self.config.NU))  # mean control sequence
        # random keys made once up front, as numpy: a jax.random.split every step is its own
        # GPU op (~5 ms on the car). 2^16 keys last ~1 h at 20 Hz, then they repeat
        self.keys = np.asarray(jax.random.split(jax.random.PRNGKey(0), 1 << 16))
        self.key_i = 0
        self.key = self.keys[0]  # for the warm-up compiles

        # jax.jit compiles mppi_step for every distinct config (it is a static argument), which
        # takes seconds: the warm-up compile runs once at the end of __init__, with the final
        # config (defaults + the ROS-parameter overrides below + obstacle avoidance)

        # added: ROS-parameter overrides of the config
        max_steer = abs(float(self.get_parameter('max_steer').value))
        steer_left = float(self.get_parameter('max_steer_left').value)
        steer_right = float(self.get_parameter('max_steer_right').value)
        steer_left = steer_left if steer_left >= 0.0 else max_steer
        steer_right = steer_right if steer_right >= 0.0 else max_steer
        # yaw_gain: how much of the yaw rate of the bicycle model (v tan(delta) / wheelbase) the
        # car really turns with. The model in MPPI's rollouts and in the latency prediction is
        # that kinematic one; the simulated car turns 0.87 of it when it corners near the limit
        # (understeer). Without delay MPPI corrects that 100 times a second and nobody notices.
        # With the car's 0.19 s of delay it plans as if it turned 13 % more than it does, and
        # ends 0.4-0.6 m wide at every corner. As a longer wheelbase in the model: WB / yaw_gain.
        self.declare_parameter('yaw_gain', 1.0)
        yaw_gain = float(np.clip(self.get_parameter('yaw_gain').value, 0.5, 1.5))
        # added: the same per side, on top of yaw_gain: left (steering > 0) / right turns as measured
        # at low speed, driven radius against wheelbase / tan(steering command). In the rollouts,
        # the latency prediction and the detour planner's tightest turn per side
        self.declare_parameter('yaw_gain_left', 1.0)
        self.declare_parameter('yaw_gain_right', 1.0)
        gain_left = float(np.clip(self.get_parameter('yaw_gain_left').value, 0.5, 1.5))
        gain_right = float(np.clip(self.get_parameter('yaw_gain_right').value, 0.5, 1.5))
        # added: understeer. yaw rate = gain * v tan(delta) / (WB + understeer_k v^2) [understeer_k: rad per
        # m/s^2], and with understeer_ay [m/s^2] the lateral acceleration of that saturates: a_y =
        # understeer_ay tanh(a_y / understeer_ay). 0 = off, each. Fit of 11 bags (race3_0001-0005, final_run1
        # of 2026-11-30, test_NAME / understeer of 2026-12-02, by hand radius_041, grip_left,
        # grip_large_servo): understeer_k 0.009, understeer_ay 5.4, yaw_gain_left 1.33, yaw_gain_right 1.18
        # (the four go together; leaving one bag out: 0.0087-0.0096, 5.33-5.45). Model yaw rate / measured:
        # the constant gains 1.3-1.75 at 2-4 m/s with more than 0.2 rad of steering (corners) and 1.6 at
        # 6 m/s on the straights; this 0.88-1.00.
        # A first try, understeer_k 0.016 alone from the corners of 2026-11-30, said the car turns 0.44 x
        # the bicycle model at 6 m/s; on the straights (small angles) it turns 0.60-0.73 x. MPPI steered
        # 1.4-1.9 x too much there: bag `understeer`, the wobble grew to +-2.5 rad/s in 1.5 s at 6 m/s and
        # the car spun. In the rollouts, the latency prediction and the detour planner's tightest turn
        self.declare_parameter('understeer_k', 0.0)
        self.declare_parameter('understeer_ay', 0.0)
        understeer_k = float(np.clip(self.get_parameter('understeer_k').value, 0.0, 0.05))
        understeer_ay = max(float(self.get_parameter('understeer_ay').value), 0.0)
        overrides = dict(MAX_SPEED=float(self.get_parameter('max_speed').value),
                         WB=MPPIConfig.WB / yaw_gain,
                         UNDERSTEER_K=understeer_k,
                         UNDERSTEER_AY=understeer_ay,
                         YAW_GAIN_LEFT=gain_left,
                         YAW_GAIN_RIGHT=gain_right,
                         MAX_STEER=steer_left,
                         MIN_STEER=-steer_right,
                         T=int(self.get_parameter('num_samples').value),
                         H=int(self.get_parameter('horizon').value),
                         DT=float(self.get_parameter('dt').value),
                         OBS_CELLS=int(self.get_parameter('obs_cells').value),
                         Q=tuple(float(q) for q in self.get_parameter('Q').value),
                         Qf=tuple(float(q) for q in self.get_parameter('Qf').value),
                         R=tuple(float(q) for q in self.get_parameter('R').value),
                         Rd=tuple(float(q) for q in self.get_parameter('Rd').value),
                         LAMBDA=float(self.get_parameter('lambda').value),
                         ESS_TARGET=float(self.get_parameter('ess_target').value),
                         U_STD=tuple(float(q) for q in self.get_parameter('u_std').value))
        if any(getattr(self.config, k) != val for k, val in overrides.items()):
            self.config = dataclasses.replace(self.config, **overrides)
            self.U = jnp.zeros((self.config.H, self.config.NU))
        self.get_logger().info(f'steering limits: left {self.config.MAX_STEER:.3f}, '
                               f'right {-self.config.MIN_STEER:.3f} rad')
        c = self.config
        self.get_logger().info(
            f'model: tightest turn left {c.WB / (c.YAW_GAIN_LEFT * np.tan(c.MAX_STEER)):.2f} m, '
            f'right {c.WB / (c.YAW_GAIN_RIGHT * np.tan(-c.MIN_STEER)):.2f} m '
            f'(yaw gain {yaw_gain:.2f}, left x{c.YAW_GAIN_LEFT:.2f}, right x{c.YAW_GAIN_RIGHT:.2f})'
            + (f'; understeer_k {c.UNDERSTEER_K:.4f}, understeer_ay {c.UNDERSTEER_AY:.1f}: yaw rate x '
               + ', '.join(f'{yaw_rate(vv, 0.02, c, np) / (vv * np.tan(0.02) / MPPIConfig.WB):.2f} at {vv:g} m/s'
                           for vv in (2.0, 4.0, 6.0))
               + ' of the bicycle model for small angles; tightest turn at 4 m/s left '
               f'{4.0 / float(yaw_rate(4.0, c.MAX_STEER, c, np)):.2f} m, right '
               f'{-4.0 / float(yaw_rate(4.0, c.MIN_STEER, c, np)):.2f} m'
               if c.UNDERSTEER_K > 0.0 or c.UNDERSTEER_AY > 0.0 else ''))

        # reference speeds above the speed cap would fight the speed penalty: clip them
        # (raise the cap with the max_speed parameter, e.g. max_speed:=8.0 for an 8 m/s csv)
        self.waypoints[:, 3] = np.clip(self.waypoints[:, 3], 0.0, self.config.MAX_SPEED)

        # added: state for the warm start / covariance bonus
        self.Sigma = _prior_sigma(self.config)
        self.last_t = None    # time [s] of the odom message U was last aligned to
        self.last_xy = None
        self.cold = True
        self.comp_time = 0.0         # EMA of the time one control step takes [s]
        self.last_cmd = (0.0, 0.0)   # last published (acceleration, steering)
        self.cmd_hist = deque(maxlen=64)  # (time.monotonic(), acceleration, steering) per command
        self.last_log = 0.0
        self.last_cb = None   # wall time of the previous control step
        self.max_gap = 0.0    # longest gap between control steps since the last log line

        # ---- added: obstacle avoidance from /scan ----
        self.declare_parameter('avoid_obstacles', False)  # False = original behavior (autograder)
        self.declare_parameter('scan_topic', '/scan')
        # laser position ahead of the odom point [m]: sim = scan_distance_to_base_link in sim.yaml
        self.declare_parameter('lidar_offset', 0.0 if self.use_sim else 0.27)
        self.declare_parameter('steer_std', 0.2)  # wider steering samples so detours get sampled
        # clearance [m] of each footprint circle to the nearest scan point: < obs_radius = collision,
        # < obs_margin = soft penalty. 0.17 covers the car (half width 0.155 m)
        self.declare_parameter('obs_radius', 0.17)
        self.declare_parameter('obs_margin', 0.22)
        # reference speed x factor in [slow_min_factor, 1] from the closest scan return ahead
        self.declare_parameter('slow_near_obstacles', True)
        self.declare_parameter('slow_min_factor', 0.2)
        # half-angle [rad] of the "front" cone for slowing down; wider also catches obstacles
        # the car turns into (in the race2 bag both contacts came in at +40..+60 deg)
        self.declare_parameter('slow_front_angle', 0.3)
        # [m] the factor goes linearly from slow_min_factor at *_stop to 1 at *_free:
        # front = nearest return in the front cone, side = nearest return within +-90 deg
        self.declare_parameter('slow_front_stop', 0.3)
        self.declare_parameter('slow_front_free', 3.0)
        self.declare_parameter('slow_side_stop', 0.2)
        self.declare_parameter('slow_side_free', 0.6)
        # added: True = while the detour planner has a free, drivable plan, the factor comes from the
        # returns within slow_path_width [m] of that plan (by their distance along it), not from the cone
        # ahead and the sides: the car is not slowed by what the plan passes. Bag run_1202_133959: the
        # factor acted in 5.7 % of the steps, by the cone in 81 % of them, and the return that set it was
        # more than 0.25 m beside the car's straight-ahead line in 91 % (median 0.99 m ahead, 0.34 m to
        # the side). Something closer than slow_path_near [m] to the laser: cone and sides as before (the
        # closest the car came to anything in that bag: 0.21 m). NOT driven on the car
        self.declare_parameter('slow_on_path', False)
        self.declare_parameter('slow_path_width', 0.30)
        self.declare_parameter('slow_path_near', 0.35)
        # shift the reference sideways when it runs through an obstacle (avoids getting stuck)
        self.declare_parameter('shift_ref', True)
        self.declare_parameter('bend_lookahead', 4.0)  # [m] of path the offsets are planned over
        self.declare_parameter('bend_extra', 0.03)     # [m] bent path keeps obs_radius + this clearance
        # detour complete v * bend_lead_time + bend_lead_dist [m] before the obstacle (0, 0 = original)
        self.declare_parameter('bend_lead_time', 0.0)  # [s]
        self.declare_parameter('bend_lead_dist', 0.0)  # [m]
        # keep the current detour where no offset is free (unseen space behind an obstacle)
        self.declare_parameter('bend_hold_blind', False)
        # added: detour planner that knows the car's turning limit (plan_lateral_offsets_curv); False = original
        self.declare_parameter('bend_curvature', False)
        self.declare_parameter('native_detour', False)
        self.declare_parameter('native_grid', False)
        self.native_detour_dp = None
        self.native_grid = None
        native_detour = self.get_parameter('native_detour').value
        native_grid = self.get_parameter('native_grid').value
        if native_detour or native_grid:
            from .native_obstacles import NativeGrid, load_detour_dp
            from ament_index_python.packages import get_package_prefix

            library = os.path.join(get_package_prefix('f1tenth_mppi_stack'), 'lib', 'libf1tenth_mppi_stack_detour.so')
            if native_detour:
                self.native_detour_dp = load_detour_dp(library)
            if native_grid:
                self.native_grid = NativeGrid(library)
            self.get_logger().info(f'C backend: detour={native_detour}, grid={native_grid}')
        self.declare_parameter('bend_curv_scale', 1.0)     # x tan(steering limit) / wheelbase per side
        self.declare_parameter('bend_station', 0.5)        # [m] between the planned offsets
        self.declare_parameter('bend_consistency', 0.0)    # weight on |offset - last plan|: no side flipping
        # reference speed x slow_min_factor while the detour planner finds no free, drivable line
        self.declare_parameter('bend_fail_slow', False)
        # added: centre the obstacle grid this far ahead of the car [m] (see scan_to_grid)
        self.declare_parameter('grid_ahead', 0.0)
        self.declare_parameter('map_grid_ahead', 0.0)
        # added (experiment): [m] the grid cut to a strip this wide along the car (strip_grid), 0 = off
        # added: look further ahead only where the car is fast (the straights). The detour planner's path is
        # v * bend_look_time [s] long, between bend_lookahead and bend_lookahead_fast [m] (0 = off: always
        # bend_lookahead), and the grid is moved ahead with it so that it ends where the path ends; the
        # number of cells stays. 1.35 s: at 6 m/s the car needs ~8 m to slow down for something standing
        # (0.3 s of delays + braking at 2.5 m/s^2 to 2 m/s), at 4 m/s 3.6 m.
        # Simulator, v_max 6, a car parked on the main straight of final_track: with 6 m the detour is
        # planned 5.6 m before it and half the passes are closer than 0.4 m (race3_data/sim/plan_report.py)
        # added: the tyres in the detour plan. bend_ay [m/s^2] (0 = off): no curve of the plan sharper than
        # bend_ay / v^2, and where the plan is sharper than the waypoints the reference speed is held to what
        # that curve allows, braking for it with bend_decel [m/s^2] (plan_lateral_offsets_curv: ay, info)
        self.declare_parameter('bend_ay', 0.0)
        self.declare_parameter('bend_decel', 2.5)
        # added (with bend_ay): True = a detour's curves as gentle as the car needs them at the waypoints'
        # speed there, where such a detour exists, not as sharp as the speed it has now allows
        # (plan_lateral_offsets_curv v_gentle). NOT driven on the car
        self.declare_parameter('bend_gentle', False)
        self.bend_vlim = None    # (distances [m], speeds [m/s]) of the last detour plan
        self.declare_parameter('bend_lookahead_fast', 0.0)
        self.declare_parameter('bend_look_time', 1.35)
        self.declare_parameter('grid_width', 0.0)
        # added (experiment): csv path, one line per control step with the detour plan and what the grid
        # and the plan cost in time ('' = off). race3_data/sim/plan_report.py reads it
        self.declare_parameter('bend_log', '')
        self.bend_log = None
        if self.get_parameter('bend_log').value:
            self.bend_log = open(self.get_parameter('bend_log').value, 'w', buffering=1)
            self.bend_log.write('t,x,y,yaw,v,grid_ms,bend_ms,ok,narrow_d,d_start,o_max,' + ','.join(f'o{k}' for k in range(1, 9)) + ',v_bend'
                                # added: what held the reference speed in this step: the scan factor, the factor
                                # after the detour / narrow-gap rules, the speed cap (follow, detour curves, hold)
                                ',f_obs,f_slow,v_cap\n')
        # added: brake for a narrow gap on the planned path ahead (narrow_gap_ahead): reference speed
        # <= sqrt(narrow_speed^2 + 2 narrow_decel (d - v latency)) with d the distance to the first point
        # of the bent path with < narrow_clearance [m] clearance. 0 = off
        self.declare_parameter('narrow_clearance', 0.0)
        self.declare_parameter('narrow_speed', 1.5)   # [m/s] at the narrow point
        self.declare_parameter('narrow_decel', 2.0)   # [m/s^2]
        self.narrow_d = None     # distance to the narrow point found by the last detour plan
        # added: static map + obstacle memory instead of "unseen = blocked" (MapObstacles)
        self.declare_parameter('use_map_prior', False)
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('obstacle_depth', 0.3)      # [m] assumed depth behind each obstacle return
        self.declare_parameter('obstacle_decay', 0.8)      # memory hits x this per scan
        self.declare_parameter('obstacle_range', 3.0)      # [m] only returns closer than this are remembered
        self.bend_ok = True
        self.prev_bend = None    # (index of the first path point, offsets) of the last detour plan
        self.map_obs = None
        self.scan_seq = 0        # counts scans, so one scan is added to the memory only once
        self.mem_seq = -1
        # stuck recovery: back up when standing still for stuck_time s
        # cold start (after a reset) runs this many MPPI iterations at most. Each iteration costs
        # a full control step, so on a slow computer 10 iterations = a long blind gap, and a gap
        # longer than H*DT triggers the next reset -> keep it small on the car
        self.declare_parameter('cold_iters', int(MPPIConfig.N_ITER_COLD))
        self.declare_parameter('warm_iters', int(MPPIConfig.N_ITER))   # MPPI updates per control step
        self.t_grid = 0.0
        self.t_bend = 0.0
        self.declare_parameter('recovery', False)   # experimental: unreliable in tests, off
        self.declare_parameter('stuck_time', 1.0)       # [s]
        self.declare_parameter('reverse_time', 0.8)     # [s] shortest; up to 2.5 x when the nose is far off
        self.declare_parameter('reverse_speed', -0.6)   # [m/s]
        self.stuck_since = None
        self.stuck_at = None    # where the car was when it last moved on
        self.recover_until = None
        self.recover_steer = 0.0
        self.avoid = bool(self.get_parameter('avoid_obstacles').value)
        self.lidar_offset = float(self.get_parameter('lidar_offset').value)
        self.scan = None  # (ranges, angles, range_min) of the newest scan
        if self.avoid:
            self.scan_sub = self.create_subscription(
                LaserScan, self.get_parameter('scan_topic').value, self.scan_callback, qos)
            # the scan already sees the walls; the off-track penalty would only fight the detours
            self.config = dataclasses.replace(
                self.config, OFFTRACK_PENALTY=0.0,
                U_STD=(self.config.U_STD[0], float(self.get_parameter('steer_std').value)),
                OBS_RADIUS=float(self.get_parameter('obs_radius').value),
                OBS_MARGIN=float(self.get_parameter('obs_margin').value))
            cfg = self.config
            self.Sigma = _prior_sigma(cfg)
            # before the first scan: an all-free grid (zero obstacle cost), so the control loop
            # always runs the obstacle version of the step and only that one is compiled
            self.empty_grid = scan_to_grid(np.array([]), np.array([]), 0.0, 0.0, 0.0, 0.0, 0.0, cfg)
            self.get_logger().info(f'obstacle avoidance ON: {self.get_parameter("scan_topic").value}, '
                                   f'lidar_offset {self.lidar_offset} m, steer_std {cfg.U_STD[1]}, '
                                   f'obs_radius {cfg.OBS_RADIUS}, obs_margin {cfg.OBS_MARGIN}')
            if self.get_parameter('use_map_prior').value:
                # map_server publishes /map once, latched
                map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                     reliability=ReliabilityPolicy.RELIABLE)
                self.map_sub = self.create_subscription(
                    OccupancyGrid, self.get_parameter('map_topic').value, self.map_callback, map_qos)

        # ---- added: head-to-head. Other cars from the LiDAR (opponent_tracking.py): follow them, pass them ----
        self.declare_parameter('h2h', False)             # False = everything below is off
        self.declare_parameter('h2h_pass', True)         # False: follow only, never leave the line to pass
        self.declare_parameter('h2h_map_topic', '/map')  # static map: tells walls from cars
        self.declare_parameter('h2h_wall_margin', 0.25)  # [m] returns this close to a map wall are wall
        self.declare_parameter('h2h_range', 6.0)         # [m] cars are tracked up to this range
        # [m] an object is a moving car only after it has come this far forward along the track since it
        # was first seen (0 = by its speed alone). Bags race3_0002-0005: things that stand next to the
        # track and are not on the map counted as moving cars in 11-25 % of the scans while driving
        self.declare_parameter('h2h_moving_travel', 0.0)
        self.declare_parameter('h2h_opp_radius', float(MPPIConfig.OPP_RADIUS))
        self.declare_parameter('h2h_opp_margin', float(MPPIConfig.OPP_MARGIN))
        # the ego's body center ahead of its pose point [m]: sim pose = rear axle, car pose = laser
        self.declare_parameter('h2h_center_offset', 0.165 if self.use_sim else -0.105)
        self.declare_parameter('h2h_lat_sep', 0.7)       # [m] center-to-center sideways distance when passing
        self.declare_parameter('h2h_pass_kappa', 0.4)    # [1/m] pass only where the raceline is straighter
        self.declare_parameter('h2h_min_dv', 0.4)        # [m/s] pass only when this much faster
        # following distance, bumper to bumper: follow_gap + follow_time * v  [m, s]
        # 0.3 + 0.2 v (1.1 m at 4 m/s): close enough to attack out of a corner. Was 0.5 + 0.4 v
        # (2.1 m), which is what the 0.3 s of delay on the real car needs: raise it again there
        self.declare_parameter('h2h_follow_gap', 0.3)
        self.declare_parameter('h2h_follow_time', 0.2)
        # SWITCHBACK before the turn-in: a second body this far [m] on the inside of the defender
        self.declare_parameter('h2h_sb_block', 0.45)
        # how early the ego brakes behind a car: the deceleration it counts on [m/s^2] and its
        # reaction time [s] (pose age + control step + actuation). The defaults are for the car's
        # 0.3 s of delay; without delay they keep the ego 3 m behind a car of its own speed.
        # (1.0 is under half of what the car brakes with, and through a corner behind a car that
        # is slow there this term holds the ego 1.9-2.1 m back, where the same car without delays
        # is at 1.3-1.5 m. Tried with delays, 2026-11-29: 2.0 gives 1.6 m and no contact in 86
        # laps of the race map and 64 passes in Levine, and no pass on the race map that 1.0 does
        # not give. But behind a car as fast as itself the ego then reaches the next switchback
        # corner 1 m closer and 1 m/s faster, and in 6 of 8 runs was 0.06-0.23 m off that car's
        # rear corner at the apex. Left at 1.0.)
        self.declare_parameter('h2h_follow_decel', 1.0)
        self.declare_parameter('h2h_pass_margin', 0.5)   # [m] soft margin to the car being passed
        # > 0: corners are judged by the speed driven there (side by side behind slow cars, moving
        # up on the inside into a corner), e.g. 0.7 = 70 % of the grip. Off: it crashed in tests
        self.declare_parameter('h2h_grip_use', 0.0)
        self.declare_parameter('h2h_pass_wait', 3.0)     # [m] a pass may start this far before its room opens
        # [s] stand still this long after the map is there. For the simulator, where the
        # opponent's controller starts 1-3 s after the ego's: the ego then reached a car that was
        # only just moving off at 4 m/s. 0 on the car.
        self.declare_parameter('h2h_start_hold', 0.0)
        self.h2h_go_t = None
        self.declare_parameter('h2h_standing_cars', True)  # tracked objects that stand still count as car bodies
        self.declare_parameter('h2h_scan_motion', True)    # bring the scan from its own time to the pose's
        self.declare_parameter('h2h_standing_speed', 1.8)  # [m/s] past a car that stands on the track
        # added: a standing object closer than this [m] to a wall of the map is not a car that stands on the
        # track: no car body in the cost and no h2h_standing_speed for it (the obstacle grid still has it).
        # 0 = off. Bag run_1202_143040, raceline v6: where the real boundary is 0.2-0.3 m inside the map's
        # wall (corner at s 42-46) the tracker has a standing object, and the reference went down to 1.8 m/s
        # there every lap with the detour plan free and no scan factor; 77 % of the steps with a speed cap
        # in that bag had no curve limit from the detour plan at all. NOT driven on the car
        self.declare_parameter('h2h_standing_wall', 0.0)
        # added: the inside line of a tight corner when the car ahead takes it wide (h2h.py Tactician._dive).
        # h2h_dive_out [m]: that car is this far outside of the raceline (0 = off); h2h_dive_kappa [1/m]:
        # a corner this tight; h2h_dive_gap [m]: from at most this far behind it; h2h_dive_dv [m/s]: closing
        # speed while still behind it. NOT driven on the car
        self.declare_parameter('h2h_dive_out', 0.0)
        self.declare_parameter('h2h_dive_kappa', 0.6)
        self.declare_parameter('h2h_dive_gap', 2.5)
        self.declare_parameter('h2h_dive_dv', 1.0)
        self.declare_parameter('h2h_react_time', 0.35)
        # the laser sees a car's rear box (12 x 12 x 20 cm, required on every car): True = a cluster
        # is that box, the car's center 0.23 m ahead of it; False = a cluster is the car's body
        self.declare_parameter('h2h_box', True)
        # the pose's stamp minus this is the time the pose is really from [s]: 0 with the fused pose,
        # ~0.125 with the particle filter's own pose (it stamps at publish time)
        self.declare_parameter('h2h_pose_lag', 0.0)
        # switchback: json of scripts/make_apex_lines.py in waypoints/ ('' = off). When the car ahead
        # covers the inside before a corner, the ego takes the late-apex line through it
        self.declare_parameter('h2h_lines', '')
        self.declare_parameter('h2h_sb_inside', 0.2)    # [m] the opponent counts as inside from here
        self.declare_parameter('h2h_sb_max_gap', 3.0)   # [m] only when this close behind it
        self.declare_parameter('h2h_sb_speed', 0.8)     # entry speed needed, as a fraction of the raceline's
        self.declare_parameter('h2h_sb_corners', '')    # 'corner2' or 'corner1,corner2': only these ('' = all)
        self.declare_parameter('h2h_sb_commit', False)  # True: a started switchback is never given up
        # [m] a corner is armed only if the line model predicts that the late-apex line gains at
        # least this much on a car that covers the inside there ('gain_m' of make_apex_lines.py).
        # Where the inside line costs the defender little (a hairpin around a thin island) or
        # there is no room to cut back (a narrow corner), going wide only loses ground.
        self.declare_parameter('h2h_sb_min_gain', 1.0)
        # the line model at run time: time the switchback by who is first where the lines cross,
        # and predict a car that covers the inside along the defender's line
        self.declare_parameter('h2h_sb_model', True)
        # right of way: next to a car, on the inside of the corner ahead and faster (or already ahead)
        # -> keep the line and the speed instead of following / braking when it closes the door
        self.declare_parameter('h2h_claim', True)
        self.declare_parameter('h2h_claim_dv', 0.2)     # [m/s] faster by at least this
        self.declare_parameter('h2h_claim_room', 0.15)  # [m] room the other car is expected to leave
        self.declare_parameter('h2h_log', '')            # csv path: one line per control step (debugging)
        # slow_near_obstacles looks at every scan return, walls included: in a hairpin the outer wall
        # is in the front cone and the car brakes for it (0.6 s of an 8.3 s lap in the simulator).
        # True: returns that are walls of the static map are left out, only real obstacles slow it
        self.declare_parameter('slow_ignore_walls', False)
        self.h2h = None
        self.h2h_log = None
        self.h2h_frame = None
        if self.avoid and (self.get_parameter('h2h').value or self.get_parameter('slow_ignore_walls').value):
            # the raceline as a frame + the static map (wall distances): for both features
            self.h2h_frame = h2h_lib.TrackFrame(self.waypoints)
            map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.h2h_map_sub = self.create_subscription(
                OccupancyGrid, self.get_parameter('h2h_map_topic').value, self.h2h_map_callback, map_qos)
        self.scan_stamp = 0.0             # stamp of the newest scan
        self.pose_buf = deque(maxlen=100) # (time, x, y, yaw): to look up the pose at the time of a scan
        if self.avoid and self.get_parameter('h2h').value:
            gp = lambda k: self.get_parameter(k).value
            self.config = dataclasses.replace(self.config, OPP_RADIUS=float(gp('h2h_opp_radius')),
                                              OPP_MARGIN=float(gp('h2h_opp_margin')),
                                              EGO_CENTER=float(gp('h2h_center_offset')))
            cfg = self.config
            box = bool(gp('h2h_box'))
            self.h2h_tracker = h2h_lib.OpponentTracker(self.h2h_frame, wall_margin=float(gp('h2h_wall_margin')),
                                                       max_range=float(gp('h2h_range')),
                                                       depth=0.05 if box else 0.2, center_ahead=0.23 if box else 0.0,
                                                       moving_travel=float(gp('h2h_moving_travel')))
            self.h2h_merge = False   # coming back to the raceline after a pass / switchback
            self.h2h_limits = dict(a_lat=opts['a_lat'], a_lon=opts['a_lon'], v_min=opts['v_min'], v_max=opts['v_max'])
            self.h2h_speed_scale = float(self.get_parameter('speed_scale').value)
            sb_corners, self.h2h_attack_wps = [], None
            self.h2h_sb_model = None
            if gp('h2h_lines'):
                ls = lines_lib.load_line_set(os.path.join(wp_dir, gp('h2h_lines')))
                d_att = lines_lib.fit_offsets(ls['attack'], len(self.waypoints))
                self.h2h_attack_d = d_att
                self.h2h_attack_wps = lines_lib.make_waypoints(
                    self.waypoints[:, :2], d_att, a_lat=opts['a_lat'], a_lon=opts['a_lon'],
                    v_min=opts['v_min'], v_max=opts['v_max'])
                self.h2h_attack_wps[:, 3] = np.clip(
                    self.h2h_attack_wps[:, 3] * float(self.get_parameter('speed_scale').value), 0.0, cfg.MAX_SPEED)
                # the same lines as the line model drives them, for the timing of the switchback
                # and for predicting a car that covers the inside (Tactician._sb_timing, sb_predict)
                d_def = lines_lib.fit_offsets(ls['defend'], len(self.waypoints))
                def_wps = lines_lib.make_waypoints(self.waypoints[:, :2], d_def, a_lat=opts['a_lat'], a_lon=opts['a_lon'],
                                                   v_min=opts['v_min'], v_max=opts['v_max'])

                def lap_clock(w):
                    seg = np.hypot(*(np.roll(w[:, :2], -1, axis=0) - w[:, :2]).T)
                    dt = seg / np.maximum(0.5 * (w[:, 3] + np.roll(w[:, 3], -1)), 1e-3)
                    return np.r_[0.0, np.cumsum(dt)[:-1]], float(dt.sum())
                (t_att, T_att), (t_def, T_def) = lap_clock(self.h2h_attack_wps), lap_clock(def_wps)
                def def_profile(slow, _w=def_wps.copy()):
                    # the defender's line for a car that takes corners `slow` times slower
                    _w[:, 3] = lines_lib.speed_profile(_w[:, :2], a_lat=opts['a_lat'] / slow ** 2, a_lon=opts['a_lon'],
                                                       v_min=opts['v_min'] / slow, v_max=opts['v_max'])
                    t, T = lap_clock(_w)
                    return _w[:, 3].copy(), (np.roll(t, -1) - t) % T
                self.h2h_sb_model = dict(d_att=d_att, d_def=d_def, v_att=self.h2h_attack_wps[:, 3].copy(),
                                         v_def=def_wps[:, 3], t_att=t_att, t_def=t_def, T_att=T_att, T_def=T_def,
                                         profile=def_profile)
                # (all of them now, 5 % apart: 0.2 s here instead of 10 ms each in the middle of a corner)
                self.h2h_sb_model['profiles'] = {g: def_profile(g / 20.0) for g in range(20, 37)}
                only = [c for c in str(gp('h2h_sb_corners')).split(',') if c]
                sb_corners = [c for c in ls['corners'] if not only or c['name'] in only]
                weak = [c for c in sb_corners if c.get('gain_m', np.inf) < float(gp('h2h_sb_min_gain'))]
                sb_corners = [c for c in sb_corners if c not in weak]
                self.get_logger().info(
                    f'switchback: {gp("h2h_lines")}, {len(sb_corners)} corners armed '
                    f'({", ".join("%s apex %.1f m" % (c["name"], c["s_apex"]) for c in sb_corners)}), '
                    f'late-apex line up to {np.abs(d_att).max():.2f} m from the raceline'
                    + (f'; not armed, predicted gain under {float(gp("h2h_sb_min_gain")):.1f} m: '
                       + ', '.join('%s (%+.1f m)' % (c['name'], c['gain_m']) for c in weak) if weak else ''))
            self.h2h_tac = Tactician(self.h2h_frame, lat_sep=float(gp('h2h_lat_sep')),
                                             corners=sb_corners, sb_inside=float(gp('h2h_sb_inside')),
                                             sb_max_gap=float(gp('h2h_sb_max_gap')), sb_speed=float(gp('h2h_sb_speed')),
                                             sb_commit=bool(gp('h2h_sb_commit')),
                                             claim=bool(gp('h2h_claim')), claim_dv=float(gp('h2h_claim_dv')),
                                             pass_kappa=float(gp('h2h_pass_kappa')),
                                             min_dv=float(gp('h2h_min_dv')) if gp('h2h_pass') else 1e9,
                                             follow_gap=float(gp('h2h_follow_gap')),
                                             follow_time=float(gp('h2h_follow_time')),
                                             follow_decel=float(gp('h2h_follow_decel')), a_lat=float(opts['a_lat']),
                                             grip_use=float(gp('h2h_grip_use')), pass_wait=float(gp('h2h_pass_wait')),
                                             react_time=float(gp('h2h_react_time')),
                                             dive_out=float(gp('h2h_dive_out')), dive_kappa=float(gp('h2h_dive_kappa')),
                                             dive_gap=float(gp('h2h_dive_gap')), dive_dv=float(gp('h2h_dive_dv')))
            self.h2h_tac.sb_model = self.h2h_sb_model if gp('h2h_sb_model') else None
            self.h2h_seq = -1       # scan the tracker was last updated with
            self.h2h_t = None       # its time
            self.h2h_pose_lag = float(gp('h2h_pose_lag'))
            self.h2h_pub_t = 0.0
            self.h2h_marker_pub = self.create_publisher(MarkerArray, '~/h2h/markers', 1)
            self.h2h_track_pub = self.create_publisher(Odometry, '~/h2h/opp_track', 1)  # nearest car
            self.h2h_line_markers = self.make_h2h_line_markers()
            self.h2h = True
            if gp('h2h_log'):
                self.h2h_log = open(gp('h2h_log'), 'w')
                self.h2h_log.write('t,state,side,s_e,d_e,v_e,gap,d_opp,v_opp,v_cap,d_pass,n_moving,a_cmd,steer_cmd,dt_trk,'
                                   'f_slow,v_ref0,v_refH,f_obs,narrow_d,sb_lead,sb_slow,corner_slow,sb_early,sb_te,sb_to,sb_sc,d_ref,'
                                   # added: age_ms = the pose's stamp -> the start of this step; step_ms = start of the
                                   # step -> command published, of the step before (as a_cmd, steer_cmd)
                                   'age_ms,step_ms\n')
            self.get_logger().info(f'head-to-head ON: waiting for {gp("h2h_map_topic")}; '
                                   f'pass {"on" if gp("h2h_pass") else "off"}, '
                                   f'opp radius {cfg.OPP_RADIUS} / margin {cfg.OPP_MARGIN} m')

        # ---- diagnostics (logging only): where do the ~200 ms on the car come from ----
        # per-segment callback times [s], printed as p50/max with the 2 s log line
        self.seg = {k: [] for k in ('pre', 'ref', 'prep', 'obs', 'mppi', 'pub', 'age')}

        # garbage collector pauses: every gen-2 collection, other generations only if > 5 ms
        self._gc_t0 = None

        def _gc_cb(phase, info):
            if phase == 'start':
                self._gc_t0 = time.perf_counter()
            elif self._gc_t0 is not None:
                dt = time.perf_counter() - self._gc_t0
                if info['generation'] == 2 or dt > 0.005:
                    self.get_logger().warn(
                        f'GC gen-{info["generation"]} took {1e3 * dt:.0f} ms '
                        f'(collected {info["collected"]})')

        gc.callbacks.append(_gc_cb)

        # the warm-up compiles, once, with the final config: exactly the steps the control loop runs
        cfg = self.config
        z_x, z_ref = np.zeros(cfg.NX), np.zeros((cfg.H + 1, cfg.NX))
        t_compile = time.perf_counter()
        if self.h2h:
            far = h2h_lib.predict_opponents(self.h2h_frame, [], np.zeros(cfg.H + 1), cfg.OPP_MAX,
                                            margin=cfg.OPP_MARGIN)
            mppi_step_h2h(self.key, self.U, z_x, z_ref, self.empty_grid, far, cfg)[0].block_until_ready()
            mppi_step_obs(self.key, self.U, z_x, z_ref, self.empty_grid, cfg)[0].block_until_ready()
        elif self.avoid and cfg.ADAPTIVE_COV:
            mppi_step_cov_obs(self.key, self.U, self.Sigma, z_x, z_ref, self.empty_grid, cfg)
        elif self.avoid:
            mppi_step_obs(self.key, self.U, z_x, z_ref, self.empty_grid, cfg)
        elif cfg.ADAPTIVE_COV:
            mppi_step_cov(self.key, self.U, self.Sigma, z_x, z_ref, cfg)
        else:
            mppi_step(self.key, self.U, z_x, z_ref, cfg)
        shift_warm_start(self.U, self.Sigma, 1, cfg)
        self.get_logger().info(f'warm-up compile: {time.perf_counter() - t_compile:.1f} s')

        # turned on only after all warm-up compiles: from here on every "Compiling ..."
        # line is a compile while driving
        jax.config.update("jax_log_compiles", True)

    def odom_callback(self, odom_msg):
        cfg = self.config
        # TODO: extract the state x0 = [p_x, p_y, yaw, v] from the ROS msg
        p = odom_msg.pose.pose.position
        q = odom_msg.pose.pose.orientation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y ** 2 + q.z ** 2))
        v = odom_msg.twist.twist.linear.x  # body frame: forward speed
        if not self.use_sim and self.measured_speed is not None:
            v = self.measured_speed  # real car: speed from the VESC
        x0 = np.array([p.x, p.y, yaw, v])
        t_start = time.perf_counter()
        # added (h2h_log age_ms): how old the pose's stamp is when this step starts
        self.pose_age = (self.get_clock().now().nanoseconds * 1e-9
                         - (odom_msg.header.stamp.sec + 1e-9 * odom_msg.header.stamp.nanosec))
        if self.last_cb is not None:
            self.max_gap = max(self.max_gap, t_start - self.last_cb)
        self.last_cb = t_start

        # latency compensation: the command computed now reaches the car only after this step's
        # compute time, so plan from where the car will be then (last command held meanwhile)
        lat = float(self.get_parameter('latency_comp').value)
        if lat < 0.0:
            lat = min(self.comp_time, 0.2)
        # added (latency_hold): then the last command, held for this long (see the parameter)
        hold_s = float(self.get_parameter('latency_hold').value)
        if hold_s < 0.0:
            hold_s = min(self.comp_time, 0.2)
        if self.last_t is None:  # first message / cold start: nothing to compensate yet
            lat = hold_s = 0.0
        if lat + hold_s > 1e-3:
            a_prev, d_prev = self.last_cmd
            n_sub = int(np.ceil((lat + hold_s) / 0.01))
            h = (lat + hold_s) / n_sub
            # added (latency_history): over the delay the car still gets the commands sent during the
            # last `lat` s, in order -- not the last one held. With lat ~0.3 s holding the last one
            # predicted heading errors of 30+ deg whenever the steering changed (closed-loop sim)
            hist = list(self.cmd_hist) if self.get_parameter('latency_history').value else []
            now = time.monotonic()

            def cmd_at(tau, last=(0.0, 0.0)):
                for t_cmd, a_c, d_c in hist:   # the newest command sent by tau
                    if t_cmd > tau:
                        break
                    last = (a_c, d_c)
                return last

            # added (steer_rate): the wheels do not jump to a commanded angle, they turn there at
            # steer_rate at most. Predicting with the commanded angles turned the car further
            # than it really turns during the delay: MPPI planned from a pose that was already
            # into the corner, steered less, and the real car turned in late and ran 0.4-0.6 m
            # wide at every corner (8.6 s per lap instead of 7.8 with the car's delays; and the
            # longer the compensation, the worse). So: follow the angle the wheels really have.
            rate = float(self.get_parameter('steer_rate').value) if hist else 0.0
            if rate > 0.0:
                if self.steer_act is None:
                    self.steer_act, self.steer_act_t = cmd_at(now - lat)[1], now
                tt = self.steer_act_t          # bring it up to now with what reached the car since
                while tt < now - 1e-6:
                    dt_s = min(0.01, now - tt)
                    d_c = cmd_at(tt - lat, (0.0, self.steer_act))[1]
                    self.steer_act += float(np.clip(d_c - self.steer_act, -rate * dt_s, rate * dt_s))
                    tt += dt_s
                self.steer_act_t = now
            d_act = self.steer_act
            for j in range(n_sub):
                if hist:
                    # the command active then (past `now`: the newest one, held for latency_hold)
                    a_prev, d_prev = cmd_at(now - lat + j * h)
                if rate > 0.0:
                    d_act += float(np.clip(d_prev - d_act, -rate * h, rate * h))
                    d_prev = d_act
                x0 = x0 + h * np.array([x0[3] * np.cos(x0[2]), x0[3] * np.sin(x0[2]),
                                        float(yaw_rate(x0[3], d_prev, cfg, np)), a_prev])
            x0[3] = float(np.clip(x0[3], cfg.MIN_SPEED, cfg.MAX_SPEED))
        v_plan = float(x0[3])   # the speed when the command of this step takes effect

        # TODO: Calculate the reference trajectory for the next H steps
        #       with the current vehicle state.
        #       ref_x, ref_y, ref_yaw, ref_v are columns of self.waypoints
        # added: the obstacle slowdown scales the speed profile BEFORE the reference is built, so
        # the reference points are spaced for the slower speed too. Scaling only ref[:, 3] afterwards
        # left the points spaced for full speed, and the position cost (Q x, y = 5) beat the speed
        # cost (Q v = 1): bags wobble_1102_1350 / 1431 drove ~1.9 m/s at any obstacle distance
        scan = self.scan if self.avoid else None
        f_slow = 1.0
        # added (head-to-head): track the other cars, take the moving ones out of the scan (the static
        # obstacle code below then does not brake or detour for them), follow or pass the one ahead
        opp_pred, wps_h2h, v_cap = None, None, np.inf
        if self.avoid and scan is None:
            # Avoidance is on and there is no scan yet: do not drive blind. (In the simulator the
            # first scan sometimes comes a second after the first pose: the car set off without
            # it and ran into the car parked in front of it.)
            v_cap = 0.0
        if self.h2h and scan is not None:
            t_pose = odom_msg.header.stamp.sec + 1e-9 * odom_msg.header.stamp.nanosec
            scan, opp_pred, v_cap, wps_h2h = self.h2h_step(scan, p.x, p.y, yaw, v, t_pose, lat + hold_s)
        if time.time() < self.start_time:
            v_cap = 0.0
        hold = self.hold_reason(p.x, p.y)   # added: deadman released / pose far from the raceline
        if hold != self.hold_why:
            self.get_logger().warn(f'holding at speed 0: {hold}' if hold else 'released: driving')
            self.hold_why = hold
        if hold:
            v_cap = 0.0
        if scan is not None and self.get_parameter('slow_near_obstacles').value:
            r_slow = scan[0]
            if self.h2h_frame is not None and self.h2h_frame.wall_dist is not None \
                    and self.get_parameter('slow_ignore_walls').value:
                # walls of the map are not obstacles: only what the map does not have slows the car
                a_w = yaw + scan[1]
                ok = np.isfinite(r_slow)
                r0 = np.where(ok, r_slow, 0.0)
                wall = self.h2h_frame.clearance(p.x + self.lidar_offset * np.cos(yaw) + r0 * np.cos(a_w),
                                                p.y + self.lidar_offset * np.sin(yaw) + r0 * np.sin(a_w)) \
                    <= float(self.get_parameter('h2h_wall_margin').value)
                r_slow = np.where(ok & wall, np.inf, r_slow)
            f_slow = obstacle_speed_factor(r_slow, scan[1], scan[2],
                                           f_min=float(self.get_parameter('slow_min_factor').value),
                                           front_half_angle=float(self.get_parameter('slow_front_angle').value),
                                           front_stop=float(self.get_parameter('slow_front_stop').value),
                                           front_free=float(self.get_parameter('slow_front_free').value),
                                           side_stop=float(self.get_parameter('slow_side_stop').value),
                                           side_free=float(self.get_parameter('slow_side_free').value))
            # added (slow_on_path): while the last detour plan is free and drivable, only what lies on that
            # plan slows the car, not what it passes. Not when something is closer than slow_path_near
            # to the laser: then the cone and the sides count as before
            path_xy = getattr(self, 'last_bent_path', None)
            if (f_slow < 1.0 and self.get_parameter('slow_on_path').value and self.bend_ok
                    and path_xy is not None and self.get_parameter('shift_ref').value):
                near = r_slow[np.isfinite(r_slow) & (r_slow > max(float(scan[2]), 0.1)) & (np.abs(scan[1]) < 0.5 * np.pi)]
                if not len(near) or float(np.min(near)) >= float(self.get_parameter('slow_path_near').value):
                    f_slow = max(f_slow, path_speed_factor(
                        r_slow, scan[1], p.x + self.lidar_offset * np.cos(yaw), p.y + self.lidar_offset * np.sin(yaw),
                        yaw, path_xy, float(self.get_parameter('slow_path_width').value),
                        f_min=float(self.get_parameter('slow_min_factor').value),
                        d_stop=float(self.get_parameter('slow_front_stop').value),
                        d_free=float(self.get_parameter('slow_front_free').value), native_grid=self.native_grid))
        f_obs = f_slow   # for the h2h log: the part from returns near the car
        if scan is not None and not self.bend_ok and self.get_parameter('bend_fail_slow').value:
            # added: the last detour plan found no free, drivable line -> slow down early
            f_slow = min(f_slow, float(self.get_parameter('slow_min_factor').value))
        if scan is not None and self.narrow_d is not None:
            # added: narrow gap ahead on the last detour plan -> brake in time to reach it at narrow_speed
            lat_s = max(float(self.get_parameter('latency_comp').value), 0.0) + hold_s
            d = self.narrow_d - max(v, 0.0) * (lat_s + cfg.DT)   # the plan is one step old
            # (its own name: as `v_cap` this replaced the head-to-head follow cap whenever a narrow
            # gap was in sight, and the car accelerated at full throttle 1.4 m/s over the cap into
            # the hairpin behind a 0.7x car and hit it)
            v_narrow = np.sqrt(float(self.get_parameter('narrow_speed').value) ** 2
                               + 2.0 * float(self.get_parameter('narrow_decel').value) * max(d, 0.0))
            i_car = int(np.argmin(np.hypot(self.waypoints[:, 0] - p.x, self.waypoints[:, 1] - p.y)))
            # (head-to-head) ... unless the narrow point is BEHIND a moving car ahead: what the
            # scan cannot see past that car is not a gap between obstacles. (Levine, 40 passes
            # behind a car: 389 steps with a narrow gap, every one of them beyond that car, none
            # on the same stretches without a car ahead; each took 15-25 % off the reference
            # speeds for a step or two.) The car itself is the tactician's to follow or pass.
            gap_h2h = self.h2h_tac.gap if self.h2h else np.nan
            if not (np.isfinite(gap_h2h) and gap_h2h > 0.0 and self.narrow_d > gap_h2h - 0.5):
                f_slow = min(f_slow, v_narrow / max(float(self.waypoints[i_car, 3]), 0.1))
        if scan is not None and self.bend_vlim is not None:
            # added (bend_ay): the curves of the last detour plan, each with the speed the tyres allow
            # there: be that slow when the car gets there
            d_b = self.bend_vlim[0] - max(v, 0.0) * (max(float(self.get_parameter('latency_comp').value), 0.0) + hold_s + cfg.DT)
            v_cap = min(v_cap, float(np.min(np.sqrt(
                self.bend_vlim[1] ** 2 + 2.0 * float(self.get_parameter('bend_decel').value) * np.maximum(d_b, 0.0)))))
        wps = self.waypoints if wps_h2h is None else wps_h2h  # PASS: the line next to the opponent
        t_a = time.perf_counter()
        # v_cap (following a car) is a speed, not a factor: a factor taken at the car's own waypoint
        # still lets the reference speed up further ahead, where the profile is faster
        ref = self.calc_ref_trajectory(x0, wps[:, 0], wps[:, 1], wps[:, 2],
                                       np.minimum(wps[:, 3] * f_slow, v_cap))
        self.h2h_dbg = (f_slow, float(np.asarray(ref)[1, 3]), float(np.asarray(ref)[-1, 3]), f_obs,
                        -1.0 if self.narrow_d is None else self.narrow_d)  # for the h2h log
        t_b = time.perf_counter()

        # TODO: warm start: the first input of self.U was applied at the last
        #       step, so shift self.U one step forward (drop the first input
        #       and repeat the last one)
        # Shift by the number of DT steps elapsed since the last shift (odom can arrive
        # faster than 1/DT); reset if time jumps backwards or the car is teleported.
        t = odom_msg.header.stamp.sec + 1e-9 * odom_msg.header.stamp.nanosec
        # same reset conditions as before, but log which one fired
        reasons = []
        if self.last_t is not None:
            d_jump = np.hypot(p.x - self.last_xy[0], p.y - self.last_xy[1])
            if d_jump > 1.0:
                reasons.append(f'pose jump {d_jump:.2f} m')
            if t < self.last_t:
                reasons.append(f'stamp backwards {1e3 * (t - self.last_t):.0f} ms')
            elif t - self.last_t > cfg.H * cfg.DT:
                reasons.append(f'gap {t - self.last_t:.2f} s')
        if self.last_t is None or reasons:
            if reasons:  # the cold start on the first message is expected: not reported
                self.get_logger().warn('cold reset: ' + ', '.join(reasons))
            self.U = jnp.zeros((cfg.H, cfg.NU))
            self.Sigma = _prior_sigma(cfg)
            self.last_t = t
            self.cold = True
        else:
            n = int((t - self.last_t) / cfg.DT + 1e-6)
            if n > 0:
                self.U, self.Sigma = shift_warm_start(self.U, self.Sigma, n, cfg)
                self.last_t += n * cfg.DT
        self.last_xy = (p.x, p.y)
        t_c = time.perf_counter()

        # added: local clearance grid from the newest scan, placed with the measured pose
        # (not the latency-compensated x0: the scan was taken where the car is now)
        obs = self.empty_grid if self.avoid else None  # no scan yet: nothing seen, no obstacle cost
        if scan is not None:
            ranges, angles, range_min = scan
            tg = time.perf_counter()
            if self.map_obs is not None:  # added: map + obstacle memory (use_map_prior)
                if self.mem_seq != self.scan_seq:
                    self.map_obs.update(ranges, angles, range_min, p.x, p.y, yaw, self.lidar_offset)
                    self.mem_seq = self.scan_seq
                obs = self.map_obs.local_grid(
                    ranges, angles, range_min, p.x, p.y, yaw, self.lidar_offset, cfg,
                    ahead=self.grid_ahead_at(v, 'map_grid_ahead'),
                )
            else:
                obs = scan_to_grid(ranges, angles, range_min, p.x, p.y, yaw, self.lidar_offset, cfg,
                                   ahead=self.grid_ahead_at(v, 'grid_ahead'), native_grid=self.native_grid)
            if float(self.get_parameter('grid_width').value) > 0.0:
                obs = strip_grid(obs, p.x, p.y, yaw, float(self.get_parameter('grid_width').value),
                                 cfg, native_grid=self.native_grid)
            tb = time.perf_counter()
            if self.get_parameter('shift_ref').value:
                wps_saved, self.waypoints = self.waypoints, wps  # detours are planned around the line in use
                try:
                    ref = self.bend_ref(np.asarray(ref, dtype=float), p.x, p.y, yaw, obs,
                                        (ranges, angles), cfg, v=v)
                finally:
                    self.waypoints = wps_saved
            te = time.perf_counter()
            self.t_grid = 0.9 * self.t_grid + 0.1 * (tb - tg)   # timing for the log line
            self.t_bend = 0.9 * self.t_bend + 0.1 * (te - tb)
            if self.bend_log is not None and self.prev_bend is not None and self.get_parameter('shift_ref').value:
                o = np.asarray(self.prev_bend[1], dtype=float)     # offsets every 0.1 m of path, from the car
                far = np.nonzero(np.abs(o) > 0.1)[0]
                at = [f'{o[10 * k]:.2f}' if 10 * k < len(o) else 'nan' for k in range(1, 9)]
                self.bend_log.write(
                    f'{time.time():.3f},{p.x:.3f},{p.y:.3f},{yaw:.3f},{v:.2f},{1e3 * (tb - tg):.2f},{1e3 * (te - tb):.2f},'
                    f'{int(self.bend_ok)},{-1.0 if self.narrow_d is None else self.narrow_d:.2f},'
                    f'{0.1 * far[0] if len(far) else -1.0:.1f},{o[int(np.argmax(np.abs(o)))]:.2f},' + ','.join(at)
                    + (f',{float(np.min(self.bend_vlim[1])):.2f}' if self.bend_vlim is not None else ',inf')
                    + f',{f_obs:.2f},{f_slow:.2f},{min(float(v_cap), 99.0):.2f}\n')

        # a new random key at every step, so MPPI draws new samples
        subkey = self.next_key()
        t_o = time.perf_counter()
        # TODO: run MPPI, keep the new mean control sequence in self.U
        # From a cold start (U = 0) a single update is noisy, so iterate a few times
        was_cold = self.cold
        # warm_iters: MPPI updates per control step. One update per step is one improvement of
        # the plan per step: at the simulator's 166 steps per second the plan is refined 166 times
        # a second, at the car's 22 only 22 times, and the same controller is 0.65 s per lap
        # slower on the same track with no delay at all (it turns in late and runs wide).
        n_iter = cfg.N_ITER_COLD if self.cold else max(cfg.N_ITER, int(self.get_parameter('warm_iters').value))
        if self.cold:  # added: fewer cold-start iterations on a slow computer (car)
            n_iter = min(n_iter, int(self.get_parameter('cold_iters').value))
        self.cold = False
        for it in range(n_iter):
            if it > 0:
                subkey = self.next_key()
            if self.h2h:
                if opp_pred is None:
                    # A field of far-away placeholder cars contributes exactly zero cost.
                    self.U, X, w = mppi_step_obs(subkey, self.U, x0, ref, obs, cfg)
                else:
                    self.U, X, w = mppi_step_h2h(subkey, self.U, x0, ref, obs, opp_pred, cfg)
            elif obs is not None:  # added: same update plus the obstacle cost
                if cfg.ADAPTIVE_COV:
                    self.U, X, w, self.Sigma = mppi_step_cov_obs(subkey, self.U, self.Sigma, x0, ref, obs, cfg)
                else:
                    self.U, X, w = mppi_step_obs(subkey, self.U, x0, ref, obs, cfg)
            elif cfg.ADAPTIVE_COV:
                self.U, X, w, self.Sigma = mppi_step_cov(subkey, self.U, self.Sigma, x0, ref, cfg)
            else:
                self.U, X, w = mppi_step(subkey, self.U, x0, ref, cfg)
        # wait for the GPU here (float(self.U[0, 0]) below waits anyway), so the
        # wait is counted in the mppi segment instead of pub
        self.U.block_until_ready()
        t_d = time.perf_counter()

        # TODO: publish drive message: steering delta_0, speed v + a_0 * DT
        #       (float() turns a JAX array into a number)
        # copy U to the CPU once: every self.U[i, j] is its own GPU op (~5 ms each on the car)
        U_host = np.asarray(self.U)
        a0 = float(np.clip(U_host[0, 0], cfg.MIN_ACCEL, cfg.MAX_ACCEL))
        delta0 = float(np.clip(U_host[0, 1], cfg.MIN_STEER, cfg.MAX_STEER))
        drive = AckermannDriveStamped()
        drive.header.stamp = self.get_clock().now().to_msg()
        drive.header.frame_id = 'ego_racecar/base_link' if self.use_sim else 'base_link'
        drive.drive.steering_angle = delta0
        lead = float(self.get_parameter('accel_lead_time' if a0 > 0.0 else 'brake_lead_time').value)
        # speed_cmd_predicted: v + a0 * lead from the speed the car WILL have when the command
        # arrives (the latency-compensated one the plan starts from), not the one measured now.
        # With 0.19 s of delay and the measured speed, a command sent while accelerating at
        # 2.5 m/s^2 is 0.5 m/s old on arrival: it asked for about the speed the car had by then,
        # and the car accelerated at half of what MPPI planned (1.3 instead of 2.4 m/s^2 in the
        # simulator: 0.4 s per lap on the two straights).
        v_cmd = v_plan if self.get_parameter('speed_cmd_predicted').value else v
        drive.drive.speed = float(np.clip(v_cmd + a0 * lead, cfg.MIN_SPEED, cfg.MAX_SPEED))
        # added: stuck recovery. MPPI only drives forward, so in a spot where every forward
        # trajectory collides (stopped with the nose at a wall after a swerve, or behind an
        # obstacle in a tight turn) it brakes and stays there for good: twice in the head-to-head
        # tests, for the rest of the run. After stuck_time s standing still although the reference
        # wants to move, back up for reverse_time s, steering so that the nose turns back to the
        # direction of the track (backing up with the wheels to the left turns the nose to the
        # right). The first version steered "opposite to what MPPI wants", but a planner whose
        # every trajectory collides wants nothing in particular, and it backed up into the wall.
        if self.avoid and self.get_parameter('recovery').value:
            if self.recover_until is not None and t < self.recover_until:
                i_near = int(np.argmin(np.hypot(self.waypoints[:, 0] - p.x, self.waypoints[:, 1] - p.y)))
                err = float(np.arctan2(np.sin(yaw - self.waypoints[i_near, 2]), np.cos(yaw - self.waypoints[i_near, 2])))
                # what is behind the car (the laser does not see there): the map, where there is one
                frame = self.h2h_frame
                rear = np.inf if frame is None or frame.wall_dist is None else float(frame.clearance(
                    p.x - 0.35 * np.cos(yaw), p.y - 0.35 * np.sin(yaw)))
                if (self.recover_steer != 0.0 and abs(err) < 0.2) or rear < 0.2:
                    self.recover_until = t      # the nose points down the track again, or a wall is behind
                else:
                    drive.drive.speed = float(self.get_parameter('reverse_speed').value)
                    drive.drive.steering_angle = self.recover_steer
            else:
                if self.recover_until is not None:  # recovery just ended: plan from scratch
                    self.recover_until = None
                    self.U = jnp.zeros((cfg.H, cfg.NU))
                    self.cold = True
                # Stuck = the reference wants to move and the car has not come 0.15 m in stuck_time
                # s. (Not "the speed is zero": against a wall with the car's delays the speed
                # twitches as it pushes on, 21 contacts in 12 s, and the timer never ran out.)
                moved = self.stuck_at is None or np.hypot(p.x - self.stuck_at[0], p.y - self.stuck_at[1]) > 0.15
                if float(ref[0, 3]) > 0.3 and not moved:
                    if t - self.stuck_since > float(self.get_parameter('stuck_time').value):
                        i_near = int(np.argmin(np.hypot(self.waypoints[:, 0] - p.x, self.waypoints[:, 1] - p.y)))
                        err = float(np.arctan2(np.sin(yaw - self.waypoints[i_near, 2]),
                                               np.cos(yaw - self.waypoints[i_near, 2])))  # + = nose to the left
                        # nose off to the left: wheels left (backing up then turns it right), and
                        # the other way round; nearly straight: back up straight
                        # (straight below 0.25 rad: a steered reverse ends as soon as the nose is
                        # within 0.2 rad, so one started at 0.15 rad ended at once, again and again)
                        self.recover_steer = 0.0 if abs(err) < 0.25 else (cfg.MAX_STEER if err > 0.0 else cfg.MIN_STEER)
                        # the further off, the longer (0.6 m/s with full lock turns about 0.6 rad/s)
                        self.recover_until = t + float(np.clip(abs(err) / 0.6, 1.0, 2.5)) \
                            * float(self.get_parameter('reverse_time').value)
                        self.stuck_at = None
                        self.get_logger().warn(f'stuck (nose {np.degrees(err):+.0f} deg off the track direction) '
                                               f'-> backing up for {self.recover_until - t:.1f} s')
                else:
                    self.stuck_at, self.stuck_since = (p.x, p.y), t   # moved on, or standing on purpose
        if hold:   # added: whatever was planned (the reference speed is already 0: v_cap above)
            drive.drive.speed = 0.0
        self.publish_drive(drive, a0)
        self.last_done = time.perf_counter()   # for the pose watchdog
        t_e = time.perf_counter()
        self.step_time = t_e - t_start   # added (h2h_log step_ms): start of the step -> command published

        # odom stamp age at publish time (includes the particle filter's delay)
        age = self.get_clock().now().nanoseconds * 1e-9 - t
        if not was_cold:  # cold-start solves are logged on their own, not mixed into the stats
            for k, val in zip(self.seg, (t_a - t_start, t_b - t_a, t_c - t_b, t_o - t_c,
                                         t_d - t_o, t_e - t_d, age)):
                self.seg[k].append(val)
        else:
            self.get_logger().info(f'cold solve ({n_iter} iters): {1e3 * (t_d - t_o):.0f} ms')

        # timing (EMA) for latency compensation + a log line every 2 s
        dt_step = time.perf_counter() - t_start
        if not was_cold:  # cold starts run several iterations: not representative of the delay
            self.comp_time = dt_step if self.comp_time == 0.0 else 0.9 * self.comp_time + 0.1 * dt_step
        if t_start - self.last_log > 2.0:
            self.last_log = t_start
            ess = 1.0 / float(np.sum(np.asarray(w)[:, 0] ** 2))
            msg = (f'control step {1e3 * self.comp_time:.1f} ms, max gap {1e3 * self.max_gap:.0f} ms, '
                   f'v={v:.2f} m/s, ESS={ess:.0f}/{cfg.T}')
            if self.h2h:
                trk = self.h2h_tracker.confirmed()
                msg += (f', h2h {self.h2h_tac.state} {self.h2h_tac.info}, '
                        f'cars {sum(tr.moving for tr in trk)}/{len(trk)}')
            if self.avoid:  # added: where the time goes
                msg += f', grid {1e3 * self.t_grid:.1f} ms, bend {1e3 * self.t_bend:.1f} ms'
            if self.max_gap > 0.1:  # the car drove blind for > 0.1 s: VM / visualization hiccup
                self.get_logger().warn(msg + '  <- hiccup')
            else:
                self.get_logger().info(msg)
            self.max_gap = 0.0
            stats = ' | '.join(f'{k} {1e3 * np.median(val):.1f}/{1e3 * np.max(val):.0f}'
                               for k, val in self.seg.items() if val)
            if stats:
                self.get_logger().info(f'p50/max ms: {stats}')
            for val in self.seg.values():
                val.clear()

        # TODO (optional, debugging only): visualize the reference, the trajectory
        #       of self.U and a few sampled trajectories, colored by their weight
        if self.get_parameter('visualize').value:
            self.publish_markers(odom_msg.header.frame_id or 'map', x0, ref, X, w)

    # ------------------------------------------------------------------ added
    def lookahead_at(self, v):
        """added: [m] of path the detour is planned over at speed v (bend_lookahead_fast)"""
        base = float(self.get_parameter('bend_lookahead').value)
        fast = float(self.get_parameter('bend_lookahead_fast').value)
        if fast <= base:
            return base
        return float(np.clip(max(v, 0.0) * float(self.get_parameter('bend_look_time').value), base, fast))

    def grid_ahead_at(self, v, name):
        """added: [m] the grid is centred ahead of the car: the parameter `name`, and further where the
        path is longer than the grid reaches (bend_lookahead_fast)"""
        ahead = float(self.get_parameter(name).value)
        if float(self.get_parameter('bend_lookahead_fast').value) > 0.0:
            ahead = max(ahead, self.lookahead_at(v) - 0.5 * self.config.OBS_CELLS * self.config.OBS_RES)
        return ahead

    def bend_ref(self, ref, px, py, yaw, obs, scan, cfg, v=0.0):
        """
        added: plan sideways offsets along the next bend_lookahead meters of the waypoints,
        starting from the car's own sideways position, and move each reference point by the
        offset at its distance along the path
        """
        gp = lambda k: self.get_parameter(k).value
        opts = dict(lookahead=self.lookahead_at(v), extra=float(gp('bend_extra')),
                    lead_time=float(gp('bend_lead_time')), lead_dist=float(gp('bend_lead_dist')),
                    hold_blind=bool(gp('bend_hold_blind')), curvature=bool(gp('bend_curvature')),
                    curv_scale=float(gp('bend_curv_scale')), station=float(gp('bend_station')),
                    consistency=float(gp('bend_consistency')), map_prior=self.map_obs is not None,
                    ay=float(gp('bend_ay')), gentle=bool(gp('bend_gentle')), info={},
                    native_dp=self.native_detour_dp, native_grid=self.native_grid)
        path, o_path, i0, self.bend_ok = detour_offsets(self.waypoints, px, py, yaw, v, obs,
                                                        (scan[0], scan[1]), self.lidar_offset, cfg, opts,
                                                        self.prev_bend)
        self.prev_bend = (i0, o_path)
        self.bend_vlim = (opts['info']['d'], opts['info']['v_lim']) if 'v_lim' in opts['info'] else None
        clearance = float(gp('narrow_clearance'))
        frame = self.h2h_frame
        map_clear = frame.clearance if (frame is not None and frame.wall_dist is not None
                                        and gp('slow_ignore_walls')) else None
        self.narrow_d = narrow_gap_ahead(path, o_path, obs, cfg, clearance, map_clear=map_clear,
                                         native_grid=self.native_grid)[0] \
            if clearance > 0.0 else None
        out = bend_reference(ref, path, o_path)
        self.last_bent_path = np.c_[path[:, 0] - o_path * np.sin(path[:, 2]),
                                    path[:, 1] + o_path * np.cos(path[:, 2])]
        return out

    def joy_callback(self, msg):
        """added (deadman): is the button held in the newest /joy message"""
        b = int(self.get_parameter('deadman_button').value)
        self.joy = (time.monotonic(), 0 <= b < len(msg.buttons) and msg.buttons[b] == 1)

    def hold_reason(self, px, py):
        """added: why the car must stand right now ('' = it may drive)"""
        if int(self.get_parameter('deadman_button').value) >= 0:
            if self.joy is None:
                return f'no {self.get_parameter("joy_topic").value} message yet (deadman)'
            if time.monotonic() - self.joy[0] > float(self.get_parameter('deadman_timeout').value):
                return f'{self.get_parameter("joy_topic").value} stopped (deadman)'
            if not self.joy[1]:
                return 'deadman button not held'
        far = float(self.get_parameter('max_line_dist').value)
        if far > 0.0:
            d = float(np.hypot(self.waypoints[:, 0] - px, self.waypoints[:, 1] - py).min())
            if d > far:
                return (f'the pose is {d:.1f} m from the raceline (limit {far:.1f} m): wrong map / raceline, '
                        f'or the localization has no start pose')
        return ''

    def publish_drive(self, drive, acceleration):
        """Center the steering on zero-speed commands and record the sent angle."""
        if drive.drive.speed == 0.0:
            drive.drive.steering_angle = 0.0
        self.drive_pub.publish(drive)
        self.last_cmd = (acceleration, drive.drive.steering_angle)
        self.cmd_hist.append((time.monotonic(), *self.last_cmd))

    def watchdog(self):
        """added (pose_timeout): poses stopped coming while the node was driving -> speed 0"""
        if self.last_done is None:
            return
        # (since the last command went out, not since the last pose came in: after a slow step
        # this timer runs before the next pose that is already waiting)
        age = time.perf_counter() - self.last_done
        lost = age > float(self.get_parameter('pose_timeout').value)
        if lost:
            drive = AckermannDriveStamped()
            drive.header.stamp = self.get_clock().now().to_msg()
            drive.header.frame_id = 'ego_racecar/base_link' if self.use_sim else 'base_link'
            self.publish_drive(drive, 0.0)
        if lost != self.pose_lost:
            self.pose_lost = lost
            if lost:
                self.get_logger().error(f'no pose on {self.get_parameter("odom_topic").value} for {age:.2f} s: sending speed 0')
            else:
                self.get_logger().warn('poses are back')

    def restart_callback(self, msg):
        """added: the simulator has put the cars back on their start poses: stand until the given
        time (+ start_offset) and forget what was seen and decided before the jump"""
        self.start_time = float(msg.data) + float(self.get_parameter('start_offset').value)
        self.U = jnp.zeros((self.config.H, self.config.NU))
        self.cold = True
        if self.h2h:
            tac = self.h2h_tac
            self.h2h_tracker.tracks = []
            tac.state, tac.side, tac.target, tac.corner, tac.sb_exit = tac.FREE, 0, None, None, False
            self.h2h_merge = False
            self.pose_buf.clear()

    def h2h_map_callback(self, msg):
        """added (head-to-head): the static map -> wall distances and the free width beside the raceline"""
        info = msg.info
        data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        self.h2h_frame.set_map((data >= 50) | (data < 0), info.resolution,
                               info.origin.position.x, info.origin.position.y)
        f = self.h2h_frame
        self.get_logger().info(f'head-to-head map: {info.width} x {info.height} cells, track width '
                               f'{(f.w_left + f.w_right).min():.2f}-{(f.w_left + f.w_right).max():.2f} m, '
                               f'raceline |kappa| max {np.abs(f.kappa).max():.2f} 1/m')

    def h2h_step(self, scan, px, py, yaw, v, t_pose, lat):
        """
        added (head-to-head), once per control step.
        :return: the scan without the moving cars, their predicted poses for the MPPI cost
                 (OPP_MAX, H+1, 3), a speed cap [m/s] for following (inf = none), and the waypoints to drive
                 (None = the raceline, else the raceline shifted next to the car being passed)
        """
        cfg, frame, tac = self.config, self.h2h_frame, self.h2h_tac
        if frame.wall_dist is None:
            # No map yet: cannot tell cars from walls, so no car is followed or avoided as one.
            # Wait for it. (The simulator's map once came 3 s after the start: the ego was at
            # 3.8 m/s when the car ahead first showed up, 0.6 m in front, and touched it.)
            now = time.monotonic()
            if now - getattr(self, 'h2h_warn_t', 0.0) > 2.0:
                self.h2h_warn_t = now
                self.get_logger().warn(f'head-to-head: no map on {self.get_parameter("h2h_map_topic").value} yet, holding')
            return scan, None, 0.0, None
        if self.h2h_go_t is None:
            self.h2h_go_t = time.monotonic() + float(self.get_parameter('h2h_start_hold').value)
        if time.monotonic() < self.h2h_go_t:
            return scan, None, 0.0, None   # simulator: until the other cars' controllers are up too
        ranges, angles, range_min = scan
        lx, ly = px + self.lidar_offset * np.cos(yaw), py + self.lidar_offset * np.sin(yaw)
        t_now = t_pose - self.h2h_pose_lag   # the time this pose is really from
        self.pose_buf.append((t_now, px, py, yaw))
        if self.scan_seq != self.h2h_seq:
            # a new scan: the cars are where the scan saw them from where the ego was THEN, so
            # look the ego's pose up at the time of the scan (not the newest pose)
            self.h2h_seq, self.h2h_t = self.scan_seq, self.scan_stamp
            sx, sy, syaw = self.pose_at(self.scan_stamp)
            self.h2h_scan_pose = (sx, sy, syaw)
            self.h2h_tracker.update(ranges, angles, sx + self.lidar_offset * np.cos(syaw),
                                    sy + self.lidar_offset * np.sin(syaw), syaw, self.scan_stamp)
        # the tracks are from the scan's time: bring their station up to the pose's time
        dt_trk = float(np.clip(t_now - self.h2h_t, 0.0, 0.3))
        for tr in self.h2h_tracker.tracks:
            if not hasattr(tr, 's_scan') or tr.t_scan != tr.t:
                tr.s_scan, tr.t_scan = tr.s, tr.t
            tr.s = (tr.s_scan + tr.vs * dt_trk) % frame.length
        c_off = cfg.EGO_CENTER
        cx, cy = px + c_off * np.cos(yaw), py + c_off * np.sin(yaw)
        tracks = self.h2h_tracker.confirmed()
        moving = sorted((tr for tr in tracks if tr.moving),
                        key=lambda tr: np.hypot(tr.c[0] - cx, tr.c[1] - cy))
        s_e, d_e = frame.frenet(cx, cy)
        tac.step(s_e, d_e, v, moving, t_pose)
        if tac.changed:
            self.get_logger().info(f'h2h -> {tac.state} {tac.info}')
        # The scan is older than the pose (up to 0.09 s with the car's 15 Hz laser: 0.35 m at
        # 4 m/s), and everything below draws it from the newest pose. Uncorrected, every wall the
        # car drives towards is drawn that much closer than it is: the car slowed for corners
        # early ("obstacle ahead": the returns were not on the map's walls any more) and stayed
        # off the walls on the wrong side of the raceline, 0.9 s per lap in the simulator with
        # the car's delays. So: where the returns ARE (from the pose the scan was taken at), seen
        # from the pose of now.
        if self.get_parameter('h2h_scan_motion').value:
            sx, sy, syaw = self.h2h_scan_pose
            ok = np.isfinite(ranges) & (ranges > max(range_min, 0.1))   # not the car's own ~0 m returns
            r0 = np.where(ok, ranges, 0.0)
            wx = sx + self.lidar_offset * np.cos(syaw) + r0 * np.cos(syaw + angles) - lx
            wy = sy + self.lidar_offset * np.sin(syaw) + r0 * np.sin(syaw + angles) - ly
            ranges = np.where(ok, np.hypot(wx, wy), ranges)
            a_now = np.arctan2(wy, wx) - yaw
            angles = np.where(ok, np.arctan2(np.sin(a_now), np.cos(a_now)), angles)
            shift = (0.0, 0.0)
        else:
            shift = (px - self.h2h_scan_pose[0], py - self.h2h_scan_pose[1])
        cast_wall = partial(self.native_grid.wall_behind, frame) if self.native_grid is not None else None
        masked = h2h_lib.OpponentTracker.mask_scan(
            ranges, angles, lx, ly, yaw, moving, shift=shift,
            wall=frame.clearance if frame.wall_dist is not None else None, cast_wall=cast_wall)
        # the plan starts `lat` s after the pose (latency compensation): so do the predictions
        # (tried and removed: phantom copies beside a followed car, to make it "as wide as the track".
        # In a hairpin they sit across the U next to the ego's own path, and a cost per step spent
        # near them is cheapest to escape by accelerating: +2.5 m/s^2 at 0.7 m/s over the speed cap)
        t_ahead = lat + np.arange(cfg.H + 1) * cfg.DT  # tr.s is already at the pose's time
        hold = None
        if tac.claim and tac.target is not None:
            # the ego holds the inside next to this car and is the faster one: it is for the other
            # car to leave room. Predict it staying where it is (not closing the door) and a bit
            # further away, so MPPI does not brake for a squeeze that is the other car's to avoid.
            # Real contact (the hard cost at OPP_RADIUS) still counts.
            # (further away only once the ego's nose is in front: next to a car that is still
            # ahead, the ego keeps the true distance)
            hold = {id(tac.target): -tac.side * (float(self.get_parameter('h2h_claim_room').value)
                                                 if tac.claim_ahead else 0.0)}
        close = None
        if tac.state in (tac.PASS, tac.SWITCHBACK) and tac.target is not None:
            close = {id(tac.target): min(float(self.get_parameter('h2h_pass_margin').value), cfg.OPP_MARGIN)}
        # Cars that stand still get their body in the cost too (nearest first, after the moving
        # ones). In the scan a car is only its rear box: the static obstacle code steers around a
        # 12 cm box, and scraped along the 58 x 31 cm car in front of it (an opponent that was
        # late off the start line, twice).
        cars = moving
        v_stand = np.inf
        if self.get_parameter('h2h_standing_cars').value:
            standing = sorted((tr for tr in tracks if not tr.moving and np.hypot(tr.c[0] - cx, tr.c[1] - cy) < 6.0),
                              key=lambda tr: np.hypot(tr.c[0] - cx, tr.c[1] - cy))
            wall_min = float(self.get_parameter('h2h_standing_wall').value)
            if wall_min > 0.0 and frame.wall_dist is not None:   # added: next to a wall = part of the track's edge
                standing = [tr for tr in standing if float(frame.clearance(tr.c[0], tr.c[1])) >= wall_min]
            cars = (moving + standing)[:cfg.OPP_MAX]
            # Come up to a car that stands on the track no faster than the ego can still brake,
            # down to h2h_standing_speed next to it: it may move off. (An opponent that started
            # late was reached at 3.9 m/s just as it pulled away, along the line the ego had
            # planned around it.)
            v_by = float(self.get_parameter('h2h_standing_speed').value)
            decel = float(self.get_parameter('h2h_follow_decel').value)
            for tr in standing:
                g = float(frame.wrap(tr.s - s_e))
                if -0.3 < g < 6.0 and abs(tr.d - d_e) < 1.0:
                    v_stand = min(v_stand, float(np.sqrt(v_by ** 2 + 2.0 * decel * max(g - 1.2, 0.0))))
        opp = None
        if cars:
            opp = h2h_lib.predict_opponents(frame, cars, t_ahead, cfg.OPP_MAX, hold=hold,
                                            margin=cfg.OPP_MARGIN, margins=close)
        sd = tac.sb_predict(t_ahead)
        if sd is not None and tac.target in cars[:cfg.OPP_MAX]:
            k = cars.index(tac.target)
            opp[k, :, 0], opp[k, :, 1], opp[k, :, 2] = frame.pose(sd[0], sd[1])
        if tac.sb_block and tac.target in cars[:cfg.OPP_MAX] and len(cars) < cfg.OPP_MAX:
            # SWITCHBACK before the turn-in: the inside of the defender is closed. A second body
            # next to it on that side, in a row of the cost that is not in use.
            k, tr = cars.index(tac.target), tac.target
            s_b, d_b = sd if sd is not None else (tr.s + tr.vs * t_ahead, tr.d + tr.vd * np.minimum(t_ahead, 0.5))
            # ... while the defender is before its apex. After it that side is the cut-back: the
            # body there, 1 s ahead in the plan, stood in the way out of the corner, and the ego
            # braked at the turn-in (1.8 m/s through an apex good for 2.5).
            pre = np.asarray(frame.wrap(np.asarray(s_b) - (tac.corner['s_apex'] - 0.5))) < 0.0
            if pre.any():
                x_b, y_b, yaw_b = frame.pose(s_b, d_b + tac.corner['inside'] * float(self.get_parameter('h2h_sb_block').value))
                opp[len(cars), :, 0] = np.where(pre, x_b, opp[len(cars), :, 0])
                opp[len(cars), :, 1] = np.where(pre, y_b, opp[len(cars), :, 1])
                opp[len(cars), :, 2] = np.where(pre, yaw_b, opp[len(cars), :, 2])
                opp[len(cars), :, 3] = opp[k, :, 3]
        wps = None
        lane_line = False
        self.h2h_dref = 0.0
        if tac.state == tac.SWITCHBACK:
            wps = self.h2h_attack_wps   # index-aligned with the raceline: just another line
            o = tac.sb_offsets(self.h2h_attack_d, s_e, d_e, v)
            self.h2h_dref = float((self.h2h_attack_d if o is None else o)[int(s_e / frame.ds) % frame.n])
            if o is not None:
                # the cut-back: the late-apex line, further in where the defender is next to it
                wps = self.waypoints.copy()
                wps[:, 0] -= o * np.sin(wps[:, 2])
                wps[:, 1] += o * np.cos(wps[:, 2])
                wps[:, 2] = np.arctan2(np.roll(wps[:, 1], -1) - np.roll(wps[:, 1], 1),
                                       np.roll(wps[:, 0], -1) - np.roll(wps[:, 0], 1))
                # ... at the late-apex line's speeds. (With a speed profile of its own, made every
                # step from where the car is, the lane was 0.4-0.6 m/s slower out of the corner
                # than the line it follows within 0.3 m: the ego left the corner slower than
                # the car it was cutting under.)
                wps[:, 3] = self.h2h_attack_wps[:, 3]
                lane_line = True
        elif tac.state == tac.PASS:
            # the raceline shifted sideways around where the opponent will be when the ego gets there
            s_wp = np.arange(frame.n) * frame.ds
            ahead = frame.wrap(s_wp - s_e)
            o = tac.ref_offsets(s_wp, np.maximum(ahead, 0.0) / max(v, 1.0), v=v)
            # leave the ego's own sideways position at 0.2 m per m at most: a line that jumps
            # sideways under the car makes MPPI brake instead of steer (and 0.35 m per m at
            # 3.5 m/s is 1.2 m/s sideways, more than the tires hold while accelerating).
            # Measured from where the car is (not from the raceline), so a line that changes
            # sides crosses over at the same rate; then inside the track again at every station.
            o = tac.shape(o, s_e, d_e, v=v)
            wps = self.waypoints.copy()
            wps[:, 0] -= o * np.sin(wps[:, 2])
            wps[:, 1] += o * np.cos(wps[:, 2])
            wps[:, 2] = np.arctan2(np.roll(wps[:, 1], -1) - np.roll(wps[:, 1], 1),
                                   np.roll(wps[:, 0], -1) - np.roll(wps[:, 0], 1))
        if wps is not None:
            self.h2h_merge = True
        elif self.h2h_merge:
            # Back from a pass / switchback line, the ego is still up to half a meter beside the
            # raceline. Do not snap the reference back under it (that swung the car across the
            # track): start the reference where the car is and bring it in over a few meters.
            if abs(d_e) < 0.12 and tac.hold is None:
                self.h2h_merge = False
            else:
                ahead = frame.wrap(np.arange(frame.n) * frame.ds - s_e)
                length = max(4.0, 1.5 * v)
                # tac.hold: dropping back next to a car after a pass that was given up. Stay on
                # this side until behind it; merging at once steers into its tail.
                hold = tac.hold or 0.0
                o = d_e * (1.0 - _smoothstep(np.clip(ahead - hold, 0.0, None) / length))
                # Behind the car: its own position for 2 m, then back to the raceline over 3 m.
                # (It used to drop to the raceline 1 m behind the car: what is behind is not
                # driven, but that step is a hairpin to the speed profile, v_min there, and with
                # the acceleration limit forward from it 2.8 m/s where the car is. Every merge
                # after a pass or a switchback was driven at 3 m/s down a 4 m/s straight.)
                o = np.where(ahead < 0.0, d_e * (1.0 - _smoothstep((-ahead - 2.0) / 3.0)), o)
                o = tac.clamp(o)
                wps = self.waypoints.copy()
                wps[:, 0] -= o * np.sin(wps[:, 2])
                wps[:, 1] += o * np.cos(wps[:, 2])
                wps[:, 2] = np.arctan2(np.roll(wps[:, 1], -1) - np.roll(wps[:, 1], 1),
                                       np.roll(wps[:, 0], -1) - np.roll(wps[:, 0], 1))
        if wps is not None and wps is not self.h2h_attack_wps and not lane_line:
            # a shifted line has its own bends (where it leaves and rejoins the raceline): give it
            # its own corner speeds, and never more than the raceline's at the same place. With the
            # raceline's speeds copied over, the car arrived at a bend on the passing line too fast.
            v_line = lines_lib.speed_profile(wps[:, :2], **self.h2h_limits) * self.h2h_speed_scale
            wps[:, 3] = np.minimum(wps[:, 3], np.clip(v_line, 0.0, cfg.MAX_SPEED))
        if self.h2h_log is not None:
            tr = tac.target
            self.h2h_log.write(
                f'{t_pose:.3f},{tac.state},{tac.side},{s_e:.2f},{d_e:.2f},{v:.2f},{tac.gap:.2f},'
                f'{tr.d if tr else np.nan:.2f},{tr.vs if tr else np.nan:.2f},{tac.v_cap:.2f},'
                f'{tac.d_pass:.2f},{len(moving)},{self.last_cmd[0]:.2f},{self.last_cmd[1]:.3f},{dt_trk:.3f},'
                + '{:.2f},{:.2f},{:.2f},{:.2f},{:.2f}'.format(*getattr(self, 'h2h_dbg', (1.0, 0.0, 0.0, 1.0, -1.0)))  # of the last step
                + f',{tac.sb_lead:.2f},{tac.sb_slow:.2f},{tac.cs_use if tac.cs_use is not None else np.nan:.3f}'
                + ',{:.2f},{:.2f},{:.2f},{:.1f}'.format(tac.sb_dbg[0], tac.sb_dbg[1], tac.sb_vin, tac.sb_dbg[3]) + f',{getattr(self, "h2h_dref", 0.0):.2f}'
                + f',{1e3 * getattr(self, "pose_age", np.nan):.0f},{1e3 * getattr(self, "step_time", np.nan):.0f}\n')
        now = time.monotonic()
        if now - self.h2h_pub_t > 0.05:  # 20 Hz: markers for the viewer, the nearest car as odometry
            self.h2h_pub_t = now
            self.h2h_publish(tracks, moving, wps)
        return (masked, angles, range_min), opp, min(tac.v_cap, v_stand), wps

    def h2h_publish(self, tracks, moving, wps):
        stamp = self.get_clock().now().to_msg()
        if self.h2h_marker_pub.get_subscription_count():
            self.publish_h2h_markers(tracks, wps, stamp)
        if moving and self.h2h_track_pub.get_subscription_count():
            tr = moving[0]
            od = Odometry()
            od.header.frame_id, od.header.stamp = 'map', stamp
            od.pose.pose.position.x, od.pose.pose.position.y = float(tr.c[0]), float(tr.c[1])
            od.twist.twist.linear.x, od.twist.twist.linear.y = float(tr.x[2]), float(tr.x[3])
            self.h2h_track_pub.publish(od)

    def make_h2h_line_markers(self):
        """Build the raceline and fixed corner lines once, after loading the waypoints."""
        def strip(mid, pts, color, width):
            m = Marker()
            m.header.frame_id = 'map'
            m.ns, m.id, m.type, m.action = 'h2h_lines', mid, Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = width
            m.color = color
            m.points = [Point(x=float(x), y=float(y), z=0.02) for x, y in pts]
            return m

        rl = self.waypoints[:, :2]
        markers = [strip(0, np.vstack([rl, rl[:1]]), ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.6), 0.03)]
        if self.h2h_attack_wps is not None:
            ds_w, n_w = self.h2h_frame.ds, len(rl)
            for j, c in enumerate(self.h2h_tac.corners):
                i0, i1 = int(c['s_split'] / ds_w), int(c['s_end'] / ds_w)
                seg = (i0 + np.arange((i1 - i0) % n_w + 1)) % n_w
                markers.append(strip(1 + j, self.h2h_attack_wps[seg, :2],
                                     ColorRGBA(r=0.1, g=0.5, b=1.0, a=0.9), 0.04))
        return markers

    def publish_h2h_markers(self, tracks, wps, stamp):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for i, tr in enumerate(tracks):
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', stamp
            m.ns, m.id, m.type, m.action = 'h2h', i, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(tr.c[0]), float(tr.c[1]), 0.15
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.35
            m.scale.z = 0.3
            m.color = (ColorRGBA(r=1.0, g=0.2, b=0.2, a=0.7) if tr.moving
                       else ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.5))  # red = moving car, grey = standing
            arr.markers.append(m)
        for marker in self.h2h_line_markers:
            marker.header.stamp = stamp
            arr.markers.append(marker)
        # what the tactician is doing, above the ego
        tac = self.h2h_tac
        txt = Marker()
        txt.header.frame_id, txt.header.stamp = 'map', stamp
        txt.ns, txt.id, txt.type, txt.action = 'h2h_state', 0, Marker.TEXT_VIEW_FACING, Marker.ADD
        ex, ey = self.pose_buf[-1][1], self.pose_buf[-1][2]
        txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = float(ex), float(ey) + 0.6, 0.6
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.35
        txt.color = {'SWITCHBACK': ColorRGBA(r=0.1, g=0.5, b=1.0, a=1.0), 'PASS': ColorRGBA(r=1.0, g=0.0, b=1.0, a=1.0),
                     'FOLLOW': ColorRGBA(r=1.0, g=0.6, b=0.0, a=1.0)}.get(tac.state, ColorRGBA(r=0.2, g=0.8, b=0.2, a=1.0))
        txt.text = tac.state
        arr.markers.append(txt)
        if wps is not None:  # the passing line (magenta)
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', stamp
            m.ns, m.id, m.type, m.action = 'h2h_line', 0, Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 0.05
            m.color = ColorRGBA(r=1.0, g=0.0, b=1.0, a=0.9)
            m.points = [Point(x=float(x), y=float(y), z=0.05) for x, y in wps[:, :2]] \
                + [Point(x=float(wps[0, 0]), y=float(wps[0, 1]), z=0.05)]
            arr.markers.append(m)
        self.h2h_marker_pub.publish(arr)

    def pose_at(self, t):
        """added (head-to-head): the ego pose (x, y, yaw) at time t from the recent poses"""
        buf = self.pose_buf
        if t <= buf[0][0]:
            return buf[0][1:]
        if t >= buf[-1][0]:
            return buf[-1][1:]
        for i in range(len(buf) - 1, 0, -1):
            if buf[i - 1][0] <= t:
                (t0, x0, y0, a0), (t1, x1, y1, a1) = buf[i - 1], buf[i]
                f = (t - t0) / max(t1 - t0, 1e-6)
                da = np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0))
                return x0 + f * (x1 - x0), y0 + f * (y1 - y0), a0 + f * da
        return buf[-1][1:]

    def next_key(self):
        """added: the next of the pre-made random keys (numpy, no GPU op)"""
        key = self.keys[self.key_i % len(self.keys)]
        self.key_i += 1
        return key

    def scan_callback(self, msg):
        """added: keep the newest scan (ranges + beam angles) for the obstacle grid"""
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + msg.angle_increment * np.arange(len(ranges))
        self.scan = (ranges, angles, float(msg.range_min))
        self.scan_seq += 1
        self.scan_stamp = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

    def map_callback(self, msg):
        """added (use_map_prior): the static map; from here on the obstacle grid uses MapObstacles"""
        gp = lambda k: float(self.get_parameter(k).value)
        self.map_obs = MapObstacles.from_occupancy_grid(msg, depth=gp('obstacle_depth'),
                                                        decay=gp('obstacle_decay'),
                                                        mem_range=gp('obstacle_range'),
                                                        native_grid=self.native_grid)
        self.get_logger().info(f'map prior: {msg.info.width} x {msg.info.height} cells at '
                               f'{msg.info.resolution} m, {int(self.map_obs.wall.sum())} wall/unknown')

    def speed_callback(self, msg):
        """real car only: forward speed from the VESC odometry"""
        self.measured_speed = msg.twist.twist.linear.x

    def publish_markers(self, frame, x0, ref, X, w, n_show=50):
        cfg = self.config
        now = self.get_clock().now().to_msg()
        X = np.asarray(X)
        w0 = np.asarray(w)[:, 0]
        idx = np.linspace(0, cfg.T - 1, min(n_show, cfg.T)).astype(int)
        w_show = w0[idx] / (w0[idx].max() + 1e-12)

        def line(mid, pts, color, width):
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, now
            m.ns, m.id, m.type, m.action = 'mppi', mid, Marker.LINE_STRIP, Marker.ADD
            m.scale.x = width
            m.pose.orientation.w = 1.0
            m.color = color
            m.points = [Point(x=float(px), y=float(py), z=0.05) for px, py in pts]  # above the map plane
            return m

        arr = MarkerArray()
        for i, (k, s) in enumerate(zip(idx, w_show)):
            # low weight: blue and faint, high weight: red and opaque
            arr.markers.append(line(i, X[k, :, :2], ColorRGBA(r=float(s), g=0.2, b=float(1 - s),
                                                             a=float(0.3 + 0.7 * s)), 0.04))
        arr.markers.append(line(n_show, ref[:, :2], ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0), 0.10))
        if getattr(self, 'last_bent_path', None) is not None:  # added: planned detour (cyan)
            arr.markers.append(line(n_show + 2, self.last_bent_path,
                                    ColorRGBA(r=0.0, g=0.8, b=1.0, a=0.8), 0.05))
        nominal = np.asarray(_simulate_jit(x0, self.U, cfg))
        arr.markers.append(line(n_show + 1, nominal[:, :2], ColorRGBA(r=1.0, g=0.8, b=0.0, a=1.0), 0.10))
        self.vis_pub.publish(arr)

    def calc_ref_trajectory(self, x0, cx, cy, cyaw, cv):
        """
        Calculate interpolated reference trajectory for H steps: [x, y, yaw, v]

        :param x0: current state [p_x, p_y, yaw, v]
        :param cx: Course X-Position
        :param cy: Course y-Position
        :param cyaw: Course Heading
        :param cv: speed profile
        :return: reference trajectory ref (H+1 x NX)
        """
        return calc_interpolated_ref_trajectory(
            x0[0], x0[1],
            cx, cy, cyaw, cv,
            self.config.DT,
            self.config.H
        )


def main(args=None):
    rclpy.init(args=args)
    print("MPPI Initialized")
    mppi_node = MPPI()
    try:
        rclpy.spin(mppi_node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl-C: stop quietly
    finally:
        mppi_node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
