#!/usr/bin/env python3
"""Puts the real car's delays between the simulator and the controller.

The simulator hands the controller a perfect pose with no delay and applies its commands at once.
On the car the pose is ~0.125 s old when it arrives, a control step takes ~0.045 s and the
steering needs ~0.125 s to act: ~0.3 s in total. A controller tuned without them is tuned for a
different car. Numbers from bag wobble_1102_1939 (race 2 track, 2 m/s average):
  laser 15.0 Hz, particle-filter pose 16.4 Hz, commands 16.0 Hz (494 of 1910 poses got none)
  steering command -> gyro yaw rate           125 ms (95-155)
  gyro yaw rate -> particle-filter yaw rate   125 ms (90-160)
  control step 45 ms: scan grid + detour 17, MPPI 15, warm-start shift 6, publish 4.5

    simulator /ego_racecar/odom --(pose_delay, pose_rate)--> /sim_delayed/odom  --> controller
    simulator /scan             --(scan_delay)------------> /sim_delayed/scan  --> controller
    controller /f1tenth_mppi_stack/sim_drive      --(actuation_delay)-------> /drive             --> simulator
    simulator /ego_racecar/odom --(50 Hz, no delay)-------> /sim/vesc_odom (speed only)
                                                            /sim/imu (yaw rate in deg/s, as the VESC IMU)
The last two are the car's fast sensors, for pose_fusion_node.py.

The delayed pose is stamped with the time it is handed over, as on the car: the particle filter
there stamps its pose when it publishes (stamp age 1.5 ms in the bag), not with the scan it was
computed from, so the stamp does not tell how old the pose really is. Scans keep their stamps.
  pose_delay       [s] particle filter + transport
  pose_rate        [Hz] poses per second handed to the controller (it runs once per pose)
  pose_lever       [m] the delayed pose is that of a point this far ahead of the simulator's pose
                   point (the rear axle). 0.27 = the laser, whose pose the car's particle filter gives
  pose_noise       [m] per axis, and pose_noise_yaw [rad]: random error of every pose handed over, as a
                   particle filter has (0 = the simulator's exact pose). race3_0003: each new pose moves
                   the car's fused estimate by 5.6 cm and 1.75 deg rms (scripts/check_pose_fusion.py)
  scan_delay       [s] the laser itself is nearly fresh: the pose is OLDER than the newest scan
  scan_rate        [Hz] scans per second (the car's laser: 15)
  actuation_delay  [s] compute time of the car's computer that this laptop does not need, plus
                   the steering / motor response
  steer_lag        [s] the steering then follows the delayed command as a first-order lag with
                   this time constant (0 = at once). Bags race3_0001-0005, yaw rate against the
                   steering command: 0.07 s of pure delay + a lag of 0.08-0.10 s fits every bag
                   (residual 13-15 deg/s; the best pure delay, 0.13-0.14 s, leaves 20-25)
  steer_scale      'v:k,v:k,...': the steering angle sent to the simulator is the command x k, k interpolated
                   at the car's true speed v [m/s] ('' = 1). For the real car's understeer: its yaw rate per
                   steering angle falls with speed (x1.05 of the bicycle model at 1.7 m/s, x0.73 at 3.5, x0.58
                   at 5.9; race3_data/analysis/understeer_fit.py), the simulator's car's hardly does. k = the
                   car's gain / the simulator's at that speed (race3_data/sim/understeer.md)
  ay_max           [m/s^2] the tyres' limit (0 = none): the steering sent is clipped to what gives this lateral
                   acceleration in a steady turn at the true speed, v^2 / 0.33 * tan(steer) * g(v), with g(v) the
                   simulated car's own yaw gain from plant_gain ('v:g,...'). More steering then turns the car no
                   more, as on the real car (4.5-4.9 m/s^2 in steady circles, 2026-11-30). The simulator's tyres
                   are linear: its car reached 8-10 m/s^2 swerving around a parked car at 5-6 m/s
  plant_log        csv path: t, true speed, true yaw rate, steering commanded, steering sent ('' = off)
"""
import math
import random
from collections import deque

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu, LaserScan


class Latency(Node):
    def __init__(self):
        super().__init__('latency_node')
        self.declare_parameter('pose_delay', 0.12)
        self.declare_parameter('pose_rate', 16.0)
        self.declare_parameter('pose_lever', 0.0)
        self.declare_parameter('pose_noise', 0.0)
        self.declare_parameter('pose_noise_yaw', 0.0)
        self.declare_parameter('scan_delay', 0.02)
        self.declare_parameter('scan_rate', 15.0)
        self.declare_parameter('actuation_delay', 0.17)
        self.declare_parameter('steer_lag', 0.0)
        self.declare_parameter('steer_scale', '')
        self.declare_parameter('ay_max', 0.0)
        self.declare_parameter('plant_gain', '1.7:0.95,2.6:0.93,3.4:0.88,4.5:0.85,5.3:0.75,5.9:0.69')
        self.declare_parameter('plant_log', '')
        self.declare_parameter('odom_in', '/ego_racecar/odom')
        self.declare_parameter('odom_out', '/sim_delayed/odom')
        self.declare_parameter('scan_in', '/scan')
        self.declare_parameter('scan_out', '/sim_delayed/scan')
        self.declare_parameter('drive_in', '/f1tenth_mppi_stack/sim_drive')
        self.declare_parameter('drive_out', '/drive')
        gp = lambda k: self.get_parameter(k).value
        self.queues = []
        self._relay(Odometry, gp('odom_in'), gp('odom_out'), float(gp('pose_delay')), float(gp('pose_rate')),
                    restamp=True, lever=float(gp('pose_lever')), noise=(float(gp('pose_noise')), float(gp('pose_noise_yaw'))))
        self._relay(LaserScan, gp('scan_in'), gp('scan_out'), float(gp('scan_delay')), float(gp('scan_rate')))
        self._relay(AckermannDriveStamped, gp('drive_in'), gp('drive_out'), float(gp('actuation_delay')), 0.0)
        # steer_lag: the newest released command is the target, the steering angle sent on moves to it
        self.steer_lag = float(gp('steer_lag'))
        self.drive_q, self.drive_target, self.steer_now, self.lag_t = self.queues[-1], None, 0.0, None
        if self.steer_lag > 0.0:
            self.create_timer(0.01, self.steer_step)
        # steer_scale: (speeds, factors), and the simulator's true speed / yaw rate for it and for the log
        def table(text):
            tab = [tuple(float(x) for x in kv.split(':')) for kv in str(text).split(',') if ':' in kv]
            return ([t[0] for t in tab], [t[1] for t in tab]) if tab else None
        self.scale_tab = table(gp('steer_scale'))
        self.ay_max, self.gain_tab = float(gp('ay_max')), table(gp('plant_gain'))
        self.v_true, self.wz_true, self.steer_cmd, self.steer_sent, self.log_last = 0.0, 0.0, 0.0, 0.0, -1e9
        self.plant_log = open(gp('plant_log'), 'w', buffering=1) if gp('plant_log') else None
        if self.plant_log:
            self.plant_log.write('t,v,wz,steer_cmd,steer_sent\n')
        # the car's fast sensors, from the simulator's true motion
        self.vesc_pub = self.create_publisher(Odometry, '/sim/vesc_odom', 10)
        self.imu_pub = self.create_publisher(Imu, '/sim/imu', 10)
        self.fast_last = -1e9
        self.create_subscription(Odometry, gp('odom_in'), self.fast_cb, 10)
        self.create_timer(0.002, self.release)
        self.get_logger().info(
            f'delays: pose {gp("pose_delay")} s at {gp("pose_rate")} Hz, scan {gp("scan_delay")} s at {gp("scan_rate")} Hz, '
            f'actuation {gp("actuation_delay")} s + steering lag {gp("steer_lag")} s'
            + (f', steering x {gp("steer_scale")} by speed' if self.scale_tab else '')
            + (f', lateral acceleration <= {self.ay_max} m/s^2' if self.ay_max > 0.0 else ''))

    def _relay(self, msg_type, topic_in, topic_out, delay, rate, restamp=False, lever=0.0, noise=(0.0, 0.0)):
        """forward topic_in to topic_out `delay` s later; rate > 0 keeps at most that many per second"""
        q = {'buf': deque(), 'pub': self.create_publisher(msg_type, topic_out, 10),
             'delay': delay, 'period': 1.0 / rate if rate > 0.0 else 0.0, 'last': -1e9,
             'restamp': restamp}

        def cb(msg, q=q):
            now = self.get_clock().now().nanoseconds * 1e-9
            if now - q['last'] < q['period'] - 1e-4:
                return
            q['last'] = now
            if lever:
                o = msg.pose.pose.orientation
                yaw = math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y ** 2 + o.z ** 2))
                msg.pose.pose.position.x += lever * math.cos(yaw)
                msg.pose.pose.position.y += lever * math.sin(yaw)
            if noise[0] > 0.0 or noise[1] > 0.0:
                o = msg.pose.pose.orientation
                yaw = math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y ** 2 + o.z ** 2)) + random.gauss(0.0, noise[1])
                msg.pose.pose.position.x += random.gauss(0.0, noise[0])
                msg.pose.pose.position.y += random.gauss(0.0, noise[0])
                o.x, o.y, o.z, o.w = 0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)
            q['buf'].append((now + q['delay'], msg))

        self.create_subscription(msg_type, topic_in, cb, 10)
        self.queues.append(q)

    @staticmethod
    def lookup(tab, v):
        """tab = (speeds, values): the value at speed v, linear between the points, held outside"""
        vs, ks = tab
        if v <= vs[0]:
            return ks[0]
        for i in range(1, len(vs)):
            if v <= vs[i]:
                return ks[i - 1] + (ks[i] - ks[i - 1]) * (v - vs[i - 1]) / (vs[i] - vs[i - 1])
        return ks[-1]

    def send_drive(self, msg, steer):
        """the command to the simulator: steering `steer` [rad] x steer_scale at the true speed"""
        self.steer_cmd = steer
        v = abs(self.v_true)
        if self.scale_tab is not None:
            steer *= self.lookup(self.scale_tab, v)
        if self.ay_max > 0.0 and self.gain_tab is not None:
            lim = math.atan(self.ay_max * 0.33 / (self.lookup(self.gain_tab, v) * max(v, 0.5) ** 2))
            steer = min(max(steer, -lim), lim)
        msg.drive.steering_angle = steer
        self.drive_q['pub'].publish(msg)
        self.steer_sent = steer

    def fast_cb(self, msg):
        self.v_true, self.wz_true = msg.twist.twist.linear.x, msg.twist.twist.angular.z
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.plant_log and now - self.log_last >= 0.01 - 1e-4:     # the steering in force, 100 times per second
            self.log_last = now
            self.plant_log.write(f'{now:.3f},{self.v_true:.3f},{self.wz_true:.4f},{self.steer_cmd:.4f},{self.steer_sent:.4f}\n')
        if now - self.fast_last < 0.02 - 1e-4:
            return
        self.fast_last = now
        od = Odometry()
        od.header.stamp = self.get_clock().now().to_msg()
        od.twist.twist.linear.x = msg.twist.twist.linear.x
        self.vesc_pub.publish(od)
        im = Imu()
        im.header.stamp = od.header.stamp
        im.angular_velocity.z = msg.twist.twist.angular.z * 57.29578
        self.imu_pub.publish(im)

    def release(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        for q in self.queues:
            while q['buf'] and q['buf'][0][0] <= now:
                msg = q['buf'].popleft()[1]
                if q['restamp']:
                    msg.header.stamp = self.get_clock().now().to_msg()
                if q is self.drive_q and self.steer_lag > 0.0:
                    self.drive_target = msg      # steer_step sends it on
                    continue
                if q is self.drive_q:
                    self.send_drive(msg, msg.drive.steering_angle)
                    continue
                q['pub'].publish(msg)

    def steer_step(self):
        """steer_lag: 100 times per second, the command in force with the steering angle the wheels have"""
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 0.01 if self.lag_t is None else min(max(now - self.lag_t, 0.0), 0.05)
        self.lag_t = now
        if self.drive_target is None:
            return
        self.steer_now += (1.0 - math.exp(-dt / self.steer_lag)) * (self.drive_target.drive.steering_angle - self.steer_now)
        out = AckermannDriveStamped()
        out.header = self.drive_target.header
        out.drive.speed = self.drive_target.drive.speed
        out.drive.acceleration = self.drive_target.drive.acceleration
        self.send_drive(out, self.steer_now)


def main(args=None):
    rclpy.init(args=args)
    node = Latency()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
