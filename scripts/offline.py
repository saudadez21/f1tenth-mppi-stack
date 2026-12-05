"""Run the controller against an in-process model or recorded odometry."""

import argparse
import csv
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from prototype.controller import Controller
from prototype.dynamics import advance
from prototype.native_rollout import load_scorer
from prototype.odometry import state_from_odometry
from prototype.optimizer import MPPIConfig, rollout_cost
from prototype.reference import Raceline
from generate_waypoints import oval_points


def simulate(controller, seconds):
    cfg = controller.config
    state = controller.raceline.sample(0.0)
    state[3] = 0.0
    for i in range(int(np.ceil(seconds / cfg.dt))):
        result = controller.step(state)
        yield i * cfg.dt, state, result
        state = advance(state, (result.acceleration, result.steering), cfg.dt, cfg.vehicle)
        state[3] = result.speed_command


def replay_states(bag, topic, frame, dt, start, seconds):
    """Read odometry directly from rosbag2. No ROS graph or publishers."""
    try:
        import rosbag2_py
        from nav_msgs.msg import Odometry
        from rclpy.serialization import deserialize_message
    except ImportError as exc:
        raise RuntimeError("replay requires a sourced ROS 2 environment and rosbag2_py") from exc
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=""),
                rosbag2_py.ConverterOptions("", ""))
    types = {item.name: item.type for item in reader.get_all_topics_and_types()}
    if types.get(topic) != "nav_msgs/msg/Odometry":
        raise ValueError(f"{topic} must exist in the bag as nav_msgs/msg/Odometry")
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    first = reader.get_metadata().starting_time.nanoseconds + round(start * 1e9)
    end = first + round(seconds * 1e9)
    step_ns = max(1, round(dt * 1e9))
    last_slot = -1
    while reader.has_next():
        _, payload, stamp = reader.read_next()
        if stamp < first:
            continue
        if stamp >= end:
            break
        slot = (stamp - first) // step_ns
        if slot <= last_slot:
            continue
        odom = deserialize_message(payload, Odometry)
        state = state_from_odometry(odom, frame)
        # The first implementation models forward motion only.
        if state[3] >= 0:
            last_slot = slot
            elapsed = start + (stamp - first) * 1e-9
            yield elapsed, state


def replay(controller, bag, topic, frame, start, seconds):
    previous_time = None
    for elapsed, state in replay_states(bag, topic, frame, controller.config.dt, start, seconds):
        if previous_time is not None and elapsed - previous_time > 2 * controller.config.dt:
            controller.reset()
        previous_time = elapsed
        yield elapsed, state, controller.step(state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("simulate", "replay"):
        command = commands.add_parser(mode)
        command.add_argument("--seconds", type=float, default=15)
        command.add_argument("--samples", type=int, default=512)
        command.add_argument("--horizon", type=int, default=20)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--speed-limit", type=float, default=2)
        command.add_argument("--waypoints", type=Path, required=mode == "replay")
        command.add_argument("--native-library", type=Path, help="Use the compiled C scorer")
        command.add_argument("--output", type=Path, help="Write traces to a new CSV file")
        if mode == "replay":
            command.add_argument("bag", type=Path)
            command.add_argument("--topic", default="/fused/odom")
            command.add_argument("--frame", default="map", help="Coordinate frame of the raceline CSV")
            command.add_argument("--start", type=float, default=0.0, help="Start time relative to the bag")
    args = parser.parse_args(argv)
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    if args.mode == "replay" and (not np.isfinite(args.start) or args.start < 0):
        parser.error("--start must be nonnegative and finite")
    scorer = load_scorer(args.native_library) if args.native_library else rollout_cost
    line = (Raceline.from_csv(args.waypoints, args.speed_limit) if args.waypoints
            else Raceline(oval_points(), args.speed_limit))
    controller = Controller(line, MPPIConfig(samples=args.samples, horizon=args.horizon),
                            speed_limit=args.speed_limit, seed=args.seed, scorer=scorer)
    samples = (simulate(controller, args.seconds) if args.mode == "simulate"
               else replay(controller, args.bag, args.topic, args.frame, args.start, args.seconds))
    stats = []
    with (args.output.open("x", newline="") if args.output else nullcontext()) as stream:
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(("t_s", "x_m", "y_m", "yaw_rad", "speed_mps", "acceleration_mps2",
                             "steering_rad", "speed_command_mps", "station_m", "cross_track_m",
                             "effective_samples", "rollout_ms", "step_ms"))
        for t, state, result in samples:
            stats.append((abs(result.cross_track_error), result.rollout_ms, result.step_ms))
            if writer:
                writer.writerow((t, *state, result.acceleration, result.steering,
                                 result.speed_command, result.station, result.cross_track_error,
                                 result.effective_samples, result.rollout_ms, result.step_ms))
    if not stats:
        parser.error("no usable input samples")
    print(f"{args.mode}: {len(stats)} steps")
    for label, values in zip(("absolute cross-track m", "rollout ms", "control step ms"), np.asarray(stats).T):
        p50, p95 = np.percentile(values, (50, 95))
        print(f"{label:<22} P50 {p50:.3f}  P95 {p95:.3f}")


if __name__ == "__main__":
    main()
