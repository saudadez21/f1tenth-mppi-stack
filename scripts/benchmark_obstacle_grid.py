#!/usr/bin/env python3
"""Compare native and NumPy grid stages without starting any ROS nodes.

Pass --bag for additional checks using the recorded scans and fused poses.
"""
import argparse
from functools import partial
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt

from benchmark_detour import compile_native, fixtures, percentiles
from f1tenth_mppi_stack.detour import _offset_costs, narrow_gap_ahead, plan_lateral_offsets_curv
from f1tenth_mppi_stack.native_obstacles import NativeGrid, load_detour_dp
from f1tenth_mppi_stack.obstacle_grid import MapObstacles, path_speed_factor, scan_to_grid
from f1tenth_mppi_stack.opponent_tracking import OpponentTracker, TrackFrame


def timed(function, *args, **kwargs):
    start = time.perf_counter_ns()
    result = function(*args, **kwargs)
    return result, (time.perf_counter_ns() - start) / 1e6


def report(name, samples):
    summary = [percentiles(values) for values in zip(*samples)]
    (p50, p95), (c50, c95) = summary
    print(f"{name:<28} {p50:7.3f}/{p95:<7.3f} {c50:7.3f}/{c95:<7.3f} {p50/c50:6.2f}x")


def check_lookup(native, native_dp, offset_costs, narrow_gap, path_speed, cfg, iterations):
    planner = plan_lateral_offsets_curv
    rng = np.random.default_rng(1130)
    offsets = np.arange(-1.0, 1.01, 0.05)
    all_times = {"offset cost table": [], "narrow clearance": [],
                 "path speed factor": [], "entire detour planner": []}
    cases = list(fixtures())
    for name, path, obs, options in cases:
        a = planner(path, obs, cfg, 0.34, **options)
        b = planner(path, obs, cfg, 0.34, native_dp=native_dp, native_grid=native, **options)
        np.testing.assert_array_equal(a[0], b[0], err_msg=name)
        assert a[1] == b[1], name

    def map_clear(x, y):
        return np.full_like(x, 0.75)

    for i in range(iterations):
        name, source_path, source_obs, options = cases[i % len(cases)]
        path = source_path.copy()
        path[:, 1] += rng.uniform(-0.45, 0.45)
        path[:, 2] += rng.uniform(-0.04, 0.04)
        obs = (source_obs[0].astype(np.float32), *source_obs[1:])
        bent = rng.uniform(-0.5, 0.5, len(path))
        lead = int(rng.integers(0, len(path) + 5))
        blind = bool(i % 2)
        angles = np.linspace(-2.35, 2.35, 1080)
        ranges = rng.uniform(0.05, 8.0, len(angles))
        ranges[::71] = np.nan
        # Alternate execution order to limit hot-cache and clock bias.
        kinds = [
            ("offset cost table",
             lambda: offset_costs(path, obs, cfg, 0.34, offsets, lead=lead, hold_blind=blind),
             lambda: native.offset_costs(path, obs, cfg.OBS_RES, 0.34, offsets, lead, blind)),
            ("narrow clearance",
             lambda: narrow_gap(path, bent, obs, cfg, 0.3, map_clear=map_clear),
             lambda: narrow_gap(path, bent, obs, cfg, 0.3, map_clear=map_clear, native_grid=native)),
            ("path speed factor",
             lambda: path_speed(ranges, angles, 0.0, 0.0, 0.0, path[:, :2], 0.3),
             lambda: path_speed(ranges, angles, 0.0, 0.0, 0.0, path[:, :2], 0.3, native_grid=native)),
        ]
        for stage, python, c in kinds:
            if i % 2:
                actual, c_ms = timed(c)
                expected, py_ms = timed(python)
            else:
                expected, py_ms = timed(python)
                actual, c_ms = timed(c)
            if stage == "narrow clearance":
                assert expected[0] == actual[0], (name, i)
                expected, actual = expected[1], actual[1]
            np.testing.assert_array_equal(expected, actual, err_msg=f"{name} #{i}: {stage}")
            all_times[stage].append((py_ms, c_ms))

        # Keep the DP comparison on the named fixtures, including grip-limited detours.
        detour_timings = []
        for backend in ((0, 1) if i % 2 == 0 else (1, 0)):
            kwargs = {"native_dp": native_dp, "native_grid": native} if backend else {}
            result, duration = timed(planner, source_path, obs, cfg, 0.34, **options, **kwargs)
            detour_timings.append((backend, duration))
        all_times["entire detour planner"].append([value for _, value in sorted(detour_timings)])

    for name, samples in all_times.items():
        report(name, samples)



def check_edt(native, cfg, iterations):
    rng = np.random.default_rng(87)
    samples = []
    for i in range(iterations):
        size = (1, 3, cfg.OBS_CELLS, 224)[i % 4]
        density = (0.0, 0.01, 0.2, 1.0)[(i // 4) % 4]
        blocked = rng.random((size, size)) < density

        def scipy_edt():
            return (distance_transform_edt(~blocked) * cfg.OBS_RES).astype(np.float32)

        if i % 2:
            actual, native_ms = timed(native.distance_transform, blocked, cfg.OBS_RES)
            expected, scipy_ms = timed(scipy_edt)
        else:
            expected, scipy_ms = timed(scipy_edt)
            actual, native_ms = timed(native.distance_transform, blocked, cfg.OBS_RES)
        np.testing.assert_array_equal(expected, actual, err_msg=f"EDT size {size}, density {density}")
        if size == cfg.OBS_CELLS:
            samples.append((scipy_ms, native_ms))
    if samples:
        report("distance transform (160x160)", samples)


def check_wall_cast(native, cfg, iterations):

    path = next(fixtures())[1]
    frame = TrackFrame(path)
    wall = np.zeros((160, 210), dtype=bool)
    wall[:, [0, 185]] = True
    wall[[3, 147], :] = True
    wall[85:145, 110] = True
    frame.set_map(wall, cfg.OBS_RES, -0.5, -4.0)
    cast = partial(native.wall_behind, frame)
    rng = np.random.default_rng(1105)
    angles = np.linspace(-2.0, 2.0, 1080)
    timings = []
    modified = 0
    for i in range(iterations):
        yaw = rng.uniform(-0.6, 0.6)
        ranges = rng.uniform(2.0, 7.0, len(angles))
        ranges[::11] = np.inf
        near = int(rng.integers(390, 690))
        ranges[near - 15:near + 15] = 1.3
        theta = yaw + angles[near]
        tracks = [SimpleNamespace(x=(1.3 * np.cos(theta), 1.3 * np.sin(theta)))]
        args = (ranges, angles, 0.0, 0.0, yaw, tracks)
        if i % 2:
            actual, c_ms = timed(OpponentTracker.mask_scan, *args, wall=frame.clearance, cast_wall=cast)
            expected, py_ms = timed(OpponentTracker.mask_scan, *args, wall=frame.clearance)
        else:
            expected, py_ms = timed(OpponentTracker.mask_scan, *args, wall=frame.clearance)
            actual, c_ms = timed(OpponentTracker.mask_scan, *args, wall=frame.clearance, cast_wall=cast)
        np.testing.assert_array_equal(expected, actual, err_msg=f"wall cast {i}")
        modified += int(np.count_nonzero(ranges != expected))
        timings.append((py_ms, c_ms))
    assert modified > 0
    report("opponent wall replacement", timings)

def synthetic_scans(count):
    rng = np.random.default_rng(6150)
    angles = np.linspace(-2.35, 2.35, 1080)
    for i in range(count):
        # Include missing beams, returns beyond sensor range, and poses near map edges.
        ranges = rng.uniform(0.03, 8.0, len(angles))
        ranges[::17] = np.inf
        ranges[::73] = np.nan
        if i % 31 == 0:
            ranges = np.empty(0)
        yield ranges, angles[:len(ranges)], 0.05, rng.uniform(-6, 6), rng.uniform(-5, 5), rng.uniform(-np.pi, np.pi)


def recorded_scans(bag):
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import LaserScan

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/scan", "/fused/odom"]))
    pose = None
    while reader.has_next():
        topic, payload, stamp = reader.read_next()
        if topic == "/fused/odom":
            odom = deserialize_message(payload, Odometry)
            pos, q = odom.pose.pose.position, odom.pose.pose.orientation
            yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            pose = stamp, pos.x, pos.y, yaw
        elif pose is not None and stamp - pose[0] <= 150_000_000:
            scan = deserialize_message(payload, LaserScan)
            ranges = np.asarray(scan.ranges, dtype=np.float64)
            angles = scan.angle_min + scan.angle_increment * np.arange(len(ranges))
            yield ranges, angles, scan.range_min, *pose[1:]


def check_map(native, map_type, cfg, wall, origin, scans, limit, label, scan_grid, track=None, native_dp=None):
    models = [map_type(wall, cfg.OBS_RES, *origin, native_grid=grid) for grid in (None, native)]
    mem_times, grid_times, scan_times, real_plan_times = [], [], [], []
    planner = plan_lateral_offsets_curv if track is not None else None
    for i, scan in enumerate(scans):
        memory, grids, scan_only = {}, {}, {}
        for backend in ((0, 1) if i % 2 == 0 else (1, 0)):
            _, memory[backend] = timed(models[backend].update, *scan, 0.27)
            grids[backend] = timed(models[backend].local_grid, *scan, 0.27, cfg,
                                   ahead=(0.0, 1.0, 2.0)[i % 3])
            scan_only[backend] = timed(scan_grid, *scan, 0.27, cfg,
                                       ahead=(0.0, 1.0, 2.0)[i % 3],
                                       native_grid=native if backend else None)
        np.testing.assert_array_equal(models[0].mem, models[1].mem, err_msg=f"{label} scan {i}: memory")
        np.testing.assert_array_equal(grids[0][0][0], grids[1][0][0], err_msg=f"{label} scan {i}: grid")
        assert grids[0][0][1:] == grids[1][0][1:]
        np.testing.assert_array_equal(scan_only[0][0][0], scan_only[1][0][0],
                                      err_msg=f"{label} scan {i}: scan-only grid")
        assert scan_only[0][0][1:] == scan_only[1][0][1:]
        scan_times.append((scan_only[0][1], scan_only[1][1]))
        if planner is not None and i % 3 == 0:
            px, py, yaw = scan[3:]
            j = np.argmin(np.hypot(track[:, 0] - px, track[:, 1] - py))
            path = track[(j + np.arange(60)) % len(track)]
            x0, y0, theta = path[0, :3]
            lateral = -(px - x0) * np.sin(theta) + (py - y0) * np.cos(theta)
            delta = np.arctan2(np.sin(yaw - theta), np.cos(yaw - theta))
            options = dict(start_offset=lateral, start_slope=np.tan(np.clip(delta, -1.2, 1.2)),
                           v=4.0, ay=2.5, lead=10, hold_blind=True)
            results, details = {}, {0: {}, 1: {}}
            for backend in ((0, 1) if i % 2 == 0 else (1, 0)):
                kwargs = {"native_dp": native_dp, "native_grid": native} if backend else {}
                results[backend] = timed(planner, path, grids[backend][0], cfg, 0.34,
                                         **options, **kwargs, info=details[backend])
            np.testing.assert_array_equal(results[0][0][0], results[1][0][0],
                                          err_msg=f"{label} scan {i}: offset plan")
            assert results[0][0][1] == results[1][0][1], (label, i)
            assert details[0].keys() == details[1].keys(), (label, i)
            for key in details[0]:
                np.testing.assert_array_equal(details[0][key], details[1][key],
                                              err_msg=f"{label} scan {i}: plan detail {key}")
            real_plan_times.append((results[0][1], results[1][1]))
        mem_times.append((memory[0], memory[1]))
        grid_times.append((grids[0][1], grids[1][1]))
        if len(mem_times) == limit:
            break
    if not mem_times:
        raise ValueError(f"No scan/pose pairs in {label}")
    print(f"{label}: {len(mem_times)} scan/pose pairs matched exactly")
    report("obstacle memory update", mem_times)
    report("local grid including EDT", grid_times)
    report("scan-only grid", scan_times)
    if real_plan_times:
        print(f"{len(real_plan_times)} waypoint plans matched exactly")
        report("recorded-scan detour", real_plan_times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=240)
    parser.add_argument("--bag", type=Path, help="Optional MCAP bag directory")
    parser.add_argument("--bag-limit", type=int,
                        help="Maximum recorded frames (default: --iterations, 0: entire bag)")
    parser.add_argument("--map", type=Path, help="Map YAML for the supplied bag")
    parser.add_argument("--waypoints", type=Path, help="Optional raceline CSV for the bag")
    args = parser.parse_args()
    if args.iterations < 1 or (args.bag_limit is not None and args.bag_limit < 0):
        parser.error("iteration count must be positive and bag limit must be nonnegative")
    if bool(args.bag) != bool(args.map) or ((args.waypoints or args.bag_limit is not None) and not args.bag):
        parser.error("provide both --bag and --map for recorded frames")
    cfg = SimpleNamespace(OBS_RES=0.05, OBS_CELLS=160)
    wall = np.zeros((180, 240), dtype=bool)
    wall[:, [4, 225]] = True
    wall[[4, 168], :] = True
    wall[35:75, 100] = True
    with tempfile.TemporaryDirectory(prefix="mppi-grid-") as directory:
        library = compile_native(directory)
        native, native_dp = NativeGrid(library), load_detour_dp(library)
        print("Stage                        NumPy P50/P95 ms   C-backed P50/P95 ms   P50 speedup")
        check_lookup(native, native_dp, _offset_costs, narrow_gap_ahead, path_speed_factor, cfg, args.iterations)
        check_edt(native, cfg, args.iterations)
        check_wall_cast(native, cfg, args.iterations)
        check_map(native, MapObstacles, cfg, wall, (-6.0, -4.5),
                  synthetic_scans(args.iterations), args.iterations, "Synthetic grid", scan_to_grid)
        if args.bag:
            import yaml
            from PIL import Image

            meta = yaml.safe_load(args.map.read_text())
            resolution = float(meta["resolution"])
            if resolution != cfg.OBS_RES or meta["origin"][2] != 0 or meta["negate"] != 0:
                parser.error("the current bag fixture expects an unrotated 5 cm map with negate=0")
            pixels = np.asarray(Image.open(args.map.parent / meta["image"]).convert("L"))
            wall = np.flipud((255.0 - pixels) / 255.0 >= meta["free_thresh"])
            track = np.loadtxt(args.waypoints, delimiter=",") if args.waypoints else None
            check_map(native, MapObstacles, cfg, wall, tuple(meta["origin"][:2]),
                      recorded_scans(args.bag), args.iterations if args.bag_limit is None else args.bag_limit,
                      args.bag.name, scan_to_grid, track, native_dp)


if __name__ == "__main__":
    main()
