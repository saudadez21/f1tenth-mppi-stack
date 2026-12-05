#!/usr/bin/env python3
"""Compare the stock detour planner with an offline C dynamic-programming kernel.

Run with Python, NumPy, SciPy and a C compiler. No ROS, JAX or live topics.
"""
import argparse
from functools import partial
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
PACKAGE = ROOT / "f1tenth_mppi_stack"
sys.path.insert(0, str(PACKAGE))
from f1tenth_mppi_stack.detour import plan_lateral_offsets_curv
from f1tenth_mppi_stack.native_obstacles import load_detour_dp


def compile_native(directory):
    library = Path(directory) / "detour.so"
    subprocess.run(
        ["cc", "-O3", "-std=c99", "-ffp-contract=off", "-Wall", "-Wextra",
         "-shared", "-fPIC", str(PACKAGE / "native/detour_dp.c"),
         str(PACKAGE / "native/obstacle_grid.c"), "-lm", "-o", str(library)],
        check=True,
    )
    return library


def fixtures():
    # The distance grids here are deterministic fixtures, already built before timing.
    resolution = 0.05
    size = 160
    origin = (-0.5, -4.0)
    x, y = np.meshgrid(*(start + (np.arange(size) + 0.5) * resolution for start in origin))

    def grid(blocked):
        return (distance_transform_edt(~blocked) * resolution, *origin)

    along = np.arange(60) * 0.10
    straight = np.column_stack((along, np.zeros((60, 3))))
    walls = np.abs(y) > 1.60
    box = (x > 3.0) & (x < 3.45) & (np.abs(y) < 0.16)
    blocked = (x > 3.0) & (x < 3.45) & (np.abs(y) < 1.20)
    raceline = np.loadtxt(PACKAGE / "waypoints/final_track_v5_raceline.csv", delimiter=",")
    i = np.argmax(np.abs(np.diff(np.unwrap(raceline[:, 2]))))
    curve = raceline[(i + np.arange(-15, 45)) % len(raceline)].copy()
    curve[:, :2] -= curve[0, :2].copy()
    yaw0 = curve[0, 2]
    c, s = np.cos(yaw0), np.sin(yaw0)
    curve[:, :2] = curve[:, :2] @ np.array([[c, -s], [s, c]])
    curve[:, 2] -= yaw0
    curve_origin = (-4.0, -4.0)
    curve_grid = (np.full((size, size), 3.0), *curve_origin)

    yield "straight clear", straight, grid(walls), dict(v=4.0, ay=3.7)
    yield "straight with box", straight, grid(walls | box), dict(v=3.5, ay=3.7, v_gentle=4.0, lead=10)
    yield "blocked corridor", straight, grid(walls | blocked), dict(v=4.0, ay=3.7, lead=7)
    fast_along = np.arange(80) * 0.10
    fast_path = np.column_stack((fast_along, np.zeros((80, 3))))
    fast_box = (x > 5.0) & (x < 5.45) & (np.abs(y) < 0.16)
    yield "8 m high-speed window", fast_path, grid(walls | fast_box), dict(v=6.0, ay=2.5, lead=18)
    yield "real raceline corner", curve, curve_grid, dict(
        v=2.5, ay=3.7, start_offset=0.25, start_slope=0.1,
        prev=np.linspace(0.25, 0.0, len(curve)), w_prev=0.2,
    )


def percentiles(timings):
    return tuple(float(v) for v in np.percentile(timings, [50, 95]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=120)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    cfg = SimpleNamespace(OBS_RES=0.05)
    planner = plan_lateral_offsets_curv
    with tempfile.TemporaryDirectory(prefix="mppi-detour-") as directory:
        planners = planner, partial(planner, native_dp=load_detour_dp(compile_native(directory)))
        print("Case                          NumPy P50/P95 ms   C-backed P50/P95 ms   P50 speedup")
        for name, path, obs, options in fixtures():
            diagnostics = [{}, {}]
            results = [fn(path, obs, cfg, 0.34, info=info, **options)
                       for fn, info in zip(planners, diagnostics)]
            np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-12, rtol=0, err_msg=name)
            assert results[0][1] == results[1][1], name
            assert diagnostics[0].keys() == diagnostics[1].keys(), name
            for key in diagnostics[0]:
                np.testing.assert_allclose(diagnostics[0][key], diagnostics[1][key], err_msg=name)
            for _ in range(5):
                for fn in planners:
                    fn(path, obs, cfg, 0.34, info={}, **options)
            timings = [[], []]
            for trial in range(args.iterations):
                for i in (trial % 2, 1 - trial % 2):
                    start = time.perf_counter_ns()
                    planners[i](path, obs, cfg, 0.34, info={}, **options)
                    timings[i].append((time.perf_counter_ns() - start) / 1e6)
            (p50, p95), (c50, c95) = map(percentiles, timings)
            print(f"{name:<27} {p50:6.2f}/{p95:<7.2f}  {c50:6.2f}/{c95:<7.2f}     {p50/c50:5.2f}x"
                  f"  valid={results[0][1]}")


if __name__ == "__main__":
    main()
