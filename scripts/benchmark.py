"""Compare NumPy and C rollout cost on identical inputs without ROS."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from prototype.native_rollout import load_scorer
from prototype.optimizer import MPPIConfig, rollout_cost
from prototype.reference import Raceline
from generate_waypoints import oval_points


def build_library(output):
    path = Path(output).resolve()
    if path.exists():
        raise FileExistsError(path)
    source = Path(__file__).resolve().parent / "prototype" / "rollout.c"
    subprocess.run(
        ["cc", "-std=c99", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
         "-fPIC", "-shared", str(source), "-lm", "-o", str(path)],
        check=True,
    )
    return path


def benchmark(scorer, iterations):
    random = np.random.default_rng(320)
    line = Raceline(oval_points(), 2.0)
    for count, horizon in ((512, 20), (2048, 40)):
        cfg = MPPIConfig(samples=count, horizon=horizon)
        measurements = [[], []]
        for i in range(iterations + 5):
            state = line.sample(i * 0.21)
            state[3] += random.uniform(-1.0, 1.0)
            target = line.horizon(i * 0.21, horizon, cfg.dt, 2.0)
            controls = cfg.vehicle.clip_controls(random.normal(size=(count, horizon, 2)) * (1.5, 0.2))
            previous = cfg.vehicle.clip_controls(random.normal(size=2) * (0.7, 0.08))
            outputs = [None, None]
            methods = (rollout_cost, scorer)
            for backend in (i % 2, 1 - i % 2):
                start = perf_counter_ns()
                outputs[backend] = methods[backend](state, controls, target, previous, cfg)
                if i >= 5:
                    measurements[backend].append((perf_counter_ns() - start) / 1e6)
            np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-12, atol=1e-10)
        numpy_times, native_times = np.percentile(measurements, (50, 95), axis=1).T
        print(f"{count}x{horizon}: NumPy {numpy_times[0]:.3f}/{numpy_times[1]:.3f} ms, "
              f"C {native_times[0]:.3f}/{native_times[1]:.3f} ms (P50/P95, costs matched)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--save-library", type=Path, help="Keep the compiled library at this path")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    with TemporaryDirectory(prefix="f1tenth-mppi-bench-") as directory:
        path = build_library(args.save_library or Path(directory) / "libf1tenth_mppi_stack_rollout.so")
        benchmark(load_scorer(path), args.iterations)
        if args.save_library:
            print(f"Library: {path}")


if __name__ == "__main__":
    main()
