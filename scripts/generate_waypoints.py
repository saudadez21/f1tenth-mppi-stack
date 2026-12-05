"""Write a synthetic oval waypoint CSV for testing the controller."""

import argparse
from pathlib import Path

import numpy as np


def oval_points(samples=320, x_radius=6.0, y_radius=4.0):
    angle = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    return np.column_stack((x_radius * np.cos(angle), y_radius * np.sin(angle)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--points", type=int, default=320)
    parser.add_argument("--x-radius", type=float, default=6.0)
    parser.add_argument("--y-radius", type=float, default=4.0)
    parser.add_argument("--speed", type=float, default=2.0)
    args = parser.parse_args()
    values = (args.x_radius, args.y_radius, args.speed)
    if args.points < 3 or any(not np.isfinite(value) or value <= 0 for value in values):
        parser.error("at least three points and positive finite dimensions and speed are required")
    xy = oval_points(args.points, args.x_radius, args.y_radius)
    data = np.column_stack((xy, np.full(args.points, args.speed)))
    with args.output.open("x") as stream:
        np.savetxt(stream, data, delimiter=",", header="x_m,y_m,v_mps", fmt="%.6f")


if __name__ == "__main__":
    main()
