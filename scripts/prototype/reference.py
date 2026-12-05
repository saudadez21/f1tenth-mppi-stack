"""Closed raceline geometry and speed reference."""

import csv

import numpy as np


class Raceline:
    def __init__(self, xy, speed):
        points = np.asarray(xy, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError("raceline requires at least three XY points")
        speeds = np.broadcast_to(np.asarray(speed, dtype=np.float64), (len(points),))
        if not np.isfinite(points).all() or not np.isfinite(speeds).all() or np.any(speeds <= 0):
            raise ValueError("raceline points must be finite and speeds must be positive")

        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]
        points, speeds = points[keep], speeds[keep]
        if np.linalg.norm(points[-1] - points[0]) <= 1e-9:
            points, speeds = points[:-1], speeds[:-1]
        if len(points) < 3:
            raise ValueError("raceline requires three distinct points")

        self.xy = points
        self.segment = np.roll(points, -1, axis=0) - points
        self.lengths = np.linalg.norm(self.segment, axis=1)
        self.tangent = self.segment / self.lengths[:, None]
        self.station = np.r_[0.0, np.cumsum(self.lengths)]
        self.length = float(self.station[-1])
        self.speeds = np.r_[speeds, speeds[0]]
        tangents = self.tangent + np.roll(self.tangent, 1, axis=0)
        use_segment = np.linalg.norm(tangents, axis=1) < 1e-9
        tangents[use_segment] = self.tangent[use_segment]
        angles = np.arctan2(tangents[:, 1], tangents[:, 0])
        self.yaw = np.unwrap(np.r_[angles, angles[0]])

    @classmethod
    def from_csv(cls, path, default_speed=2.0):
        """Read x,y or x_m,y_m plus optional v_mps/vx_mps, with or without #."""
        header = None
        rows = []
        with open(path, newline="") as stream:
            for raw in stream:
                line = raw.strip()
                if not line:
                    continue
                fields = [cell.strip() for cell in next(csv.reader([line.lstrip("# ")]))]
                names = [name.lower() for name in fields]
                if not rows and any(name in names for name in ("x", "x_m")) and any(
                    name in names for name in ("y", "y_m")
                ):
                    header = names
                elif not line.startswith("#"):
                    rows.append(fields)
        data = np.asarray(rows, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError("raceline CSV requires numeric x and y columns")
        if header is None:
            return cls(data[:, :2], default_speed)
        x_index = header.index("x_m" if "x_m" in header else "x")
        y_index = header.index("y_m" if "y_m" in header else "y")
        speed_name = next((name for name in ("v_mps", "vx_mps") if name in header), None)
        speed = data[:, header.index(speed_name)] if speed_name else default_speed
        return cls(data[:, [x_index, y_index]], speed)

    def project(self, xy):
        """Return station and signed cross-track error at the nearest segment."""
        delta = np.asarray(xy) - self.xy
        along = np.clip(np.sum(delta * self.tangent, axis=1), 0.0, self.lengths)
        residual = delta - along[:, None] * self.tangent
        i = int(np.argmin(np.sum(residual * residual, axis=1)))
        tx, ty = self.tangent[i]
        dx, dy = residual[i]
        return float((self.station[i] + along[i]) % self.length), float(tx * dy - ty * dx)

    def sample(self, station):
        s = np.asarray(station) % self.length
        i = np.searchsorted(self.station, s, side="right") - 1
        fraction = (s - self.station[i]) / self.lengths[i]
        xy = self.xy[i] + fraction[..., None] * self.segment[i]
        yaw = np.interp(s, self.station, self.yaw)
        speed = np.interp(s, self.station, self.speeds)
        return np.concatenate((xy, np.stack((yaw, speed), axis=-1)), axis=-1)

    def horizon(self, station, steps, dt, speed_limit):
        """Reference for the H states after the current state."""
        stations = np.empty(steps)
        s = station
        for k in range(steps):
            speed = min(float(np.interp(s % self.length, self.station, self.speeds)), speed_limit)
            s += speed * dt
            stations[k] = s
        result = self.sample(stations)
        np.minimum(result[:, 3], speed_limit, out=result[:, 3])
        return result
