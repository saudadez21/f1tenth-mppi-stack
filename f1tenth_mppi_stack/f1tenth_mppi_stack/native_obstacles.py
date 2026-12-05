"""Load the native detour dynamic-programming kernel once at node startup."""

import ctypes
import os

import numpy as np


def load_detour_dp(library):
    """Return a NumPy-compatible callable for the native kernel."""
    kernel = ctypes.CDLL(os.fspath(library)).f1tenth_mppi_stack_detour_dp
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    kernel.argtypes = (
        [ctypes.c_int] * 4 + [i64] + [f64] * 8 + [ctypes.c_int]
        + [ctypes.c_double] * 7 + [i32]
    )
    kernel.restype = ctypes.c_double

    def run(sta, offs, node, sx, sy, left, right, gen_l, gen_r, gentle,
            k0, bx0, by0, ds, fstep, max_offset, max_slope, w_smooth):
        choices = np.empty(len(sta), dtype=np.int32)
        arrays = [np.ascontiguousarray(a, dtype=np.float64)
                  for a in (offs, node, sx, sy, left, right, gen_l, gen_r)]
        best = kernel(len(sta), len(offs), node.shape[1], k0,
                      np.ascontiguousarray(sta, dtype=np.int64), *arrays,
                      gentle, bx0, by0, ds, fstep, max_offset, max_slope, w_smooth,
                      choices)
        if not np.isfinite(best):
            raise RuntimeError("Native detour solver could not produce a finite cost")
        return best, choices

    return run


class NativeGrid:
    """Bindings for the CPU grid kernels used by the optional detour backend."""

    def __init__(self, library):
        dll = ctypes.CDLL(os.fspath(library))
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self._offset_costs = dll.f1tenth_mppi_stack_offset_costs
        self._offset_costs.argtypes = (
            [ctypes.c_int] * 3 + [f64] * 5 + [ctypes.c_double] * 4
            + [ctypes.c_int] * 2 + [f64]
        )
        self._offset_costs.restype = ctypes.c_int
        self._narrow = dll.f1tenth_mppi_stack_narrow_clearance
        self._narrow.argtypes = [ctypes.c_int] * 3 + [f64] * 6 + [ctypes.c_double] * 3 + [f64] * 2
        self._narrow.restype = None

        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        mask = np.ctypeslib.ndpointer(dtype=np.bool_, flags="C_CONTIGUOUS")
        self._memory = dll.f1tenth_mppi_stack_update_obstacle_memory
        self._memory.argtypes = (
            [ctypes.c_int] * 4 + [ctypes.c_double] * 7 + [ctypes.c_float]
            + [f64] * 4 + [f32] * 2
        )
        self._memory.restype = ctypes.c_int
        self._raster = dll.f1tenth_mppi_stack_rasterize_obstacles
        self._raster.argtypes = (
            [ctypes.c_int] * 5 + [i32] * 2 + [mask] + [f32] * 2
            + [ctypes.c_float] * 2 + [ctypes.c_double] * 10 + [f64] * 4 + [mask]
        )
        self._raster.restype = None
        self._distance_transform = dll.f1tenth_mppi_stack_obstacle_distance_transform
        self._distance_transform.argtypes = [ctypes.c_int, mask, ctypes.c_double, f32]
        self._distance_transform.restype = ctypes.c_int
        self._clear_beams = dll.f1tenth_mppi_stack_clear_scan_beams
        self._clear_beams.argtypes = [ctypes.c_int] * 3 + [f64] * 3 + [f32] + [ctypes.c_double] * 5 + [mask]
        self._clear_beams.restype = None
        self._first_path_hit = dll.f1tenth_mppi_stack_first_path_hit
        self._first_path_hit.argtypes = [ctypes.c_int] * 2 + [f64] * 3 + [ctypes.c_double]
        self._first_path_hit.restype = ctypes.c_int
        self._wall_behind = dll.f1tenth_mppi_stack_wall_behind_returns
        self._wall_behind.argtypes = (
            [ctypes.c_int] * 4 + [f32] + [f64] * 4 + [ctypes.c_double] * 5 + [f64]
        )
        self._wall_behind.restype = None

    def offset_costs(self, path, obs, res, need, offsets, lead, hold_blind):
        dist, ox, oy = obs
        xy = np.ascontiguousarray(path[:, :2], dtype=np.float64)
        nx, ny = -np.sin(path[:, 2], dtype=np.float64), np.cos(path[:, 2], dtype=np.float64)
        grid = np.ascontiguousarray(dist, dtype=np.float64)
        out = np.empty((len(path), len(offsets)))
        if not self._offset_costs(len(path), len(offsets), len(grid), xy, nx, ny,
                                  offsets, grid, ox, oy, res, need, lead, hold_blind, out):
            raise MemoryError("Could not allocate native offset-cost workspace")
        return out

    def narrow_clearance(self, path, bent, offsets, obs, res, nx, ny):
        dist, ox, oy = obs
        xy = np.ascontiguousarray(path[:, :2], dtype=np.float64)
        grid = np.ascontiguousarray(dist, dtype=np.float64)
        actual = np.empty(len(path))
        best = np.empty(len(path))
        self._narrow(len(path), len(offsets), len(grid), xy, np.ascontiguousarray(nx, dtype=np.float64),
                     np.ascontiguousarray(ny, dtype=np.float64), np.ascontiguousarray(bent, dtype=np.float64),
                     offsets, grid, ox, oy, res, actual, best)
        return actual, best


    def update_memory(self, model, ranges, angles, range_min, lx, ly, yaw):
        steps = np.arange(0.3, model.mem_range + 0.5, 0.1)
        bearings = yaw + angles
        if not self._memory(*model.wall.shape, len(ranges), len(steps), model.res,
                            model.ox, model.oy, lx, ly, max(range_min, 0.1),
                            model.mem_range, model.wall_margin, ranges,
                            np.cos(bearings), np.sin(bearings), steps,
                            model.wall_dist, model.mem):
            raise MemoryError("Could not allocate native obstacle hit mask")

    def rasterize(self, model, rows, cols, ranges, angles, range_min,
                  px, py, yaw, lidar_offset, res, gx, gy, ahead):
        size = len(rows)
        blocked = np.empty((size, size), dtype=np.bool_)
        extra = np.arange(0.0, model.depth + 1e-9, res)
        bearings = yaw + angles
        lx = px + lidar_offset * np.cos(yaw)
        ly = py + lidar_offset * np.sin(yaw)
        self._raster(size, *model.wall.shape, len(ranges), len(extra), rows, cols,
                     model.wall, model.mem, model.wall_dist, model.hit_thresh,
                     model.wall_margin, model.res, model.ox, model.oy, res, gx, gy, lx, ly,
                     max(range_min, 0.1), 1.45 * (0.5 * size * res) + abs(ahead),
                     ranges, np.cos(bearings), np.sin(bearings), extra, blocked)
        return blocked


    def distance_transform(self, blocked, resolution):
        result = np.empty(blocked.shape, dtype=np.float32)
        if not self._distance_transform(len(blocked), blocked, resolution, result):
            raise MemoryError("Could not allocate native distance-transform workspace")
        return result


    def clear_scan_beams(self, free, free_range, cos_b, sin_b, step, lx, ly, ox, oy, resolution):
        self._clear_beams(len(free), len(free_range), len(step), free_range, cos_b, sin_b,
                          step, lx, ly, ox, oy, resolution, free)


    def first_path_hit(self, qx, qy, path, width):
        return self._first_path_hit(len(qx), len(path), qx, qy, path, width)


    def wall_behind(self, frame, lx, ly, bearings, ranges, steps):
        wall = frame.wall_dist
        out = np.empty(len(ranges))
        self._wall_behind(*wall.shape, len(ranges), len(steps), wall, ranges,
                          np.cos(bearings), np.sin(bearings), steps,
                          frame.res, frame.ox, frame.oy, lx, ly, out)
        return out
