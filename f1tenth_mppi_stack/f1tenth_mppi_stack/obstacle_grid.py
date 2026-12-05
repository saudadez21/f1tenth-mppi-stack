"""Build local clearance fields from LiDAR and the static map."""

import numpy as np
from scipy.ndimage import distance_transform_edt


def scan_to_grid(ranges, angles, range_min, px, py, yaw, lidar_offset, cfg, blind_radius=0.8,
                 min_valid=0.1, ahead=0.0, native_grid=None):
    """
    Added: LaserScan -> local clearance grid around the car, axis-aligned in the map frame.
    Only cells the scan has actually seen as empty (between the laser and each return) count
    as free. Everything else -- the returns, the inside and far side of obstacles, the space
    behind walls -- counts as blocked, so a gap that only looks open because its far side was
    never seen is not used. Everything within blind_radius of the car is free (unless hit).
    Returns shorter than min_valid are dropped: the car's laser reports ~0.002 m returns off its
    own body, which would put an "obstacle" inside the car and make every sample collide.
    :param ahead: [m] centre the grid this far in front of the car (added). Centred on the car the
        8 m grid only reaches 4 m ahead; wobble_1103_2012 saw a corner obstacle 6 m ahead (1.6-1.9 s at
        3.6-3.9 m/s) but neither the detour nor the slowdown knew about it until it was inside 4 m
    :return: (dist (OBS_CELLS, OBS_CELLS) float32, ox, oy), same layout as obstacle_cost expects.
        numpy, not jnp: every jnp.asarray / jnp.float32 here is its own GPU op (~2-5 ms each on
        the car), while the jitted MPPI step copies numpy arguments to the GPU with the call
    """
    n, res = cfg.OBS_CELLS, cfg.OBS_RES
    half = 0.5 * n * res
    ox, oy = px + ahead * np.cos(yaw) - half, py + ahead * np.sin(yaw) - half
    if len(ranges) == 0:  # no scan (e.g. the warm-up compile): everything free
        return (np.full((n, n), 10.0, dtype=np.float32), np.float32(ox), np.float32(oy))
    lx0 = px + lidar_offset * np.cos(yaw)
    ly0 = py + lidar_offset * np.sin(yaw)
    r_max = 1.45 * half + abs(ahead)  # far enough to reach the grid corners
    valid = np.isfinite(ranges) & (ranges > max(range_min, min_valid))
    hit = valid & (ranges < r_max)
    r_free = np.where(hit, ranges, r_max)
    r_free = np.where(valid | ~np.isfinite(ranges), r_free, 0.0)  # dropped returns: nothing known

    # cos / sin once per beam, not once per sample point along it (~800 vs ~90k)
    cos_b = np.cos(yaw + angles)
    sin_b = np.sin(yaw + angles)

    def to_cells(r, b):
        wx = lx0 + r * cos_b[b]
        wy = ly0 + r * sin_b[b]
        col = ((wx - ox) / res).astype(np.int32)
        row = ((wy - oy) / res).astype(np.int32)
        keep = (row >= 0) & (row < n) & (col >= 0) & (col < n)
        return row[keep], col[keep]

    free = np.zeros((n, n), dtype=bool)
    # free space: one point per cell length along each beam, up to the return (the return's
    # own cell is set back to blocked below)
    t = np.arange(0.0, r_max, res, dtype=np.float32)                        # (S,)
    if native_grid is None:
        along = t[None, :] < (r_free[:, None] - 0.25 * res)                # (B, S)
        bi, si = np.nonzero(along)
        rr, cc = to_cells(t[si], bi)
        free[rr, cc] = True
    else:
        native_grid.clear_scan_beams(free, r_free, cos_b, sin_b, t, lx0, ly0, ox, oy, res)
    # around the car itself (the car body behind the laser and the laser's rear blind spot are
    # never scanned, but nothing else can be where the car is): free unless the scan hit it
    k = int(np.ceil(blind_radius / res))
    c0 = int((px - ox) / res)
    r0 = int((py - oy) / res)
    ys, xs = np.mgrid[max(r0 - k, 0):min(r0 + k + 1, n), max(c0 - k, 0):min(c0 + k + 1, n)]
    near = np.hypot((xs + 0.5) * res + ox - px, (ys + 0.5) * res + oy - py) < blind_radius
    free[ys[near], xs[near]] = True
    # the returns themselves are blocked
    rr, cc = to_cells(ranges[hit], hit)
    free[rr, cc] = False
    if native_grid is None:
        dist = (distance_transform_edt(free) * res).astype(np.float32)
    else:
        dist = native_grid.distance_transform(~free, res)
    return (dist, np.float32(ox), np.float32(oy))


def strip_grid(obs, px, py, yaw, width, cfg, native_grid=None):
    """
    Added (experiment, grid_width): the grid as a strip of `width` m along the car's heading. Cells
    further to the side of the car are outside the grid: nothing there is an obstacle, and the
    clearance of the cells inside does not know about it. What a grid that turns with the car and
    is `width` m wide would give, without building one (race3_data/analysis/grid_fit.py).
    """
    dist, ox, oy = obs
    n = dist.shape[0]
    ctr = (np.arange(n) + 0.5) * cfg.OBS_RES
    lat = -(float(ox) + ctr[None, :] - px) * np.sin(yaw) + (float(oy) + ctr[:, None] - py) * np.cos(yaw)
    inside = np.abs(lat) <= 0.5 * width
    blocked = (np.asarray(dist) <= 0.0) & inside
    if not blocked.any():
        d = np.full(dist.shape, 10.0, dtype=np.float32)
    elif native_grid is None:
        d = (distance_transform_edt(~blocked) * cfg.OBS_RES).astype(np.float32)
    else:
        d = native_grid.distance_transform(blocked, cfg.OBS_RES)
    d[~inside] = 10.0
    return (d, ox, oy)


def obstacle_speed_factor(ranges, angles, range_min, f_min=0.35,
                          front_half_angle=0.3, front_stop=0.3, front_free=3.0,
                          side_stop=0.2, side_free=0.6):
    """
    Added: reference speed factor in [f_min, 1] from the scan, so the car is already slow
    when it reaches a narrow gap (braking from 3 m/s takes ~1.5 m):
      - front: closest return within +-front_half_angle rad, linear from front_stop to front_free
      - side:  closest return within +-90 deg, linear from side_stop to side_free
    The smaller of the two wins.
    """
    ok = np.isfinite(ranges) & (ranges > max(range_min, 0.1))  # drop the car's own ~0 m returns

    def lin(sel, d0, d1):
        if not sel.any():
            return 1.0
        d = float(np.min(ranges[sel]))
        return float(np.clip(f_min + (1.0 - f_min) * (d - d0) / (d1 - d0), f_min, 1.0))

    f_front = lin(ok & (np.abs(angles) < front_half_angle), front_stop, front_free)
    f_side = lin(ok & (np.abs(angles) < 0.5 * np.pi), side_stop, side_free)
    return min(f_front, f_side)


def path_speed_factor(ranges, angles, lx, ly, yaw, path_xy, width, f_min=0.35,
                      d_stop=0.3, d_free=3.0, native_grid=None):
    """
    Added (slow_on_path): the front part of obstacle_speed_factor along the planned path instead of in a
    cone ahead of the car. The closest return that lies within `width` m of the path (path_xy: (M, 2),
    the bent path of the last detour plan, from the car on) counts, by its distance along the path from
    the laser (lx, ly): linear from f_min at d_stop to 1 at d_free. Returns beside the path do not slow
    the car: the plan passes them.
    """
    ok = np.isfinite(ranges) & (ranges > 0.1) & (ranges < d_free + 1.0)
    if not ok.any() or len(path_xy) < 2:
        return 1.0
    a = yaw + angles[ok]
    qx, qy = lx + ranges[ok] * np.cos(a), ly + ranges[ok] * np.sin(a)
    # from the laser to the path (the plan starts where the car will be after the delay, up to ~1 m
    # ahead), then along it: points every ~0.1 m
    j0 = int(np.argmin(np.hypot(path_xy[:, 0] - lx, path_xy[:, 1] - ly)))
    n0 = int(np.hypot(path_xy[j0, 0] - lx, path_xy[j0, 1] - ly) / 0.1) + 1
    pts = np.vstack([np.c_[np.linspace(lx, path_xy[j0, 0], n0, endpoint=False),
                           np.linspace(ly, path_xy[j0, 1], n0, endpoint=False)], path_xy[j0:, :2]])
    ahead = np.r_[0.0, np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
    if native_grid is not None and np.isfinite(pts).all():
        first = native_grid.first_path_hit(qx, qy, pts, width)
        if first < 0:
            return 1.0
        distance = float(ahead[first])
    else:
        d = np.hypot(qx[:, None] - pts[None, :, 0], qy[:, None] - pts[None, :, 1])
        j = np.argmin(d, axis=1)
        hit = (d[np.arange(len(j)), j] < width) & (j > 0)
        if not hit.any():
            return 1.0
        distance = float(np.min(ahead[j[hit]]))
    return float(np.clip(f_min + (1.0 - f_min) * (distance - d_stop) / (d_free - d_stop), f_min, 1.0))


class MapObstacles:
    """
    Added: what the obstacle grid knows besides the newest scan.
    scan_to_grid only trusts space the scan has seen empty, so the gap behind/inside an obstacle on the
    apex of a hairpin stays blocked until the car is through the turn (bag wobble_1103_1647: the inside
    line looked impossible from the entry straight, then possible 1.7 m before the obstacle -- too late).
    Here the static map (the particle filter's /map) says where the walls are, so unseen cells are free
    unless the map has a wall there, and a short memory keeps the obstacles that are not in the map:
      - every scan return not on a map wall counts as a hit; hits fade by `decay` per scan and a cell is
        an obstacle while it has >= hit_thresh (one stray return is not enough, a stationary box is)
      - cells a beam has passed through are cleared (moved obstacles, floor returns seen from closer)
      - a return is assumed to be the front of a box `depth` m deep along the beam (its back is unseen)
    Map layout as nav_msgs/OccupancyGrid: cell (r, c) covers x >= ox + c*res, y >= oy + r*res.
    """
    def __init__(self, wall, res, ox, oy, wall_margin=0.15, decay=0.8, hit_thresh=1.5, mem_range=3.0,
                 depth=0.3, native_grid=None):
        self.native_grid = native_grid
        self.wall = np.ascontiguousarray(wall, dtype=bool)             # wall or unknown
        self.res, self.ox, self.oy = float(res), float(ox), float(oy)
        self.wall_dist = (distance_transform_edt(~self.wall) * self.res).astype(np.float32)
        self.mem = np.zeros(self.wall.shape, dtype=np.float32)
        self.wall_margin, self.decay, self.hit_thresh = wall_margin, decay, hit_thresh
        self.mem_range, self.depth = mem_range, depth

    @classmethod
    def from_occupancy_grid(cls, msg, **kw):
        info = msg.info
        data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        return cls((data >= 50) | (data < 0), info.resolution, info.origin.position.x,
                   info.origin.position.y, **kw)

    def _cells(self, x, y):
        c = np.floor((x - self.ox) / self.res).astype(np.int32)
        r = np.floor((y - self.oy) / self.res).astype(np.int32)
        ok = (r >= 0) & (r < self.wall.shape[0]) & (c >= 0) & (c < self.wall.shape[1])
        return r, c, ok

    def update(self, ranges, angles, range_min, px, py, yaw, lidar_offset):
        """one scan, taken at pose (px, py, yaw)"""
        lx, ly = px + lidar_offset * np.cos(yaw), py + lidar_offset * np.sin(yaw)
        self.mem *= self.decay
        if self.native_grid is not None:
            self.native_grid.update_memory(self, ranges, angles, range_min, lx, ly, yaw)
            return
        valid = np.isfinite(ranges) & (ranges > max(range_min, 0.1))
        # clear what the beams passed through (every 2nd beam, 0.1 m steps, stop 0.15 m before the return)
        b = np.arange(0, len(ranges), 2)
        reach = np.where(valid[b], np.minimum(ranges[b], self.mem_range + 0.5), 0.0)
        t = np.arange(0.3, self.mem_range + 0.5, 0.1)
        bi, si = np.nonzero(t[None, :] < reach[:, None] - 0.15)
        r, c, ok = self._cells(lx + t[si] * np.cos(yaw + angles[b[bi]]), ly + t[si] * np.sin(yaw + angles[b[bi]]))
        self.mem[r[ok], c[ok]] = 0.0
        # hits: returns within mem_range that are not part of a map wall
        h = valid & (ranges < self.mem_range)
        r, c, ok = self._cells(lx + ranges[h] * np.cos(yaw + angles[h]), ly + ranges[h] * np.sin(yaw + angles[h]))
        r, c = r[ok], c[ok]
        keep = self.wall_dist[r, c] > self.wall_margin
        cells = np.unique(np.c_[r[keep], c[keep]], axis=0)
        self.mem[cells[:, 0], cells[:, 1]] += 1.0

    def local_grid(self, ranges, angles, range_min, px, py, yaw, lidar_offset, cfg, ahead=0.0):
        """same output as scan_to_grid: (dist, ox, oy) around the car, axis-aligned"""
        n, res = cfg.OBS_CELLS, cfg.OBS_RES
        half = 0.5 * n * res
        gx = px + ahead * np.cos(yaw) - half
        gy = py + ahead * np.sin(yaw) - half
        ctr = (np.arange(n) + 0.5) * res
        r = np.floor((gy + ctr - self.oy) / self.res).astype(np.int32)        # map row of each grid row
        c = np.floor((gx + ctr - self.ox) / self.res).astype(np.int32)        # map column of each grid column
        if self.native_grid is not None:
            blocked = self.native_grid.rasterize(self, r, c, ranges, angles, range_min,
                                                 px, py, yaw, lidar_offset, res, gx, gy, ahead)
        else:
            ok_r = (r >= 0) & (r < self.wall.shape[0])
            ok_c = (c >= 0) & (c < self.wall.shape[1])
            rows = np.clip(r, 0, self.wall.shape[0] - 1)[:, None]
            cols = np.clip(c, 0, self.wall.shape[1] - 1)[None, :]
            blocked = self.wall[rows, cols] | (self.mem[rows, cols] >= self.hit_thresh)
            blocked |= ~(ok_r[:, None] & ok_c[None, :])                           # off the map
            if len(ranges):
                lx, ly = px + lidar_offset * np.cos(yaw), py + lidar_offset * np.sin(yaw)
                hit = np.isfinite(ranges) & (ranges > max(range_min, 0.1)) & (ranges < 1.45 * half + abs(ahead))
                rh, ah = ranges[hit], angles[hit]
                wx, wy = lx + rh * np.cos(yaw + ah), ly + rh * np.sin(yaw + ah)
                mr, mc, mok = self._cells(wx, wy)
                on_wall = np.zeros(len(rh), dtype=bool)
                on_wall[mok] = self.wall_dist[mr[mok], mc[mok]] <= self.wall_margin
                # every return blocks its cell; returns off the map walls also the `depth` behind them
                t = np.arange(0.0, self.depth + 1e-9, res)
                ext = np.where(on_wall[:, None], 0.0, t[None, :])                 # (B, S)
                ex = lx + (rh[:, None] + ext) * np.cos(yaw + ah)[:, None]
                ey = ly + (rh[:, None] + ext) * np.sin(yaw + ah)[:, None]
                gc = np.floor((ex - gx) / res).astype(np.int32)
                gr = np.floor((ey - gy) / res).astype(np.int32)
                k = (gr >= 0) & (gr < n) & (gc >= 0) & (gc < n)
                blocked[gr[k], gc[k]] = True
        if self.native_grid is not None:
            dist = self.native_grid.distance_transform(blocked, res)
        else:
            dist = (distance_transform_edt(~blocked) * res).astype(np.float32)
        return (dist, np.float32(gx), np.float32(gy))
