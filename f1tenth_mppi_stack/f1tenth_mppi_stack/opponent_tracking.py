"""Track LiDAR opponents in raceline coordinates and predict their positions."""

import numpy as np
from scipy.ndimage import distance_transform_edt


class TrackFrame:
    def __init__(self, waypoints):
        """waypoints: (N, 4) [x, y, yaw, v] of a closed line, uniformly spaced"""
        self.wps = np.asarray(waypoints, dtype=float)
        self.n = len(self.wps)
        self.ds = float(np.mean(np.hypot(np.diff(self.wps[:, 0]), np.diff(self.wps[:, 1]))))
        self.length = self.n * self.ds
        yaw = self.wps[:, 2]
        dyaw = np.arctan2(np.sin(np.roll(yaw, -1) - np.roll(yaw, 1)), np.cos(np.roll(yaw, -1) - np.roll(yaw, 1)))
        kappa = dyaw / (2.0 * self.ds)
        win = max(1, int(0.3 / self.ds))  # ~0.6 m moving average
        self.kappa = np.convolve(np.r_[kappa[-win:], kappa, kappa[:win]],
                                 np.ones(2 * win + 1) / (2 * win + 1), mode='same')[win:-win]
        # free width left / right of the line; "very wide" until the map arrives
        self.w_left = np.full(self.n, 5.0)
        self.w_right = np.full(self.n, 5.0)
        self.wall_dist = None  # (rows, cols) distance to the nearest wall / unknown cell [m]
        self.res = self.ox = self.oy = None

    # ---- static map ----
    def set_map(self, wall, res, ox, oy, w_max=5.0, step=0.02):
        """wall: (rows, cols) bool, True = wall or unknown; cell (r, c) covers x >= ox + c*res"""
        wall = np.asarray(wall, dtype=bool)
        self.res, self.ox, self.oy = float(res), float(ox), float(oy)
        self.wall_dist = (distance_transform_edt(~wall) * self.res).astype(np.float32)
        nx, ny = -np.sin(self.wps[:, 2]), np.cos(self.wps[:, 2])
        d = np.arange(0.0, w_max, step)
        for sign, out in ((1.0, self.w_left), (-1.0, self.w_right)):
            px = self.wps[:, 0:1] + sign * d[None, :] * nx[:, None]
            py = self.wps[:, 1:2] + sign * d[None, :] * ny[:, None]
            blocked = self.clearance(px, py) <= 0.0
            out[:] = d[np.where(blocked.any(axis=1), blocked.argmax(axis=1), len(d) - 1)]

    def clearance(self, x, y):
        """distance to the nearest wall of the static map [m]; 0 off the map, inf without a map"""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if self.wall_dist is None:
            return np.full(x.shape, np.inf)
        c = np.floor((x - self.ox) / self.res).astype(int)
        r = np.floor((y - self.oy) / self.res).astype(int)
        ok = (r >= 0) & (r < self.wall_dist.shape[0]) & (c >= 0) & (c < self.wall_dist.shape[1])
        out = np.zeros(x.shape, dtype=float)
        out[ok] = self.wall_dist[r[ok], c[ok]]
        return out

    # ---- Frenet ----
    def nearest(self, x, y):
        """index of the nearest waypoint (x, y scalars or arrays)"""
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        return np.argmin(np.hypot(self.wps[None, :, 0] - x[:, None], self.wps[None, :, 1] - y[:, None]), axis=1)

    def frenet(self, x, y):
        """(s, d) of one point"""
        i = int(self.nearest(x, y)[0])
        wx, wy, yaw = self.wps[i, 0], self.wps[i, 1], self.wps[i, 2]
        dx, dy = x - wx, y - wy
        s = (i * self.ds + dx * np.cos(yaw) + dy * np.sin(yaw)) % self.length
        return s, -dx * np.sin(yaw) + dy * np.cos(yaw)

    def pose(self, s, d):
        """(x, y, yaw) at station(s) s with sideways offset d"""
        s = np.asarray(s, dtype=float) % self.length
        f = s / self.ds
        i = np.floor(f).astype(int) % self.n
        j = (i + 1) % self.n
        t = f - np.floor(f)
        dyaw = np.arctan2(np.sin(self.wps[j, 2] - self.wps[i, 2]), np.cos(self.wps[j, 2] - self.wps[i, 2]))
        yaw = self.wps[i, 2] + t * dyaw
        x = (1.0 - t) * self.wps[i, 0] + t * self.wps[j, 0] - d * np.sin(yaw)
        y = (1.0 - t) * self.wps[i, 1] + t * self.wps[j, 1] + d * np.cos(yaw)
        return x, y, yaw

    def wrap(self, ds):
        """station difference wrapped to -L/2 .. L/2"""
        return (np.asarray(ds, dtype=float) + 0.5 * self.length) % self.length - 0.5 * self.length

    def window(self, s0, s1):
        """waypoint indices covering stations s0 .. s1 (s1 may wrap past the finish line)"""
        i0 = int(np.floor((s0 % self.length) / self.ds))
        m = max(int(np.ceil(self.wrap(s1 - s0) / self.ds)), 1) if s1 != s0 else 1
        return (i0 + np.arange(m + 1)) % self.n


class Track:
    """one tracked car: constant-velocity Kalman filter on [x, y, vx, vy]"""
    _next_id = 0

    def __init__(self, x, y, t, vx=0.0, vy=0.0):
        self.x = np.array([x, y, vx, vy], dtype=float)
        self.P = np.diag([0.1, 0.1, 9.0, 9.0])
        self.t, self.born, self.last_seen, self.hits = t, t, t, 1
        self.beams = np.zeros(0, dtype=int)
        self.id = Track._next_id
        Track._next_id += 1
        self.s = self.d = self.vs = self.vd = 0.0   # station, offset, speed along / across the raceline
        self.c = (x, y)        # the car's center (the measured point may be its rear box)
        self.moving = False
        self.vf = self.af = 0.0   # vs smoothed over ~0.3 s [m/s], and how fast that changes [m/s^2]
        self.travel = 0.0         # [m] forward along the track since it was confirmed (net)
        self.placed = False       # confirmed, and s is that of the scan before

    def predict(self, t, accel_std):
        dt = max(t - self.t, 0.0)
        self.t = t
        if dt <= 0.0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = accel_std ** 2
        Q = q * np.array([[dt ** 4 / 4, 0, dt ** 3 / 2, 0], [0, dt ** 4 / 4, 0, dt ** 3 / 2],
                          [dt ** 3 / 2, 0, dt ** 2, 0], [0, dt ** 3 / 2, 0, dt ** 2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, meas_std):
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        S = H @ self.P @ H.T + np.eye(2) * meas_std ** 2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.last_seen = self.t
        self.hits += 1


class OpponentTracker:
    def __init__(self, frame, wall_margin=0.25, max_range=6.0, cluster_gap=0.3, min_points=3,
                 max_extent=0.9, depth=0.2, gate=0.8, accel_std=4.0, meas_std=0.08,
                 confirm_hits=5, coast_time=0.6, moving_speed=0.4, center_ahead=0.0, moving_travel=0.0):
        self.frame = frame
        self.wall_margin, self.max_range = wall_margin, max_range
        self.cluster_gap, self.min_points, self.max_extent = cluster_gap, min_points, max_extent
        self.depth, self.gate = depth, gate
        self.accel_std, self.meas_std = accel_std, meas_std
        self.confirm_hits, self.coast_time, self.moving_speed = confirm_hits, coast_time, moving_speed
        # what the laser sees of a car is its rear box (12 x 12 cm, on every car by the rules): the
        # car's center is center_ahead m in front of it, along the car's heading (0 = the cluster
        # is the car body itself)
        self.center_ahead = center_ahead
        # A moving car has to have MOVED: `moving_travel` m forward along the track since it was
        # confirmed, not only a speed estimate above moving_speed at this instant. The speed of a thing
        # that stands is noise around 0 (a piece of a wall that is not on the map 'slides' along it
        # as the ego drives by), and in the bags from the car such things were moving cars in a
        # third of their scans: followed, braked for, passed. What they do not do is get anywhere.
        # (race3_0002-0005 replayed, scans with a false moving car ahead while driving: 11-25 % by speed
        # alone, 1.4-7 % with 0.8 m; a real car is recognised 0.3-0.5 s later.)
        self.moving_travel = moving_travel
        self.tracks = []
        self.t_scan = None

    def detect(self, ranges, angles, lx, ly, yaw):
        """clusters of scan returns that are not walls of the map: [(cx, cy, beam indices)]"""
        ok = np.isfinite(ranges) & (ranges > 0.2) & (ranges < self.max_range)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            return []
        ca, sa = np.cos(yaw + angles[idx]), np.sin(yaw + angles[idx])
        wx, wy = lx + ranges[idx] * ca, ly + ranges[idx] * sa
        keep = self.frame.clearance(wx, wy) > self.wall_margin
        idx, wx, wy, ca, sa = idx[keep], wx[keep], wy[keep], ca[keep], sa[keep]
        if len(idx) == 0:
            return []
        # split where two consecutive kept returns are far apart
        cut = np.nonzero(np.hypot(np.diff(wx), np.diff(wy)) > self.cluster_gap)[0] + 1
        out = []
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(idx)]):
            if b - a < self.min_points:
                continue
            if np.hypot(wx[b - 1] - wx[a], wy[b - 1] - wy[a]) > self.max_extent:
                continue
            # the returns are the car's visible faces; its center is ~depth further along the beams
            mx, my = wx[a:b].mean(), wy[a:b].mean()
            ux, uy = ca[a:b].mean(), sa[a:b].mean()
            nrm = max(np.hypot(ux, uy), 1e-6)
            out.append((mx + self.depth * ux / nrm, my + self.depth * uy / nrm, idx[a:b]))
        return out

    def update(self, ranges, angles, lx, ly, yaw, t):
        """one scan taken at lidar position (lx, ly) and heading yaw, at time t [s]"""
        dets = self.detect(ranges, angles, lx, ly, yaw)
        dt = 0.0 if self.t_scan is None else float(np.clip(t - self.t_scan, 0.0, 0.2))
        self.t_scan = t
        for tr in self.tracks:
            tr.predict(t, self.accel_std)
            tr.beams = np.zeros(0, dtype=int)
        # greedy nearest-neighbour association, closest pairs first
        pairs = sorted((np.hypot(tr.x[0] - cx, tr.x[1] - cy), ti, di)
                       for ti, tr in enumerate(self.tracks) for di, (cx, cy, _) in enumerate(dets))
        used_t, used_d = set(), set()
        for dist, ti, di in pairs:
            if dist > self.gate or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].update(dets[di][:2], self.meas_std)
            self.tracks[ti].beams = dets[di][2]
        for di, (cx, cy, beams) in enumerate(dets):
            if di not in used_d:
                tr = Track(cx, cy, t)
                tr.beams = beams
                self.tracks.append(tr)
        self.tracks = [tr for tr in self.tracks if t - tr.last_seen < self.coast_time]
        for tr in self.tracks:
            # tr.x is what was measured (the box); tr.c the car's center, ahead of it along the
            # direction the car drives
            s_box, _ = self.frame.frenet(tr.x[0], tr.x[1])
            # (the raceline's direction at the box, not the velocity estimate: a 12 cm box gives
            # few returns and the velocity's direction is too noisy to lever 0.23 m off it)
            yaw_c = self.frame.wps[int(s_box / self.frame.ds) % self.frame.n, 2]
            tr.c = (tr.x[0] + self.center_ahead * np.cos(yaw_c), tr.x[1] + self.center_ahead * np.sin(yaw_c))
            s_old = tr.s
            tr.s, tr.d = self.frame.frenet(tr.c[0], tr.c[1])
            # (counted from when the track is confirmed: in its first scans the filter is still
            # settling and its position jumps by more than a standing thing ever moves)
            if tr.placed:
                tr.travel += float(self.frame.wrap(tr.s - s_old))
            tr.placed = tr.hits >= self.confirm_hits
            yaw_s = self.frame.wps[int(tr.s / self.frame.ds) % self.frame.n, 2]
            tr.vs = float(tr.x[2] * np.cos(yaw_s) + tr.x[3] * np.sin(yaw_s))
            tr.vd = float(-tr.x[2] * np.sin(yaw_s) + tr.x[3] * np.cos(yaw_s))
            # is it accelerating? (the tactician's question at a standing start, see its `pace`)
            v_old = tr.vf
            tr.vf += dt / (0.3 + dt) * (tr.vs - tr.vf)
            if dt > 0.0:
                tr.af += dt / (0.3 + dt) * ((tr.vf - v_old) / dt - tr.af)
            # hysteresis, so a car at about the threshold does not flip between car and obstacle
            tr.moving = tr.vs > (0.6 if tr.moving else 1.0) * self.moving_speed \
                and (tr.moving or tr.travel >= self.moving_travel)
        return self.confirmed()

    def confirmed(self):
        return [tr for tr in self.tracks if tr.hits >= self.confirm_hits]

    @staticmethod
    def mask_scan(ranges, angles, lx, ly, yaw, tracks, radius=0.5, shift=(0.0, 0.0),
                  wall=None, cast_wall=None):
        """the scan without the returns of the given tracks: beams that end within `radius` of a
        track get the range of the wall behind the car, so the static obstacle code does not see
        moving cars. Geometric, not by beam index: the scan given here may be newer than the one
        the tracks were last updated with.
        The wall behind the car: where the beam meets a wall of the static map (`wall`, f(x, y) ->
        distance to the nearest wall), or without a map the range of the neighbouring beams.
        (With the neighbours' ranges, at a corner where the walls on the two sides of the car
        are at very different distances, the static obstacle code saw something on the path
        behind the car that is not on the map: Levine with the car's delays, 5 switchbacks in 20
        braked from 2.5 to 1.9 m/s at the apex, each with a "narrow gap" 2.6-3.4 m ahead in the
        steps before. With the map's wall: no such step and no such braking in 40. What exactly
        the neighbours' ranges put there was not looked at.)"""
        if not tracks:
            return ranges
        ok = np.isfinite(ranges)
        r = np.where(ok, ranges, 0.0)
        wx, wy = lx + r * np.cos(yaw + angles), ly + r * np.sin(yaw + angles)
        mask = np.zeros(len(ranges), dtype=bool)
        for tr in tracks:
            mask |= ok & (np.hypot(wx - tr.x[0] - shift[0], wy - tr.x[1] - shift[1]) < radius)
        good = ~mask & ok
        if not mask.any() or good.sum() < 2:
            return ranges
        out = np.array(ranges, dtype=float)
        k = np.arange(len(out))
        out[mask] = np.interp(k[mask], k[good], out[good])
        if wall is not None:
            t = np.arange(0.2, 12.0, 0.05)
            a = yaw + np.asarray(angles)[mask]
            returns = np.asarray(ranges, dtype=float)[mask]
            if cast_wall is None:
                hit = wall(lx + t[None, :] * np.cos(a)[:, None], ly + t[None, :] * np.sin(a)[:, None]) <= 0.03
                # (not nearer than the car itself: a beam that grazes a wall on its way to the car)
                hit &= t[None, :] >= returns[:, None]
                cast = np.where(hit.any(axis=1), t[np.argmax(hit, axis=1)], np.inf)
            else:
                cast = cast_wall(lx, ly, a, returns, t)
            out[mask] = np.where(np.isfinite(cast), cast, out[mask])
        return out


def predict_opponents(frame, tracks, times, k_max, far=1e6, hold=None, margin=0.65, margins=None):
    """(k_max, len(times), 4) [x, y, yaw, soft margin] of the moving cars at `times` [s from
    now]: each keeps its speed along the raceline and its sideways offset. Unused rows are far
    away (no cost).
    hold: {id(track): sideways shift}: these cars are predicted to stay on their offset (no
    sideways speed), moved by the shift -- cars the ego has the right of way against.
    margin: [m] distance at which the soft cost of a car starts; margins: {id(track): margin}
    for single cars (smaller for the car being passed: next to it is where the ego wants to be)."""
    out = np.full((k_max, len(times), 4), far, dtype=np.float32)
    out[:, :, 2] = 0.0
    out[:, :, 3] = margin
    times = np.asarray(times, dtype=float)
    for k, tr in enumerate(tracks[:k_max]):
        # it keeps moving sideways for a moment (a defender crossing the track), not for the whole second
        if hold and id(tr) in hold:
            x, y, yaw = frame.pose(tr.s + tr.vs * times, tr.d + hold[id(tr)])
        else:
            x, y, yaw = frame.pose(tr.s + tr.vs * times, tr.d + tr.vd * np.minimum(times, 0.5))
        out[k, :, 0], out[k, :, 1], out[k, :, 2] = x, y, yaw
        if margins and id(tr) in margins:
            out[k, :, 3] = margins[id(tr)]
    return out
