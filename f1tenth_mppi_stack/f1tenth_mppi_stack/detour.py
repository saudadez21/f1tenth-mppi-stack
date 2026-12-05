"""Plan lateral offsets and use the local clearance field to shape the reference."""

import numpy as np

from .vehicle_model import yaw_rate


def plan_lateral_offsets(path, obs, cfg, need, scan_view=None, start_offset=0.0,
                         max_offset=1.0, step=0.05, w_smooth=2.0, lead=0, hold_blind=False):
    """
    Added: bend the reference around obstacles. For the next few meters of the waypoint path
    (path: (M, 4) [x, y, yaw, v], ~0.1 m apart) pick a sideways offset at every point by dynamic
    programming over a grid of offsets, so that every point keeps >= need clearance in the scan
    grid and the offset changes by at most one grid step (step) per point (a smooth curve the car
    can follow). One offset for the whole horizon cannot pass a slalom; a per-point one can.
      cost = sum |offset| + w_smooth * |change| ; blocked cells cost 1e3 (soft, so DP always ends)
    A shifted point must also be in front of the scan return in its direction (not behind a wall),
    unless no offset at that point is visible at all (e.g. around a corner): then the grid decides.
    Minimizing sum |offset| keeps the path on the waypoints as long as possible, so a detour starts
    at the last moment (~0.6 m before the obstacle at one step per point) -- later than the car can
    react (~0.35 s of pose + compute + steering delay). Added for that:
      lead: a point counts as blocked if its offset is blocked within the next `lead` points, so the
            detour is complete that many points before the obstacle
      hold_blind: points where every offset is blocked (typically the unseen space behind an
            obstacle) cost nothing, so the DP keeps the detour it is on there; without it they all
            cost 1e3 and |offset| pulls the path back to 0, i.e. no detour until the car sees around
    lead=0, hold_blind=False is the original planner.
    :return: offsets (M,)
    """
    offs = np.arange(-max_offset, max_offset + 1e-9, step)                   # (K,)
    node = _offset_costs(path, obs, cfg, need, offs, scan_view, lead, hold_blind)
    M, K = node.shape
    k0 = int(np.argmin(np.abs(offs - start_offset)))
    INF = 1e12
    J = np.full(K, INF); J[k0] = node[0, k0]
    back = np.zeros((M, K), dtype=int)
    # max one step per point: offset k comes from k+1, k or k-1 (rows dk = -1, 0, 1 below).
    # One (3, K) array per point instead of a np.roll per move (np.roll was ~70% of the time)
    k_idx = np.arange(K)
    move = (w_smooth * step * np.array([1.0, 0.0, 1.0]))[:, None]          # (3, 1)
    Jp = np.full(K + 2, INF)                                                 # J padded by INF
    for m in range(1, M):
        Jp[1:-1] = J
        cand = np.stack((Jp[2:], Jp[1:-1], Jp[:-2])) + move                 # (3, K)
        d = np.argmin(cand, axis=0)                                          # first min wins
        J = cand[d, k_idx] + node[m]
        back[m] = k_idx - (d - 1)                                            # k - dk
    k = int(np.argmin(J))
    out = np.empty(M)
    for m in range(M - 1, -1, -1):
        out[m] = offs[k]
        k = back[m, k]
    return out


def _offset_costs(path, obs, cfg, need, offs, scan_view=None, lead=0, hold_blind=False):
    """
    Added: cost of every (path point, sideways offset) for the detour planners, shape (M, K):
    |offset| + 1e3 where the offset is blocked (see plan_lateral_offsets for scan_view / lead / hold_blind)
    """
    dist = np.asarray(obs[0]); ox, oy = float(obs[1]), float(obs[2])
    n = dist.shape[0]
    nx, ny = -np.sin(path[:, 2]), np.cos(path[:, 2])                         # left normals
    px = path[:, 0:1] + offs[None, :] * nx[:, None]                          # (M, K)
    py = path[:, 1:2] + offs[None, :] * ny[:, None]
    c = np.floor((px - ox) / cfg.OBS_RES).astype(int)
    r = np.floor((py - oy) / cfg.OBS_RES).astype(int)
    inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    clr = np.full(px.shape, np.inf)
    clr[inside] = dist[r[inside], c[inside]]
    free = clr >= need
    if scan_view is not None:
        ranges, angles, lx, ly, yaw = scan_view
        d = np.hypot(px - lx, py - ly)
        b = np.arctan2(py - ly, px - lx) - yaw
        b = np.arctan2(np.sin(b), np.cos(b))
        in_fov = (b >= angles[0]) & (b <= angles[-1])
        idx = np.clip(np.round((b - angles[0]) / (angles[1] - angles[0])).astype(int), 0, len(angles) - 1)
        rr = ranges[idx]
        seen = ~in_fov | ~np.isfinite(rr) | (d < rr - 0.1)
        any_seen = seen.any(axis=1, keepdims=True)
        free &= seen | ~any_seen
    M, K = free.shape
    blocked = ~free
    blind = blocked.all(axis=1) if hold_blind else np.zeros(M, dtype=bool)  # (M,)
    if lead > 0:
        # spread real obstacles (not the blind points) `lead` points back AND forward: MPPI tracks
        # points up to a horizon ahead, so a path that turns back right after the obstacle gets its
        # corner cut into the obstacle (seen in the closed-loop sim)
        src = blocked & ~blind[:, None]
        spread = src.copy()
        for s in range(1, min(lead, M - 1) + 1):
            spread[:-s] |= src[s:]
            spread[s:] |= src[:-s]
        blocked = blocked | spread
    node = np.abs(offs)[None, :] + np.where(blocked, 1e3, 0.0)               # (M, K)
    node[blind] = 0.0
    return node


def plan_lateral_offsets_curv(path, obs, cfg, need, start_offset=0.0, start_slope=0.0,
                              kmax_left=1.0, kmax_right=1.0, max_offset=1.0, station=0.5, step=0.1,
                              max_slope=0.5, w_smooth=2.0, lead=0, hold_blind=False, prev=None, w_prev=0.0,
                              ay=0.0, v=0.0, info=None, v_gentle=0.0, native_dp=None, native_grid=None):
    """
    Added: plan_lateral_offsets with the car's turning limit. bags wobble_1103_1647 (99 s / 163 s): an
    obstacle on the apex of a hairpin the waypoints already drive at ~R 1.07 m (the car's limit ~1.05 m).
    The point-by-point DP picked the inside gap but has no idea of curvature, so the bent path asked for
    a much tighter turn than the car can do, and MPPI hesitated between straight and full left until it
    was too late. Here the offsets are chosen on stations `station` m apart, and every three stations
    in a row form a curve whose curvature must stay within [-kmax_right, kmax_left] (left > 0). The
    first curve starts at the car: its offset (start_offset) and heading (start_slope = tan(yaw - path
    yaw)), so an inside line that should have been started earlier is seen as undrivable.
      cost = sum |offset| + w_smooth * |change| (+ w_prev * |offset - prev|) per path point,
             + 1e3 for every blocked point or too sharp curve (soft, so the DP always ends)
    prev: the last plan on the current path points (nan where none): w_prev > 0 keeps the side chosen
    in the last control steps instead of flipping between two detours from one scan to the next.
    ay, v (added): the tyres' limit. A curve may not be sharper than ay / v^2 either (v = the car's speed
    now): at 6 m/s and 3.7 m/s^2 that is R 9.7 m, where the steering limit alone allows 0.76 m. Without it
    the plan around a car parked on a straight is a swerve the car cannot drive, the plan counts as free
    and nothing brakes (simulator with the car's grip, 5.5-5.8 m/s: rear-end hits in 3 of 4 runs).
    info (added): a dict that gets 'd' [m along the path] and 'v_lim' [m/s] per station: sqrt(ay / the
    plan's curvature there) where the plan is sharper than the waypoints are, inf elsewhere. The speed
    the plan can be driven at; the node brakes for it.
    v_gentle (added, 0 = off): the speed the car should have here (the waypoints'). The limit ay / v^2
    is taken at the speed the car has NOW: the slower the car, the sharper the curves the plan may use,
    it uses them (|offset| is cheapest back on the line at once), and the speed the plan can be driven
    at comes out as the speed the car has: the car that braked for an obstacle stays that slow until
    nothing is on the path any more (bags run_1202_130956 / 131913: the reference at 1.8 m/s for
    0.6-1.5 m after the obstacle; this function alone, car 0.6 m off the line with something else on
    the line 4.5 m ahead: speed 2.5 / 3.0 / 4.0 m/s for a car at 2 / 3 / 4 m/s). With v_gentle a curve
    sharper than ay / v_gentle^2 costs GENTLE_COST (x 1 + the relative excess): used where nothing
    gentler passes, as before, but not to come back onto the line early. Same case: 5 m/s, back on the
    line over 3-4 m instead of 1.5-2 m. A weight on |offset| does not do this: x 0.2 gives the same
    plans, x 0.02 plans that never come back.
    :return: offsets (M,), True if no point is blocked and every curve is drivable
    """
    M = len(path)
    ds = float(np.mean(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))) if M > 1 else 0.1
    fstep = 0.05
    offs_f = np.arange(-max_offset, max_offset + 1e-9, fstep)               # fine grid of the costs
    if native_grid is None:
        node = _offset_costs(path, obs, cfg, need, offs_f, None, lead, hold_blind)
    else:
        node = native_grid.offset_costs(path, obs, cfg.OBS_RES, need, offs_f, lead, hold_blind)
    if prev is not None and w_prev > 0.0:
        has = np.isfinite(prev)
        node[has] += w_prev * np.abs(offs_f[None, :] - prev[has, None])
    if ay > 0.0 and not np.any(node[:, int(np.argmin(np.abs(offs_f)))] >= 1e3):
        # Nothing stands on the path itself: no detour, so nothing for the tyres' limit to judge. (Applied
        # to every plan, it could not bring a car that is 0.2 m off the line in an S-bend back onto it
        # "within the limit", planned on outwards instead, and the car followed: up to 0.73 m off the
        # raceline on an empty track, 1 s a lap.)
        ay = 0.0
    if ay > 0.0:
        k_grip = ay / max(v, 1.0) ** 2
        kmax_left, kmax_right = min(kmax_left, k_grip), min(kmax_right, k_grip)
        # one offset step between three stations in a row is a curvature of step / station^2: the
        # stations must be far enough apart for the gentlest curve to be one the limit allows
        station = max(station, float(np.sqrt(step / k_grip)))
    k_gentle = 0.0
    if ay > 0.0 and v_gentle > max(v, 1.0):
        k_gentle = ay / v_gentle ** 2
        station = max(station, float(np.sqrt(step / k_gentle)))   # the gentle curve must be on the grid too
    L = max(1, int(round(station / ds)))
    sta = np.arange(0, M, L)
    if len(sta) < 3:
        return np.full(M, float(np.clip(start_offset, -max_offset, max_offset))), True
    offs = np.arange(-max_offset, max_offset + 1e-9, step)                   # (K,) station offsets
    K = len(offs)
    nx, ny = -np.sin(path[:, 2]), np.cos(path[:, 2])
    SX = path[sta, 0:1] + offs[None, :] * nx[sta, None]                       # (S, K) station points
    SY = path[sta, 1:2] + offs[None, :] * ny[sta, None]
    INF = 1e12

    def edge(j):
        """(K, K) cost of going from offset k at station j to k' at station j+1"""
        m0, m1 = sta[j], sta[j + 1]
        do = offs[None, :] - offs[:, None]
        c = w_smooth * np.abs(do) + np.where(np.abs(do) > max_slope * (m1 - m0) * ds + 1e-9, INF, 0.0)
        for m in range(m0 + 1, m1 + 1):
            o = offs[:, None] + do * (m - m0) / (m1 - m0)
            kf = np.clip(np.round((o + max_offset) / fstep).astype(int), 0, len(offs_f) - 1)
            c = c + node[m, kf]
        return c

    def kappa(ax, ay, bx, by, cx, cy):
        """signed curvature of the circle through a, b, c (left > 0)"""
        cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        den = np.hypot(bx - ax, by - ay) * np.hypot(cx - bx, cy - by) * np.hypot(cx - ax, cy - ay) + 1e-9
        return 2.0 * cross / den

    # the waypoints themselves are driven every lap: a station may always be as sharp as the waypoints
    # there (their hairpin is ~R 1.07 m, right at the car's limit, and the 3-point estimate scatters)
    i_mid = int(np.argmin(np.abs(offs)))
    k_base = np.zeros(len(sta))
    k_base[1:-1] = kappa(SX[:-2, i_mid], SY[:-2, i_mid], SX[1:-1, i_mid], SY[1:-1, i_mid], SX[2:, i_mid], SY[2:, i_mid])
    k_base[0] = k_base[1]
    lim_l = np.maximum(kmax_left, 1.05 * k_base)
    lim_r = np.maximum(kmax_right, -1.05 * k_base)
    GENTLE_COST = 20.0    # (v_gentle) per station; |offset| held 0.3 m for 2 m longer costs 6
    gen_l = np.maximum(min(kmax_left, k_gentle), 1.05 * k_base)
    gen_r = np.maximum(min(kmax_right, k_gentle), -1.05 * k_base)

    def curv_cost(j, ax, ay, bx, by, cx, cy):
        """1e3 (+ the relative excess) where the curve at station j is sharper than the car can turn;
        v_gentle: GENTLE_COST (+ the excess) where it is sharper than the car turns at that speed"""
        kap = kappa(ax, ay, bx, by, cx, cy)
        over = np.maximum(kap - lim_l[j], 0.0) / lim_l[j] + np.maximum(-kap - lim_r[j], 0.0) / lim_r[j]
        if k_gentle <= 0.0:
            return np.where(over > 0.0, 1e3 * (1.0 + over), 0.0)
        soft = np.maximum(kap - gen_l[j], 0.0) / gen_l[j] + np.maximum(-kap - gen_r[j], 0.0) / gen_r[j]
        return np.where(over > 0.0, 1e3 * (1.0 + over), np.where(soft > 0.0, GENTLE_COST * (1.0 + soft), 0.0))

    # station 0 is the car; the point one station behind it continues the car's heading
    k0 = int(np.argmin(np.abs(offs - start_offset)))
    tx, ty = np.cos(path[0, 2]), np.sin(path[0, 2])
    o_back = offs[k0] - start_slope * L * ds
    bx0 = path[0, 0] - L * ds * tx + o_back * nx[0]
    by0 = path[0, 1] - L * ds * ty + o_back * ny[0]
    if native_dp is not None:
        best, ks = native_dp(sta, offs, node, SX, SY, lim_l, lim_r, gen_l, gen_r,
                             k_gentle > 0.0, k0, bx0, by0, ds, fstep,
                             max_offset, max_slope, w_smooth)
    else:
        J = np.full((K, K), INF)                                                   # J[k_prev, k_cur]
        J[k0, :] = edge(0)[k0] + curv_cost(0, bx0, by0, SX[0, k0], SY[0, k0], SX[1], SY[1])
        backs = []
        for j in range(1, len(sta) - 1):
            cc = curv_cost(j, SX[j - 1][:, None, None], SY[j - 1][:, None, None], SX[j][None, :, None],
                           SY[j][None, :, None], SX[j + 1][None, None, :], SY[j + 1][None, None, :])
            tot = J[:, :, None] + cc                                               # (kp, k, kn)
            bp = np.argmin(tot, axis=0)                                            # (k, kn)
            J = np.take_along_axis(tot, bp[None], axis=0)[0] + edge(j)
            backs.append(bp)
        kp, kc = np.unravel_index(int(np.argmin(J)), J.shape)
        best = float(J[kp, kc])
        ks = [kc, kp]
        for bp in reversed(backs):
            ks.append(int(bp[ks[-1], ks[-2]]))
        ks = ks[::-1]                                                              # one per station
    out = np.interp(np.arange(M), sta[:len(ks)], offs[ks])
    n = len(ks)
    px, py = SX[np.arange(n), ks], SY[np.arange(n), ks]
    kap = np.zeros(n)
    kap[1:-1] = kappa(px[:-2], py[:-2], px[1:-1], py[1:-1], px[2:], py[2:])
    kap[0] = kappa(bx0, by0, px[0], py[0], px[1], py[1])
    if info is not None and ay > 0.0:
        sharper = np.abs(kap) > 1.05 * np.abs(k_base[:n]) + 0.02
        info['d'] = sta[:n] * ds
        info['v_lim'] = np.where(sharper, np.sqrt(ay / np.maximum(np.abs(kap), 1e-6)), np.inf)
    if k_gentle > 0.0:
        # "free and drivable" as without v_gentle: the plan's cost without what the gentle limit added
        jj = np.arange(n - 1)
        hard = (np.maximum(kap[jj] - lim_l[jj], 0.0) + np.maximum(-kap[jj] - lim_r[jj], 0.0)) > 0.0
        soft = np.maximum(kap[jj] - gen_l[jj], 0.0) / gen_l[jj] + np.maximum(-kap[jj] - gen_r[jj], 0.0) / gen_r[jj]
        best -= float(np.sum(np.where(~hard & (soft > 0.0), GENTLE_COST * (1.0 + soft), 0.0)))
    return out, best < 1e3


def detour_offsets(wps, px, py, yaw, v, obs, scan, lidar_offset, cfg, opts, prev_bend=None):
    """
    Added: the node's bend_ref without the node (the closed-loop test calls this too). Plans sideways
    offsets along the next opts['lookahead'] m of the waypoints wps, starting at the car's own offset.
    :param scan: (ranges, angles) of the newest scan, for the "in front of the return" check
    :param prev_bend: (first path index, offsets) of the last plan, for opts['consistency']
    :return: path (M, 4), offsets (M,), index of path[0] in wps, True if the plan is free and drivable
    """
    N = len(wps)
    i0 = int(np.argmin(np.hypot(wps[:, 0] - px, wps[:, 1] - py)))
    ds = float(np.mean(np.hypot(np.diff(wps[:50, 0]), np.diff(wps[:50, 1]))))
    M = max(int(opts['lookahead'] / ds), 5)
    path = wps[(i0 + np.arange(M)) % N]
    # the car's own sideways offset from the path, so the bent path starts at the car
    nx, ny = -np.sin(path[0, 2]), np.cos(path[0, 2])
    start = (px - path[0, 0]) * nx + (py - path[0, 1]) * ny
    need = cfg.OBS_RADIUS + opts['extra']
    # finish the detour this far before the obstacle: the distance driven during the delay
    lead = int(round((max(v, 0.0) * opts['lead_time'] + opts['lead_dist']) / ds))
    if not opts.get('curvature', False):
        lx = px + lidar_offset * np.cos(yaw)
        ly = py + lidar_offset * np.sin(yaw)
        # with the map prior the grid already knows what is behind the walls: no visibility check
        view = None if opts.get('map_prior', False) else (scan[0], scan[1], lx, ly, yaw)
        o_path = plan_lateral_offsets(path, obs, cfg, need=need, scan_view=view, start_offset=start,
                                      lead=lead, hold_blind=opts['hold_blind'])
        return path, o_path, i0, True
    prev = None
    if prev_bend is not None and opts.get('consistency', 0.0) > 0.0:
        i_prev, o_prev = prev_bend
        shift = (i0 - i_prev) % N
        prev = np.full(M, np.nan)
        if shift < len(o_prev):
            k = min(M, len(o_prev) - shift)
            prev[:k] = o_prev[shift:shift + k]
    dyaw = np.arctan2(np.sin(yaw - path[0, 2]), np.cos(yaw - path[0, 2]))
    scale = opts.get('curv_scale', 1.0)
    # added (understeer): the tightest turn at the car's speed, as in dynamics()
    v_k = max(float(v), 0.5)
    o_path, ok = plan_lateral_offsets_curv(
        path, obs, cfg, need, start_offset=start, start_slope=float(np.tan(np.clip(dyaw, -1.2, 1.2))),
        kmax_left=scale * float(yaw_rate(v_k, cfg.MAX_STEER, cfg, np)) / v_k,
        kmax_right=scale * -float(yaw_rate(v_k, cfg.MIN_STEER, cfg, np)) / v_k,
        station=opts.get('station', 0.5), lead=lead, hold_blind=opts['hold_blind'], prev=prev,
        w_prev=opts.get('consistency', 0.0), ay=opts.get('ay', 0.0), v=v, info=opts.get('info'),
        # added (bend_gentle): the waypoints' speed where the car is (the fastest of the next 2 m)
        v_gentle=float(np.max(path[:max(int(2.0 / ds), 1), 3])) if opts.get('gentle', False) else 0.0,
        native_dp=opts.get('native_dp'), native_grid=opts.get('native_grid'))
    return path, o_path, i0, ok


def bend_reference(ref, path, o_path):
    """Added: move each reference point sideways by the offset at its distance along path"""
    ds = float(np.mean(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))))
    # distance of every reference point along the path, measured from path[0]
    tx, ty = np.cos(path[0, 2]), np.sin(path[0, 2])
    s0 = (ref[0, 0] - path[0, 0]) * tx + (ref[0, 1] - path[0, 1]) * ty
    s_ref = s0 + np.r_[0.0, np.cumsum(np.hypot(np.diff(ref[:, 0]), np.diff(ref[:, 1])))]
    o_ref = np.interp(s_ref, np.arange(len(path)) * ds, o_path)
    out = np.array(ref, dtype=float)
    out[:, 0] += o_ref * -np.sin(ref[:, 2])
    out[:, 1] += o_ref * np.cos(ref[:, 2])
    return out


def narrow_gap_ahead(path, o_path, obs, cfg, clearance, start=0.3, max_offset=1.0, step=0.1, blind=0.1,
                     map_clear=None, native_grid=None):
    """
    Added: distance [m] along path to the first point of the planned (bent) path whose clearance in
    the grid is below `clearance`, or None. Only the part of the path the grid can judge counts: the
    scan stops at the first point where no sideways offset has even `blind` m of clearance (the unseen
    space around a corner is all blocked in the grid -- not a narrow gap). Points closer than `start`
    are where the car already is. wobble_1103_2012: a 0.6 m gap between the inside wall and an
    obstacle at a corner entry, reached at 2.7-2.8 m/s; the front slowdown only acted 0.4 s before
    :param map_clear: (added) f(x, y) -> distance to the walls of the static map. With it a point
        is narrow only if something that is NOT on the map makes it so (the grid's clearance is
        0.15 m below the map's): the raceline itself runs 0.42-0.5 m from the walls at every
        corner, and the car braked for its own track as for a gap between obstacles (0.2 s a lap)
    :return: distance or None, the path's clearance (M,)
    """
    dist, ox, oy = np.asarray(obs[0]), float(obs[1]), float(obs[2])
    n = dist.shape[0]
    M = len(path)
    ds = float(np.mean(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))) if M > 1 else 0.1
    nx, ny = -np.sin(path[:, 2]), np.cos(path[:, 2])

    def lookup(px, py):
        c = np.floor((px - ox) / cfg.OBS_RES).astype(int)
        r = np.floor((py - oy) / cfg.OBS_RES).astype(int)
        inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        out = np.full(px.shape, np.nan)
        out[inside] = dist[r[inside], c[inside]]
        return out

    offs = np.arange(-max_offset, max_offset + 1e-9, step)
    if native_grid is None:
        clr = lookup(path[:, 0] + o_path * nx, path[:, 1] + o_path * ny)
        best = np.nanmax(lookup(path[:, 0:1] + offs[None, :] * nx[:, None],
                                path[:, 1:2] + offs[None, :] * ny[:, None]),
                         axis=1, initial=-1.0)
    else:
        clr, best = native_grid.narrow_clearance(path, o_path, offs, obs, cfg.OBS_RES, nx, ny)
    judged = (best >= blind) & np.isfinite(clr)
    stop = int(np.argmin(judged)) if not judged.all() else M     # first point the grid cannot judge
    s = np.arange(M) * ds
    narrow = clr < clearance
    if map_clear is not None:
        narrow &= clr < map_clear(path[:, 0] + o_path * nx, path[:, 1] + o_path * ny) - 0.15
    hit = np.where((s[:stop] >= start) & narrow[:stop])[0]
    return (float(s[hit[0]]) if len(hit) else None), clr
