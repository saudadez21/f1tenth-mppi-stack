"""Load and resample the original H2H racelines and their speed profiles."""

import re

import numpy as np


# Waypoints are read from waypoints/<waypoint_file> (default: <track>.csv, the same
# naming as the MPC lab, so its levine.csv / spielberg.csv can be copied over as is).
# Columns are detected from the header comment, otherwise:
#   >= 4 columns  -> x, y, yaw, v   (MPC-lab format; yaw is recomputed from x, y)
#   2-3 columns   -> x, y           (speed profile built from curvature)
#   f1tenth centerline "# x_m, y_m, w_tr_right_m, w_tr_left_m"             -> x, y (curvature speed)
#   f1tenth raceline   "# s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax"  -> x_m, y_m, vx_mps
# If <track>.csv is missing, the simulator centerline below is used as a fallback.
WAYPOINTS = {
    'levine': dict(fallback='levine_centerline.csv',
                   ccw=True,   # graded run: counter-clockwise
                   v_min=1.5, v_max=4.0, a_lat=3.0, a_lon=3.0),
    'spielberg': dict(fallback='Spielberg_centerline.csv',
                      ccw=None,  # graded run: direction of the centerline
                      v_min=2.0, v_max=6.0, a_lat=4.0, a_lon=3.0),
}
WAYPOINT_SPACING = 0.1  # [m] reference.calc_interpolated_ref_trajectory assumes uniform spacing


def _read_csv(path):
    """numeric rows of a csv (',' ';' or whitespace separated) and its last '#' header line"""
    rows, header = [], ''
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('#'):
                # keep the column-name line (e.g. "x_m, y_m, ..."), not a later free-text comment
                if not re.search(r'\bx_m\b', header):
                    header = line.lstrip('#').strip()
                continue
            if not line:
                continue
            try:
                rows.append([float(s) for s in re.split(r'[,;\s]+', line) if s])
            except ValueError:
                continue  # header line
    n = min(len(r) for r in rows)
    return np.array([r[:n] for r in rows]), header


def detect_columns(path):
    """(x_col, y_col, v_col) of a waypoint csv; v_col None -> speed from curvature"""
    data, header = _read_csv(path)
    names = [h.strip().lower() for h in re.split(r'[,;]', header)]
    if 'x_m' in names and 'y_m' in names:  # f1tenth track files
        v_col = names.index('vx_mps') if 'vx_mps' in names else None
        return names.index('x_m'), names.index('y_m'), v_col
    return 0, 1, (3 if data.shape[1] >= 4 else None)


def load_waypoints(path, x_col=0, y_col=1, v_col=None, ccw=None,
                   v_min=1.5, v_max=6.0, a_lat=3.0, a_lon=3.0, ds=WAYPOINT_SPACING, **_):
    """
    Load a closed track, resample it uniformly, fix its direction and give it yaw and speed.
    :return: (N, 4) array of [x, y, yaw, v]
    """
    data, _ = _read_csv(path)
    xy = data[:, [x_col, y_col]]
    v = data[:, v_col] if v_col is not None else None

    # drop duplicated points (nearest_point divides by segment length)
    keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6]
    xy = xy[keep]
    v = v[keep] if v is not None else None
    if np.linalg.norm(xy[0] - xy[-1]) < 1e-3:  # closing point
        xy = xy[:-1]
        v = v[:-1] if v is not None else None

    # resample uniformly along the closed loop
    xy_c = np.vstack([xy, xy[:1]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy_c, axis=0), axis=1))]
    n = int(s[-1] / ds)
    s_new = np.linspace(0.0, s[-1], n, endpoint=False)
    x = np.interp(s_new, s, xy_c[:, 0])
    y = np.interp(s_new, s, xy_c[:, 1])
    if v is not None:
        v = np.interp(s_new, s, np.r_[v, v[:1]])
    ds_real = s[-1] / n

    # driving direction (shoelace: positive area = counter-clockwise)
    if ccw is not None:
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        if (area > 0) != ccw:
            x, y = x[::-1].copy(), y[::-1].copy()
            v = v[::-1].copy() if v is not None else None

    # heading from central differences
    yaw = np.arctan2(np.roll(y, -1) - np.roll(y, 1), np.roll(x, -1) - np.roll(x, 1))

    if v is None:
        # speed profile from curvature: v = sqrt(a_lat / |kappa|), then accel / decel limits
        dyaw = np.arctan2(np.sin(np.roll(yaw, -1) - yaw), np.cos(np.roll(yaw, -1) - yaw))
        kappa = dyaw / ds_real
        win = max(1, int(1.0 / ds_real))  # ~1 m circular moving average
        kappa = np.convolve(np.r_[kappa[-win:], kappa, kappa[:win]],
                            np.ones(2 * win + 1) / (2 * win + 1), mode='same')[win:-win]
        v = np.sqrt(a_lat / np.maximum(np.abs(kappa), 1e-3))
        v = np.clip(v, v_min, v_max)
        N = len(v)
        for _ in range(2):  # twice around the loop so the limits wrap
            for i in range(1, 2 * N):  # forward: acceleration limit
                j, k = i % N, (i - 1) % N
                v[j] = min(v[j], np.sqrt(v[k] ** 2 + 2 * a_lon * ds_real))
            for i in range(2 * N - 2, -1, -1):  # backward: braking limit
                j, k = i % N, (i + 1) % N
                v[j] = min(v[j], np.sqrt(v[k] ** 2 + 2 * a_lon * ds_real))
        v = np.clip(v, v_min, v_max)
    return np.column_stack([x, y, yaw, v])
