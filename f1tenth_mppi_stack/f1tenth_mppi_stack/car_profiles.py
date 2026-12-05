"""Presets and launch arguments for the H2H real-car controller."""

import json
import os
import time


CAR_PARAMETERS = {
    'track': 'levine',
    'use_sim': False,
    'odom_topic': '/pf/pose/odom',
    'speed_topic': '/odom',
    'drive_topic': '/drive',

    # raceline2_fast_lateapex.csv (late apex in the long hairpin) is NOT used yet: its apex comes within
    # ~0.14 m of a west wall the lidar sees but the map does not have. v_mps column is ignored
    'waypoint_file': 'raceline2_fast.csv',  # x, y only -> speed from curvature
    'waypoint_direction': 'keep',           # drive the csv in its recorded direction
    # speed profile from curvature, in what the car gets (speed_scale 1, keep it: the real-car default is
    # 0.5): v = clip(sqrt(a_lat / |kappa|), v_min, v_max), accel / brake <= a_lon. Same profile as the
    # old speed_scale 0.75 with the table's a_lat 3.0, v_min 1.5 and a_lon 4.5 (x 0.75 or 0.75^2)
    'speed_scale': 1.0,
    'a_lat': 1.6875,   # [m/s^2] corner speed (was 3.0 x 0.75^2)
    'v_min': 1.125,    # [m/s] floor (was 1.5 x 0.75); not reached on raceline2_fast (corners ~1.35)
    # [m/s] straights / gentle curves; wobble_1103_1910: 3 m/s (4.0 x 0.75) limited the straights
    'v_max': 5.0,
    # [m/s^2] accel / brake; wobble_1103_1929: the car did up to +2.0 m/s^2 on the exit straight and
    # ~1.7 (3.0 x 0.75^2) kept the profile peak at ~3.9 m/s on that ~5 m straight
    'a_lon': 2.53125,  # (was 4.5 x 0.75^2)
    # bag 2: contacts at 1.7-1.8 m/s. wobble_1102_1337 ran clean at 1.5 (commands hit the cap,
    # p95 lateral accel 1.8 m/s^2). MPPI speed cap: must be >= v_max, or the reference is clipped to it
    'max_speed': 5.0,
    # the VESC servo range 0.15..0.85 (vesc.yaml, gain -1.2135, offset 0.52) only allows -0.272 (right)
    # .. +0.305 (left) rad; MPPI planned with +-0.419 and ran wide into the outer wall (wobble_1102_1542:
    # commands -0.35..-0.42 gave -0.275 measured, 23% of steps asked for more than the servo has)
    # vesc offset 0.54: the servo range allows -0.255 (right) .. +0.321 (left) rad
    'max_steer': 0.25,
    # wobble_1103_1556: both hairpins are LEFT turns and the car ran ~0.5-0.7 m wide out of them
    # into the obstacles behind the exit (stops at 75 s, 103 s, 203 s). With +-0.25 the MPPI mean
    # (an average of clipped samples) only reached +0.21..0.23 -> R ~1.3-1.5 m. The left side has
    # servo room up to 0.321, so use it there; the right side stays at the servo limit
    'max_steer_left': 0.32,
    'max_steer_right': 0.25,
    # speed command = v + a * lead when MPPI accelerates. 0.05 asked for
    # <= 0.09 m/s over the current speed (p95) -> only ~0.7 m/s^2 (p95) in wobble_1102_1350 / 1431
    'accel_lead_time': 0.2,
    # the same when braking (was DT = 0.05): wobble_1103_1910 planned -1.16 m/s^2 (median) but got -0.23,
    # slow corners ran 1.86 m/s instead of 1.45
    'brake_lead_time': 0.2,

    # compute: the log line shows "control step", "grid" and "bend" times.
    # control step must stay well below 50 ms; if not, lower num_samples to 256
    'num_samples': 512,
    'cold_iters': 3,                    # 10 cold-start iterations froze the car for ~1 s
    # bag wobble_1102_1322: pose age ~55 ms + steering -> IMU response ~140 ms. -1 (auto) only
    # covered the ~50 ms compute time, and the car swung 40-70 cm left-right on straights.
    # 0.2 missed that the PF heading itself lags the IMU by ~120 ms (all bags 1322-1507):
    # total ~0.12 + 0.05 + 0.15 = 0.32 s (sim at 1.85 m/s: 30 cm swing with 0.2, 5 cm with 0.32)
    'latency_comp': 0.32,
    # predict over that delay with the commands actually sent in the last 0.32 s, not the last one
    # held (closed-loop sim, box obstacle, 0.315 s delay: 2-3 of 6 passes hit with hold-last, 0 of
    # 12 with the history; straight-line swing 4.8 -> 3.6 cm)
    'latency_history': True,
    'visualize': False,

    # heading 3 / Rd steer 1.5 was tried and reverted: the under-steer at s 10.5-13.5 m in wobble_1102_1620
    # came from the obstacle cost reacting to floor returns (lidar tilted ~3-5 deg down), not from these weights
    # speed weight 1 -> 3: wobble_1103_1947 ran 0.5 m/s over the profile in the top hairpin and 1.1-1.4 under it on
    # the exit straight. Replaying that bag's states: hairpin braking -0.16 -> -0.85 m/s^2, straight accel
    # +1.51 -> +1.82 m/s^2; 5 and 10 brake much harder for little more on the straight
    'Q':  [5.0, 5.0, 1.0, 3.0],
    'Qf': [5.0, 5.0, 1.0, 3.0],
    'R':  [0.01, 0.01],
    # Rd: 0.01, 2.0, min speed 1.25
    'Rd': [0.01, 2.0],                  # smoother steering (the bag showed +-0.4 rad flips)
    'lambda': 0.01,                     # only used when ess_target is 0
    'ess_target': 0.1,                  # adaptive lambda: ~10% of the samples count (ESS ~51/512)
    'u_std': [1.0, 0.1],

    # ---- obstacle avoidance from /scan ----
    'avoid_obstacles': True,
    'scan_topic': '/scan',
    'lidar_offset': 0.27,               # laser ahead of the pose point [m]
    'steer_std': 0.15,
    # real car: ~10 Hz control + steering lag + localization noise -> bigger margins than in sim
    # (0.17 left 1.5 cm; in bag 2 the driven path was only 0.10-0.25 m from the obstacles)
    'obs_radius': 0.24,
    'obs_margin': 0.40,
    'slow_near_obstacles': True,
    'slow_min_factor': 0.3,
    # +-17 deg (was 0.8 = +-46 deg, for contacts at +40..+60 deg in the old layout). wobble_1103_1910: with
    # +-46 deg the walls of this narrow track were always < 1.5 m in the cone -> slowed 82% of the time
    # (x0.6 on the fastest straight). Obstacles are not placed in the corners any more.
    # 0.3 -> 0.45 (+-26 deg): wobble_1103_1929 had straight obstacles first < 1.5 m at +14..+39 deg and
    # one contact at 2.7 m/s; 0.45 costs ~0.1 m/s on the fastest straight (3.02 -> 2.90 requested)
    'slow_front_angle': 0.45,
    # full speed once the nearest return in that cone is >= this [m] (default 3.0). The factor
    # scales the profile before the ref is built, so it really sets the speed; walls at ~1.15 m in
    # the cone give ~0.5x with 3.0 (vs ~0.8x with 1.5). 3.0 after the crash in wobble_1102_1507,
    # 1.5 again together with the earlier detours (bend_lead_*)
    'slow_front_free': 1.5,
    'shift_ref': True,
    # wobble_1103_2012: an obstacle at the top-right corner entry was in the scan 6 m ahead (1.6-1.9 s at
    # 3.6-3.9 m/s), but the grid and the detour only reached 4 m -> 2 hits at 2.7-2.8 m/s. Grid centred
    # 2 m ahead (2 m behind .. 6 m ahead, same cell count) and a 6 m detour plan (was 4.0)
    'grid_ahead': 2.0,
    'bend_lookahead': 6.0,
    # brake for a narrow gap on the planned path: ref <= sqrt(1.5^2 + 2 * 1.5 * (d - v * latency)).
    # Replay of 2012: 0.30 m asked 2.0 / 2.9 m/s (was 3.3) 1 s before the two hits and capped 6.6% of the
    # other frames by 0.03 m/s on average; 0.15-0.20 missed one of the hits
    'narrow_clearance': 0.30,
    'narrow_speed': 1.5,
    'narrow_decel': 1.5,
    'bend_extra': 0.10,                 # detour keeps >= obs_radius + 0.10 = 0.34 m clearance
    # wobble_1102_1519: obstacles seen 2.6-2.9 m ahead, but the detour only started ~0.6 m before
    # them, i.e. within the ~0.35 s pose + compute + steering delay. Finish it v * 0.35 s + 0.2 m
    # early (~0.9 m at 2 m/s), and keep it through the unseen space behind the obstacle
    'bend_lead_time': 0.35,
    'bend_lead_dist': 0.2,
    'bend_hold_blind': True,
    # wobble_1103_1647: obstacle on the apex of the bottom-left hairpin (waypoints at ~R 1.07 m, the car's
    # limit). The old detour planner picked the inside gap without knowing the turning limit and MPPI
    # hesitated until too late. The curvature-aware planner (closed-loop sim with synthetic scans):
    # apex obstacle passed 7/8 (old 0/8), no obstacle unchanged; obstacles at the hairpin exit still fail.
    # use_map_prior / bend_consistency / bend_fail_slow made it worse in the sim: left off
    'bend_curvature': True,
}


# name, default, description
ARGUMENTS = [
    ('track', '', "line set: <track>_raceline.csv and <track>_raceline_apex.json in waypoints"),
    ('raceline', '', "raceline csv, if not <track>_raceline.csv"),
    ('lines', '', "line set json, if not <track>_raceline_apex.json"),
    ('role', 'ego', "'ego' = follow / pass / switchback; 'defender' = the car to be passed: covers the "
                    "inside of the corners (the early-apex line), slow in them, no head-to-head logic"),
    ('dry_run', 'false', 'false: commands go to /drive; true: use /f1tenth_mppi_stack/drive_dry'),
    ('native_detour', 'true', 'Use the C dynamic-programming backend for curvature detours'),
    ('native_grid', 'true', 'Use the C backend for obstacle-grid kernels'),
    ('h2h', 'true', 'false: no opponent logic at all (raceline + static obstacles)'),
    ('h2h_pass', 'true', 'false: follow only'),
    ('switchback', 'true', 'false: no switchback (follow, pass on straights)'),
    ('sb_corners', '', "switchback only in these corners of the line set, e.g. 'corner2' ('' = all it has)"),
    ('v_max', '3.0', '[m/s] top speed'),
    ('a_lat', '3.7', '[m/s^2] cornering (0.8 x the limit measured in steady circles, 4.5-4.9)'),
    ('a_lon', '2.53', '[m/s^2] accelerating / braking'),
    ('defender_slow', '1.3', 'role:=defender: this many times slower through corners than a_lat gives'),
    ('deadman_button', '8', 'joy button to hold while driving (8 = left trigger of the 8BitDo pad); -1 = none'),
    ('fused_pose', 'true', 'false: the particle filter\'s pose as it is (no gyro on the car)'),
    ('opp_box', 'true', 'the car ahead carries the 12 cm rear box; false = the laser sees its whole body'),
    ('understeer', 'false', 'true: the model turns less with speed and lateral acceleration (UNDERSTEER '
                            'below). This set NOT driven on the car'),
    ('latency_split', 'false', 'true: the delay in two parts (LATENCY_SPLIT below: the commands of the last 0.15 s '
                               'replayed, then the last one held for the measured step time). NOT driven on the car'),
    ('bend_gentle', 'false', 'true: a detour comes back onto the line with curves for the speed of the raceline '
                             'there, not as sharp as the speed the car has now allows (mppi_node.py bend_gentle): '
                             'the car is not held at the speed it braked to. NOT driven on the car'),
    ('slow_on_path', 'false', 'true: while the detour plan is free, only obstacles on that plan slow the car, '
                              'not what it passes (mppi_node.py slow_on_path). NOT driven on the car'),
    ('dive_out', '0.0', '[m] > 0: in a tight corner, when the car ahead is this far outside of the raceline, the ego '
                        'keeps the raceline (the inside) and stops following it (h2h.py _dive), e.g. 0.7. 0 = off. '
                        'NOT driven on the car'),
    ('standing_speed', '1.8', '[m/s] the speed past an object that stands on the track (it may be a car that moves off). '
                              'It holds from 1.2 m before the object until 0.3 m after it'),
    ('standing_wall', '0.0', '[m] a standing object closer than this to a wall of the map is the edge of the track, '
                             'not a car: no speed limit and no car body for it. 0 = off. NOT driven on the car'),
    ('log', 'true', 'one csv line per control step in ~/f1tenth_mppi_stack_logs: h2h_<time>.csv (ego only) and bend_<time>.csv '
                    '(the detour plan and what held the reference speed)'),
    ('params', '', 'json of mppi_node parameters that replace the ones set here, e.g. {"h2h_follow_time": 0.3}'),
]

# on top of car_launch.PARAMETERS
H2H_CAR = {
    'use_sim': False,
    'speed_scale': 1.0,
    'recovery': False,             # no backing up on its own next to another car
    'yaw_gain': 1.0,               # bag wobble_1102_1939: the car turns 1.02 x the model's yaw rate at ~2 m/s
    'use_map_prior': True,         # obstacle grid: the map + what the scan sees that is not on it
    # the 8 m grid centred 2 m ahead of the car (2 m behind .. 6 m ahead), as car_launch.py's grid_ahead
    # does for the grid without the map. The map's grid reads map_grid_ahead, which was 0 unless
    # params gave grid_ahead: race3_0001 / 0002 (v_max 6, 6 m per horizon) saw 4 m ahead
    'map_grid_ahead': 2.0,
    # above 4.4 m/s (on final_track: the main straight at v_max > 4.4) the detour is planned over v x 1.35 s
    # of path, up to 8 m, and the grid moves ahead with it; below, the 6 m of car_launch.py. Simulator,
    # v_max 6, a car parked on the raceline on the straight, 8 passes each: with 6 m the detour enters the
    # plan 5.6 m before the car and 4 passes were closer than 0.4 m (2 contacts, 4 wall hits); with this
    # 7.6 m, none closer than 0.61 m, no contact. NOT driven on the car yet; on the Jetson the plan should
    # take ~5 ms longer while it is in force (x1.28 on the laptop). 0 = off
    'bend_lookahead_fast': 8.0,
    'slow_ignore_walls': True,     # slow down for obstacles, not for the walls of the map
    'speed_cmd_predicted': True,   # speed command from the speed the car has when it arrives
    'h2h_start_hold': 0.0,
    # a moving car is one that has come 0.8 m along the track (bags race3_0002-0005: things next to
    # the track that are not on the map were 'moving cars' in 11-25 % of the scans, 1.4-7 % with this)
    'h2h_moving_travel': 0.8,
    # steering limit: what the servo has. vesc.yaml (gain -1.05, offset 0.54, servo 0.10..0.94, 0.02
    # inside the travel measured on a stand, 2026-11-30) allows +0.419 rad (left) .. -0.381 (right);
    # the driver clips anything beyond that (it logs each one). NOT driven yet beyond +-0.34: at
    # 0.34 by hand (bags grip_left / grip_large_servo) the radius at low speed was 0.82 m left,
    # 0.92 m right (the bicycle model: 0.93 m). car_launch.py has race 2's 0.25 right / 0.32 left
    'max_steer': 0.38,
    'max_steer_left': 0.41,
    'max_steer_right': 0.38,
    # the model's turn per side: driven radius at low speed against 0.33 / tan(command), by hand at
    # full lock on 2026-11-30 (bags grip_left, grip_large_servo, radius_041):
    #   left   0.30 rad 0.90 m (x1.19)   0.34 rad 0.82 m (x1.14)   0.41 rad 0.71 m (x1.07, ~1 s of data)
    #   right  0.30 rad 1.07 m (x1.00)   0.34 rad 0.92 m (x1.01)   0.381 rad 0.83 m (x0.99)
    # Left: the value at the limit, so the tightest left turn of the model is the car's (0.71 m; right
    # 0.83 m). Between 0.30 and 0.34 rad the car still turns left 6-10 % more than this model.
    # Nothing measured below 0.30 rad.
    'yaw_gain_left': 1.07,
    'yaw_gain_right': 1.0,
    # understeer: the model turns less with speed and with lateral acceleration (mppi_node.py understeer_k).
    # 0 = off. The constant gains above are right below 2 m/s only: the model's yaw rate is 1.3-1.75 x the
    # car's at 2-4 m/s in the corners. understeer:=true sets UNDERSTEER below (the four values go together)
    'understeer_k': 0.0,
    'understeer_ay': 0.0,
    # safety, car only
    'pose_timeout': 0.25,          # [s] without a pose: speed 0
    # [m] from the raceline: stand (wrong map, or no start pose). 0 = off. Was 1.5: it stopped the car
    # after every obstacle or spin that left it further out (2026-12-02), taken out on request. Without it
    # the car drives from wherever the localization says it is: check the pose in Foxglove before the start
    'max_line_dist': 0.0,
}
# fused_pose:=true: the rear axle's pose, up to date
FUSED_POSE = {
    'odom_topic': '/fused/odom',
    'latency_comp': 0.19,          # 0.045 control step + 0.125 steering + ~0.02 sensor age
    'lidar_offset': 0.27,          # laser ahead of the rear axle (tf base_link -> laser)
    'h2h_center_offset': 0.165,    # body center ahead of the rear axle
    'h2h_pose_lag': 0.0,
}
FUSION_NODE = {
    'pf_topic': '/pf/pose/odom',
    'odom_topic': '/odom',
    'imu_topic': '/sensors/imu/raw',
    'lag': 0.125,
    'lever': 0.27,                 # the particle filter's pose is the laser's
    'out_lever': 0.0,              # publish the rear axle's
    'pf_timeout': 0.3,             # [s] (the bag's longest gap between two poses: 0.11 s)
}
# fused_pose:=false: the particle filter's pose, 0.125 s old, of the laser
PF_POSE = {
    'odom_topic': '/pf/pose/odom',
    'latency_comp': 0.32,
    'lidar_offset': 0.0,
    'h2h_center_offset': -0.105,
    'h2h_pose_lag': 0.125,
}


# understeer:=true: fit of 11 bags (2026-11-30 and 12-02, driven by MPPI and by hand; mppi_node.py
# understeer_k): yaw rate = gain * v tan(delta) / (0.33 + understeer_k v^2), its lateral acceleration
# saturating at understeer_ay. The first set (understeer_k 0.016, gains 1.25 / 1.11, no saturation) made the
# car wobble and spin on the straight at 6 m/s (bag `understeer`): do not use it
UNDERSTEER = {
    'understeer_k': 0.009,
    'understeer_ay': 5.4,
    'yaw_gain_left': 1.33,
    'yaw_gain_right': 1.18,
}


# latency_split:=true (mppi_node.py latency_hold). latency_comp alone replays the commands of the last
# 0.19 s and stops at the start of the step. The delay measured in the bags is 0.23-0.25 s with h2h, of
# which ~0.15 s are commands that have not reached the pose yet (replay) and 0.07-0.09 s the time the step
# takes, with the last command held. Replaying the bags' own commands, heading the plan starts from against
# the heading the car had when the command acted, rms over 6 bags (command -> turn 0.13 s):
#                           constant gains    understeer:=true
#   latency_comp 0.19       0.128 rad         0.102
#   latency_comp 0.26       0.198             0.123     (driven: bag run_1202_124859, the wobble doubled)
#   latency_comp 0.15       0.106             0.111
#   0.15 + step time        0.135             0.089
# So: this goes with understeer:=true. With the constant gains the model turns too much, and a longer
# prediction only adds to that. For fused_pose:=true; the particle filter's own pose is 0.125 s older
LATENCY_SPLIT = {
    'latency_comp': 0.15,
    'latency_hold': -1.0,
}


def car_config(a):
    """mppi_node parameters for the launch arguments `a` (name -> string)"""
    yes = lambda k: str(a[k]).lower() == 'true'
    if str(a['dry_run']).lower() not in ('true', 'false'):
        raise ValueError('dry_run must be true or false')
    if not (a['track'] or a['raceline']):
        raise RuntimeError("h2h_car_launch.py: give track:=<line set> (see waypoints/*_raceline_apex.json)")
    defender = a['role'] == 'defender'
    lines = a['lines'] or (a['track'] + '_raceline_apex.json' if a['track'] else '')
    p = dict(CAR_PARAMETERS)
    p.update(H2H_CAR)
    p.update(FUSED_POSE if yes('fused_pose') else PF_POSE)
    v_max, a_lat = float(a['v_max']), float(a['a_lat'])
    if defender:
        a_lat /= float(a['defender_slow']) ** 2
    p.update({
        'waypoint_file': a['raceline'] or a['track'] + '_raceline.csv',
        'waypoint_direction': 'keep',
        'v_max': v_max, 'a_lat': a_lat, 'a_lon': float(a['a_lon']),
        # a detour around something on the path may ask the tyres for what the raceline asks, no more: no
        # curve of it sharper than a_lat / v^2, and the reference speed held to what its curves allow
        # (mppi_node.py bend_ay). Without it the plan around a car parked on the straight is a swerve of
        # R 0.76 m at any speed and nothing brakes: simulator with the car's understeer and a 4.7 m/s^2
        # grip limit, 5.5-5.8 m/s: rear-end hits in 3 of 4 runs; with 2.5: 12 passes, none touched.
        # NOT driven on the car yet. 0 = off
        'bend_ay': a_lat,
        'bend_gentle': yes('bend_gentle'),
        'slow_on_path': yes('slow_on_path'),
        'h2h_dive_out': float(a['dive_out']),
        'h2h_standing_speed': float(a['standing_speed']),
        'h2h_standing_wall': float(a['standing_wall']),
        'v_min': min(float(p['v_min']), 0.6 * v_max),
        'max_speed': v_max + 0.5,      # MPPI's cap: above the reference, or the reference is clipped to it
        'deadman_button': int(a['deadman_button']),
        'drive_topic': '/f1tenth_mppi_stack/drive_dry' if yes('dry_run') else '/drive',
        'h2h': yes('h2h') and not defender,
        'native_detour': yes('native_detour'),
        'native_grid': yes('native_grid'),
        'h2h_pass': yes('h2h_pass'),
        'h2h_box': yes('opp_box'),
        'h2h_lines': lines if yes('switchback') and not defender else '',
        'h2h_sb_corners': a['sb_corners'],
        'h2h_log': '',
    })
    if defender:
        p.update({'line_set': lines, 'line_key': 'defend'})
    elif yes('log') and p['h2h']:
        log_dir = os.path.expanduser('~/f1tenth_mppi_stack_logs')
        os.makedirs(log_dir, exist_ok=True)
        p['h2h_log'] = os.path.join(log_dir, time.strftime('h2h_%Y%m%d_%H%M%S.csv'))
    if yes('log') and not defender:
        log_dir = os.path.expanduser('~/f1tenth_mppi_stack_logs')
        os.makedirs(log_dir, exist_ok=True)
        p['bend_log'] = os.path.join(log_dir, time.strftime('bend_%Y%m%d_%H%M%S.csv'))
    if yes('understeer'):
        p.update(UNDERSTEER)
    if yes('latency_split'):
        p.update(LATENCY_SPLIT)
        if not yes('fused_pose'):
            p['latency_comp'] += 0.125
    overrides = json.loads(a['params'] or '{}')
    if 'grid_ahead' in overrides and 'map_grid_ahead' not in overrides:
        overrides['map_grid_ahead'] = overrides['grid_ahead']
    p.update(overrides)
    return p
