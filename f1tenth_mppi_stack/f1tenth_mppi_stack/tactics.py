"""Head-to-head policy for following, passing and switchbacks."""

import numpy as np


CAR_LENGTH = 0.58
CAR_WIDTH = 0.31


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class Tactician:
    """FOLLOW or PASS for the nearest moving car ahead.

    PASS: where the ego is meaningfully faster and there is a straight stretch with room to move
    up NEXT TO the opponent (on either side, the ego may wait for it or change sides while it is
    still behind). It does not have to get past before the straight ends: side by side, the ego on
    the inside of the next corner keeps its line (_hold_inside), on the outside it drops back or
    the switchback takes over. Otherwise FOLLOW: an adaptive-cruise speed cap that keeps
    `follow_gap + follow_time * v` m bumper to bumper.
    """
    FREE, FOLLOW, PASS, SWITCHBACK = 'FREE', 'FOLLOW', 'PASS', 'SWITCHBACK'

    def __init__(self, frame, lat_sep=0.7, min_lat_sep=0.5, wall_margin=0.12, pass_kappa=0.4,
                 min_dv=0.4, look=4.0, follow_gap=0.3, follow_time=0.2, follow_gain=1.5,
                 pass_timeout=8.0, cooldown=1.5, overlap_gap=0.8, clear_ahead=0.6, max_pass_time=5.0,
                 move_kappa=0.6, ego_accel=1.8, follow_decel=1.0, react_time=0.35, follow_step=0.3,
                 corners=(), sb_inside=0.2, sb_max_gap=3.0, sb_speed=0.8, sb_give_up=0.15,
                 sb_commit=False, claim=True, claim_dv=0.2, pass_min_time=0.8, brake_look=2.5,
                 pass_look=3.5, pass_path_kappa=0.35, beside_sep=0.36, drop_dv=0.5, drop_rate=1.2,
                 pass_wait=3.0, beside_gap=0.2, a_lat=4.3, grip_use=0.0, pass_dv=0.8,
                 kappa_inside=0.6, kappa_steer=0.75, slow_pace=0.5, pace_accel=0.8,
                 dive_out=0.0, dive_kappa=0.6, dive_gap=2.5, dive_look=3.0, dive_dv=1.0):
        self.f = frame
        self.lat_sep, self.min_lat_sep, self.wall_margin = lat_sep, min_lat_sep, wall_margin
        self.pass_kappa, self.min_dv, self.look = pass_kappa, min_dv, look
        self.follow_gap, self.follow_time, self.follow_gain = follow_gap, follow_time, follow_gain
        self.pass_timeout, self.cooldown = pass_timeout, cooldown
        self.overlap_gap, self.clear_ahead, self.max_pass_time = overlap_gap, clear_ahead, max_pass_time
        self.move_kappa, self.ego_accel = move_kappa, ego_accel
        self.follow_decel, self.react_time, self.follow_step = follow_decel, react_time, follow_step
        # switchback: corners with a late-apex line (scripts/make_apex_lines.py); empty = off
        self.corners, self.sb_inside, self.sb_max_gap, self.sb_speed = list(corners), sb_inside, sb_max_gap, sb_speed
        self.sb_give_up = sb_give_up
        self.sb_commit = sb_commit   # True: never give a started switchback up (to test the line itself)
        self.claim_on, self.claim_dv = claim, claim_dv
        self.pass_min_time, self.brake_look = pass_min_time, brake_look
        self.pass_look, self.pass_path_kappa = pass_look, pass_path_kappa
        self.beside_sep, self.drop_dv, self.drop_rate = beside_sep, drop_dv, drop_rate
        self.cap_last = np.inf
        self.pass_wait = pass_wait   # [m] of the opponent's path the ego may wait for room to open
        self.beside_gap = beside_gap  # [m] gap at which the cars count as side by side
        # corners, judged by the speed driven there (see _kappa_limits)
        self.a_lat, self.grip_use, self.pass_dv = a_lat, grip_use, pass_dv
        self.kappa_inside, self.kappa_steer, self.slow_pace = kappa_inside, kappa_steer, slow_pace
        # added (dive, see _dive): dive_out [m] = 0: off
        self.dive_out, self.dive_kappa, self.dive_gap = dive_out, dive_kappa, dive_gap
        self.dive_look, self.dive_dv = dive_look, dive_dv
        self.dive = False      # a dive is running
        self.dives = 0
        self.vo_f, self.vo_of, self.t_last = 0.0, None, None   # smoothed speed of the target
        self.pace = None       # of the target, relative to the raceline's speeds; None: not known yet
        self.pace_accel = pace_accel   # [m/s^2] a car gaining speed faster than this has no pace yet
        self.t_steady = 0.0
        self.hold = None       # FOLLOW next to a car (pass given up): keep this far ahead [m] beside it
        self.passes = self.passes_given_up = self.side_switches = 0
        self.claim = False     # the ego holds the inside against the target right now
        self.claim_ahead = False
        self.claim_gap = 0.3   # [m] center gap at which the ego counts as next to the car
        self.switched = False  # this pass has changed sides once already
        self.corner = None     # the corner of the running switchback
        self.sb_exit = False   # ... and the ego has cut back to the inside of the defender
        # the two lines of the switchback as the line model drives them (set by the node): offsets
        # d_att / d_def, the defender's speeds v_def and the attacker's v_att, the time at which
        # each waypoint is reached t_att / t_def and the lap times T_att / T_def. None: no model.
        self.sb_model = None
        self.sb_ahead = False  # the ego will be at the crossing of the lines before the defender
        self.sb_slow = 1.0     # how much slower than its line's speeds the defender drives this corner
        self.sb_lead = np.nan  # ... by this much [m] (the model's prediction, < 0: after it)
        # How much slower than the line model the car ahead takes corners (1.3: its corner speeds
        # are the model's / 1.3), remembered from the corners it has been seen through; None: not
        # seen through one yet. _cs_run / _cs_t: the corner it is in now.
        self.corner_slow = None
        self._cs_run, self._cs_t = (np.inf, np.inf), 0.0
        # The same, per corner of the defender's line and from the TIME the car took through it
        # (_corner_time): cs_zone {zone: value}, _cz the passage being timed, cs_use the value
        # the timing of a switchback works with now (the corner ahead of that car).
        self.cs_zone = {}
        self._cz = None
        self._cz_last = None
        self.cs_use = None
        self.sb_brake = 2.3    # [m/s^2] SWITCHBACK with delays: braking for the turn-in speed is planned at this
        self.sb_vin = np.nan   # ... and that speed
        self.sb_pace = 1.0     # the defender's pace on the straights against that, in this switchback
        self.sb_block = False  # SWITCHBACK before the turn-in: the defender's inside is closed
        self.sb_dbg = (np.nan, np.nan, np.nan, np.nan)   # timing: early by [s], ego's / defender's time, to station
        self.def_seen = -1e9   # when the car ahead was last seen on the defender's line
        self.def_predict = True
        self.keep = None       # FOLLOW next to a car before a corner: keep the place (True) or drop back
        self.sb_count = 0      # switchbacks started / given up before the turn-in
        self.sb_aborted = 0
        self.state, self.side, self.target = self.FREE, 0, None
        self.t_pass = self.t_block = self.t_start = -1e9
        self.d_pass = 0.0   # sideways position (Frenet d) the ego passes at
        self.v_cap = np.inf
        self.info = ''
        self.changed = False
        self.gap = np.nan   # to the car being followed / passed [m]

    def room(self, tr, side, s0, s1):
        """smallest sideways distance from the opponent's center to the wall on `side`
        (+1 left, -1 right) over stations s0 .. s1 [m]"""
        idx = self.f.window(s0, s1)
        w = self.f.w_left[idx] if side > 0 else self.f.w_right[idx]
        return float(np.min(w - side * tr.d))

    def step(self, s_e, d_e, v_e, tracks, t):
        f = self.f
        # the nearest moving car ahead (or alongside / just passed while a pass is running)
        best, best_gap = None, np.inf
        for tr in tracks:
            if not tr.moving:
                continue
            gap = float(f.wrap(tr.s - s_e))
            lo = -3.0 if (self.state == self.PASS and tr is self.target) else -0.3
            if lo < gap < self.look and gap < best_gap:
                best, best_gap = tr, gap
        if self.state == self.PASS and self.target is not None and self.target in tracks:
            g = float(f.wrap(self.target.s - s_e))
            if -3.0 < g < self.look:
                best, best_gap = self.target, g  # finish the pass that is running
        self.cap_last = self.v_cap   # of the step before
        self.v_cap = np.inf
        self.changed = False
        self.gap = np.nan if best is None else best_gap
        self.claim = self.claim_ahead = False
        self.hold = None
        # the target's speed along the line, smoothed over ~0.3 s: the estimate is noisy
        # (p95 0.4 m/s), and decisions that predict seconds ahead with it flip with the noise
        dt = 0.0 if self.t_last is None else float(np.clip(t - self.t_last, 0.0, 0.2))
        self.t_last = t
        if best is None or best is not self.vo_of:
            self.vo_of, self.vo_f, self.pace = best, (0.0 if best is None else best.vs), None
            self.t_steady = 0.0
        else:
            self.vo_f += dt / (0.3 + dt) * (best.vs - self.vo_f)
        if best is not None:
            # its pace: how fast it drives relative to the raceline's speeds, over the last seconds
            # (taken at one instant out of a corner, while it is still accelerating, the pace
            # came out 10 % low, and the pass was planned against a slower car than it met)
            r = float(np.clip(best.vs / max(f.wps[int(best.s / f.ds) % f.n, 3], 0.5), 0.3, 1.2))
            # A car that is gaining speed hard has no pace yet: what it drives now is where it
            # comes from, not what it will drive. (At a standing start the car ahead set off 0.8 s
            # after the ego: 0.4 m/s on a 4 m/s straight, pace 0.3, "2.7 m/s slower". The ego
            # pulled out at once, the other car accelerated as hard as it did, and the two went
            # into the next corner side by side at 4.2 m/s: contact in 6 of 8 runs.) So its speed
            # counts only while it is steady (for 0.3 s: the rate is noisy), or as a lower bound;
            # until then it is taken for a car as fast as the raceline.
            self.t_steady = self.t_steady + dt if getattr(best, 'af', 0.0) < self.pace_accel else 0.0
            if self.pace is None:
                if self.t_steady >= 0.3:
                    self.pace = r
            elif self.t_steady > 0.0 or r > self.pace:
                self.pace += dt / (2.0 + dt) * (r - self.pace)
        pace = 1.0 if self.pace is None else self.pace
        if best is not None and self.sb_model is not None:
            io = int(best.s / f.ds) % f.n
            if abs(self.sb_model['d_def'][io]) > 0.3 and abs(best.d - self.sb_model['d_def'][io]) < 0.3:
                self.def_seen = t     # the car ahead is on the defender's line, where that is not the raceline
        self._corner_pace(best, dt)
        self._corner_time(best, t)
        self.sb_block = False
        if self._switchback(s_e, d_e, v_e, best, best_gap, t):
            return
        if best is None:
            self._set(self.FREE, 0, None, t, '')
            return
        if self._hold_inside(s_e, d_e, v_e, best, best_gap, t):
            return
        if self._dive(s_e, d_e, v_e, best, best_gap, t):
            return
        tr, gap = best, best_gap
        v_free = float(np.mean(f.wps[f.window(s_e, s_e + 6.0), 3]))  # what the ego could drive here
        # what the other car will drive on the stretch ahead of it: as fast, relative to the
        # raceline's speeds, as it is now. Out of a corner it is still accelerating: a pass planned
        # against its corner-exit speed ran out of straight (0.4 m/s of closing where 1.2 was planned)
        v_o = max(self.vo_f, pace * float(np.mean(f.wps[f.window(tr.s, tr.s + 6.0), 3])))
        dv = v_free - v_o
        need = self.min_lat_sep + 0.5 * CAR_WIDTH + self.wall_margin  # opponent center -> wall

        # A pass is to get NEXT TO the car where the ego is faster, not to be past it before the
        # straight ends: side by side, the next corner decides (the ego on the inside keeps its
        # line, _hold_inside; on the outside it drops back or the switchback takes over). With
        # "clear ahead before the room ends" as the condition, the ego followed a 0.7x car for
        # whole laps on a track whose longest straight is 10 m.
        # So what needs a straight with room is the stretch where the ego moves up beside the
        # car: from the first overlap (gap = overlap_gap) until the cars are side by side
        # (gap = beside_gap). Where will the opponent be then? Earliest from s_a on (the ego
        # accelerating all the way), for `span` m of its path. On a straight the raceline crosses
        # from one wall to the other, so each side is open only for a part of it: look for the
        # first stretch that is long enough (the ego can wait behind the car for it), on either side.
        # Before the ego gains anything it has to react and to get out from behind the car (in
        # line it may not close in faster than it can brake). Without this time in the plan, a
        # pass with the car's delays was 0.7 s later than planned: its nose got in front 1 m
        # after the room on its side had ended, between the other car and the wall, and it
        # scraped the wall.
        t_out = self.react_time + max(self.beside_sep - abs(d_e - tr.d), 0.0) / 0.6 if gap > self.overlap_gap else 0.0
        t_a = min(t_out + self._time_to_gain(gap - self.overlap_gap, v_e, v_o, v_free), 8.0)
        running = self.state == self.PASS and tr is self.target
        t_b = t_out + self._time_to_gain(gap - self.beside_gap, v_e, v_o, v_free)
        s_a = tr.s + v_o * t_a - 0.6
        span = v_o * (min(t_b, 8.0) - t_a) + 0.9
        search = self.pass_wait if gap > self.overlap_gap else 0.2   # next to it already: no waiting
        ease = 0.07 if running else 0.0    # a running pass is judged a little less strictly
        slack = 0.0 if running else 0.3    # and has to fit with a little to spare to start
        k_o = f.kappa[f.window(tr.s, tr.s + 10.0)]
        k_big = float(k_o[int(np.argmax(np.abs(k_o)))])
        inside = int(np.sign(k_big)) if abs(k_big) > self.pass_kappa else 0   # of the next corner
        kaps = self._kappa_limits(pace)
        if running:
            kaps = {sd: k + 0.5 * ease for sd, k in kaps.items()}
        # (where the car ahead WILL be, _opp_side, decides whether a pass starts. One that is
        # running is judged by where that car is: next to it on the inside before a corner is
        # the place a switchback is for, and given up 8 m early for "no room at the corner" the
        # ego dropped back from 0.4 m behind a car that was about to brake.)
        self.def_predict = not running
        wins = {side: self._open_stretch(tr, side, s_a, span + slack, need - ease, kaps[side], search)
                for side in (1, -1)}

        if running:
            young = t - self.t_start < self.pass_min_time
            win = wins[self.side]
            why = None
            # Beside the car, on the inside of the corner the stretch ends at: the place to take that
            # corner from (_hold_inside). Whether the ego gets its nose in is decided where the car
            # ahead brakes for the corner, not on the straight before it, where both drive the same
            # top speed and "time to gain" has no end. Given up there for "cannot finish" at a gap of
            # 0.81 m (kept at 0.79: the rule below starts at overlap_gap), the ego braked behind a car
            # that 0.4 s later slowed from 4.0 to 2.2 m/s for the corner: most of the 11 switchbacks
            # lost of 54 (Levine corner 2 -> 3, 2026-11-30).
            # (the inside of the NEXT corner, up to 20 m ahead: not _open_stretch's inside_end, since
            # behind a car that covers the inside the stretch ends with "no room" there, which is
            # what the claim is about; and not `inside` above, which looks 10 m: the passes were
            # given up 8-10 m before the corner, where it saw none)
            k_far = f.kappa[f.window(tr.s, tr.s + 20.0)]
            far = np.nonzero(np.abs(k_far) > self.pass_kappa)[0]
            inside_next = int(np.sign(k_far[far[0]])) if len(far) else 0
            standby = win is not None and self.side == inside_next and gap < CAR_LENGTH + 0.3 \
                and abs(d_e - tr.d) >= self.beside_sep
            if gap > 0.0 and not young:      # nose ahead: never; just started / switched: not yet
                # (next to the car already, overlapping it: nothing to "get alongside" any more.
                # Out of a switchback the ego is there at the other car's speed; given up, it
                # dropped back a car length that the corner had just gained it.)
                beside_now = gap < CAR_LENGTH + 0.3 and abs(d_e - tr.d) >= self.beside_sep
                if t - self.t_pass > self.pass_timeout or (t_b > self.max_pass_time + 1.0 and not beside_now):
                    why = f'not getting alongside (dv {dv:.1f} m/s)'
                elif win is not None and gap >= self.overlap_gap and not standby \
                        and not self._can_finish(win, gap, t_a, v_e, v_o, v_free, 1.0, t_out):
                    why = 'cannot finish before the room ends'
                elif win is None:
                    other = self._open_stretch(tr, -self.side, s_a, span, need,
                                               self._kappa_limits(pace)[-self.side], search)
                    # (only from right behind the car and with room to cross: changing sides
                    # from half a meter out, 0.9 m behind it, ended on its rear bumper)
                    if gap >= self.overlap_gap + 0.4 and other is not None and not self.switched \
                            and abs(d_e - tr.d) < 0.2 \
                            and self._can_finish(other, gap, t_a, v_e, v_o, v_free, 0.85, t_out):
                        # (once per pass: left, right, left again is a pass that goes nowhere)
                        self.switched = True
                        # still behind it: cross to the side that is open where the pass will happen
                        self.side_switches += 1
                        self.t_start, win = t, other
                        self._set(self.PASS, -self.side, tr, t,
                                  f'switched to the {"left" if self.side < 0 else "right"}: '
                                  f'room {other[1]:.2f} m, gap {gap:+.1f} m')
                    else:
                        # corner hand-off included: no straight stretch with room left before the
                        # corner. (Next to the car on the inside and faster is _hold_inside above.)
                        why = self._why_closed(tr, self.side, s_a, span, need - ease, kaps[self.side])
            if why is not None:
                self.t_block = t
                self.passes_given_up += 1
                self._set(self.FOLLOW, 0, tr, t, f'pass given up: {why}, gap {gap:+.1f} m')
            else:
                if win is not None:
                    self.d_pass = self._pass_line(tr, self.side, win[1])
                    if win[0] > 0.3 and gap > self.overlap_gap - 0.1:
                        # the open stretch starts win[0] m further on: do not run up to the car's
                        # tail before it gets there. (Loose on purpose: with the smoothed speed
                        # of a car that is still accelerating, a tight cap made the ego late.)
                        self.v_cap = max(tr.vs, self.vo_f) + 0.3 \
                            + max(gap - self.overlap_gap, 0.0) / (win[0] / max(v_o, 0.5))
                if not self.changed:
                    self.info = f'gap {gap:+.1f} m'
                if gap >= self.overlap_gap and not standby \
                        and not self._can_finish(win, gap, t_a, v_e, v_o, v_free, 1.0, t_out):
                    # (also in the first moments of a pass, when it is not given up yet)
                    self.v_cap = min(self.v_cap, self.vo_f + float(np.sqrt(
                        2.0 * self.follow_decel * max(gap - self.overlap_gap - 0.1, 0.0))))
                if gap > 0.0 and abs(d_e - tr.d) < self.beside_sep:
                    # Still in line behind the car (not out to the side yet, or the wall does not
                    # let it): close in only as fast as the ego can brake again in the gap it
                    # has. Uncapped, it came up to 1 m behind a 0.4x car at +1.3 m/s waiting for
                    # room on a side where the wall was; the room did not come, the pass was
                    # given up, and what was left was full braking and a swerve to the wall.
                    # (the smoothed speed: while the ego pulls out it sees the box from another
                    # side, and the raw estimate of a car driving 1.8 m/s read 0.9 for a moment)
                    v_now = self.vo_f
                    self.v_cap = min(self.v_cap, float(np.sqrt(
                        max(v_now, 0.0) ** 2 + 2.0 * self.follow_decel * max(gap - CAR_LENGTH - 0.1, 0.0))))
        else:
            # the ego's own path: how much it is turning now, and the bends just ahead. Judged by
            # the speed it will have there while it is still behind the car (the car's, and a bit)
            kap_e = float(np.max(np.abs(f.kappa[f.window(s_e, s_e + 1.5)])))
            lim_e = float(np.clip(self.grip_use * self.a_lat / max(v_e + 0.3, 0.5) ** 2,
                                  self.move_kappa, self.kappa_steer))
            idx_p = f.window(s_e, s_e + self.pass_look)
            v_p = np.minimum(f.wps[idx_p, 3], v_o + 0.6)
            lim_p = np.clip(self.grip_use * self.a_lat / np.maximum(v_p, 0.5) ** 2, self.pass_path_kappa, self.kappa_steer)
            over_p = np.abs(f.kappa[idx_p]) >= lim_p
            kap_path = float(np.max(np.abs(f.kappa[idx_p])[over_p])) if over_p.any() else 0.0
            open_sides = [sd for sd in (1, -1) if wins[sd] is not None]
            unfinished = [sd for sd in open_sides if not self._can_finish(wins[sd], gap, t_a, v_e, v_o, v_free, 0.85, t_out)]
            open_sides = [sd for sd in open_sides if sd not in unfinished]
            # the side that opens first; if both do, the one that stays open longer (the ego is
            # often later than planned), the inside of the next corner counting 1.5 m more (side
            # by side there, the corner is the ego's)
            side = min(open_sides, key=lambda sd: (round(wins[sd][0], 1),
                                                   -(wins[sd][2] + (1.5 if sd == inside else 0.0)))) if open_sides else 0
            if dv <= self.min_dv or t_b >= self.max_pass_time:
                why = f'too slow (dv {dv:.1f} m/s)'
            elif gap < self.overlap_gap + 0.1 and abs(d_e - tr.d) < self.beside_sep:
                # right behind its bumper: no room to pull out (a car that had just started to
                # move was "passed" from 0.6 m behind, and touched)
                why = 'too close'
            elif side == 0:
                why = 'no stretch (left: {}, right: {})'.format(
                    *('too short to finish' if sd in unfinished else
                      self._why_closed(tr, sd, s_a, span + slack, need, kaps[sd]) for sd in (1, -1)))
            elif kap_e >= lim_e:
                # the ego itself is still turning: it has no steering left to change lanes
                # (and a move to the inside of a hairpin is tighter than the car can turn)
                why = f'ego in corner (kappa {kap_e:.2f})'
            elif over_p.any():
                # a bend within the next few meters of the ego's own path. Pulling out of line
                # while accelerating out of one corner into the next put the car 0.5 m/s over the
                # speed of that bend and 1.4 m off the raceline: it slid into the wall (twice
                # in two runs, at the right kink after the first hairpin)
                why = f'bend ahead (kappa {kap_path:.2f})'
            elif t - self.t_block <= self.cooldown:
                why = 'cooldown'
            elif self._sb_stretch(s_e) is not None:
                # In the decision stretch of a switchback corner the corner decides, not a pass
                # that cannot be finished before it. (Levine, 3 m between two corners: whether
                # the stretch was "too short to finish" flipped from run to run. Started, the
                # pass took the ego to the inside for 0.8 s, was given up when the car ahead
                # covered that side, and the switchback then began late and from the wrong
                # side of the track: not past, where the runs without that pass got past.)
                why = f'switchback corner ahead ({self._sb_stretch(s_e)["name"]})'
            else:
                why = None
            if why is None:
                self.t_pass = self.t_start = t
                self.passes += 1
                self.switched = False
                self.d_pass = self._pass_line(tr, side, wins[side][1])
                self._set(self.PASS, side, tr, t,
                          f'{"left" if side > 0 else "right"}: gap {gap:+.1f} m, dv {dv:.1f} m/s, '
                          f'room {wins[side][1]:.2f} m, opens in {wins[side][0]:.1f} m')
            else:
                self._set(self.FOLLOW, 0, tr, t, why)

        if self.state == self.FOLLOW:
            gap_b = gap - CAR_LENGTH
            want = self.follow_gap + self.follow_time * max(v_e, 0.0)
            # the speed the car ahead is about to have, not the one it has: it will brake for the
            # corner in front of it as the ego's own profile does there, scaled by how fast it is
            # driving relative to that profile now. With the short gap and only its current speed,
            # the ego was still 0.7 m/s faster when the car ahead braked for the hairpin, and
            # touched its tail (bumper gap 5 cm, one contact in 50 s behind a 0.92x car).
            idx_o = f.window(tr.s, tr.s + self.brake_look)
            ratio = float(np.clip(tr.vs / max(f.wps[idx_o[0], 3], 0.5), 0.5, 1.2))
            v_o = min(tr.vs, ratio * float(np.min(f.wps[idx_o, 3])))
            v_lin = v_o + self.follow_gain * (gap_b - want)
            # and never faster than the ego can still brake down to the opponent's speed in the gap
            # it has, after its reaction time (pose age + control step + actuation). The linear law
            # alone starts braking too late when closing fast: with the car's 0.3 s of delay the
            # ego arrived 1 m/s too fast, swerved around the opponent and stopped at the wall
            free = gap_b - self.follow_gap - max(v_e - v_o, 0.0) * self.react_time
            v_brk = np.sqrt(max(v_o, 0.0) ** 2 + 2.0 * self.follow_decel * max(free, 0.0))
            # and never much above the ego's own speed: MPPI accelerates at its limit (+2.5 m/s^2)
            # up to whatever the cap allows, and with 0.3 s of delay it then overshoots a cap that
            # drops as the gap closes (0.7 m/s over it out of a hairpin, then a swerve around the car)
            v_soft = max(v_e, 0.0) + self.follow_step
            self.v_cap = max(min(v_lin, v_brk, v_soft), 0.0)
            if not (abs(d_e - tr.d) > self.beside_sep and gap_b < want):
                self.keep = None
            if abs(d_e - tr.d) > self.beside_sep and gap_b < want:
                # Next to the car, not behind it (a pass that was given up): there is nothing in
                # front to run into, so ease off instead of braking for a gap that is not there.
                # Drop back a little slower than the car, staying on this side until behind it.
                # (The law above took the car from 4.0 to 1.9 m/s within half a second here.)
                # The cap comes down at drop_rate, from the speed the car has: a cap a fixed step
                # below the car's own speed is chased by the car at full braking (-2.5 m/s^2).
                last = self.cap_last if np.isfinite(self.cap_last) else v_e
                rate = self.follow_decel if v_e - tr.vs > 0.8 else self.drop_rate   # still closing fast: not so gently
                self.v_cap = max(min(v_o - self.drop_dv, v_soft), min(last, v_e) - rate * dt, 0.0)
                self.hold = max(gap, 0.0) + 1.0
                # ... but BEHIND it before the next corner: there the car ahead brakes and turns
                # in, across the side the ego is on if that is the inside. (Levine with the car's
                # delays, after a switchback that ended 0.8 m short: the ego stayed next to the
                # defender's rear wheel down the whole 23 m straight, 0.5 m further back after
                # 1.5 s; the defender braked for the next corner and turned in to its early apex,
                # and they touched or the ego went into the inside wall, 16 times in 177 laps.)
                # So the gap it needs behind that car is opened in the time there is until that
                # car is 3 m before the bend (where it brakes and starts to move over).
                # Unless the ego is all but next to it (within a hand of overlapping) on the
                # inside of that corner, and the car ahead is one that is slow in corners: it
                # will brake first, the ego is next to it then, and the corner is the ego's
                # (_hold_inside). That place is what the switchback before was for; it is kept,
                # at the car's speed. (From 0.8 m and more behind, the ego is not next to it by
                # the time it turns in: back, as above.)
                idx_b = f.window(tr.s, tr.s + 20.0)
                bend = np.nonzero(np.abs(f.kappa[idx_b]) > 0.25)[0]
                # Decided once, when the ego comes to be next to the car like this, and kept to:
                # how close it has to be depends on how much that car loses in corners (the more
                # it brakes, the more the ego gains on it before it turns in). (Decided anew at
                # every step, at 0.8 m, the ego first braked to drop back, 3.9 -> 2.7 m/s, then
                # "kept the place" at that speed next to a car that was turning in: contact.)
                if self.keep is None:
                    cs = self.cs_use or 1.0
                    self.keep = bool(len(bend) and cs >= 1.15 and gap <= float(np.clip(0.3 + 1.5 * (cs - 1.0), 0.3, 0.8))
                                     and np.sign(f.kappa[idx_b[bend[0]]]) == np.sign(d_e - tr.d))
                if self.keep:
                    self.v_cap = np.inf
                elif len(bend):
                    t_bend = max((bend[0] * f.ds - 3.0) / max(tr.vs, 1.0), 0.3)
                    dv_need = (want + CAR_LENGTH + 0.2 - gap) / t_bend
                    if dv_need > self.drop_dv:
                        self.v_cap = max(min(tr.vs - min(dv_need, 1.5), self.v_cap),
                                         min(last, v_e) - max(self.follow_decel, 2.0) * dt, 0.0)

    def _switchback(self, s_e, d_e, v_e, tr, gap, t):
        """the switchback: when the car ahead covers the inside before a corner, take the late-apex
        line through it (wide in, late apex, out on the inside) instead of following it.
        True while it is running: the caller then uses the late-apex line and no speed cap."""
        f = self.f
        if self.state == self.SWITCHBACK:
            c = self.corner
            zone = (c['s_end'] - c['s_split']) % f.length
            if float(f.wrap(s_e - c['s_split'])) > zone:        # the lines are together again: done
                self.corner, self.sb_exit = None, False
                k_next = float(np.max(np.abs(f.kappa[f.window(s_e, s_e + 8.0)])))
                if tr is not None and 0.0 < gap < 1.5 and k_next > self.pass_kappa:
                    # Not past, and the next corner is right there (Levine: 8 m from apex to apex).
                    # No finishing on the inside then: the car ahead turns in to that corner, the
                    # lane next to it closes against the inside wall, and the ego is there at the
                    # speed of a straight. (At 4.1 m/s into the wall, 3.5 m before the next apex.)
                    # Behind it again instead; what the corner gained stays for the next one.
                    self.t_block = t
                    self._set(self.FOLLOW, 0, tr, t,
                              f'switchback {c["name"]} through, next corner too close to finish, gap {gap:+.1f} m')
                    return False
                if tr is not None and -2.0 < gap < 1.5 and c['inside'] * (d_e - tr.d) > 0.0:
                    # Not clear of the car yet (next to it, or its nose just behind): the ego keeps
                    # its lane on the inside until it is, as a pass on that side. Both lines end
                    # on the raceline here: handed back to FREE / FOLLOW, the ego steered onto it
                    # with the other car 0.6 m ahead on the same line, and touched its tail.
                    self.t_pass = self.t_start = t
                    self.switched = True
                    self.d_pass = self._pass_line(tr, c['inside'], self.room(tr, c['inside'], tr.s - 0.3, tr.s + 1.5))
                    self._set(self.PASS, c['inside'], tr, t,
                              f'switchback {c["name"]} through, finishing on the inside, gap {gap:+.1f} m')
                else:
                    self._set(self.FREE, 0, None, t, f'switchback {c["name"]} finished, gap {gap:+.1f} m')
                return False
            before_commit = float(f.wrap(s_e - c['s_commit'])) < 0.0
            # Before the turn-in the ego's place is on the OUTSIDE of the defender, and the gap
            # between that car and the inside wall is not a way through: it closes at the apex.
            # (Levine corner 4 with the car's delays: 3 m before the turn-in the wall has a
            # recess on the inside, the defender's early line dips into it and comes back, and
            # the ego went around the defender's tail into the recess, into the wall behind it:
            # 20 times in 177 laps.) The node closes that side while this is set.
            self.sb_block = tr is not None and before_commit and gap > 0.3
            opp_before_apex = tr is not None and float(f.wrap(tr.s - c['s_apex'])) < -0.5
            if not self.sb_commit and before_commit and opp_before_apex and gap > 0.3 \
                    and c['inside'] * tr.d < -self.sb_give_up:
                # the car ahead went to the OUTSIDE after all, where the late-apex line goes:
                # nothing to cut under, follow it. Only while the opponent has not reached the apex:
                # past it, running wide is exactly what an early-apex car does and what the
                # late-apex line cuts under. (Two earlier versions ended every switchback within a
                # second: one gave up when the opponent was < 5 cm inside, the other when it ran
                # wide AFTER its apex.)
                self.corner = None
                self.sb_aborted += 1
                self.t_block = t
                self._set(self.FOLLOW, 0, tr, t, f'switchback {c["name"]} given up: opponent at {tr.d:+.2f} m')
                return False
            self._sb_timing(c, s_e, d_e, v_e, tr, gap)
            # the cut-back: past the turn-in and on the inside of the defender, the ego drives
            # NEXT TO that car (sb_offsets), not along a line that does not know where it is
            self.sb_exit = (tr is not None and not before_commit and -2.0 < gap < 2.5
                            and c['inside'] * (d_e - tr.d) > 0.0)
            if tr is not None and gap > 0.0 and abs(d_e - tr.d) < self.beside_sep:
                # In line behind it (crossing its track from the outside to the inside, or no room
                # to get next to it): close in only as fast as the ego can still brake. An early
                # apex ends in a slow exit; the ego came out of the corner 1.4 m/s faster than
                # the car in front of it.
                # (its speed over ground, not along the raceline: turning in early it points
                # 30-40 deg off the raceline, and the speed along it read 0.9 for a car doing 1.7)
                v_now = max(min(float(np.hypot(tr.vs, tr.vd)), max(self.vo_f, 0.0) + 0.5), 0.0)
                room = max(gap - CAR_LENGTH - 0.1, 0.0)
                cap = float(np.sqrt(v_now ** 2 + 2.0 * self.follow_decel * room))
                # ... unless that car is on its way out of the ego's path: crossing behind a
                # defender that runs wide out of its early apex is the switchback itself. Then the
                # ego may close the gap it has in the time until the two are next to each other.
                # (Held to the defender's speed here, the ego went through the apex at 1.7 m/s
                # on a line good for 2.7, came out of the corner slower than the car it was
                # attacking, and the whole pass was left to the straight.)
                tau = self._sb_clear_time(c, s_e, d_e, v_e, tr, v_now)
                if tau is not None:
                    # (what is commanded now is driven `lead` s from now, with the car's delays:
                    # the gap and the time are those of then. Without it the ego came off this cap
                    # 0.3 s after the lane next to the defender had opened, 0.2 m/s slower out of
                    # the corner than the same car without delays.)
                    lead = max(self.react_time - 0.1, 0.0)
                    room_l = max(room - max(v_e - v_now, 0.0) * min(lead, tau), 0.0)
                    cap = max(cap, v_now + room_l / max(tau - lead, 0.15)) if tau > lead else np.inf
                self.v_cap = min(self.v_cap, cap)
            self.info = f'{c["name"]} gap {gap:+.1f} m' + ('' if np.isnan(self.sb_lead) else
                                                          f', at the crossing {self.sb_lead:+.1f} m')
            return True
        if tr is None or not self.corners:
            return False
        if self.state == self.PASS and (gap < self.overlap_gap or self.side == 0):
            return False    # next to the car already: no cutting back behind it
        for c in self.corners:
            a, b = c['s_decide']
            if (s_e - a) % f.length > (b - a) % f.length:
                continue                                        # not in this corner's decision stretch
            if self.state == self.PASS and self.side == c['inside']:
                continue                                        # already moving up on its inside
            inside_now = c['inside'] * (tr.d + 0.4 * tr.vd)     # where it is heading in 0.4 s
            # (and it has to BE on the inside a little: the sideways speed alone is noisy, and
            # triggered switchbacks behind cars that were 6 cm off the raceline)
            inside_now = min(inside_now, 2.0 * c['inside'] * tr.d)
            v_line = float(f.wps[int(s_e / f.ds) % f.n, 3])
            # the entry speed: sb_speed of what the ego could drive here, which behind a slower
            # car is that car's speed and not the raceline's (measured against the raceline
            # alone, the switchback never started behind a 0.7x car: the ego, held up by it,
            # was "too slow" for the corner)
            v_can = min(v_line, max(tr.vs, self.vo_f) + 0.5)
            # ... or simply as fast as the car it is behind. (sb_speed x (that car's speed + 0.5) is
            # MORE than that car's speed for any car slower than 2 m/s: the ego that follows a slow
            # defender, held to its speed, never had the 'entry speed'. final_track corner3 behind a
            # 0.6x car, 1.1-1.4 m/s in the decision stretch: no switchback in 2 of 2, FOLLOW to the
            # end; the car in race3_0005 drove 1.4-2.9 m/s.)
            keeps_up = v_e >= max(tr.vs, self.vo_f) - 0.2
            if 0.3 < gap < self.sb_max_gap and inside_now >= self.sb_inside \
                    and (v_e >= self.sb_speed * v_can or keeps_up) and v_e >= tr.vs - 0.8:
                self.corner = c
                self.sb_ahead = False
                self.sb_slow = self.sb_pace = 1.0
                self.sb_count += 1
                self._set(self.SWITCHBACK, -c['inside'], tr, t,
                          f'{c["name"]}: opponent {c["inside"] * tr.d:+.2f} m inside, gap {gap:+.1f} m, '
                          f'entry speed {v_e:.1f} of {v_line:.1f} m/s')
                return True
        return False

    def _corner_pace(self, tr, dt):
        """corner_slow: how much slower than the line model the car ahead drives through corners.
        The timing of a switchback needs it BEFORE the corner: a car that is as fast as the ego
        on the straight and brakes to 1.5 m/s where the model expects 2.4 was planned for at 2.4
        until it had slowed down, and the ego, by then 1 m/s too fast with 0.3 s of delay, braked
        to 1.7 m/s at the apex of a line good for 2.5 and left the corner at the defender's speed.
        Per corner: the model's slowest speed there / the car's slowest (while it is not gaining
        speed hard: a car that sets off from standstill in a corner is not slow in corners)."""
        m, f = self.sb_model, self.f
        if tr is None or m is None:
            return
        io = int(tr.s / f.ds) % f.n
        v_mod = float(m['v_def'][io]) if abs(tr.d - float(m['d_def'][io])) < 0.4 else float(f.wps[io, 3])
        if 'v_hi' not in m:
            m['v_hi'] = 0.9 * float(np.max(m['v_def']))
        if v_mod < m['v_hi']:
            if getattr(tr, 'af', 0.0) < self.pace_accel and self.t_steady > 0.2:
                self._cs_run = (min(self._cs_run[0], v_mod), min(self._cs_run[1], max(self.vo_f, 0.5)))
                self._cs_t += dt
        else:
            if self._cs_t > 0.3:
                r = float(np.clip(self._cs_run[0] / self._cs_run[1], 1.0, 1.8))
                self.corner_slow = r if self.corner_slow is None else 0.5 * (self.corner_slow + r)
            self._cs_run, self._cs_t = (np.inf, np.inf), 0.0

    def _corner_time(self, tr, t):
        """cs_zone / cs_use: corner_slow per corner, from the time the car ahead took through it.

        corner_slow above comes from the slowest speed the car was seen at, and the speed of a
        tracked car is the noisy part of what the ego knows about it: 1.28-1.38 for a car that is
        1.31. The timing of a switchback is that sensitive: 0.05 too high is a defender expected
        0.07 s later at the turn-in than it comes; the ego waits for it and leaves the corner
        0.3-0.5 m further behind. (Levine with the car's delays, 40 passes: the exit gap follows
        the estimate with r = 0.83; 0.4-0.6 m behind and in front after the next braking zone
        with 1.28-1.32, 0.7-1.1 m behind and never in front with 1.33-1.38.)
        WHERE the car is, is known to centimeters. So: the time it takes from one end of a
        corner zone of the defender's line (where the line model is under v_hi) to the other,
        and the corner_slow whose speed profile takes that long. Per zone, because that also
        takes in what the model does not know about the corner (the same car came out as 1.32
        +- 0.01 in one corner and 1.36 +- 0.02 in the one before, pass after pass), and the
        next time through THIS corner is what the timing is for: its time to the turn-in is
        then predicted to +- 0.02 s."""
        m, f = self.sb_model, self.f
        self.cs_use = self.corner_slow
        if tr is None or m is None or 'profile' not in m:
            self._cz = self._cz_last = None
            return
        if 'zones' not in m:
            if 'v_hi' not in m:
                m['v_hi'] = 0.9 * float(np.max(m['v_def']))
            low = m['v_def'] < m['v_hi']
            zones = []
            if low.any() and not low.all():
                i0 = int(np.argmin(low))                   # outside every zone: none wraps around it
                idx = (i0 + np.arange(f.n)) % f.n
                edge = np.diff(np.r_[0, low[idx].astype(int), 0])
                zones = [(int(idx[a]), int(b - a)) for a, b in zip(np.nonzero(edge > 0)[0], np.nonzero(edge < 0)[0])
                         if (b - a) * f.ds >= 2.0]          # (first waypoint, number of waypoints)
            m['zones'], m['zone_T'] = zones, {}
        zones = m['zones']
        # the zone the car is in, or the next one ahead of it: that corner's value, if known
        ahead = [float((z[0] + z[1]) * f.ds - tr.s) % f.length for z in zones]
        if zones:
            z = int(np.argmin(ahead))
            if z in self.cs_zone:
                self.cs_use = self.cs_zone[z]
            elif self.cs_zone:
                self.cs_use = float(np.mean(list(self.cs_zone.values())))
        last, self._cz_last = self._cz_last, (tr, tr.s, t)
        if last is None or last[0] is not tr or t - last[2] > 0.3 or not -0.2 <= float(f.wrap(tr.s - last[1])) < 1.0:
            self._cz = None                                # another car, or lost for a moment
            return
        io = int(tr.s / f.ds) % f.n
        if self._cz is not None and abs(tr.d - float(m['d_def'][io])) > 0.4:
            self._cz = None                                # not on the defender's line: not its profile

        def crossed(s_x):
            """the time at which the car crossed station s_x since the step before, or None"""
            a, b = float(f.wrap(last[1] - s_x)), float(f.wrap(tr.s - s_x))
            return last[2] + (t - last[2]) * (-a) / max(b - a, 1e-6) if a < 0.0 <= b else None

        for z, (i_a, k) in enumerate(zones):
            t_in = crossed(i_a * f.ds)
            if t_in is not None and abs(tr.d - float(m['d_def'][io])) <= 0.4:
                self._cz = (z, t_in)
        if self._cz is not None:
            z = self._cz[0]
            i_a, k = zones[z]
            t_out = crossed((i_a + k) * f.ds)
            if t_out is not None:
                if z not in m['zone_T']:
                    grid = np.arange(20, 37)
                    idx = (i_a + np.arange(k)) % f.n
                    m['zone_T'][z] = (grid / 20.0, np.array([float(np.sum(self._def_grid(g)[1][idx])) for g in grid]))
                qs, Ts = m['zone_T'][z]
                q = float(np.interp(t_out - self._cz[1], Ts, qs))
                self.cs_zone[z] = q if z not in self.cs_zone else 0.5 * (self.cs_zone[z] + q)
                self._cz = None

    def _def_grid(self, g):
        """(speeds, time per waypoint) of the defender's line for corner_slow = g / 20"""
        cache = self.sb_model.setdefault('profiles', {})
        if g not in cache:
            cache[g] = self.sb_model['profile'](g / 20.0)
        return cache[g]

    def _att_time(self, ie, i_to, v_e, clock=False):
        """[s] the ego needs at least from waypoint ie to i_to along the late-apex line: from the
        speed it has, gaining speed as it can, never above the line's speeds. (It used to be the
        line's own time times 1.0-1.3 for an ego that is slower than the line now, as if it
        stayed that much slower all the way: 30 % too long behind a slower car, so the ego was
        "late" where it was early, ran up to the defender before the apex and braked behind it.)"""
        m, f = self.sb_model, self.f
        if 'dt_att' not in m:
            m['dt_att'] = (np.roll(m['t_att'], -1) - m['t_att']) % m['T_att']
        k = np.arange((i_to - ie) % f.n + 1)
        idx = (ie + k) % f.n
        v = np.minimum(m['v_att'][idx], np.sqrt(max(v_e, 0.5) ** 2 + 2.0 * self.ego_accel * k * f.ds))
        cum = np.cumsum(m['dt_att'][idx[:-1]] * m['v_att'][idx[:-1]] / np.maximum(v[:-1], 0.3))
        # With the car's delays it is later than that: what is commanded now is driven 0.25 s
        # from now, and through the corner it stays 0.2-0.3 m/s under the line's speeds.
        # (Measured in Levine at two corners: 0.17 s late at the point it was timed for, 0.4 m
        # further behind the defender than planned, with half the speed advantage.)
        cum = cum + 0.6 * max(self.react_time - 0.1, 0.0)
        return (float(cum[-1]) if len(cum) else 0.0, cum) if clock else (float(cum[-1]) if len(cum) else 0.0)

    def _def_time(self, c, io, i_to):
        """([s] the defender needs from waypoint io to i_to along its line, its speed at i_to).
        Seen through a corner before (corner_slow): its line with the speeds of a car that takes
        corners that much slower -- less sideways acceleration, the same braking and
        acceleration -- times its pace on the straights in this switchback (sb_pace). Scaling
        the model's speeds down everywhere made it slow OUT of the corner too, where a car that
        is slow at the apex accelerates like any other: the ego waited for a car that was gone,
        and was at the turn-in 0.4 m further back than planned.
        Not seen through a corner yet: the model's speeds over sb_slow, its pace so far."""
        m, f = self.sb_model, self.f
        idx = (io + np.arange((i_to - io) % f.n + 1)) % f.n
        prof = self._def_profile()
        if prof is not None:
            return float(np.sum(prof[1][idx[:-1]])) * self.sb_pace, float(prof[0][idx[-1]]) / self.sb_pace
        if 'dt_def' not in m:
            m['dt_def'] = (np.roll(m['t_def'], -1) - m['t_def']) % m['T_def']
        return float(np.sum(m['dt_def'][idx[:-1]])) * self.sb_slow, float(m['v_def'][idx[-1]]) / self.sb_slow

    def _def_profile(self):
        """(speeds, time per waypoint) of the defender's line for a car with corner_slow; None if
        it is not known, or the node gave no way to compute it"""
        m = self.sb_model
        cs = self.cs_use if self.cs_use is not None else self.corner_slow
        if cs is None or m is None or 'profile' not in m:
            return None
        # (a profile is 10 ms of work: one per 5 %, and between two of them by how far cs is from
        # each. Rounded to the nearest one, 1.32 was a car of 1.30 and 1.33 one of 1.35: 0.07 s
        # at the turn-in for 0.01 in the estimate.)
        x = float(np.clip(cs, 1.0, 1.8)) * 20.0
        g = min(int(x + 1e-6), 35)
        w = x - g
        mix = m.get('prof_mix')
        if mix is None or mix[0] != (g, round(w, 2)):
            a, b = self._def_grid(g), self._def_grid(g + 1)
            mix = m['prof_mix'] = ((g, round(w, 2)), ((1.0 - w) * a[0] + w * b[0], (1.0 - w) * a[1] + w * b[1]))
        return mix[1]

    def _sb_stretch(self, s_e, before=3.0):
        """the switchback corner whose decision stretch the ego is in or about to enter
        (`before` m ahead of it: a pass started half a meter before the stretch is the same
        pass), or None"""
        for c in self.corners:
            a, b = c['s_decide']
            if (s_e - a + before) % self.f.length <= (b - a) % self.f.length + before:
                return c
        return None

    def _sb_timing(self, c, s_e, d_e, v_e, tr, gap):
        """SWITCHBACK before the lines cross: who is at the crossing first?

        The late-apex line is outside of the defender's on the way in and inside of it on the
        way out, so the two cross once, around the apex. A car that covers the inside brakes
        early and deep for its tight line; the ego, on the outside, brakes later. Driven flat
        out, the ego arrives at the crossing next to that car, which is the one place where it
        must not be: the defender runs wide out of its early apex, onto the line of a car on
        its outside. So the ego is there either clearly before it (then the corner is the ego's:
        it has out-braked the other car around the outside) or behind it, to cut back under it.
        Which one is decided from the line model: both lines' own speed profiles from where
        the cars are now, the defender's scaled to the pace it is driving at.
          before it by more than a car:  nothing to do
          otherwise:                     the late-apex line's speeds scaled down so that the ego
                                         arrives a car length and a bit behind the defender (more
                                         the slower that car is), still faster than it
                                         (the run it takes onto the inside out of the corner)"""
        self.sb_lead = np.nan
        self.sb_dbg = (np.nan, np.nan, np.nan, np.nan)
        self.sb_vin = np.nan
        m, f = self.sb_model, self.f
        if m is None or tr is None or gap < -1.0 or gap > 4.0:
            return
        side, n = c['inside'], f.n
        if 'i_x' not in c:
            # where the late-apex line gets inside of the defender's
            idx = (int(c['s_commit'] / f.ds) - 20 + np.arange(int(((c['s_end'] - c['s_commit']) % f.length) / f.ds) + 20)) % n
            k = np.nonzero(side * (m['d_att'][idx] - m['d_def'][idx]) >= 0.0)[0]
            c['i_x'] = int(idx[k[0]]) if len(k) else int(c['s_apex'] / f.ds) % n
        ix, ie, io = c['i_x'], int(s_e / f.ds) % n, int(tr.s / f.ds) % n
        if float(f.wrap(ix * f.ds - s_e)) <= 0.0 or side * (d_e - tr.d) > 0.0:
            return                                              # past the crossing, or inside already
        te = self._att_time(ie, ix, v_e)
        slow = float(np.clip(m['v_def'][io] / max(self.vo_f, 0.5), 0.75, 3.0))   # the defender's pace: 1.25 = 0.8x
        # (its pace in this corner: the slowest it has been against its line's speeds since the
        # switchback started -- at the moment it brakes, the moment alone says 1.0)
        self.sb_slow = max(self.sb_slow, slow)
        prof = self._def_profile()
        if prof is not None and prof[0][io] >= m['v_hi'] and abs(getattr(tr, 'af', 0.0)) < 0.5 and self.t_steady > 0.3:
            # (at a steady speed only. On the 8 m between two corners the profile is at 3.6 m/s
            # while a car out of the first one is still at 2.9 and gaining: "24 % slower on the
            # straights", and the ego braked to 2 m/s before the corner to wait for a car that
            # was pulling away from it.)
            self.sb_pace = max(self.sb_pace, float(np.clip(prof[0][io] / max(self.vo_f, 0.5), 1.0, 3.0)))
        if float(f.wrap(ix * f.ds - tr.s)) > 0.0:
            to = self._def_time(c, io, ix)[0]
        else:
            to = -float((m['t_def'][io] - m['t_def'][ix]) % m['T_def']) * slow   # the defender is through
        v_x = float(m['v_def'][ix])
        self.sb_lead = (to - te) * v_x
        # (hysteresis: a decision that flips at every step is braking and accelerating in turns)
        # (2.5 m: a car length clear of it and more. At 1.5 m, against a defender that is slow in
        # corners and with the car's delays, "before it" came out as next to it on the outside
        # at the apex: braking at the limit, the defender forced to stop, one contact in 8 laps.)
        self.sb_ahead = self.sb_lead > (2.0 if self.sb_ahead else 2.5)
        if not self.sb_ahead:
            # Behind it, then: WHEN may the ego be where? The two lines cross at ix; clear_m
            # further on they are a car's width apart sideways (the defender on its way out,
            # the ego on its way in), and from there the ego may draw level. So the ego is
            # timed to be at that point, ic, a car length behind the defender, at its own
            # line's speed: slow in, fast out.
            if 'clear_m' not in c:
                idx = (ix + np.arange(80)) % n
                k = np.nonzero(side * (m['d_att'][idx] - m['d_def'][idx]) >= CAR_WIDTH + 0.1)[0]
                c['clear_m'] = (float(k[0]) if len(k) else 40.0) * f.ds
            ic = (ix + int(round(c['clear_m'] / f.ds))) % n
            # The defender's pace in this corner: the slowest it has been against its line's
            # speeds since the switchback started. (Taken from the moment alone, a car that is
            # as fast as the ego on the straight and brakes to 1.6 m/s for the corner was
            # expected at the apex at 2.3: the ego arrived half a second early, sat behind it
            # at 1.5 m/s on a line good for 2.5, and left the corner no faster than it.)
            te_c, clock = self._att_time(ie, ic, v_e, True)
            to_c, v_def_c = self._def_time(c, io, ic) if float(f.wrap(ic * f.ds - tr.s)) > 0.0 \
                else (0.0, float(m['v_def'][ic]) / self.sb_slow)
            early = to_c + (CAR_LENGTH + 0.15) / max(v_def_c, 0.5) - te_c
            # ... and at the crossing itself, where the ego turns in across the defender's track,
            # it is still in line behind that car and faster than it: a car length, and what it
            # closes in the time it needs to react. (Levine with the car's delays, 16 laps: at
            # the turn-in at 3.0 m/s and 1.1-1.2 m behind a car at 1.5, the ego ran 0.1 m wide
            # of its line, stayed in that car's track and went through the apex at 1.8 m/s, out
            # of the corner 1.7 m behind; at 2.8 m/s and 1.2 m, or 3.05 and 1.4, it was 0.5 m
            # behind and on the inside.)
            v_def_x = self._def_time(c, ix, (ix + 1) % n)[1]
            l_x = CAR_LENGTH + 0.15 + (self.react_time + 0.1) * max(float(m['v_att'][ix]) - v_def_x, 0.0)
            i_l = (ix + int(round(l_x / f.ds))) % n
            if float(f.wrap(i_l * f.ds - tr.s)) > 0.0:
                early = max(early, self._def_time(c, io, i_l)[0] - te)
            self.sb_dbg = (early, te_c, to_c, ic * f.ds)
            lead = max(self.react_time - 0.1, 0.0)
            dist_in = float(f.wrap(c['s_commit'] - s_e))
            if lead > 0.0 and dist_in > 0.0:
                # The speed AT the turn-in, with the car's delays. There the ego gets in line
                # behind the defender, which is at its slowest (1.5 m/s where the ego's line says
                # 3.2), and may only close the gap it has in the half second until that car is out
                # of its way. The cap for that (_switchback) appears when the two are in line: a
                # car that reacts 0.25 s later is 0.3 m/s over it by then, brakes at its limit
                # while it turns in, runs 0.1-0.2 m wide and goes through the apex at 1.9 m/s
                # instead of 2.4. So that speed is planned for from where the ego is, at a
                # deceleration it can follow: where the defender will be when the ego is at the
                # turn-in, its speed there, and what closes the gap to it in 0.5 s.
                # (Before, this was done by a mistake: what the scan could not see behind the car
                # ahead read as a "narrow gap" 4 m on and took 15 % off the speeds 1.5 m before
                # the turn-in, in most passes. With that mistake fixed and nothing in its place,
                # the ego was at the turn-in at 2.9-3.1 m/s instead of 2.6-2.8 and in front in 4
                # of 13 passes instead of 9 of 12.)
                i_c = int(c['s_commit'] / f.ds) % n
                prof = self._def_profile()
                if 'dt_def' not in m:
                    m['dt_def'] = (np.roll(m['t_def'], -1) - m['t_def']) % m['T_def']
                dt_o = prof[1] * self.sb_pace if prof is not None else m['dt_def'] * self.sb_slow
                v_o = prof[0] / self.sb_pace if prof is not None else m['v_def'] / self.sb_slow
                idx_o = (io + np.arange(80)) % n
                t_o = np.cumsum(dt_o[idx_o])
                idx_e = (ie + np.arange((i_c - ie) % n + 1)) % n
                seg = (m['dt_att'] * m['v_att'])[idx_e]                    # the way per waypoint
                way = np.cumsum(seg[::-1])[::-1]                           # ... still to go to the turn-in
                v_free = np.minimum(m['v_att'][idx_e], np.sqrt(max(v_e, 0.5) ** 2 + 2.0 * self.ego_accel * (way[0] - way)))
                # (the time to the turn-in depends on the speed to be there with, and that on where
                # the defender is by then: a few rounds. Taken with the line's own speeds all the
                # way, the ego was "there" 0.1 s sooner than it could be, the defender 0.15 m
                # closer, the speed 0.2 m/s lower than the gap it really had allowed.)
                v_in = float(m['v_att'][i_c])
                for _ in range(4):
                    v_plan = np.minimum(v_free, np.sqrt(v_in ** 2 + 2.0 * self.sb_brake * way))
                    t_in = float(np.sum(seg / np.maximum(v_plan, 0.3)))
                    i_then = int(idx_o[min(int(np.searchsorted(t_o, t_in)), 79)])
                    gap_then = float(f.wrap(i_then * f.ds - c['s_commit']))
                    v_new = min(float(v_o[i_then]) + max(gap_then - CAR_LENGTH - 0.1, 0.0) / 0.5, float(m['v_att'][i_c]))
                    v_in = 0.5 * (v_in + v_new)
                # (what is commanded now is driven 0.3 s from now: the speed for where the ego is then)
                self.sb_vin = v_in
                self.v_cap = min(self.v_cap, max(float(np.sqrt(
                    v_in ** 2 + 2.0 * self.sb_brake * max(dist_in - 0.3 * max(v_e, 0.0), 0.0))), 0.6 * max(self.vo_f, 0.0)))
            if early > 0.0:
                # The time it is early is lost BEFORE the corner: a speed to hold on the way in,
                # down to the line's slowest point, and the line's own speeds from there (as fast
                # out of the corner as it can be). Which speed: the one with which the whole way
                # takes the time there is.
                # (Two earlier versions. The line's speed times the share of the time: behind a
                # car at 2.7 m/s where the line says 4.0, "0.68 of the line" was no slower at
                # all; the ego was next to the defender on the outside 2 m before the apex and
                # lost there, braking to 1.6 m/s, what it should have lost before. Then a speed
                # held until 0.6 s before the point, "the line's speed" after it: released at 2.5
                # m/s where the line brakes from 3.2 to 2.5, there was nothing to gain any more,
                # and the ego was 0.1 s late, 0.25 m, the margin by which the pass succeeds.)
                # (Without delays a little early rather than late: what the model does not know
                # about the defender is +-0.1 s, 0.25 m; an ego that reacts at once comes up to
                # the car and holds its distance there, one that is late has lost the pass. With
                # the car's delays, early is the hard braking at the apex: on time.)
                lead = max(self.react_time - 0.1, 0.0)
                if lead > 0.0:
                    # With the car's delays: the speed that loses the time over all but the last
                    # 0.6 s, and never much under the speed the ego has. On time (early by a few
                    # hundredths) that holds the speed it has instead of gaining 0.8 m/s on the
                    # way in and braking it off again at the turn-in, which with delays ends
                    # 0.1 m wide and 0.5 m/s slow at the apex.
                    # And only what it is early by more than 0.05 s. Since the speed at the
                    # turn-in is planned for (above), the ego that is a little early comes up to
                    # the defender more slowly and the one that is a little late faster: out of
                    # the corner they are the same (19 of 20 passes in front with 0.03 s, 19 of
                    # 20 with 0.08 s, the same 0.56 m behind in the middle). A margin to the
                    # side of early is what an ego needs whose idea of the defender is off: the
                    # first time behind a car, 0.05 too high in its corner_slow is 0.07 s.
                    # (Without that plan the window was 0.05 s wide: nothing held at all, the ego
                    # was at the defender's tail before that car was out of the way, braked to
                    # 1.9 m/s 0.25 m wide of its line, and came out 1.3-1.5 m behind.)
                    early -= 0.05
                    hold = te_c - 0.6 if te_c > 0.8 else te_c
                    cap = None if early <= 0.0 else min(
                        max(int(np.searchsorted(clock, hold)) * f.ds, v_e * hold) / (hold + early), float(m['v_att'][ie]))
                else:
                    cap = self._att_hold(ie, ic, v_e, te_c + early - 0.1)
                if cap is not None:
                    self.v_cap = min(self.v_cap, max(cap, 0.6 * max(self.vo_f, 0.0)))

    def _att_hold(self, ie, i_to, v_e, t_want):
        """the speed to hold on the way into the corner so that the ego is at waypoint i_to
        t_want s from now: that speed (or the line's, where the line is slower) down to the
        line's slowest point, from there the line's speeds again, gaining speed as the car can.
        None: no speed limit needed (past the slowest point, or the time is not longer than the
        fastest way takes)."""
        m, f = self.sb_model, self.f
        k = np.arange((i_to - ie) % f.n + 1)
        idx = (ie + k) % f.n
        v_line = m['v_att'][idx]
        v = np.minimum(v_line, np.sqrt(max(v_e, 0.5) ** 2 + 2.0 * self.ego_accel * k * f.ds))
        i_min = int(np.argmin(v_line))
        if i_min < 3:
            return None
        seg = m['dt_att'][idx[:-1]] * v_line[:-1]            # the way per waypoint
        lag = 0.6 * max(self.react_time - 0.1, 0.0)

        def clock(v_h):
            vp = v.copy()
            vp[:i_min + 1] = np.minimum(vp[:i_min + 1], v_h)
            vp[i_min + 1:] = np.minimum(vp[i_min + 1:], np.sqrt(
                vp[i_min] ** 2 + 2.0 * self.ego_accel * (k[i_min + 1:] - i_min) * f.ds))
            return float(np.sum(seg / np.maximum(vp[:-1], 0.3))) + lag

        lo, hi = 0.5, float(np.max(v[:i_min + 1]))
        if clock(hi) >= t_want:
            return None
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if clock(mid) > t_want:
                lo = mid
            else:
                hi = mid
        return hi

    def _sb_clear_time(self, c, s_e, d_e, v_e, tr, v_o):
        """[s] until the ego (on the late-apex line) and the defender (on its line) are a car's
        width apart sideways; None if not within 1.2 s, or the car ahead is not on the
        defender's line (the line model). The defender as sb_predict sees it (out of its apex
        it gains speed); the ego at the speed it has, up to the line's.
        (With both at the speed of the moment, a defender that was accelerating out of its apex
        was expected to stay in the way for longer than it did: the cap behind it was 0.3-0.5
        m/s too low at the apex, and with the car's delays the ego dropped under even that.)"""
        m, f = self.sb_model, self.f
        if m is None:
            return None
        io, ie = int(tr.s / f.ds) % f.n, int(s_e / f.ds) % f.n
        err_o, err_e = tr.d - float(m['d_def'][io]), d_e - float(m['d_att'][ie])
        if abs(err_o) > 0.4:
            return None
        taus = np.arange(0.0, 1.21, 0.1)
        pred = self.sb_predict(taus)
        s_a = s_e
        for k, tau in enumerate(taus):
            if pred is not None:
                d_o = float(pred[1][k])
            else:
                d_o = float(m['d_def'][int((tr.s + v_o * tau) / f.ds) % f.n]) + err_o
            if k:
                s_a += min(max(v_e, 0.0) + self.ego_accel * tau, float(m['v_att'][int(s_a / f.ds) % f.n])) * 0.1
            d_a = float(m['d_att'][int(s_a / f.ds) % f.n]) + err_e
            if c['inside'] * (d_a - d_o) >= CAR_WIDTH + 0.1:
                return float(tau)
        return None

    def sb_predict(self, times):
        """SWITCHBACK: where the defender will be at `times` [s from now] if it drives the
        defender's line of this corner (the line model), (s, d) arrays; None if it is not on
        that line (more than 0.5 m off it) or there is no model. Its early apex takes it from
        the inside wall to the outside one within a second: predicted on the offset it has now,
        it is in the way of the cut-back and gone by the time the ego gets there."""
        m, tr, f = self.sb_model, self.target, self.f
        if self.state != self.SWITCHBACK or m is None or tr is None:
            return None
        io = int(tr.s / f.ds) % f.n
        err = tr.d - float(m['d_def'][io])
        if abs(err) > 0.5:
            return None
        # (its line's speeds for a car as slow in corners as it has been seen to be, if known:
        # with the model's speeds scaled by what it drives at the apex, it was predicted to
        # leave the corner that much slower too, and MPPI braked for a car that pulls away)
        prof = self._def_profile()
        v_line = m['v_def'] if prof is None else prof[0]
        s, d, ratio = np.empty(len(times)), np.empty(len(times)), max(tr.vs, 0.0) / max(float(v_line[io]), 0.5)
        ratio = float(np.clip(ratio, 0.6, 1.4))
        s_k, t_k = tr.s, 0.0
        for k, t in enumerate(times):
            i = int(s_k / f.ds) % f.n
            s_k += float(v_line[i]) * ratio * (t - t_k)
            t_k = t
            s[k], d[k] = s_k, float(m['d_def'][int(s_k / f.ds) % f.n]) + err
        return s % f.length, d

    def sb_offsets(self, o_att, s_e, d_e, v):
        """SWITCHBACK after the turn-in: the late-apex line (o_att, its offsets from the raceline),
        moved further to the inside where the defender will be when the ego gets there, so that
        the ego comes out of the corner lat_sep next to that car and not behind it. The late-apex
        line and the defender's line both end on the raceline; next to each other the cars cannot.
        None: the late-apex line as it is."""
        if self.state != self.SWITCHBACK or not self.sb_exit or self.target is None:
            return None
        f, side, tr = self.f, self.corner['inside'], self.target
        s_wp = np.arange(f.n) * f.ds
        ahead = np.maximum(f.wrap(s_wp - s_e), 0.0)
        g = f.wrap(s_wp - (tr.s + tr.vs * ahead / max(v, 1.0)))     # station relative to the car, then
        k = max(1.0, v / 4.0)
        w = np.where(g < 0.0, _smoothstep((g + 1.2 + 1.8 * k) / (1.8 * k)), 1.0 - _smoothstep((g - 1.6) / (3.0 * k)))
        # A defender coming back from the outside is moving towards the ego's lane: where will it
        # be in 0.4 s? On its line (the line model), if it is driving that; else by its sideways
        # speed now. (By its sideways speed alone, a car returning to the raceline at 1 m/s was
        # put 0.45 m further in than it ever came, and the ego's lane against the inside wall.)
        m = self.sb_model
        io = int(tr.s / f.ds) % f.n
        if m is not None and abs(tr.d - float(m['d_def'][io])) < 0.5:
            d_next = float(m['d_def'][int((tr.s + 0.4 * max(tr.vs, 0.0)) / f.ds) % f.n]) + tr.d - float(m['d_def'][io])
        else:
            d_next = tr.d + 0.4 * tr.vd
        # (a car's width and a hand: next to it out of a corner, not lat_sep as on a straight)
        lane = side * max(side * tr.d, side * d_next) + side * (self.min_lat_sep + 0.05)
        extra = side * np.maximum(side * (lane - o_att), 0.0) * w
        if float(np.max(np.abs(extra))) < 0.05:
            # the line is far enough from the car as it is: drive it as it is (re-shaped from the
            # car's own position it gets bends of its own, 0.4 m/s out of the corner for nothing)
            return None
        # from where the car is relative to the line, sideways no faster than it can follow
        extra = self.shape(extra, s_e, d_e - o_att[int(s_e / f.ds) % f.n], v=v)
        return self.clamp(o_att + extra)

    def _hold_inside(self, s_e, d_e, v_e, tr, gap, t):
        """right of way: the ego is next to the car (overlapping or ahead), on the inside of the
        corner ahead, and faster (or its nose is already in front). Then the corner is the ego's:
        it keeps its line beside the car and its speed -- no following, no giving the pass up --
        and the other car is the one that has to leave room. Before this rule the ego braked
        every time the car on the outside started to close the door, and gave the place back."""
        if not self.claim_on:
            return False
        f = self.f
        side = 1 if d_e > tr.d else -1                      # the ego is on this side of the car
        k = f.kappa[f.window(s_e, s_e + 8.0)]
        k_big = float(k[int(np.argmax(np.abs(k)))])
        inside = int(np.sign(k_big)) if abs(k_big) > 0.25 else 0   # inside of the corner ahead (0: none)
        # Really next to it: half a car of overlap and the bodies clear of each other. (With
        # "within 0.8 m behind and 0.25 m to the side" the ego claimed the corner from behind the
        # other car's inside rear wheel; the car turned in to its apex and they touched.)
        beside = gap < self.claim_gap and abs(d_e - tr.d) > self.beside_sep
        if not (beside and side == inside and (v_e > tr.vs + self.claim_dv or gap < 0.0)):
            return False
        self.claim = True
        self.claim_ahead = gap < 0.0     # nose in front: the other car is the one to leave room
        if self.state != self.PASS:
            self.t_start = t
        self.t_pass = t
        # stay beside it: as far apart as now (at least half a car more than touching), inside the track
        idx = f.window(tr.s - 0.3, tr.s + 1.5)
        wall = float(np.min(f.w_left[idx] if side > 0 else f.w_right[idx])) - 0.5 * CAR_WIDTH - self.wall_margin
        sep = float(np.clip(abs(d_e - tr.d), self.min_lat_sep - 0.1, self.lat_sep))
        self.d_pass = side * min(side * (tr.d + side * sep), wall)
        self._set(self.PASS, side, tr, t, f'holding the inside ({"left" if side > 0 else "right"}), gap {gap:+.1f} m')
        return True

    def _dive(self, s_e, d_e, v_e, tr, gap, t):
        """Added (dive_out > 0): the car ahead has left the raceline to the OUTSIDE of a tight corner (a
        hairpin taken wide: it is dive_out m or more outside of the raceline where |kappa| >= dive_kappa,
        or will be within dive_look m). The raceline is the inside line there (it runs along the apex),
        and it is free: the ego stays on it and stops following -- no speed cap of the car ahead, only
        dive_dv m/s faster than that car while the ego is still behind it. A pass does not start in a
        corner otherwise ('ego in corner', 'bend ahead', 'no stretch': those are about moving OUT of the
        line next to a car; here the ego does not leave its line).
        Next to the car on the inside, _hold_inside (before this) keeps the place. The dive ends when the
        car ahead comes back to within dive_out - 0.2 m of the raceline while the ego is still behind it
        (FOLLOW again, with its cap), or at the end of the corner (the rules for a running pass take
        over). NOT driven on the car."""
        was, self.dive = self.dive and tr is self.target and self.state == self.PASS, False
        if self.dive_out <= 0.0:
            return False
        f = self.f
        k = f.kappa[f.window(tr.s - 1.0, tr.s + self.dive_look)]
        k_big = float(k[int(np.argmax(np.abs(k)))])
        if abs(k_big) < self.dive_kappa:
            return False
        inside = int(np.sign(k_big))
        out = -inside * tr.d                       # the car ahead: this far outside of the raceline
        if was:
            ok = out >= self.dive_out - 0.2 or gap < CAR_LENGTH
        else:
            # from behind it, on the ego's own line, with the car not on its way back in, and not
            # straight after a pass or a dive that was given up
            ok = (out >= self.dive_out and CAR_LENGTH < gap < self.dive_gap and abs(d_e) < 0.35
                  and inside * tr.vd < 0.5 and t - self.t_block > self.cooldown)
        if not ok:
            if was:   # the door is closing and the ego is not next to the car: behind it again
                self.t_block = t
                self.passes_given_up += 1
                self._set(self.FOLLOW, 0, tr, t, f'dive given up: the car is {out:+.2f} m outside, gap {gap:+.1f} m')
            return False
        if not was:
            self.t_pass = self.t_start = t
            self.passes += 1
            self.dives += 1
            self.switched = False
        self.dive = True
        self.d_pass = 0.0                          # the raceline
        if gap > 0.0:
            self.v_cap = max(tr.vs, self.vo_f) + self.dive_dv
        self._set(self.PASS, inside, tr, t,
                  f'dive inside ({"left" if inside > 0 else "right"}): the car is {out:.2f} m outside, gap {gap:+.1f} m')
        return True

    def _kappa_limits(self, pace):
        """how much curvature of the raceline the cars may be side by side on, per waypoint and
        side {+1: left, -1: right}.

        The fixed limit (pass_kappa) is right for two cars at the limit of grip. Behind a slow car
        nobody is: next to a 0.6x car the ego needs a third of the grip the raceline's speed there
        uses, and it still followed it down a straight with a meter of room on both sides because
        the stretch ended in a bend of kappa 0.46. So: the speed the ego passes at there (the
        other car's, pace x the raceline's, plus pass_dv) may use grip_use of the lateral
        acceleration a_lat. On the inside of a corner up to kappa_inside (the line next to the
        car is tighter than the raceline, and the car turns no tighter than it can steer): moving
        up on the inside into a corner is the pass, the corner is then the ego's (_hold_inside).
        On the outside only around a car slower than slow_pace.

        grip_use = 0 (the default) turns all of this off: pass_kappa everywhere. With 0.7 the ego
        did pass a 0.6x car on the inside into the first hairpin, and in the same tests a pass
        into a corner was given up 0.7 m behind a 0.5x car at +1 m/s: full braking, a swerve, the
        wall. Not before giving a pass up is safe at any moment."""
        f = self.f
        v_line = f.wps[:, 3]
        v_pass = np.minimum(v_line, pace * v_line + self.pass_dv)
        grip = self.grip_use * self.a_lat / np.maximum(v_pass, 0.5) ** 2
        inside = np.sign(f.kappa)
        out = {}
        for side in (1, -1):
            cap = np.where(inside == side, self.kappa_inside, 1.0 if pace < self.slow_pace else self.pass_kappa)
            out[side] = np.maximum(self.pass_kappa, np.minimum(cap, grip))
        return out

    def _opp_side(self, tr, side, idx):
        """how far to `side` (+1 left, -1 right) the car ahead will be at the waypoints idx: where
        it is now, or further that way where its line goes there -- for a car that has been seen
        on the defender's line (the line model) in the last 40 s. A car that covered the inside
        of the last corners covers it at the next one. (Levine, continuous laps with the car's
        delays: 5 m before a corner the car ahead was on the raceline, the inside was "open",
        0.78 m of room; the pass started, the car turned in to its early apex, and the ego was
        between it and the inside wall: two contacts in four runs.)"""
        m = self.sb_model
        if m is None or not self.def_predict or self.t_last - self.def_seen > 40.0:
            return side * tr.d
        return np.maximum(side * tr.d, side * (m['d_def'][idx] + tr.d - float(m['d_def'][int(tr.s / self.f.ds) % self.f.n])))

    def _open_stretch(self, tr, side, s_from, span, need, kap_max, search):
        """the first `span` m of the opponent's path, starting at station s_from or up to `search` m
        after it, with `need` m of room on `side` of the car and no corner (|kappa| < kap_max, a
        value per waypoint).
        Returns (how much later than s_from it starts [m], smallest room in it [m], how long
        the open run goes on from there [m], looking 6 m past the stretch, and whether what ends
        the run is a corner with `side` as its inside) or None."""
        f = self.f
        idx = f.window(s_from, s_from + search + span + 6.0)
        w = (f.w_left[idx] if side > 0 else f.w_right[idx]) - self._opp_side(tr, side, idx)
        no_room, corner = w < need, np.abs(f.kappa[idx]) >= kap_max[idx]
        bad = np.r_[0, np.cumsum(no_room | corner)]
        m = min(int(np.ceil(span / f.ds)) + 1, len(idx))
        free = np.nonzero(bad[m:] - bad[:-m] == 0)[0]
        free = free[free * f.ds <= search + 1e-6]
        if self.sb_model is not None and self.def_predict and self.t_last - self.def_seen <= 40.0 and no_room.any():
            # Behind a car that covers the inside of corners, a stretch that opens only AFTER it
            # has closed this side (its early apex) is not one to wait for next to it: the ego
            # would be on that side when it comes over. (Levine: "opens in 1.7 m", the room
            # behind the defender's apex of the next corner; the ego moved to the inside at
            # once, the defender turned in, and the ego braked to 1 m/s at the apex.)
            free = free[free <= int(np.argmax(no_room))]
        if len(free) == 0:
            return None
        i = int(free[0])
        end = np.nonzero(bad[i + 1:] > bad[i])[0]              # where the open run ends
        j = int(end[0]) if len(end) else len(idx)              # first point that is not open
        inside_end = bool(j < len(idx) and corner[i + j] and not no_room[i + j]
                          and np.sign(f.kappa[idx[i + j]]) == side)
        return i * f.ds, float(np.min(w[i:i + m])), j * f.ds if len(end) else 99.0, inside_end

    def _can_finish(self, win, gap, t_a, v_e, v_o, v_free, slack, t_out=0.0):
        """A pass has to END somewhere safe: can the ego be there before the open stretch (win,
        of _open_stretch) is over? Safe is: its nose in front of the other car (then the place
        is taken), or, where the stretch ends at a corner with the ego on the inside, really next
        to the car (then the corner is the ego's, _hold_inside). Anywhere else next to the car
        when the room or the straight runs out leaves only full braking and a swerve: that is
        how the car ended against the wall twice."""
        if win is None:
            return False
        delay, _, run, inside_end = win
        t_end = t_a + (delay + run - 0.6) / max(v_o, 0.3)          # the opponent at the end of the run
        g_ok = self.claim_gap - 0.05 if inside_end else -0.3
        return t_out + self._time_to_gain(gap - g_ok, v_e, v_o, v_free) <= slack * t_end

    def _why_closed(self, tr, side, s_from, span, need, kap_max):
        """what is in the way of a pass on `side` over the stretch from s_from: 'room 0.42 m',
        'corner 0.94' (the curvature over the limit there) or both"""
        f = self.f
        idx = f.window(s_from, s_from + span)
        room = float(np.min((f.w_left[idx] if side > 0 else f.w_right[idx]) - self._opp_side(tr, side, idx)))
        over = np.abs(f.kappa[idx]) >= kap_max[idx]
        why = ([f'room {room:.2f} m'] if room < need else []) \
            + ([f'corner {float(np.max(np.abs(f.kappa[idx])[over])):.2f}'] if over.any() else [])
        return ' + '.join(why) if why else 'later only'

    def _time_to_gain(self, dist, v_e, v_o, v_free):
        """time [s] for the ego to gain `dist` m on a car driving v_o, accelerating with ego_accel
        from v_e up to v_free (what the raceline allows here); inf if it never does"""
        if dist <= 0.0:
            return 0.0
        a = self.ego_accel
        t1 = max(v_free - v_e, 0.0) / a                      # end of the acceleration
        gain1 = (v_e - v_o) * t1 + 0.5 * a * t1 ** 2
        if gain1 >= dist:                                    # reached while still accelerating
            b = v_e - v_o
            return (-b + np.sqrt(max(b * b + 2.0 * a * dist, 0.0))) / a
        dv = max(v_free, v_e) - v_o
        return t1 + (dist - gain1) / dv if dv > 1e-3 else np.inf

    def _pass_line(self, tr, side, room):
        """Frenet d to pass at: lat_sep next to the opponent, less if the wall is closer"""
        sep = min(self.lat_sep, room - 0.5 * CAR_WIDTH - self.wall_margin)
        return tr.d + side * max(sep, self.min_lat_sep - 0.1)

    def _set(self, state, side, target, t, info):
        self.changed = (state != self.state or side != self.side
                        or (state == self.FOLLOW and info.split(' (')[0] != self.info.split(' (')[0]))
        self.state, self.side, self.target, self.info = state, side, target, info
        if state != self.FOLLOW:
            self.keep = None

    def ref_offsets(self, s_ref, t_ref, v=4.0):
        """sideways shift [m] of reference points at stations s_ref reached after t_ref seconds:
        full shift from 1.2 m behind to 1.2 m ahead of where the opponent will be then, blended
        to the raceline over the 1.8 m before and after"""
        if self.state != self.PASS or self.target is None:
            return np.zeros(len(s_ref))
        tr = self.target
        g = self.f.wrap(np.asarray(s_ref) - (tr.s + tr.vs * np.asarray(t_ref)))
        k = max(1.0, v / 4.0)      # the blends as long in time at any speed (they were made at 4 m/s)
        w = np.where(g < 0.0, _smoothstep((g + 1.2 + 1.8 * k) / (1.8 * k)), 1.0 - _smoothstep((g - 1.6) / (3.0 * k)))
        return self.clamp(w * self.d_pass, (np.asarray(s_ref) / self.f.ds).astype(int) % self.f.n)

    def shape(self, o, s_e, d_e, slope=0.2, soften=1.5, v=None):
        """offsets of a passing line (one per waypoint) made drivable at speed: the line leaves
        the car's own sideways position d_e, and moves sideways by at most `slope` m per m in
        either direction -- it starts to come back early enough for where it has to be back (in
        front of the other car, or where the wall closes in) -- with the corners rounded over
        `soften` m. The sideways move of 0.6 m used to come back within 1.8 m: a bend of its own
        that the car may take at 2.1 m/s, slower than a 0.7x opponent drives on the straight."""
        f = self.f
        if v is not None:
            # about 0.7 m/s sideways: 0.2 m per m at 3.5 m/s (more than that the tires do not hold
            # while accelerating), up to 0.35 behind a slow car, where 0.2 took 1.3 s to get out
            # (0.7 m/s sideways at any speed: with 0.2 m per m as the least, the line moved over at
            # 1.2 m/s at 6 m/s, a bend its own speed profile takes at 4.3 m/s, on a straight)
            slope = float(np.clip(0.7 / max(v, 0.5), 0.1, 0.35))
            soften = soften * max(1.0, v / 4.0)
        n, i0 = f.n, int(s_e / f.ds) % f.n
        m = n // 2                                    # the half of the lap ahead of the car
        u = np.roll(np.asarray(o, dtype=float), -i0)[:m]
        sign = 1.0 if u[int(np.argmax(np.abs(u)))] >= 0.0 else -1.0
        u, k, a = sign * u, slope * f.ds * np.arange(m), sign * d_e
        u = np.minimum.accumulate(u - k) + k                       # rises by at most `slope`
        u = (np.minimum.accumulate((u + k)[::-1])[::-1]) - k       # and falls by at most `slope`
        u = np.clip(u, a - k, a + k)                               # from where the car is
        # rounded corners. Before the car the line continues straight (padded with the car's own
        # position): a corner AT the car is a bend the speed profile brakes for, on every step
        w = max(1, int(0.5 * soften / f.ds))
        u = np.convolve(np.r_[np.full(w, a), u, np.full(w, u[-1])], np.ones(2 * w + 1) / (2 * w + 1), mode='valid')
        out = np.zeros(n)
        out[:m] = sign * u
        # behind the car: its own position for 2 m, then back to the raceline over 3 m (what is
        # behind is not driven, but a jump there is a bend for the speed profile just as well)
        back = f.ds * np.arange(1, n - m + 1)[::-1]                # distance behind, per point
        out[m:] = d_e * (1.0 - _smoothstep((back - 2.0) / 3.0))
        return self.clamp(np.roll(out, i0))

    def clamp(self, o, idx=None):
        """sideways offsets (one per waypoint, or at waypoint indices idx) kept inside the track:
        the car's side wall_margin off the wall at every station. Without it the passing line
        went 0.48 m to the right where the wall is 0.5 m from the raceline; the car would not
        follow it there, stayed behind the opponent and lost the straight."""
        f = self.f
        hi = np.maximum(f.w_left - 0.5 * CAR_WIDTH - self.wall_margin, 0.0)
        lo = -np.maximum(f.w_right - 0.5 * CAR_WIDTH - self.wall_margin, 0.0)
        if idx is not None:
            hi, lo = hi[idx], lo[idx]
        return np.clip(o, lo, hi)
