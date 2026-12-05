"""Stateful orchestration shared by offline tests and future ROS adapters."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .dynamics import advance
from .optimizer import MPPI, MPPIConfig, rollout_cost


@dataclass(frozen=True)
class ControlStep:
    acceleration: float
    steering: float
    speed_command: float
    station: float
    cross_track_error: float
    reference: np.ndarray
    effective_samples: float
    rollout_ms: float
    step_ms: float


class Controller:
    def __init__(self, raceline, config=None, speed_limit=3.0, seed=0, scorer=rollout_cost):
        self.config = config or MPPIConfig()
        if not np.isfinite(speed_limit) or not 0 < speed_limit <= self.config.vehicle.max_speed:
            raise ValueError("speed limit must be positive and within vehicle limits")
        self.raceline = raceline
        self.speed_limit = speed_limit
        self.solver = MPPI(self.config, seed=seed, scorer=scorer)
        self.reset()

    def reset(self):
        """Discard warm start and previous command after a discontinuous pose."""
        self.nominal = np.zeros((self.config.horizon, 2))
        self.previous = np.zeros(2)

    def step(self, state):
        start = perf_counter_ns()
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (4,) or not np.isfinite(state).all() or state[3] < 0:
            raise ValueError("state must be finite [x, y, yaw, forward speed]")
        cfg = self.config
        station, error = self.raceline.project(state[:2])
        reference = self.raceline.horizon(station, cfg.horizon, cfg.dt, self.speed_limit)
        solved = self.solver.solve(state, reference, self.nominal, self.previous)
        action = solved.controls[0].copy()
        speed = advance(state, action, cfg.dt, cfg.vehicle)[3]
        self.previous = action
        self.nominal[:-1] = solved.controls[1:]
        self.nominal[-1] = solved.controls[-1]
        return ControlStep(
            float(action[0]), float(action[1]), min(float(speed), self.speed_limit),
            station, error, reference, solved.effective_samples, solved.rollout_ms,
            (perf_counter_ns() - start) / 1e6,
        )
