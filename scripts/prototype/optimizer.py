"""Sampled MPPI rollout and softmin update."""

from dataclasses import dataclass, field
from time import perf_counter_ns

import numpy as np

from .dynamics import Vehicle, advance_components, wrap_angle


@dataclass(frozen=True)
class Weights:
    position: float = 7.0
    heading: float = 2.0
    speed: float = 2.5
    acceleration: float = 0.04
    steering: float = 0.10
    acceleration_change: float = 0.03
    steering_change: float = 1.6
    terminal: float = 2.0

    def __post_init__(self):
        if any(not np.isfinite(w) or w < 0 for w in vars(self).values()):
            raise ValueError("cost weights must be finite and nonnegative")


@dataclass(frozen=True)
class MPPIConfig:
    dt: float = 0.05
    horizon: int = 20
    samples: int = 512
    temperature: float = 2.0
    acceleration_noise: float = 1.4
    steering_noise: float = 0.17
    vehicle: Vehicle = field(default_factory=Vehicle)
    weights: Weights = field(default_factory=Weights)

    def __post_init__(self):
        if self.horizon < 1 or self.samples < 2:
            raise ValueError("horizon must be positive and samples must be at least two")
        positive = (self.dt, self.temperature, self.acceleration_noise, self.steering_noise)
        if any(not np.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("step time, temperature and sampling noise must be positive and finite")


def rollout_cost(state, controls, reference, previous, config):
    """Score bounded controls shaped (samples, horizon, 2) in one batch."""
    weights = config.weights
    current = state
    last_accel, last_steer = previous
    score = np.zeros(len(controls))
    for k, (ref_x, ref_y, ref_yaw, ref_speed) in enumerate(reference):
        accel, steer = controls[:, k, :].T
        current = advance_components(current, (accel, steer), config.dt, config.vehicle)
        x, y, yaw, speed = current
        tracking = (
            weights.position * ((x - ref_x) ** 2 + (y - ref_y) ** 2)
            + weights.heading * wrap_angle(yaw - ref_yaw) ** 2
            + weights.speed * (speed - ref_speed) ** 2
        )
        score += (
            tracking
            + weights.acceleration * accel ** 2
            + weights.steering * steer ** 2
            + weights.acceleration_change * (accel - last_accel) ** 2
            + weights.steering_change * (steer - last_steer) ** 2
        )
        last_accel, last_steer = accel, steer
    return score + weights.terminal * tracking


@dataclass(frozen=True)
class SolverResult:
    controls: np.ndarray
    effective_samples: float
    rollout_ms: float


class MPPI:
    def __init__(self, config, seed=0, scorer=rollout_cost):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.scorer = scorer

    def solve(self, state, reference, nominal, previous):
        cfg = self.config
        noise = self.rng.standard_normal((cfg.samples, cfg.horizon, 2))
        noise *= (cfg.acceleration_noise, cfg.steering_noise)
        noise[0] = 0
        candidates = cfg.vehicle.clip_controls(nominal + noise)
        start = perf_counter_ns()
        scores = self.scorer(state, candidates, reference, previous, cfg)
        rollout_ms = (perf_counter_ns() - start) / 1e6
        if not np.isfinite(scores).all():
            raise FloatingPointError("MPPI rollout produced a non-finite cost")
        weights = np.exp(-(scores - np.min(scores)) / cfg.temperature)
        weights /= np.sum(weights)
        controls = np.einsum("n,nhi->hi", weights, candidates)
        return SolverResult(cfg.vehicle.clip_controls(controls),
                            float(1.0 / np.sum(weights * weights)), rollout_ms)
