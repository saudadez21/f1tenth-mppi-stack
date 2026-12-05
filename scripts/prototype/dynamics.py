"""Forward-only rear-axle bicycle model, with SI units."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Vehicle:
    wheelbase: float = 0.33
    max_speed: float = 8.0
    min_acceleration: float = -3.5
    max_acceleration: float = 2.5
    max_right_steering: float = 0.38
    max_left_steering: float = 0.41

    def __post_init__(self):
        if not all(np.isfinite(value) for value in vars(self).values()):
            raise ValueError("vehicle limits must be finite")
        if self.wheelbase <= 0 or self.max_speed <= 0:
            raise ValueError("wheelbase and max speed must be positive")
        if not self.min_acceleration < 0 < self.max_acceleration:
            raise ValueError("acceleration bounds must include zero")
        if not all(0 < angle < np.pi / 2
                   for angle in (self.max_right_steering, self.max_left_steering)):
            raise ValueError("steering bounds must be between zero and pi/2")

    def clip_controls(self, controls):
        return np.clip(
            controls,
            (self.min_acceleration, -self.max_right_steering),
            (self.max_acceleration, self.max_left_steering),
        )


def advance(state, control, dt, vehicle):
    """One Euler step for [x, y, yaw, speed] and [acceleration, steering]."""
    return np.stack(
        advance_components(np.moveaxis(state, -1, 0), np.moveaxis(control, -1, 0), dt, vehicle),
        axis=-1,
    )


def advance_components(state, control, dt, vehicle):
    """Advance scalar or batched components without materializing a state matrix."""
    x, y, yaw, speed = state
    acceleration, steering = control
    return (
        x + dt * speed * np.cos(yaw),
        y + dt * speed * np.sin(yaw),
        yaw + dt * speed * np.tan(steering) / vehicle.wheelbase,
        np.clip(speed + dt * acceleration, 0.0, vehicle.max_speed),
    )


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))
