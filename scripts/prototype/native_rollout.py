"""Optional CPU scorer. ROS and the optimizer stay in Python."""

import ctypes
from pathlib import Path

import numpy as np


class _RolloutConfig(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_double)
        for name in (
            "dt", "wheelbase", "max_speed", "position", "heading", "speed",
            "acceleration", "steering", "acceleration_change", "steering_change", "terminal",
        )
    ]

    @classmethod
    def from_config(cls, config):
        weights = config.weights
        return cls(
            config.dt, config.vehicle.wheelbase, config.vehicle.max_speed,
            weights.position, weights.heading, weights.speed, weights.acceleration,
            weights.steering, weights.acceleration_change, weights.steering_change,
            weights.terminal,
        )


def load_scorer(library):
    native = ctypes.CDLL(str(Path(library).resolve()))
    kernel = native.f1tenth_mppi_stack_rollout_costs
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    kernel.argtypes = [
        ctypes.c_size_t, ctypes.c_size_t, f64, f64, f64, f64,
        ctypes.POINTER(_RolloutConfig), f64,
    ]
    kernel.restype = None

    def score(state, controls, reference, previous, config):
        state = np.require(state, dtype=np.float64, requirements=("C", "A"))
        controls = np.require(controls, dtype=np.float64, requirements=("C", "A"))
        reference = np.require(reference, dtype=np.float64, requirements=("C", "A"))
        previous = np.require(previous, dtype=np.float64, requirements=("C", "A"))
        if (
            controls.ndim != 3 or controls.shape[2] != 2 or controls.shape[1] == 0
            or state.shape != (4,) or previous.shape != (2,)
            or reference.shape != (controls.shape[1], 4)
        ):
            raise ValueError("rollout inputs must be state (4,), controls (N,H,2), reference (H,4), previous (2,)")
        count, horizon = controls.shape[:2]
        out = np.empty(count)
        params = _RolloutConfig.from_config(config)
        kernel(count, horizon, state, controls, reference, previous, ctypes.byref(params), out)
        return out

    return score
