"""Yaw model shared by both NumPy and JAX callers."""


def yaw_rate(v, delta, cfg, xp):
    """Added: the yaw rate [rad/s] of the model at speed v with the steering angle delta. The bicycle model
    v tan(delta) / WB x the gain of the side; with UNDERSTEER_K the wheelbase grows with v^2; with
    UNDERSTEER_AY the lateral acceleration saturates. xp: jnp (rollouts) or np (latency prediction, detour)"""
    gain = xp.where(delta > 0.0, cfg.YAW_GAIN_LEFT, cfg.YAW_GAIN_RIGHT)
    w = gain * v * xp.tan(delta) / (cfg.WB + cfg.UNDERSTEER_K * v * v)
    if cfg.UNDERSTEER_AY > 0.0:
        x = v * w / cfg.UNDERSTEER_AY
        small = xp.abs(x) < 1e-3
        w = w * xp.where(small, 1.0, xp.tanh(x) / xp.where(small, 1.0, x))
    return w
