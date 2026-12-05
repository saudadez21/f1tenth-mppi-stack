"""JAX bicycle rollout, costs, sampling and MPPI updates."""

from functools import partial
import os

import jax
import jax.numpy as jnp

from .vehicle_model import yaw_rate

jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/f1tenth_mppi_stack/jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)


def dynamics(x, u, cfg):
    """
    Kinematic bicycle model f(x, u) of a single state (README Section II.a)
    Use jnp instead of np or math so JAX can trace it.
    :param x: state [p_x, p_y, yaw, v], shape (NX,)
    :param u: input [a, delta], shape (NU,)
    :param cfg: MPPIConfig, cfg.WB is the wheelbase
    :return: dx/dt, shape (NX,)
    """
    # TODO: fill in the kinematic model
    yaw, v = x[2], x[3]
    a, delta = u[0], u[1]
    # added: per-side yaw gain, understeer (yaw_rate(); all off = the bicycle model as it was)
    return jnp.stack([
        v * jnp.cos(yaw),
        v * jnp.sin(yaw),
        yaw_rate(v, delta, cfg, jnp),
        a,
    ])


def step_euler(x, u, cfg):
    """
    Forward Euler step: x_{k+1} = x_k + f(x_k, u_k) * DT (README Section II.b.i)
    :return: next state, shape (NX,)
    """
    # TODO: fill in the Euler step
    return x + dynamics(x, u, cfg) * cfg.DT


def step_rk4(x, u, cfg):
    """
    Bonus: Runge-Kutta 4 step (README Section II.b.ii)
    :return: next state, shape (NX,)
    """
    # TODO: fill in the RK4 step
    dt = cfg.DT
    k1 = dynamics(x, u, cfg)
    k2 = dynamics(x + 0.5 * dt * k1, u, cfg)
    k3 = dynamics(x + 0.5 * dt * k2, u, cfg)
    k4 = dynamics(x + dt * k3, u, cfg)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def step(x, u, cfg):
    """
    Discretized dynamics F(x, u): the state after DT, holding u constant
    """
    if cfg.INTEGRATOR == "rk4":
        return step_rk4(x, u, cfg)
    return step_euler(x, u, cfg)


def simulate(x0, U, cfg):
    """
    Simulate one control sequence from x0
    :param x0: initial state, shape (NX,)
    :param U: control sequence u_0 ... u_{H-1}, shape (H, NU)
    :return: states x_0 ... x_H, shape (H+1, NX), starting with x0
    """
    # TODO: apply step() H times. A for loop works, but jax.lax.scan compiles
    #       much faster: jax.lax.scan(f, x0, U) calls carry, out = f(carry, u)
    #       for each row u of U and returns the last carry and the stacked outs
    x0 = jnp.asarray(x0, dtype=jnp.float32)

    def f(x, u):
        x_next = step(x, u, cfg)
        return x_next, x_next

    _, xs = jax.lax.scan(f, x0, U)
    return jnp.concatenate([x0[None, :], xs], axis=0)


def rollout(x0, U, cfg):
    """
    Simulate all T sampled control sequences from x0, in parallel
    :param x0: initial state, shape (NX,)
    :param U: sampled control sequences, shape (T, H, NU)
    :return: states, shape (T, H+1, NX)
    """
    # TODO: vectorize simulate() over the first axis of U with jax.vmap
    #       (its in_axes say which axis of each argument to map over, None for none)
    # cfg is a static Python object, so it is closed over instead of passed to vmap
    return jax.vmap(lambda Uk: simulate(x0, Uk, cfg), in_axes=0)(U)


def cost(X, U, ref, cfg):
    """
    Cost of each step of one trajectory (README Section III.a): c[t] is the cost
    of applying u_t and reaching x_{t+1}
        c[t] = (x_{t+1} - ref_{t+1})^T Q (x_{t+1} - ref_{t+1})   (Qf for the last step)
             + u_t^T R u_t
             + (u_t - u_{t-1})^T Rd (u_t - u_{t-1})              (from t = 1)
    :param X: states x_0 ... x_H, shape (H+1, NX)
    :param U: inputs u_0 ... u_{H-1}, shape (H, NU)
    :param ref: reference states, shape (H+1, NX)
    :return: c, shape (H,)
    """
    # TODO: Q, Qf, R and Rd are diagonal: e^T Q e = sum(jnp.array(cfg.Q) * e**2)
    # TODO: wrap the heading error to [-pi, pi]
    # TODO: add your own penalties if you want, e.g. for going over cfg.MAX_SPEED
    H = U.shape[0]
    Q = jnp.array(cfg.Q)
    Qf = jnp.array(cfg.Qf)
    R = jnp.array(cfg.R)
    Rd = jnp.array(cfg.Rd)

    # state error of x_1 ... x_H, heading error wrapped to [-pi, pi]
    e = X[1:] - ref[1:]
    e = e.at[:, 2].set(jnp.arctan2(jnp.sin(e[:, 2]), jnp.cos(e[:, 2])))
    W = jnp.tile(Q, (H, 1)).at[H - 1].set(Qf)  # Q for t < H-1, Qf for the last step
    c = jnp.sum(W * e ** 2, axis=1)

    # input cost
    c = c + jnp.sum(R * U ** 2, axis=1)

    # input difference cost, from t = 1
    dU = U[1:] - U[:-1]
    c = c.at[1:].add(jnp.sum(Rd * dU ** 2, axis=1))

    # extra penalty: speed outside [MIN_SPEED, MAX_SPEED]
    v = X[1:, 3]
    c = c + cfg.SPEED_PENALTY * (jnp.maximum(v - cfg.MAX_SPEED, 0.0) ** 2
                                 + jnp.maximum(cfg.MIN_SPEED - v, 0.0) ** 2)

    # extra penalty: leaving the corridor around the reference path (keeps the car off the walls).
    # distance from each predicted position to the closest reference point
    d = jnp.min(jnp.linalg.norm(X[1:, None, :2] - ref[None, :, :2], axis=-1), axis=1)
    c = c + cfg.OFFTRACK_PENALTY * (d > cfg.OFFTRACK_DIST)
    return c


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step(key, U, x0, ref, cfg):
    """
    One MPPI update (README Section IV)
    :param key: JAX random key, a new one at every call
    :param U: mean control sequence, already warm started, shape (H, NU)
    :param x0: current state, shape (NX,)
    :param ref: reference states, shape (H+1, NX)
    :param cfg: MPPIConfig
    :return: the new mean control sequence, shape (H, NU),
             the sampled trajectories (for visualization), shape (T, H+1, NX),
             and the weights of the samples at each step, shape (T, H)
    For the covariance update (bonus), you may change the inputs and outputs.
    """
    # --------------------------------------------------------
    # TODO 1. Sample: T control sequences around U with noise of std cfg.U_STD
    #         (jax.random.normal(key, shape)), clipped to the input bounds.
    #         Bonus: sample from a truncated distribution instead of clipping

    # TODO 2. Simulate: roll out all T sequences from x0

    # TODO 3. Score: the cost of each step of each sample, c of shape (T, H)
    #         (vectorize cost() with jax.vmap), then the cost-to-go
    #         S[k, t] = c[k, t] + ... + c[k, H-1] (cumsum of the reversed steps)

    # TODO 4. Weight: for each step t, normalize S[:, t] to [0, 1] over the
    #         samples, (S - min) / (max - min + 1e-6), then take its softmax
    #         over the samples, w[:, t] = softmax(-S[:, t] / cfg.LAMBDA)

    # TODO 5. Update: U_new[t] = sum over the samples k of w[k, t] * u_k[t]
    #         Bonus: also update the covariance
    # --------------------------------------------------------
    # Steps 1-5 live in _mppi_update() so the covariance bonus (mppi_step_cov)
    # can reuse them; mppi_step keeps the skeleton's inputs and outputs.
    U_new, X, w, _ = _mppi_update(key, U, x0, ref, _prior_sigma(cfg), cfg)
    return U_new, X, w


# ---------------------------------------------------------------------------
# Added helpers for mppi_step (sampling, update, covariance bonus)
# ---------------------------------------------------------------------------
def _bounds(cfg):
    lo = jnp.array([cfg.MIN_ACCEL, cfg.MIN_STEER])
    hi = jnp.array([cfg.MAX_ACCEL, cfg.MAX_STEER])
    return lo, hi


def _prior_sigma(cfg):
    """Fixed covariance diag(U_STD^2) for every step, shape (H, NU, NU)"""
    return jnp.tile(jnp.diag(jnp.array(cfg.U_STD) ** 2)[None], (cfg.H, 1, 1))


def _sample(key, U, Sigma, cfg):
    """Step 1: T control sequences around U, shape (T, H, NU), inside the input bounds"""
    lo, hi = _bounds(cfg)
    U = jnp.clip(U, lo, hi)
    shape = (cfg.T, cfg.H, cfg.NU)
    if cfg.SAMPLING == "truncnorm":
        # Bonus: Gaussian truncated to [lo, hi] (per-channel std = sqrt(diag Sigma))
        std = jnp.maximum(jnp.sqrt(jnp.diagonal(Sigma, axis1=1, axis2=2)), 1e-6)  # (H, NU)
        z = jax.random.truncated_normal(key, (lo - U) / std, (hi - U) / std, shape)
        u = U + std * z
    else:
        # Gaussian N(U, Sigma_t) (Sigma_t may be full with the covariance bonus), then clip
        L = jnp.linalg.cholesky(Sigma + 1e-9 * jnp.eye(cfg.NU))  # (H, NU, NU)
        z = jax.random.normal(key, shape)
        u = U + jnp.einsum('hij,thj->thi', L, z)
    return jnp.clip(u, lo, hi)  # also guards against round-off for truncnorm


def obstacle_cost(X, obs, cfg):
    """
    Added: per-step obstacle cost of one trajectory, shape (H,)
    :param X: states x_0 ... x_H, shape (H+1, NX)
    :param obs: (dist, ox, oy) local grid from the scan: dist[r, c] = clearance [m] of the cell
                whose lower-left corner is (ox + c*res, oy + r*res)
    """
    dist, ox, oy = obs
    n = dist.shape[0]
    # car footprint = a few circles along the heading (one point would miss the corners)
    off = jnp.array(cfg.OBS_CIRCLES)                                   # (K,)
    px = X[1:, 0:1] + jnp.cos(X[1:, 2:3]) * off                        # (H, K)
    py = X[1:, 1:2] + jnp.sin(X[1:, 2:3]) * off
    c = jnp.floor((px - ox) / cfg.OBS_RES).astype(jnp.int32)
    r = jnp.floor((py - oy) / cfg.OBS_RES).astype(jnp.int32)
    inside = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    clr = dist[jnp.clip(r, 0, n - 1), jnp.clip(c, 0, n - 1)]
    clr = jnp.where(inside, clr, cfg.OBS_MARGIN)  # outside the grid: nothing seen, no cost
    clr = jnp.min(clr, axis=1)                    # the closest circle counts
    return cfg.OBS_HARD * (clr < cfg.OBS_RADIUS) \
        + cfg.OBS_SOFT * jnp.maximum(cfg.OBS_MARGIN - clr, 0.0) ** 2


def opponent_cost(X, opp, cfg):
    """
    Added (head-to-head): per-step cost of one trajectory against moving cars, shape (H,)
    :param X: states x_0 ... x_H, shape (H+1, NX)
    :param opp: predicted opponent poses [x, y, yaw, soft margin] at the same H+1 times, shape (OPP_MAX, H+1, 4);
                unused rows are far away. Unlike the scan grid this is time-indexed: where the
                other car WILL be when the ego gets there, not where it is now
    """
    off_e = jnp.array(cfg.OBS_CIRCLES) + cfg.EGO_CENTER                # (Ke,)
    ex = X[1:, 0:1] + jnp.cos(X[1:, 2:3]) * off_e                      # (H, Ke)
    ey = X[1:, 1:2] + jnp.sin(X[1:, 2:3]) * off_e
    off_o = jnp.array(cfg.OPP_CIRCLES)                                 # (Ko,)
    ox = opp[:, 1:, 0:1] + jnp.cos(opp[:, 1:, 2:3]) * off_o            # (K, H, Ko)
    oy = opp[:, 1:, 1:2] + jnp.sin(opp[:, 1:, 2:3]) * off_o
    d = jnp.sqrt((ex[None, :, :, None] - ox[:, :, None, :]) ** 2
                 + (ey[None, :, :, None] - oy[:, :, None, :]) ** 2 + 1e-9)  # (K, H, Ke, Ko)
    d = jnp.min(d, axis=(2, 3))                                        # (K, H) closest pair per car and step
    # The soft margin comes with each car (opp[..., 3]), not from cfg: next to the car it is
    # passing the ego has to be closer than it should come to any other car. With 0.65 m for
    # all, MPPI held back diagonally behind a car it was 0.6 m beside instead of driving past
    # (the soft cost there is as large as the cost of being 0.5 m/s too slow).
    return cfg.OPP_HARD * jnp.any(d < cfg.OPP_RADIUS, axis=0) \
        + cfg.OPP_SOFT * jnp.max(jnp.maximum(opp[:, 1:, 3] - d, 0.0) ** 2, axis=0)


def _lambda_for_ess(S_n, target, n_iter=16):
    """
    Added: per-step temperature lambda (1, H) with ESS(softmax(-S_n / lambda)) ~= target,
    by bisection on log10(lambda) in [-4, 1] (ESS grows with lambda; with S_n in [0, 1],
    1e-4 keeps only the best sample and 10 weighs all of them about equally)
    """
    def ess(log_lam):
        w = jax.nn.softmax(-S_n / 10.0 ** log_lam, axis=0)
        return 1.0 / jnp.sum(w ** 2, axis=0, keepdims=True)

    def body(_, lo_hi):
        lo, hi = lo_hi
        mid = 0.5 * (lo + hi)
        too_few = ess(mid) < target
        return jnp.where(too_few, mid, lo), jnp.where(too_few, hi, mid)

    shape = (1, S_n.shape[1])
    lo, hi = jax.lax.fori_loop(0, n_iter, body, (jnp.full(shape, -4.0), jnp.full(shape, 1.0)))
    return 10.0 ** (0.5 * (lo + hi))


def _mppi_update(key, U, x0, ref, Sigma, cfg, obs=None, opp=None):
    x0 = jnp.asarray(x0, dtype=jnp.float32)
    ref = jnp.asarray(ref, dtype=jnp.float32)

    # 1. Sample
    u = _sample(key, U, Sigma, cfg)                                   # (T, H, NU)
    # 2. Simulate
    X = rollout(x0, u, cfg)                                           # (T, H+1, NX)
    # 3. Score: per-step cost, then cost-to-go
    c = jax.vmap(lambda Xk, uk: cost(Xk, uk, ref, cfg))(X, u)         # (T, H)
    if obs is not None:  # added: obstacles seen by the scan
        c = c + jax.vmap(lambda Xk: obstacle_cost(Xk, obs, cfg))(X)
    if opp is not None:  # added: moving cars from the tracker
        c = c + jax.vmap(lambda Xk: opponent_cost(Xk, opp, cfg))(X)
    S =jnp.flip(jnp.cumsum(jnp.flip(c, axis=1), axis=1), axis=1)     # S[k,t] = sum_{t'>=t} c[k,t']
    # 4. Weight: normalize each step to [0, 1] over the samples, softmax over the samples
    S_min = jnp.min(S, axis=0, keepdims=True)
    S_max = jnp.max(S, axis=0, keepdims=True)
    S_n = (S - S_min) / (S_max - S_min + 1e-6)
    lam = _lambda_for_ess(S_n, cfg.ESS_TARGET * cfg.T) if cfg.ESS_TARGET > 0.0 else cfg.LAMBDA
    w = jax.nn.softmax(-S_n / lam, axis=0)                            # (T, H), sums to 1 over T
    # 5. Update: weighted average of the samples (stays inside the bounds by construction)
    U_new = jnp.einsum('th,thu->hu', w, u)                            # (H, NU)
    # Bonus: weighted covariance  Sigma_t = sum_k w_t^k (u_t^k - U_t)(u_t^k - U_t)^T
    du = u - U_new[None]
    Sigma_w = jnp.einsum('th,thi,thj->hij', w, du, du)                # (H, NU, NU)
    return U_new, X, w, Sigma_w


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_cov(key, U, Sigma, x0, ref, cfg):
    """
    Bonus: MPPI update that also adapts the proposal covariance (README IV.5).
    :param Sigma: proposal covariance per step, shape (H, NU, NU), already warm started
    :return: U_new, X, w (as mppi_step) and the new covariance, shape (H, NU, NU)
    """
    U_new, X, w, Sigma_w = _mppi_update(key, U, x0, ref, Sigma, cfg)
    # blend with the prior and keep a minimum std so exploration never dies out
    Sigma_new = (1.0 - cfg.COV_ALPHA) * _prior_sigma(cfg) + cfg.COV_ALPHA * Sigma_w
    Sigma_new = Sigma_new + jnp.diag(jnp.array(cfg.COV_MIN_STD) ** 2)[None]
    return U_new, X, w, Sigma_new


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_obs(key, U, x0, ref, obs, cfg):
    """Added: mppi_step plus the obstacle cost of the local scan grid obs = (dist, ox, oy)"""
    U_new, X, w, _ = _mppi_update(key, U, x0, ref, _prior_sigma(cfg), cfg, obs)
    return U_new, X, w


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_cov_obs(key, U, Sigma, x0, ref, obs, cfg):
    """Added: mppi_step_cov plus the obstacle cost"""
    U_new, X, w, Sigma_w = _mppi_update(key, U, x0, ref, Sigma, cfg, obs)
    Sigma_new = (1.0 - cfg.COV_ALPHA) * _prior_sigma(cfg) + cfg.COV_ALPHA * Sigma_w
    Sigma_new = Sigma_new + jnp.diag(jnp.array(cfg.COV_MIN_STD) ** 2)[None]
    return U_new, X, w, Sigma_new


@partial(jax.jit, static_argnames=("cfg",))
def mppi_step_h2h(key, U, x0, ref, obs, opp, cfg):
    """Added: mppi_step_obs plus the moving-car cost (opp: see opponent_cost)"""
    U_new, X, w, _ = _mppi_update(key, U, x0, ref, _prior_sigma(cfg), cfg, obs, opp)
    return U_new, X, w


@partial(jax.jit, static_argnames=("cfg",))
def shift_warm_start(U, Sigma, n, cfg):
    """Added: shift U and Sigma n steps forward (repeat the last input, refill Sigma with
    the prior). n is traced, not a slice size, so the shapes never change and a new n
    does not recompile while driving."""
    idx = jnp.arange(cfg.H) + n
    keep = jnp.minimum(idx, cfg.H - 1)
    U_new = U[keep]
    Sigma_new = jnp.where((idx < cfg.H)[:, None, None], Sigma[keep], _prior_sigma(cfg))
    return U_new, Sigma_new


_simulate_jit = jax.jit(simulate, static_argnames=("cfg",))  # visualization only
