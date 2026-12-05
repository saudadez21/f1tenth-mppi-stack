"""MPPI solver configuration and vehicle limits."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MPPIConfig:
    # frozen so jax.jit can take it as a static argument: use tuples, not arrays
    NX: int = 4  # length of state vector: x = [p_x, p_y, yaw, v]
    NU: int = 2  # length of input vector: u = [a, delta]
    T: int = 1024  # number of sampled control sequences
    H: int = 20  # horizon length
    DT: float = 0.05  # time step [s]
    INTEGRATOR: str = "euler"  # "euler" or "rk4" (bonus)

    # ---------------------------------------------------
    # TODO: you may need to tune the following parameters
    LAMBDA: float = 0.01  # temperature
    U_STD: tuple = (1.0, 0.1)  # std of the sampled inputs [a, delta]
    Q: tuple = (5.0, 5.0, 1.0, 1.0)  # state error cost [x, y, yaw, v]
    Qf: tuple = (5.0, 5.0, 1.0, 1.0)  # final state error cost [x, y, yaw, v]
    R: tuple = (0.01, 0.01)  # input cost [a, delta]
    Rd: tuple = (0.01, 1.0)  # input difference cost [a, delta]
    # ---------------------------------------------------

    WB: float = 0.33  # Wheelbase [m]
    # added: the yaw rate per side, x the bicycle model's v tan(delta) / WB (delta > 0 = left).
    # A car whose steering linkage turns one way further than the other for the same command
    YAW_GAIN_LEFT: float = 1.0
    YAW_GAIN_RIGHT: float = 1.0
    # added: understeer that grows with speed. Yaw rate = gain * v tan(delta) / (WB + UNDERSTEER_K v^2),
    # UNDERSTEER_K in rad per m/s^2 of lateral acceleration. 0 = the model as it was
    UNDERSTEER_K: float = 0.0
    # added: the tyres. The lateral acceleration v * yaw rate of the model above goes into saturation at
    # UNDERSTEER_AY [m/s^2]: a_y = UNDERSTEER_AY tanh(a_y of the line above / UNDERSTEER_AY). 0 = off
    UNDERSTEER_AY: float = 0.0
    MIN_STEER: float = -0.4189  # minimum steering angle [rad]
    MAX_STEER: float = 0.4189  # maximum steering angle [rad]
    MIN_ACCEL: float = -3.0  # minimum acceleration [m/ss]
    MAX_ACCEL: float = 3.0  # maximum acceleration [m/ss]
    MIN_SPEED: float = 0.0  # minimum speed [m/s]
    MAX_SPEED: float = 6.0  # maximum speed [m/s]

    # ---------------- added options (not in the skeleton) ----------------
    # extra cost terms (README III.b: constraints enforced as penalties)
    SPEED_PENALTY: float = 50.0     # weight on (v - MAX_SPEED)^2 and (MIN_SPEED - v)^2
    OFFTRACK_DIST: float = 0.6      # [m] allowed lateral distance from the reference path
    OFFTRACK_PENALTY: float = 50.0  # cost per step beyond OFFTRACK_DIST (0 disables)
    # Bonus: proposal distribution. "clip" = Gaussian + clipping (README default),
    #        "truncnorm" = Gaussian truncated to the input bounds
    SAMPLING: str = "clip"
    # Bonus: covariance update (README IV.5). When True the node uses mppi_step_cov()
    ADAPTIVE_COV: bool = False
    COV_ALPHA: float = 0.3            # blend: Sigma <- (1-a) Sigma_prior + a Sigma_weighted
    COV_MIN_STD: tuple = (0.2, 0.02)  # floor on the std so the proposal never collapses
    # MPPI iterations per odom message: N_ITER_COLD right after a (re)start from U = 0,
    # N_ITER afterwards (the warm start already carries the previous solution)
    N_ITER_COLD: int = 10
    N_ITER: int = 1
    # adaptive temperature: > 0 picks lambda at every step so the effective sample size
    # ESS = 1 / sum(w^2) is about ESS_TARGET * T. The [0, 1] normalization makes a fixed
    # LAMBDA depend on the worst sample: one collision sample squeezes everything else
    # near 0 (ESS ~T/2, plain average), none spreads them out (ESS ~1, only the best counts).
    # 0 = fixed LAMBDA (the skeleton's behavior)
    ESS_TARGET: float = 0.0
    # obstacle avoidance from /scan (only used when avoid_obstacles is True)
    OBS_RES: float = 0.05      # [m] cell size of the local grid built from the scan
    OBS_CELLS: int = 160       # grid is OBS_CELLS x OBS_CELLS around the car (160 * 0.05 = 8 m)
    # 5 circles of radius 0.17 cover the 0.58 x 0.31 m car (corners are 0.163 m from the end
    # circles) while staying only 1.5 cm wider than the car, so ~0.4 m gaps are still passable
    OBS_CIRCLES: tuple = (-0.24, -0.12, 0.0, 0.12, 0.24)  # [m] circle centers along the car
    OBS_RADIUS: float = 0.17   # [m] circle center closer than this to a scan point = collision
    OBS_MARGIN: float = 0.22   # [m] start the soft penalty at this clearance
    OBS_HARD: float = 100.0    # cost per step in collision
    OBS_SOFT: float = 100.0    # weight on (OBS_MARGIN - d)^2
    # head-to-head: moving cars from the LiDAR tracker (only used when h2h is True)
    OPP_MAX: int = 3                          # cars in the cost (4-car race: 3 opponents)
    OPP_CIRCLES: tuple = (-0.17, 0.0, 0.17)   # [m] circle centers along an opponent, from its center
    OPP_RADIUS: float = 0.38   # [m] ego circle center closer than this to an opponent circle = collision
    OPP_MARGIN: float = 0.65   # [m] start the soft penalty at this distance
    OPP_HARD: float = 200.0    # cost per step in collision
    OPP_SOFT: float = 200.0    # weight on (OPP_MARGIN - d)^2
    EGO_CENTER: float = 0.165  # [m] the ego's body center ahead of its pose point
