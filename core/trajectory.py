"""
Pure NumPy Trajectory Generation: MoveJ and MoveL with Quintic and Trapezoidal profiles.
Shared across Soal 1, Soal 3, and Soal 4.
"""
from typing import Callable, Tuple
import numpy as np


def quintic_scaling(t: np.ndarray, T: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    5th-order polynomial time scaling s(t) in [0, 1] with zero boundary velocity & accel.
    Returns (s, s_dot, s_ddot).
    """
    if T <= 0.0:
        raise ValueError("Trajectory duration T must be positive.")
    tau = np.clip(t / T, 0.0, 1.0)
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    s_dot = (30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4) / T
    s_ddot = (60.0 * tau - 180.0 * tau**2 + 120.0 * tau**3) / (T**2)
    return s, s_dot, s_ddot


def trapezoidal_scaling(t: np.ndarray, T: float, blend_ratio: float = 0.25) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Symmetric trapezoidal velocity profile s(t) in [0, 1].
    blend_ratio = t_a / T in (0, 0.5].
    """
    if T <= 0.0:
        raise ValueError("Trajectory duration T must be positive.")
    ta = np.clip(blend_ratio, 1e-3, 0.5) * T
    v_c = 1.0 / (T - ta)
    a_c = v_c / ta

    s = np.zeros_like(t, dtype=float)
    s_dot = np.zeros_like(t, dtype=float)
    s_ddot = np.zeros_like(t, dtype=float)

    for idx, ti in enumerate(np.clip(t, 0.0, T)):
        if ti < ta:
            s[idx] = 0.5 * a_c * ti**2
            s_dot[idx] = a_c * ti
            s_ddot[idx] = a_c
        elif ti <= T - ta:
            s[idx] = 0.5 * a_c * ta**2 + v_c * (ti - ta)
            s_dot[idx] = v_c
            s_ddot[idx] = 0.0
        else:
            rem = T - ti
            s[idx] = 1.0 - 0.5 * a_c * rem**2
            s_dot[idx] = a_c * rem
            s_ddot[idx] = -a_c
    return s, s_dot, s_ddot


def compute_min_duration(
    delta: np.ndarray,
    v_max: np.ndarray,
    a_max: np.ndarray,
    profile: str = "quintic",
    min_T: float = 0.2,
) -> float:
    """Compute minimum duration T satisfying peak velocity and acceleration limits."""
    d = np.abs(np.asarray(delta, dtype=float))
    v = np.asarray(v_max, dtype=float)
    a = np.asarray(a_max, dtype=float)
    if profile == "quintic":
        T_v = np.max(1.875 * d / np.maximum(v, 1e-9))
        T_a = np.max(np.sqrt(5.7735 * d / np.maximum(a, 1e-9)))
    else:
        # Trapezoidal with blend_ratio = 0.25 -> v_max = 4/(3T), a_max = 16/(3T^2)
        T_v = np.max((4.0 / 3.0) * d / np.maximum(v, 1e-9))
        T_a = np.max(np.sqrt((16.0 / 3.0) * d / np.maximum(a, 1e-9)))
    return float(max(min_T, T_v, T_a))


def generate_move_j(
    q_start: np.ndarray,
    q_end: np.ndarray,
    dt: float = 0.05,
    duration: float = None,
    v_max: np.ndarray = None,
    a_max: np.ndarray = None,
    profile: str = "quintic",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Joint-space point-to-point trajectory (MoveJ).
    Returns (t, q, q_dot, q_ddot).
    """
    q0 = np.asarray(q_start, dtype=float)
    qf = np.asarray(q_end, dtype=float)
    dq = qf - q0

    if duration is None:
        v_lim = np.ones_like(q0) * 1.5 if v_max is None else np.asarray(v_max, dtype=float)
        a_lim = np.ones_like(q0) * 3.0 if a_max is None else np.asarray(a_max, dtype=float)
        duration = compute_min_duration(dq, v_lim, a_lim, profile=profile)

    steps = max(2, int(np.ceil(duration / dt)) + 1)
    t = np.linspace(0.0, duration, steps)
    if profile == "quintic":
        s, sd, sdd = quintic_scaling(t, duration)
    else:
        s, sd, sdd = trapezoidal_scaling(t, duration)

    q = q0[None, :] + s[:, None] * dq[None, :]
    q_dot = sd[:, None] * dq[None, :]
    q_ddot = sdd[:, None] * dq[None, :]
    return t, q, q_dot, q_ddot


def generate_move_l(
    p_start: np.ndarray,
    p_end: np.ndarray,
    ik_fn: Callable[[np.ndarray], np.ndarray],
    dt: float = 0.05,
    duration: float = None,
    v_lin_max: float = 0.15,
    a_lin_max: float = 0.5,
    profile: str = "quintic",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cartesian straight-line trajectory (MoveL) mapped through analytical IK.
    Returns (t, p_traj, q_traj).
    """
    p0 = np.asarray(p_start, dtype=float)
    pf = np.asarray(p_end, dtype=float)
    dp = pf - p0
    dist = float(np.linalg.norm(dp))

    if duration is None:
        duration = compute_min_duration(
            np.array([dist]),
            np.array([v_lin_max]),
            np.array([a_lin_max]),
            profile=profile,
        )

    steps = max(2, int(np.ceil(duration / dt)) + 1)
    t = np.linspace(0.0, duration, steps)
    if profile == "quintic":
        s, _, _ = quintic_scaling(t, duration)
    else:
        s, _, _ = trapezoidal_scaling(t, duration)

    p_traj = p0[None, :] + s[:, None] * dp[None, :]
    q_list = [ik_fn(p) for p in p_traj]
    return t, p_traj, np.asarray(q_list, dtype=float)
