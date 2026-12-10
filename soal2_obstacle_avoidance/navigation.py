"""
Soal 2: Pure NumPy Differential-Drive Kinematics, 16-Sonar Processing,
Artificial Potential Field (APF), and Hybrid Bug2 Wall-Following Escape.
"""
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from core.transforms import wrap_to_pi


@dataclass
class P3DXGeometry:
    wheel_radius: float
    track_width: float
    sonar_transforms: np.ndarray  # shape (16, 4, 4) T_robot^sonar_i


class P3DXKinematics:
    def __init__(self, geom: P3DXGeometry):
        self.g = geom

    def ik(self, v: float, omega: float) -> Tuple[float, float]:
        """Body (v, omega) -> (omega_L, omega_R)."""
        r, L = self.g.wheel_radius, self.g.track_width
        w_r = (2.0 * v + omega * L) / (2.0 * r)
        w_l = (2.0 * v - omega * L) / (2.0 * r)
        return float(w_l), float(w_r)

    def fk(self, w_l: float, w_r: float) -> Tuple[float, float]:
        """(omega_L, omega_R) -> body (v, omega)."""
        r, L = self.g.wheel_radius, self.g.track_width
        v = 0.5 * r * (w_r + w_l)
        omega = (r / L) * (w_r - w_l)
        return float(v), float(omega)

    def sonars_to_robot_points(
        self, detections: np.ndarray, distances: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform valid sonar readings into 2D obstacle points in robot frame {R}.
        Assumes CoppeliaSim proximity sensor sensing axis is +Z_sensor.
        Returns (points_xy [M, 2], valid_distances [M]).
        """
        pts = []
        dists = []
        for i in range(len(detections)):
            if detections[i] and distances[i] > 1e-4:
                p_s = np.array([0.0, 0.0, float(distances[i]), 1.0])
                p_r = self.g.sonar_transforms[i] @ p_s
                pts.append(p_r[:2])
                dists.append(float(distances[i]))
        if not pts:
            return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float)
        return np.asarray(pts, dtype=float), np.asarray(dists, dtype=float)


class APFBug2Navigator:
    """
    Supports two modes for comparative evaluation:
    - mode="apf": Pure Artificial Potential Field
    - mode="apf_bug2": Hybrid APF + Bug2 Wall-Following for U-shaped dead-end escape
    """
    def __init__(
        self,
        mode: str = "apf_bug2",
        k_att: float = 1.0,
        d_star: float = 0.8,
        k_rep: float = 0.35,
        d0: float = 0.85,
        v_max: float = 0.45,
        w_max: float = 1.4,
        k_w: float = 2.0,
        d_wall: float = 0.38,
        stuck_window_s: float = 3.0,
        stuck_min_progress_m: float = 0.08,
    ):
        self.mode = mode
        self.k_att = k_att
        self.d_star = d_star
        self.k_rep = k_rep
        self.d0 = d0
        self.v_max = v_max
        self.w_max = w_max
        self.k_w = k_w
        self.d_wall = d_wall
        self.stuck_window_s = stuck_window_s
        self.stuck_min_progress_m = stuck_min_progress_m

        self.state = "APF"
        self.p_start = np.zeros(2)
        self.p_goal = np.zeros(2)
        self.rho_hit = np.inf
        self._progress_hist: List[Tuple[float, float]] = []

    def set_goal(self, p_start: np.ndarray, p_goal: np.ndarray):
        self.p_start = np.asarray(p_start[:2], dtype=float)
        self.p_goal = np.asarray(p_goal[:2], dtype=float)
        self.state = "APF"
        self.rho_hit = np.inf
        self._progress_hist.clear()

    def _dist_to_mline(self, p: np.ndarray) -> float:
        ab = self.p_goal - self.p_start
        denom = float(np.linalg.norm(ab))
        if denom < 1e-6:
            return 0.0
        return float(abs(ab[1] * (p[0] - self.p_start[0]) - ab[0] * (p[1] - self.p_start[1])) / denom)

    def _is_stuck(self, sim_t: float, rho: float) -> bool:
        self._progress_hist.append((sim_t, rho))
        while self._progress_hist and (sim_t - self._progress_hist[0][0]) > self.stuck_window_s:
            self._progress_hist.pop(0)
        if len(self._progress_hist) < 2:
            return False
        dt_span = sim_t - self._progress_hist[0][0]
        if dt_span < self.stuck_window_s * 0.9:
            return False
        return (self._progress_hist[0][1] - rho) < self.stuck_min_progress_m

    def compute_cmd(
        self,
        pose: np.ndarray,
        obs_pts_r: np.ndarray,
        obs_dists: np.ndarray,
        sim_t: float,
        goal_tol: float = 0.12,
    ) -> Tuple[float, float, bool]:
        """Returns (v, omega, reached_goal)."""
        x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
        p = np.array([x, y], dtype=float)
        diff_w = self.p_goal - p
        rho = float(np.linalg.norm(diff_w))
        if rho < goal_tol:
            return 0.0, 0.0, True

        # Goal in robot frame
        c, s = np.cos(-th), np.sin(-th)
        R_wr = np.array([[c, -s], [s, c]])
        p_g_r = R_wr @ diff_w

        # Attractive force (robot frame)
        if rho <= self.d_star:
            f_att = self.k_att * p_g_r
        else:
            f_att = self.k_att * self.d_star * (p_g_r / rho)

        # Repulsive force (robot frame)
        f_rep = np.zeros(2, dtype=float)
        for pt, d in zip(obs_pts_r, obs_dists):
            if d < self.d0:
                d_safe = max(d, 0.05)
                norm_pt = max(float(np.linalg.norm(pt)), 1e-6)
                f_rep += self.k_rep * (1.0 / d_safe - 1.0 / self.d0) * (1.0 / (d_safe**2)) * (-pt / norm_pt)

        f_tot = f_att + f_rep
        f_norm = float(np.linalg.norm(f_tot))

        # State transitions for Hybrid APF + Bug2
        if self.mode == "apf_bug2":
            if self.state == "APF":
                if f_norm < 0.15 or self._is_stuck(sim_t, rho):
                    self.state = "WALL_FOLLOW"
                    self.rho_hit = rho
                    self._progress_hist.clear()
            elif self.state == "WALL_FOLLOW":
                on_mline = self._dist_to_mline(p) < 0.15
                closer = rho < (self.rho_hit - 0.15)
                # Check if goal direction sector is clear
                g_ang = float(np.arctan2(p_g_r[1], p_g_r[0]))
                sector_clear = True
                for pt, d in zip(obs_pts_r, obs_dists):
                    p_ang = float(np.arctan2(pt[1], pt[0]))
                    if abs(wrap_to_pi(p_ang - g_ang)) < np.deg2rad(35.0) and d < 0.55:
                        sector_clear = False
                        break
                if on_mline and closer and sector_clear:
                    self.state = "APF"
                    self._progress_hist.clear()

        if self.state == "WALL_FOLLOW":
            # Right-hand wall-following using robot-frame obstacle points
            front_d = 10.0
            right_d = 10.0
            for pt, d in zip(obs_pts_r, obs_dists):
                ang = float(np.arctan2(pt[1], pt[0]))
                if abs(ang) < np.deg2rad(30.0):
                    front_d = min(front_d, d)
                elif -np.deg2rad(115.0) < ang < -np.deg2rad(25.0):
                    right_d = min(right_d, d)
            if front_d < 0.35:
                return 0.0, self.w_max * 0.7, False  # Turn left away from obstacle
            if right_d > 1.5:
                return self.v_max * 0.45, -0.55, False  # Gently curve right to keep wall
            err_w = self.d_wall - right_d
            omega = float(np.clip(2.2 * err_w, -self.w_max, self.w_max))
            v = self.v_max * 0.55
            return v, omega, False

        # Default APF velocity mapping
        th_f = float(np.arctan2(f_tot[1], f_tot[0]))
        omega = float(np.clip(self.k_w * th_f, -self.w_max, self.w_max))
        v = float(np.clip(self.v_max * min(1.0, f_norm / 0.8) * max(0.0, np.cos(th_f)), 0.0, self.v_max))
        return v, omega, False
