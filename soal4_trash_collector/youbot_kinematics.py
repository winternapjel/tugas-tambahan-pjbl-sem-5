"""
Soal 4: Pure NumPy Mecanum Holonomic Kinematics, 5-DOF KUKA youBot Arm FK/IK
(top-down grasping), Pinhole Camera Projection, and Rotation-Free Visual Servoing.
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np

from core.dobot_kinematics import WorkspaceError


@dataclass
class MecanumGeometry:
    wheel_radius: float
    lx: float  # Half wheelbase (m)
    ly: float  # Half track width (m)
    wheel_signs: np.ndarray = None  # [s_FL, s_FR, s_RL, s_RR]

    def __post_init__(self):
        if self.wheel_signs is None:
            self.wheel_signs = np.ones(4, dtype=float)
        else:
            self.wheel_signs = np.asarray(self.wheel_signs, dtype=float)


class MecanumKinematics:
    def __init__(self, geom: MecanumGeometry):
        self.g = geom
        L = self.g.lx + self.g.ly
        self.J_inv = (1.0 / self.g.wheel_radius) * np.array([
            [1.0, -1.0, -L],
            [1.0,  1.0,  L],
            [1.0,  1.0, -L],
            [1.0, -1.0,  L],
        ], dtype=float)
        self.J_fwd = np.linalg.pinv(self.J_inv)

    def ik(self, vx: float, vy: float, wz: float) -> np.ndarray:
        """Body twist [vx, vy, wz] -> wheel speeds [w_FL, w_FR, w_RL, w_RR]."""
        xi = np.array([vx, vy, wz], dtype=float)
        return (self.J_inv @ xi) * self.g.wheel_signs

    def fk(self, w_wheels: np.ndarray) -> np.ndarray:
        """Wheel speeds [w_FL, w_FR, w_RL, w_RR] -> body twist [vx, vy, wz]."""
        w = np.asarray(w_wheels, dtype=float) * self.g.wheel_signs
        return self.J_fwd @ w


@dataclass
class YouBotArmGeometry:
    L1: float  # Base to shoulder height (m)
    dr: float  # Horizontal waist-to-shoulder offset (m)
    L2: float  # Upper arm length (m)
    L3: float  # Forearm length (m)
    L4: float  # Wrist to gripper tip length (m)
    joint_limits: np.ndarray  # shape (5, 2)


class YouBotArmKinematics:
    """5-DOF KUKA youBot arm FK & analytical top-down IK (pitch beta = pi)."""

    def __init__(self, geom: YouBotArmGeometry):
        self.g = geom

    def fk(self, q: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Returns (p=[x, y, z], pitch_beta, gripper_roll)."""
        t1, t2, t3, t4, t5 = [float(v) for v in q]
        phi2 = t2
        phi3 = t2 + t3
        phi4 = t2 + t3 + t4

        r = self.g.dr + self.g.L2 * np.sin(phi2) + self.g.L3 * np.sin(phi3) + self.g.L4 * np.sin(phi4)
        z = self.g.L1 + self.g.L2 * np.cos(phi2) + self.g.L3 * np.cos(phi3) + self.g.L4 * np.cos(phi4)
        x = r * np.cos(t1)
        y = r * np.sin(t1)
        return np.array([x, y, z], dtype=float), float(phi4), float(t1 + t5)

    def ik_top_down(
        self, p: np.ndarray, grip_yaw: float = 0.0, check_limits: bool = True
    ) -> np.ndarray:
        """Analytical IK with end-effector pointing straight down (beta = pi)."""
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        t1 = float(np.arctan2(y, x))

        rw = float(np.hypot(x, y)) - self.g.dr
        zw = z + self.g.L4 - self.g.L1
        D = float(np.hypot(rw, zw))

        if D > (self.g.L2 + self.g.L3) + 1e-9 or D < abs(self.g.L2 - self.g.L3) - 1e-9 or D < 1e-9:
            raise WorkspaceError(f"youBot arm target {p} unreachable (D={D:.4f} m).")

        cos_t3 = np.clip((D**2 - self.g.L2**2 - self.g.L3**2) / (2.0 * self.g.L2 * self.g.L3), -1.0, 1.0)
        t3 = float(np.arccos(cos_t3))  # Elbow-up branch
        t2 = float(np.arctan2(rw, zw) - np.arctan2(self.g.L3 * np.sin(t3), self.g.L2 + self.g.L3 * np.cos(t3)))
        t4 = float(np.pi - (t2 + t3))
        t5 = float(grip_yaw - t1)

        q = np.array([t1, t2, t3, t4, t5], dtype=float)
        if check_limits:
            for i in range(5):
                lo, hi = self.g.joint_limits[i]
                if q[i] < lo - 1e-6 or q[i] > hi + 1e-6:
                    raise WorkspaceError(f"youBot Joint {i+1} out of limits: {q[i]:.3f} rad.")
        return q


def project_pixel_to_plane(
    u: float,
    v: float,
    width: int,
    height: int,
    fov_rad: float,
    T_base_cam: np.ndarray,
    z_plane: float,
) -> np.ndarray:
    """Project pixel (u, v) through pinhole camera onto plane z = z_plane in base frame."""
    f = (width / 2.0) / np.tan(fov_rad / 2.0)
    ray_c = np.array([(u - width / 2.0) / f, (v - height / 2.0) / f, 1.0], dtype=float)
    R_bc = T_base_cam[:3, :3]
    p_bc = T_base_cam[:3, 3]
    ray_b = R_bc @ ray_c
    if abs(ray_b[2]) < 1e-6:
        raise ValueError("Camera ray parallel to ground plane.")
    lam = (z_plane - p_bc[2]) / ray_b[2]
    return p_bc + lam * ray_b


def holonomic_visual_servo(
    p_trash_b: np.ndarray,
    p_pick_ref_b: np.ndarray,
    kp: float = 1.2,
    v_max: float = 0.25,
    tol: float = 0.015,
) -> Tuple[float, float, float, bool]:
    """
    Align holonomic base to pick offset WITHOUT rotating the chassis (wz = 0).
    Returns (vx, vy, wz=0.0, aligned).
    """
    ex = float(p_trash_b[0] - p_pick_ref_b[0])
    ey = float(p_trash_b[1] - p_pick_ref_b[1])
    if np.hypot(ex, ey) < tol:
        return 0.0, 0.0, 0.0, True
    vx = float(np.clip(kp * ex, -v_max, v_max))
    vy = float(np.clip(kp * ey, -v_max, v_max))
    return vx, vy, 0.0, False
