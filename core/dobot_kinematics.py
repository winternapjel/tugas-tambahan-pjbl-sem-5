"""
Analytical Geometric FK and IK for the Dobot Magician (Soal 1 & Soal 3).
All link dimensions and joint limits are injected dynamically from CoppeliaSim.
"""
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class DobotGeometry:
    L1: float  # Base to shoulder vertical height (m)
    L2: float  # Upper arm length (m)
    L3: float  # Forearm length (m)
    L4: float  # Wrist to suction cup horizontal offset (m)
    L5: float  # Wrist to suction cup vertical drop (m, positive downward)
    joint_limits: np.ndarray  # shape (4, 2) -> [[q1_min, q1_max], ...]
    joint_signs: np.ndarray = None  # shape (4,) -> +1 or -1 for scene mapping
    parallel_elbow: bool = False  # True if J3 is measured from horizontal instead of relative to J2

    def __post_init__(self):
        self.joint_limits = np.asarray(self.joint_limits, dtype=float)
        if self.joint_signs is None:
            self.joint_signs = np.ones(4, dtype=float)
        else:
            self.joint_signs = np.asarray(self.joint_signs, dtype=float)


class WorkspaceError(ValueError):
    """Raised when a Cartesian target lies outside Dobot reach or joint limits."""


class DobotKinematics:
    def __init__(self, geom: DobotGeometry):
        self.g = geom

    def fk(self, q: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Forward Kinematics: q = [theta1, theta2, theta3, theta4] -> (p=[x,y,z], phi).
        Convention: theta2 measured from +Z toward +r; theta3 exterior elbow bend (or horizontal if parallel_elbow).
        """
        q = np.asarray(q, dtype=float)
        t1, t2, t3 = q[0], q[1], q[2]
        t4 = q[3] if len(q) > 3 else 0.0

        alpha2 = 0.5 * np.pi - t2
        alpha3 = -t3 if self.g.parallel_elbow else (alpha2 - t3)

        r = self.g.L2 * np.cos(alpha2) + self.g.L3 * np.cos(alpha3) + self.g.L4
        z = self.g.L1 + self.g.L2 * np.sin(alpha2) + self.g.L3 * np.sin(alpha3) - self.g.L5
        x = r * np.cos(t1)
        y = r * np.sin(t1)
        phi = t1 + t4
        return np.array([x, y, z], dtype=float), float(phi)

    def ik(self, p: np.ndarray, phi: float = 0.0, check_limits: bool = True) -> np.ndarray:
        """
        Analytical Geometric Inverse Kinematics (elbow-up configuration).
        Returns q = [theta1, theta2, theta3, theta4].
        """
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        t1 = float(np.arctan2(y, x))

        rw = np.hypot(x, y) - self.g.L4
        zw = z - self.g.L1 + self.g.L5
        D = float(np.hypot(rw, zw))

        if D > (self.g.L2 + self.g.L3) + 1e-9 or D < abs(self.g.L2 - self.g.L3) - 1e-9 or D < 1e-9:
            raise WorkspaceError(
                f"Target {p} unreachable: wrist distance D={D:.4f} m outside "
                f"[{abs(self.g.L2 - self.g.L3):.4f}, {self.g.L2 + self.g.L3:.4f}] m."
            )

        cos_gamma = np.clip((self.g.L2**2 + self.g.L3**2 - D**2) / (2.0 * self.g.L2 * self.g.L3), -1.0, 1.0)
        gamma = float(np.arccos(cos_gamma))
        t3_rel = np.pi - gamma

        beta = float(np.arctan2(zw, rw))
        cos_psi = np.clip((self.g.L2**2 + D**2 - self.g.L3**2) / (2.0 * self.g.L2 * D), -1.0, 1.0)
        psi = float(np.arccos(cos_psi))

        alpha2 = beta + psi
        t2 = 0.5 * np.pi - alpha2
        t3 = -(alpha2 - t3_rel) if self.g.parallel_elbow else t3_rel
        t4 = phi - t1

        q = np.array([t1, t2, t3, t4], dtype=float)
        if check_limits:
            for i in range(4):
                lo, hi = self.g.joint_limits[i]
                if q[i] < lo - 1e-6 or q[i] > hi + 1e-6:
                    raise WorkspaceError(
                        f"Joint {i+1} angle {np.rad2deg(q[i]):.2f} deg outside limits "
                        f"[{np.rad2deg(lo):.2f}, {np.rad2deg(hi):.2f}] deg."
                    )
        return q

    def to_sim_joints(self, q_model: np.ndarray) -> np.ndarray:
        return np.asarray(q_model, dtype=float) * self.g.joint_signs

    def from_sim_joints(self, q_sim: np.ndarray) -> np.ndarray:
        return np.asarray(q_sim, dtype=float) * self.g.joint_signs
