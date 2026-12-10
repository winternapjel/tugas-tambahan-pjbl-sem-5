"""
Pure NumPy 2D/3D Homogeneous Transformations (MP1 / MP4).
No external robotics libraries used.
"""
import numpy as np


def rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0,   c,  -s, 0.0],
        [0.0,   s,   c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [  c, 0.0,   s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [ -s, 0.0,   c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [  c,  -s, 0.0, 0.0],
        [  s,   c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def trans(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    return np.array([
        [1.0, 0.0, 0.0, float(x)],
        [0.0, 1.0, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def dh_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Standard Denavit-Hartenberg homogeneous transform."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)


def se2_matrix(x: float, y: float, theta: float) -> np.ndarray:
    """2D homogeneous transform in SE(2)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, -s, float(x)],
        [s,  c, float(y)],
        [0.0, 0.0, 1.0],
    ], dtype=float)


def wrap_to_pi(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def coppelia_matrix_to_4x4(mat12) -> np.ndarray:
    """Convert CoppeliaSim 12-element row-major matrix to 4x4 homogeneous matrix."""
    T = np.eye(4, dtype=float)
    T[:3, :4] = np.asarray(mat12, dtype=float).reshape(3, 4)
    return T
