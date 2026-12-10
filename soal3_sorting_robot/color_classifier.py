"""
Soal 3: Pure NumPy RGB-to-HSV Conversion, Color Classifier (HSV Thresholding &
Circular-Hue Nearest Centroid), Confusion Matrix Evaluator, and Moving-Conveyor
Intercept Planner.
"""
from typing import Dict, List, Tuple
import numpy as np


def rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB in [0, 1] (shape (..., 3)) to HSV where H in [0, 360), S, V in [0, 1].
    Pure NumPy implementation (no OpenCV/skimage required).
    """
    rgb = np.asarray(rgb, dtype=float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    delta = c_max - c_min

    h = np.zeros_like(c_max)
    mask = delta > 1e-8
    rm = mask & (c_max == r)
    gm = mask & (c_max == g)
    bm = mask & (c_max == b)

    h[rm] = 60.0 * (((g[rm] - b[rm]) / delta[rm]) % 6.0)
    h[gm] = 60.0 * (((b[gm] - r[gm]) / delta[gm]) + 2.0)
    h[bm] = 60.0 * (((r[bm] - g[bm]) / delta[bm]) + 4.0)

    s = np.where(c_max > 1e-8, delta / np.maximum(c_max, 1e-8), 0.0)
    v = c_max
    return np.stack([h, s, v], axis=-1)


def extract_roi_mean_rgb(img_rgb: np.ndarray, roi_frac: float = 0.4) -> np.ndarray:
    """Extract central ROI mean RGB from a vision sensor image (H, W, 3) in [0, 1]."""
    H, W = img_rgb.shape[:2]
    dh = max(1, int(H * (1.0 - roi_frac) / 2.0))
    dw = max(1, int(W * (1.0 - roi_frac) / 2.0))
    roi = img_rgb[dh:H - dh, dw:W - dw]
    return np.mean(roi.reshape(-1, 3), axis=0)


def hsv_to_feature(hsv: np.ndarray) -> np.ndarray:
    """Map [H_deg, S, V] -> [cos(H), sin(H), S, V] to handle Red 0/360 wrap-around."""
    rad = np.deg2rad(hsv[..., 0])
    return np.stack([np.cos(rad), np.sin(rad), hsv[..., 1], hsv[..., 2]], axis=-1)


class ColorClassifier:
    """Nearest Centroid classifier in circular-Hue HSV feature space."""

    def __init__(self, s_min: float = 0.25, v_min: float = 0.15):
        self.s_min = s_min
        self.v_min = v_min
        self.centroids: Dict[str, np.ndarray] = {}

    def fit(self, samples_by_class: Dict[str, np.ndarray]):
        """Fit class centroids from dict {class_name: array of shape (N, 3) RGB in [0,1]}."""
        self.centroids.clear()
        for label, rgb_arr in samples_by_class.items():
            hsv_arr = rgb_to_hsv_np(rgb_arr)
            feats = hsv_to_feature(hsv_arr)
            self.centroids[label] = np.mean(feats, axis=0)

    def predict_rgb(self, rgb: np.ndarray) -> str:
        hsv = rgb_to_hsv_np(np.asarray(rgb, dtype=float))
        if hsv[1] < self.s_min or hsv[2] < self.v_min:
            return "BACKGROUND"
        feat = hsv_to_feature(hsv)
        best_label = "UNKNOWN"
        best_dist = np.inf
        for label, mu in self.centroids.items():
            d = float(np.linalg.norm(feat - mu))
            if d < best_dist:
                best_dist = d
                best_label = label
        return best_label


def compute_confusion_matrix(
    y_true: List[str], y_pred: List[str], classes: List[str]
) -> Tuple[np.ndarray, float]:
    """Return (confusion_matrix [C, C], accuracy_percent)."""
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt in idx and yp in idx:
            cm[idx[yt], idx[yp]] += 1
    total = int(np.sum(cm))
    acc = (100.0 * float(np.trace(cm)) / total) if total > 0 else 0.0
    return cm, acc


def predict_moving_intercept(
    p0: np.ndarray,
    t0: float,
    t_now: float,
    v_belt: float,
    u_belt: np.ndarray,
    move_time_fn,
    max_iters: int = 4,
) -> Tuple[np.ndarray, float]:
    """
    Fixed-point solver for Mode B moving-conveyor interception:
    p_int = p0 + v_belt * (t_now + T_move(p_int) - t0) * u_belt
    """
    u = np.asarray(u_belt, dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    p_est = np.asarray(p0, dtype=float) + v_belt * max(0.0, t_now - t0) * u
    t_int = t_now
    for _ in range(max_iters):
        t_move = float(move_time_fn(p_est))
        t_int = t_now + t_move
        p_new = np.asarray(p0, dtype=float) + v_belt * (t_int - t0) * u
        if float(np.linalg.norm(p_new - p_est)) < 1e-4:
            p_est = p_new
            break
        p_est = p_new
    return p_est, t_int
