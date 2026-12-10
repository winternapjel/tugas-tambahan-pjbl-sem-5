"""
================================================================================
PjBL Semester 5 (Proyek 3: Robot Industri) - SOAL 2: OBSTACLE AVOIDANCE (P3DX)
Standalone Single-File Runner (Pioneer P3DX + 16 Sonars + APF & Bug2 Escape)
================================================================================
Usage:
  1. Open `scenes/soal2_obstacle_avoidance.ttt` in CoppeliaSim EDU (stopped).
  2. Run: `python main_soal2.py --mode apf_bug2`  (or `--mode apf` to compare)
  Optional:
     `python main_soal2.py --self-test`
"""
import argparse
import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple
import numpy as np


# ==============================================================================
# 1. CSV LOGGER & MATH HELPERS
# ==============================================================================
class CSVLogger:
    def __init__(self, filepath: str, fieldnames: List[str]):
        self.filepath = filepath
        self.fieldnames = list(fieldnames)
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        if not os.path.isfile(filepath) or os.path.getsize(filepath) == 0:
            with open(self.filepath, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.fieldnames).writeheader()

    def log(self, row: Dict):
        clean = {k: row.get(k, "") for k in self.fieldnames}
        if "timestamp" in self.fieldnames and not clean["timestamp"]:
            clean["timestamp"] = datetime.now().isoformat(timespec="milliseconds")
        with open(self.filepath, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(clean)


def wrap_to_pi(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


def mat12_to_4x4(mat12) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :4] = np.asarray(mat12, dtype=float).reshape(3, 4)
    return T


# ==============================================================================
# 2. DIFFERENTIAL-DRIVE KINEMATICS + SONAR TRANSFORMS + APF/BUG2 NAVIGATOR
# ==============================================================================
@dataclass
class P3DXGeometry:
    wheel_radius: float
    track_width: float
    sonar_transforms: np.ndarray  # (16, 4, 4)


class P3DXKinematics:
    def __init__(self, g: P3DXGeometry):
        self.g = g

    def ik(self, v: float, w: float) -> Tuple[float, float]:
        r, L = self.g.wheel_radius, self.g.track_width
        return float((2.0 * v - w * L) / (2.0 * r)), float((2.0 * v + w * L) / (2.0 * r))

    def sonars_to_robot_points(self, dets: np.ndarray, dists: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pts, valid_d = [], []
        for i in range(len(dets)):
            if dets[i] and dists[i] > 1e-4:
                p_r = self.g.sonar_transforms[i] @ np.array([0.0, 0.0, float(dists[i]), 1.0])
                pts.append(p_r[:2])
                valid_d.append(float(dists[i]))
        if not pts:
            return np.zeros((0, 2)), np.zeros((0,))
        return np.asarray(pts, dtype=float), np.asarray(valid_d, dtype=float)


class APFBug2Navigator:
    def __init__(self, mode: str = "apf_bug2", k_att: float = 1.4, k_rep: float = 0.14, d0: float = 0.65):
        self.mode = mode
        self.k_att = k_att
        self.k_rep = k_rep
        self.d0 = d0
        self.v_max = 0.65
        self.w_max = 1.8
        self.state = "APF"
        self.p_start = np.zeros(2)
        self.p_goal = np.zeros(2)
        self.rho_hit = np.inf
        self.wf_enter_t = 0.0
        self._hist: List[Tuple[float, float]] = []

    def set_goal(self, p_start: np.ndarray, p_goal: np.ndarray):
        self.p_start = np.asarray(p_start[:2], dtype=float)
        self.p_goal = np.asarray(p_goal[:2], dtype=float)
        self.state = "APF"
        self.rho_hit = np.inf
        self.wf_enter_t = 0.0
        self._hist.clear()

    def _dist_mline(self, p: np.ndarray) -> float:
        ab = self.p_goal - self.p_start
        denom = float(np.linalg.norm(ab))
        if denom < 1e-6:
            return 0.0
        return float(abs(ab[1] * (p[0] - self.p_start[0]) - ab[0] * (p[1] - self.p_start[1])) / denom)

    def _is_stuck(self, sim_t: float, rho: float) -> bool:
        self._hist.append((sim_t, rho))
        while self._hist and (sim_t - self._hist[0][0]) > 3.0:
            self._hist.pop(0)
        return len(self._hist) >= 2 and (sim_t - self._hist[0][0]) >= 2.7 and (self._hist[0][1] - rho) < 0.08

    def step_control(self, pose: np.ndarray, pts_r: np.ndarray, dists: np.ndarray, sim_t: float) -> Tuple[float, float, bool]:
        x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
        p = np.array([x, y])
        diff = self.p_goal - p
        rho = float(np.linalg.norm(diff))
        if rho < 0.14:
            return 0.0, 0.0, True

        c, s = np.cos(-th), np.sin(-th)
        p_g_r = np.array([[c, -s], [s, c]]) @ diff
        f_att = self.k_att * (p_g_r if rho <= 0.8 else 0.8 * p_g_r / rho)

        f_rep = np.zeros(2)
        for pt, d in zip(pts_r, dists):
            if d < self.d0:
                ds = max(d, 0.05)
                u_away = -pt / max(float(np.linalg.norm(pt)), 1e-6)
                # Add slight tangential swirl to break head-on symmetry on convex pillars/plants
                u_tang = np.array([-u_away[1], u_away[0]])
                mag = self.k_rep * (1.0 / ds - 1.0 / self.d0) * (1.0 / ds**2)
                f_rep += mag * (u_away + 0.25 * u_tang)

        f_tot = f_att + f_rep
        f_norm = float(np.linalg.norm(f_tot))
        th_f = float(np.arctan2(f_tot[1], f_tot[0]))
        g_ang = float(np.arctan2(p_g_r[1], p_g_r[0]))

        # Only consider robot trapped if an obstacle is actually blocking the front/goal direction
        has_front_obs = any(
            abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(55) and d < 0.75
            for pt, d in zip(pts_r, dists)
        )
        goal_clear = all(
            not (abs(wrap_to_pi(float(np.arctan2(pt[1], pt[0])) - g_ang)) < np.deg2rad(30) and d < 0.45)
            for pt, d in zip(pts_r, dists)
        )

        if self.mode == "apf_bug2":
            # Vector Field Histogram (VFH) + U-trap escape commitment
            n_bins = 36
            angles = np.linspace(-np.pi, np.pi, n_bins, endpoint=False)
            hist = np.zeros(n_bins, dtype=float)
            for pt, d in zip(pts_r, dists):
                if d < 0.80:
                    obs_ang = float(np.arctan2(pt[1], pt[0]))
                    weight = (0.80 - d) / max(d, 0.08)
                    for k, a in enumerate(angles):
                        da = abs(wrap_to_pi(a - obs_ang))
                        if da < np.deg2rad(32.0):
                            hist[k] = max(hist[k], weight * (1.0 - da / np.deg2rad(32.0)))

            # Trigger committed escape turn if goal corridor is blocked & robot is stuck
            if self.state == "APF":
                if not has_front_obs and abs(g_ang) > np.deg2rad(40):
                    self._hist.clear()
                elif has_front_obs and self._is_stuck(sim_t, rho):
                    self.state = "WALL_FOLLOW"
                    self.rho_hit = rho
                    self.wf_enter_t = sim_t
                    self._hist.clear()
            elif self.state == "WALL_FOLLOW":
                if goal_clear and (rho < self.rho_hit - 0.15 or (sim_t - self.wf_enter_t) > 4.0):
                    self.state = "APF"
                    self._hist.clear()

            if self.state == "WALL_FOLLOW":
                front_d = min([d for pt, d in zip(pts_r, dists) if abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(40)], default=10.0)
                if front_d < 0.45:
                    return 0.0, self.w_max * 0.8, False
                return self.v_max * 0.65, -0.35, False

            # Pick clearest VFH sector closest to goal heading
            free_mask = hist < 0.65
            if np.any(free_mask):
                free_idx = np.where(free_mask)[0]
                best_k = min(free_idx, key=lambda k: abs(wrap_to_pi(angles[k] - g_ang)) + 0.35 * hist[k])
                steer = float(angles[best_k])
            else:
                steer = float(angles[int(np.argmin(hist))])

            front_min = min([d for pt, d in zip(pts_r, dists) if abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(28)], default=10.0)
            w = float(np.clip(2.4 * steer, -self.w_max, self.w_max))
            speed_scale = min(1.0, max(0.0, (front_min - 0.18) / 0.35))
            v = float(np.clip(self.v_max * speed_scale * max(0.0, np.cos(steer)), 0.0, self.v_max))
            return v, w, False

        w = float(np.clip(2.0 * th_f, -self.w_max, self.w_max))
        v = float(np.clip(self.v_max * min(1.0, f_norm / 0.8) * max(0.0, np.cos(th_f)), 0.0, self.v_max))
        return v, w, False


# ==============================================================================
# 3. SINGLE ROBOT CLASS (ONLY INTERFACE TO COPPELIASIM ZMQ REMOTE API)
# ==============================================================================
class Robot:
    def __init__(self, host: str = "localhost", port: int = 23000):
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self.client = RemoteAPIClient(host=host, port=port)
        self.sim = self.client.require("sim")
        self.base_h = self.sim.getObject("/PioneerP3DX")
        self.left_h = self.sim.getObject("/PioneerP3DX/leftMotor")
        self.right_h = self.sim.getObject("/PioneerP3DX/rightMotor")
        self.sonars = [self.sim.getObject(f"/PioneerP3DX/visible/ultrasonicSensor[{i}]") for i in range(16)]
        self.target_paths = ["/Target_1_Blue", "/Target_2_Yellow", "/Target_3_Red"]

    def start(self):
        self.sim.setStepping(True)
        self.sim.startSimulation()

    def stop(self):
        self.sim.stopSimulation()

    def step(self):
        self.sim.step()

    def sim_time(self) -> float:
        return float(self.sim.getSimulationTime())

    def introspect_geometry(self) -> P3DXGeometry:
        pl = np.array(self.sim.getObjectPosition(self.left_h, self.base_h), dtype=float)
        pr = np.array(self.sim.getObjectPosition(self.right_h, self.base_h), dtype=float)
        L = float(np.linalg.norm(pl - pr))
        try:
            wh = self.sim.getObject("/PioneerP3DX/leftMotor/leftWheel")
            bb = self.sim.getShapeBB(wh)
            size = bb[0] if isinstance(bb, (tuple, list)) and isinstance(bb[0], (tuple, list)) else bb
            r = float(max(size) / 2.0)
        except Exception:
            pl_w = self.sim.getObjectPosition(self.left_h, -1)
            r = float(abs(pl_w[2]))
        T_sonars = np.asarray([mat12_to_4x4(self.sim.getObjectMatrix(s, self.base_h)) for s in self.sonars])
        return P3DXGeometry(wheel_radius=r, track_width=L, sonar_transforms=T_sonars)

    def get_targets(self) -> List[np.ndarray]:
        out = []
        for p in self.target_paths:
            try:
                h = self.sim.getObject(p)
                pos = self.sim.getObjectPosition(h, -1)
                out.append(np.array([pos[0], pos[1]], dtype=float))
            except Exception:
                pass
        return out

    def get_pose(self) -> np.ndarray:
        pos = self.sim.getObjectPosition(self.base_h, -1)
        ori = self.sim.getObjectOrientation(self.base_h, -1)
        return np.array([pos[0], pos[1], ori[2]], dtype=float)

    def read_sonars(self) -> Tuple[np.ndarray, np.ndarray]:
        dets = np.zeros(16, dtype=bool)
        dists = np.full(16, np.inf)
        for i, sh in enumerate(self.sonars):
            res = self.sim.readProximitySensor(sh)
            if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0]:
                dets[i] = True
                dists[i] = float(res[1])
        return dets, dists

    def set_wheels(self, wl: float, wr: float):
        self.sim.setJointTargetVelocity(self.left_h, float(wl))
        self.sim.setJointTargetVelocity(self.right_h, float(wr))


# ==============================================================================
# 4. AUTONOMOUS MULTI-TARGET RUNNER
# ==============================================================================
def run_soal2(mode: str = "apf_bug2", max_time_s: float = 90.0, port: int = 23000):
    robot = Robot(port=port)
    geom = robot.introspect_geometry()
    kin = P3DXKinematics(geom)
    nav = APFBug2Navigator(mode=mode)
    targets = robot.get_targets()
    print(f"[SOAL 2] r={geom.wheel_radius:.4f} m, L={geom.track_width:.4f} m, mode={mode}, targets={len(targets)}")

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    kpi_log = CSVLogger(
        os.path.join(log_dir, "soal2_kpi.csv"),
        ["timestamp", "mode", "status", "targets_reached", "total_targets",
         "travel_time_s", "path_length_m", "min_clearance_m", "collisions"],
    )
    trace_path = os.path.join(log_dir, "soal2_trace.csv")
    if os.path.isfile(trace_path):
        os.remove(trace_path)
    trace_log = CSVLogger(
        trace_path,
        ["time_s", "x_m", "y_m", "theta_rad", "state", "min_sonar_m"],
    )

    robot.start()
    try:
        pose = robot.get_pose()
        prev_xy = pose[:2].copy()
        path_len = 0.0
        min_clear = np.inf
        collisions = 0
        reached_count = 0
        t_start = robot.sim_time()

        for idx, tgt in enumerate(targets, start=1):
            nav.set_goal(robot.get_pose()[:2], tgt)
            print(f"  -> Navigating to Target {idx}: ({tgt[0]:.2f}, {tgt[1]:.2f})")
            while robot.sim_time() - t_start < max_time_s:
                pose = robot.get_pose()
                dets, dists = robot.read_sonars()
                pts_r, valid_d = kin.sonars_to_robot_points(dets, dists)

                step_d = float(np.linalg.norm(pose[:2] - prev_xy))
                path_len += step_d
                prev_xy = pose[:2].copy()

                cur_min = float(np.min(valid_d)) if len(valid_d) else np.inf
                min_clear = min(min_clear, cur_min)
                if cur_min < 0.04:
                    collisions += 1

                v, w, reached = nav.step_control(pose, pts_r, valid_d, robot.sim_time())
                wl, wr = kin.ik(v, w)
                robot.set_wheels(wl, wr)
                robot.step()

                trace_log.log({
                    "time_s": f"{robot.sim_time():.3f}",
                    "x_m": f"{pose[0]:.4f}", "y_m": f"{pose[1]:.4f}", "theta_rad": f"{pose[2]:.4f}",
                    "state": nav.state, "min_sonar_m": f"{cur_min:.4f}" if np.isfinite(cur_min) else "inf",
                })
                if reached:
                    reached_count += 1
                    print(f"     Reached Target {idx} at t={robot.sim_time():.2f}s (state={nav.state})")
                    break

        robot.set_wheels(0.0, 0.0)
        total_t = robot.sim_time() - t_start
        ok = (reached_count == len(targets)) and (collisions == 0)
        kpi_log.log({
            "mode": mode, "status": "PASS" if ok else "FAIL",
            "targets_reached": reached_count, "total_targets": len(targets),
            "travel_time_s": f"{total_t:.2f}", "path_length_m": f"{path_len:.3f}",
            "min_clearance_m": f"{min_clear:.3f}", "collisions": collisions,
        })
        print(f"\n[SOAL 2 DONE] {'PASS' if ok else 'FAIL'} | {reached_count}/{len(targets)} targets | L={path_len:.2f}m | min_d={min_clear:.3f}m | col={collisions}")
    finally:
        robot.stop()


def self_test():
    kin = P3DXKinematics(P3DXGeometry(0.0975, 0.331, np.tile(np.eye(4), (16, 1, 1))))
    wl, wr = kin.ik(0.3, 0.5)
    assert np.isfinite(wl) and np.isfinite(wr)
    nav = APFBug2Navigator("apf_bug2")
    nav.set_goal(np.array([0.0, 0.0]), np.array([2.0, 0.0]))
    v, w, done = nav.step_control(np.array([0.0, 0.0, 0.0]), np.zeros((0, 2)), np.zeros((0,)), 0.1)
    assert v > 0.0 and not done
    print("[SELF-TEST PASS] main_soal2.py P3DX kinematics & APF/Bug2 verified.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["apf", "apf_bug2"], default="apf_bug2")
    ap.add_argument("--max-time", type=float, default=90.0)
    ap.add_argument("--port", type=int, default=23000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        run_soal2(mode=args.mode, max_time_s=args.max_time, port=args.port)
