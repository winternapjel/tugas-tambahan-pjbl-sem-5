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
    def __init__(self, mode: str = "vfh", k_att: float = 1.6, k_rep: float = 0.055, d0: float = 0.48):
        self.mode = mode
        self.k_att = k_att
        self.k_rep = k_rep
        self.d0 = d0
        self.v_max = 0.54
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
        g_ang = float(np.arctan2(p_g_r[1], p_g_r[0]))
        f_att = self.k_att * (p_g_r / max(rho, 0.25))

        # Modified APF (Ge & Cui): scale repulsion near goal to prevent GNRON wall-spinning,
        # and normalize by active sonar count so flat walls do not multiply repulsion by 5x.
        f_rep = np.zeros(2)
        active_cnt = 0
        gnron_scale = min(1.0, (rho / 0.45) ** 2)
        for pt, d in zip(pts_r, dists):
            if d < self.d0:
                ds = max(d, 0.06)
                u_away = -pt / max(float(np.linalg.norm(pt)), 1e-6)
                # Tangential swirl breaks head-on symmetry on convex pillars/plants
                u_tang = np.array([-u_away[1], u_away[0]])
                scale = 1.0 if d < 0.16 else gnron_scale
                mag = scale * self.k_rep * (1.0 / ds - 1.0 / self.d0) * (1.0 / ds**2)
                f_rep += mag * (u_away + 0.20 * u_tang)
                active_cnt += 1
        if active_cnt > 1:
            f_rep /= np.sqrt(active_cnt)
        # Cap repulsion magnitude so it never causes violent 180-deg oscillation in open space
        rep_norm = float(np.linalg.norm(f_rep))
        if rep_norm > 2.2 * self.k_att:
            f_rep *= (2.2 * self.k_att) / rep_norm

        f_tot = f_att + f_rep
        f_norm = float(np.linalg.norm(f_tot))
        th_f = float(np.arctan2(f_tot[1], f_tot[0]))

        # Only consider robot trapped if an obstacle is actually blocking the front/goal direction
        has_front_obs = any(
            abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(55) and d < 0.65
            for pt, d in zip(pts_r, dists)
        )
        goal_clear = all(
            not (abs(wrap_to_pi(float(np.arctan2(pt[1], pt[0])) - g_ang)) < np.deg2rad(32) and d < min(0.50, rho))
            for pt, d in zip(pts_r, dists)
        )

        if self.mode == "gtg":
            # Pure Go-to-Goal pose control (Modul 4/5 baseline, ignores obstacles)
            w = float(np.clip(2.2 * g_ang, -self.w_max, self.w_max))
            v = float(np.clip(0.8 * rho * max(0.0, np.cos(g_ang)), 0.0, self.v_max))
            return v, w, False

        if self.mode == "apf":
            # Pure Artificial Potential Field (no U-trap escape; used as comparison baseline)
            front_min = min([d for pt, d in zip(pts_r, dists) if abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(28)], default=10.0)
            w = float(np.clip(2.2 * th_f, -self.w_max, self.w_max))
            speed_scale = min(1.0, max(0.0, (front_min - 0.14) / 0.30))
            v = float(np.clip(self.v_max * speed_scale * min(1.0, f_norm / 0.6) * max(0.0, np.cos(th_f)), 0.0, self.v_max))
            return v, w, False

        if self.mode == "apf_bug2":
            # Hybrid APF + Bug2 Wall-Following (M-line & hit-point U-trap escape)
            if self.state == "APF":
                if not has_front_obs and abs(th_f) > np.deg2rad(40):
                    self._hist.clear()
                elif has_front_obs and (f_norm < 0.25 or self._is_stuck(sim_t, rho)):
                    self.state = "WALL_FOLLOW"
                    self.rho_hit = rho
                    self.wf_enter_t = sim_t
                    self._hist.clear()
            elif self.state == "WALL_FOLLOW":
                wf_t = sim_t - self.wf_enter_t
                # True Bug2 leave condition: strictly closer to goal than hit-point and line-of-sight clear
                if goal_clear and rho < self.rho_hit - 0.12 and (
                    self._dist_mline(p) < 0.45 or wf_t > 2.0
                ):
                    self.state = "APF"
                    self._hist.clear()

            if self.state == "WALL_FOLLOW":
                front_d = min([d for pt, d in zip(pts_r, dists) if abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(40)], default=10.0)
                right_d = min([d for pt, d in zip(pts_r, dists) if -np.deg2rad(125) < np.arctan2(pt[1], pt[0]) < -np.deg2rad(20)], default=10.0)
                if front_d < 0.36:
                    return 0.0, self.w_max * 0.80, False
                if right_d > 0.80:
                    if goal_clear and rho < self.rho_hit - 0.08:
                        self.state = "APF"
                        self._hist.clear()
                    else:
                        # Tight corner wrap (R ~ 0.21 m) around the outer tip of the U-trap wall
                        return self.v_max * 0.35, -1.10, False
                else:
                    return self.v_max * 0.62, float(np.clip(2.0 * (0.34 - right_d), -self.w_max, self.w_max)), False

            front_min = min([d for pt, d in zip(pts_r, dists) if abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(28)], default=10.0)
            w = float(np.clip(2.2 * th_f, -self.w_max, self.w_max))
            speed_scale = min(1.0, max(0.0, (front_min - 0.14) / 0.30))
            v = float(np.clip(self.v_max * speed_scale * min(1.0, f_norm / 0.6) * max(0.0, np.cos(th_f)), 0.0, self.v_max))
            return v, w, False

        # Default mode == "vfh": 36-Sector Valley-Centered VFH + U-trap escape commitment
        n_bins = 36
        angles = np.linspace(-np.pi, np.pi, n_bins, endpoint=False)
        hist = np.zeros(n_bins, dtype=float)
        d_sense = 0.90
        half_cone = np.deg2rad(44.0)
        for pt, d in zip(pts_r, dists):
            if d < d_sense:
                obs_ang = float(np.arctan2(pt[1], pt[0]))
                weight = (d_sense - d) / max(d, 0.08)
                for k, a in enumerate(angles):
                    da = abs(wrap_to_pi(a - obs_ang))
                    if da < half_cone:
                        hist[k] = max(hist[k], weight * (1.0 - da / half_cone))

        if self.state == "APF":
            if not has_front_obs and abs(g_ang) > np.deg2rad(40):
                self._hist.clear()
            elif has_front_obs and self._is_stuck(sim_t, rho):
                self.state = "WALL_FOLLOW"
                self.rho_hit = rho
                self.wf_enter_t = sim_t
                self._hist.clear()
        elif self.state == "WALL_FOLLOW":
            if goal_clear and (rho < self.rho_hit - 0.15 or (sim_t - self.wf_enter_t) > 4.5):
                self.state = "APF"
                self._hist.clear()

        # Wide-cone close-range guard: angled sonars (45-80 deg) see plant pots first.
        close = [(d, float(np.arctan2(pt[1], pt[0]))) for pt, d in zip(pts_r, dists)
                 if abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(80)]
        if close:
            d_c, a_c = min(close, key=lambda t: t[0])
            if d_c < 0.10:
                # Hard stop: back off and rotate away from the nearest obstacle side
                away = -1.0 if a_c > 0 else 1.0
                return -0.10, away * self.w_max * 0.6, False

        if self.state == "WALL_FOLLOW":
            front_d = min([d for pt, d in zip(pts_r, dists) if abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(42)], default=10.0)
            if front_d < 0.45:
                return 0.0, self.w_max * 0.80, False
            return self.v_max * 0.60, -0.35, False

        free_mask = hist < 0.55
        if np.any(free_mask):
            free_idx = np.where(free_mask)[0]
            # Strong hist[k] weight centers P3DX in free valleys instead of grazing obstacles
            best_k = min(free_idx, key=lambda k: abs(wrap_to_pi(angles[k] - g_ang)) + 1.25 * hist[k])
            steer = float(angles[best_k])
        else:
            steer = float(angles[int(np.argmin(hist))])

        front_min = min([d for pt, d in zip(pts_r, dists) if abs(np.arctan2(pt[1], pt[0])) < np.deg2rad(32)], default=10.0)
        w = float(np.clip(2.4 * steer, -self.w_max, self.w_max))
        speed_scale = min(1.0, max(0.0, (front_min - 0.24) / 0.36))
        v = float(np.clip(self.v_max * speed_scale * max(0.0, np.cos(steer)), 0.0, self.v_max))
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

    def set_start_pose(self, x: float, y: float, yaw: float = 0.0):
        self.sim.setObjectPosition(self.base_h, -1, [float(x), float(y), 0.1387])
        self.sim.setObjectOrientation(self.base_h, -1, [0.0, 0.0, float(yaw)])
        self.sim.resetDynamicObject(self.base_h)


# ==============================================================================
# 4. 10 TEST SCENARIOS (INCLUDING U-SHAPED DEAD-END TRAPS S7 & S8)
# ==============================================================================
SCENARIOS = {
    "S1":  {"desc": "Obstacle-free baseline (Go-to-Goal)",     "start": (-1.5,  1.2, 0.0), "targets": [(-1.5, 0.0), (-1.5, -1.2)]},
    "S2":  {"desc": "Single plant on line of sight",           "start": (-1.4,  0.4, 0.0), "targets": [( 1.0,  0.4)]},
    "S3":  {"desc": "Two plants slalom",                       "start": (-1.5,  0.6, 0.0), "targets": [( 1.5, -0.5)]},
    "S4":  {"desc": "Corridor between Plant1 & Plant2",        "start": (-0.6,  1.4, -1.5), "targets": [( 0.9, -1.2)]},
    "S5":  {"desc": "Cluttered diagonal crossing",             "start": (-1.5,  1.4, -0.7), "targets": [( 1.5, -1.3)]},
    "S6":  {"desc": "Reverse diagonal patrol",                 "start": ( 1.5, -1.3,  2.4), "targets": [(-1.4,  1.3)]},
    "S7":  {"desc": "DEAD-END U-Trap (direct mouth entry)",    "start": (-1.0, -1.0,  0.0), "targets": [( 0.95, -1.0)]},
    "S8":  {"desc": "DEAD-END Deep U-Trap + multi-target",     "start": (-0.35,-1.0,  0.0), "targets": [( 0.95, -1.0), (1.4, 1.2)]},
    "S9":  {"desc": "Full 3-target patrol (default scene)",    "start": (-1.6, -1.2,  0.0), "targets": [(-1.0,  1.2), (0.75, -1.0), (1.5, 1.2)]},
    "S10": {"desc": "Goal near obstacle (GNRON check)",        "start": (-1.4, -0.2,  0.0), "targets": [( 0.35, -0.2)]},
}


def run_soal2(
    mode: str = "vfh",
    scenario: str = "S9",
    max_time_s: float = 60.0,
    port: int = 23000,
    robot: Robot = None,
) -> bool:
    own_robot = robot is None
    if own_robot:
        robot = Robot(port=port)
    geom = robot.introspect_geometry()
    kin = P3DXKinematics(geom)
    nav = APFBug2Navigator(mode=mode)

    sc = SCENARIOS.get(scenario, SCENARIOS["S9"])
    targets = [np.array(t, dtype=float) for t in sc["targets"]]
    print(f"[SOAL 2] {scenario} ({sc['desc']}) | mode={mode} | r={geom.wheel_radius:.4f}m, L={geom.track_width:.4f}m")

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    kpi_log = CSVLogger(
        os.path.join(log_dir, "soal2_kpi.csv"),
        ["timestamp", "scenario", "mode", "status", "targets_reached", "total_targets",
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
        sx, sy, sth = sc["start"]
        robot.set_start_pose(sx, sy, sth)
        robot.step()

        pose = robot.get_pose()
        prev_xy = pose[:2].copy()
        path_len = 0.0
        min_clear = np.inf
        collisions = 0
        reached_count = 0
        t_start = robot.sim_time()

        for idx, tgt in enumerate(targets, start=1):
            nav.set_goal(robot.get_pose()[:2], tgt)
            while robot.sim_time() - t_start < max_time_s:
                pose = robot.get_pose()
                dets, dists = robot.read_sonars()
                pts_r, valid_d = kin.sonars_to_robot_points(dets, dists)

                path_len += float(np.linalg.norm(pose[:2] - prev_xy))
                prev_xy = pose[:2].copy()

                cur_min = float(np.min(valid_d)) if len(valid_d) else np.inf
                min_clear = min(min_clear, cur_min)
                if cur_min < 0.08:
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
                    print(f"     Reached T{idx} ({tgt[0]:.2f}, {tgt[1]:.2f}) at t={robot.sim_time()-t_start:.2f}s (state={nav.state})")
                    break

        robot.set_wheels(0.0, 0.0)
        total_t = robot.sim_time() - t_start
        ok = (reached_count == len(targets)) and (collisions == 0)
        kpi_log.log({
            "scenario": scenario, "mode": mode, "status": "PASS" if ok else "FAIL",
            "targets_reached": reached_count, "total_targets": len(targets),
            "travel_time_s": f"{total_t:.2f}", "path_length_m": f"{path_len:.3f}",
            "min_clearance_m": f"{min_clear:.3f}", "collisions": collisions,
        })
        print(f"  => [{scenario} | {mode}] {'PASS' if ok else 'FAIL'} | {reached_count}/{len(targets)} | t={total_t:.1f}s | L={path_len:.2f}m | min_d={min_clear:.3f}m | col={collisions}")
        return ok
    finally:
        robot.stop()
        while robot.sim.getSimulationState() != robot.sim.simulation_stopped:
            pass


def run_all_10_scenarios(modes: List[str], max_time_s: float = 55.0, port: int = 23000):
    robot = Robot(port=port)
    for m in modes:
        passed = 0
        print(f"\n================ RUNNING 10 SCENARIOS ({m.upper()}) ================")
        for sid in [f"S{i}" for i in range(1, 11)]:
            if run_soal2(mode=m, scenario=sid, max_time_s=max_time_s, port=port, robot=robot):
                passed += 1
        print(f"=== SUMMARY ({m.upper()}): {passed}/10 SCENARIOS PASSED (Target >= 8/10) ===")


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
    ap.add_argument("--mode", choices=["gtg", "apf", "apf_bug2", "vfh"], default="vfh")
    ap.add_argument("--scenario", choices=list(SCENARIOS.keys()), default="S9")
    ap.add_argument("--run-all-10", action="store_true", help="Run all 10 scenarios (S1..S10) for --mode")
    ap.add_argument("--compare", action="store_true", help="Compare pure APF vs VFH across all 10 scenarios")
    ap.add_argument("--max-time", type=float, default=55.0)
    ap.add_argument("--port", type=int, default=23000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.compare:
        run_all_10_scenarios(["apf", "vfh"], max_time_s=args.max_time, port=args.port)
    elif args.run_all_10:
        run_all_10_scenarios([args.mode], max_time_s=args.max_time, port=args.port)
    else:
        run_soal2(mode=args.mode, scenario=args.scenario, max_time_s=args.max_time, port=args.port)
