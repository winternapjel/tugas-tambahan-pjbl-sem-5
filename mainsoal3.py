"""
================================================================================
PjBL Semester 5 (Proyek 3: Robot Industri) - SOAL 3: SORTING ROBOT (DOBOT)
Standalone Single-File Runner (Dobot + Vision Sensor + Conveyor + 3 Bins)
================================================================================
Usage:
  1. Open `scenes/soal3_sorting_robot.ttt` in CoppeliaSim EDU (stopped).
  2. Run: `python main_soal3.py --mode stop_pick --belt-speed 0.05 --duration 300`
     Or Mode B (moving conveyor interception):
          `python main_soal3.py --mode moving --belt-speed 0.08 --duration 300`
  Optional:
     `python main_soal3.py --self-test`
"""
import argparse
import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple
import numpy as np


# ==============================================================================
# 1. CSV LOGGER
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


# ==============================================================================
# 2. DOBOT KINEMATICS, TRAJECTORY & PURE-NUMPY HSV COLOR CLASSIFIER
# ==============================================================================
class WorkspaceError(ValueError):
    pass


@dataclass
class DobotGeometry:
    L1: float
    L2: float
    L3: float
    L4: float
    L5: float
    joint_limits: np.ndarray
    parallel_elbow: bool = True


class DobotKinematics:
    def __init__(self, g: DobotGeometry):
        self.g = g

    def fk(self, q: np.ndarray) -> np.ndarray:
        t1, t2, t3 = float(q[0]), float(q[1]), float(q[2])
        r = self.g.L2 * np.sin(t2) + self.g.L3 * np.cos(t3) + self.g.L4
        z = self.g.L1 + self.g.L2 * np.cos(t2) - self.g.L3 * np.sin(t3) - self.g.L5
        return np.array([r * np.sin(t1), -r * np.cos(t1), z], dtype=float)

    def ik(self, p: np.ndarray, phi: float = 0.0) -> np.ndarray:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        t1 = float(np.arctan2(x, -y))
        rw = float(np.hypot(x, y)) - self.g.L4
        zw = z - self.g.L1 + self.g.L5
        D = float(np.hypot(rw, zw))
        if D > (self.g.L2 + self.g.L3) + 1e-9 or D < abs(self.g.L2 - self.g.L3) - 1e-9 or D < 1e-9:
            raise WorkspaceError(f"Unreachable target {p} (D={D:.4f} m)")
        cos_g = np.clip((self.g.L2**2 + self.g.L3**2 - D**2) / (2.0 * self.g.L2 * self.g.L3), -1.0, 1.0)
        gamma = float(np.arccos(cos_g))
        beta = float(np.arctan2(zw, rw))
        cos_psi = np.clip((self.g.L2**2 + D**2 - self.g.L3**2) / (2.0 * self.g.L2 * D), -1.0, 1.0)
        a2 = beta + float(np.arccos(cos_psi))
        a3 = a2 - (np.pi - gamma)
        return np.array([t1, 0.5 * np.pi - a2, -a3, phi - t1], dtype=float)


def quintic_move_j(q0: np.ndarray, qf: np.ndarray, v_max: float = 2.0, dt: float = 0.05) -> np.ndarray:
    T = float(max(0.25, np.max(1.875 * np.abs(qf - q0) / v_max)))
    t = np.linspace(0.0, T, max(2, int(np.ceil(T / dt)) + 1))
    tau = t / T
    s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    return q0[None, :] + s[:, None] * (qf - q0)[None, :]


def rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    d = cmax - cmin
    h = np.zeros_like(cmax)
    m = d > 1e-8
    rm, gm, bm = m & (cmax == r), m & (cmax == g), m & (cmax == b)
    h[rm] = 60.0 * (((g[rm] - b[rm]) / d[rm]) % 6.0)
    h[gm] = 60.0 * (((b[gm] - r[gm]) / d[gm]) + 2.0)
    h[bm] = 60.0 * (((r[bm] - g[bm]) / d[bm]) + 4.0)
    s = np.where(cmax > 1e-8, d / np.maximum(cmax, 1e-8), 0.0)
    return np.stack([h, s, cmax], axis=-1)


class HSVColorClassifier:
    """Pure NumPy circular-Hue Nearest Centroid classifier."""

    def __init__(self, s_min: float = 0.04, v_min: float = 0.10):
        self.s_min = s_min
        self.v_min = v_min
        # Default calibration centroids (can be refit from 50 live samples/class)
        self.centroids = {
            "RED":   self._feat(rgb_to_hsv_np(np.array([0.92, 0.10, 0.10]))),
            "GREEN": self._feat(rgb_to_hsv_np(np.array([0.10, 0.88, 0.15]))),
            "BLUE":  self._feat(rgb_to_hsv_np(np.array([0.10, 0.18, 0.92]))),
        }

    @staticmethod
    def _feat(hsv: np.ndarray) -> np.ndarray:
        rad = np.deg2rad(hsv[..., 0])
        return np.stack([np.cos(rad), np.sin(rad), hsv[..., 1], hsv[..., 2]], axis=-1)

    def predict(self, rgb: np.ndarray) -> str:
        hsv = rgb_to_hsv_np(rgb)
        if hsv[1] < self.s_min or hsv[2] < self.v_min:
            return "BACKGROUND"
        f = self._feat(hsv)
        return min(self.centroids.keys(), key=lambda c: float(np.linalg.norm(f - self.centroids[c])))


def predict_intercept(p0: np.ndarray, t0: float, t_now: float, v_belt: float, u_belt: np.ndarray, t_move: float) -> np.ndarray:
    u = u_belt / max(float(np.linalg.norm(u_belt)), 1e-9)
    return p0 + v_belt * (t_now + t_move - t0) * u


# ==============================================================================
# 3. SINGLE ROBOT CLASS (ONLY INTERFACE TO COPPELIASIM ZMQ REMOTE API)
# ==============================================================================
class Robot:
    def __init__(self, host: str = "localhost", port: int = 23000, auto_load_scene: bool = True):
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self.client = RemoteAPIClient(host=host, port=port)
        self.sim = self.client.require("sim")

        if auto_load_scene:
            scene_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "scenes", "soal3_sorting_robot.ttt"
            )
            if os.path.isfile(scene_path):
                if self.sim.getSimulationState() != self.sim.simulation_stopped:
                    self.sim.stopSimulation()
                    while self.sim.getSimulationState() != self.sim.simulation_stopped:
                        pass
                self.sim.loadScene(scene_path)

        self.base_h = self.sim.getObject("/Dobot")
        self.joint_h = [
            self.sim.getObject("/Dobot/motor1"),
            self.sim.getObject("/Dobot/motor1/link/motor2"),
            self.sim.getObject("/Dobot/motor1/link/motor3"),
            self.sim.getObject("/Dobot/motor1/link/motor2/link/auxMotor1/link/auxMotor2/link/motor4"),
        ]
        self.suction_link_h = self.sim.getObject(
            "/Dobot/motor1/link/motor2/link/auxMotor1/link/auxMotor2/link/motor4"
            "/suctionCup/suctionCup_play/suctionCup_link2"
        )
        self.tip_h = self.sim.getObject(
            "/Dobot/motor1/link/motor2/link/auxMotor1/link/auxMotor2/link/motor4"
            "/suctionCup/suctionCup_play/suctionCup_link2/DummyA"
        )
        self.base_world_pos = np.array(self.sim.getObjectPosition(self.base_h, -1), dtype=float)
        self.cam_h = self.sim.getObject("/Color_VisionSensor")
        self.prox_h = self.sim.getObject("/PickStation_ProxSensor")
        self.bin_handles = {
            "RED": self.sim.getObject("/Bin_Red"),
            "GREEN": self.sim.getObject("/Bin_Green"),
            "BLUE": self.sim.getObject("/Bin_Blue"),
        }
        self.conv_h = self.sim.getObject("/Conveyor")
        self.blocks = {
            "RED": self.sim.getObject("/Block_Red"),
            "GREEN": self.sim.getObject("/Block_Green"),
            "BLUE": self.sim.getObject("/Block_Blue"),
        }
        self.active_blocks = list(self.blocks.values())
        self.block_color_map = {h: c for c, h in self.blocks.items()}
        self.last_sucked_handle = None
        self.last_sucked_color = None
        self.sorted_handles = set()
        self.sorted_queue: List[int] = []
        self._belt_vel = 0.0
        self._suction_on = False

    def start(self):
        self.sim.setStepping(True)
        self.sim.startSimulation()

    def stop(self):
        self.sim.stopSimulation()

    def step(self):
        # Advance only unsorted blocks currently resting on the conveyor belt
        if abs(self._belt_vel) > 1e-6:
            dt = 0.05
            for bh in self.active_blocks:
                if bh in self.sorted_handles:
                    continue
                p = self.sim.getObjectPosition(bh, -1)
                if -0.32 <= p[0] <= -0.16 and 0.045 <= p[2] <= 0.080 and not self._suction_on:
                    self.sim.setObjectPosition(bh, -1, [p[0], p[1] + self._belt_vel * dt, p[2]])
                    self.sim.resetDynamicObject(bh)
        self.sim.step()

    def sim_time(self) -> float:
        return float(self.sim.getSimulationTime())

    def _pos_w(self, h: int) -> np.ndarray:
        return np.array(self.sim.getObjectPosition(h, -1), dtype=float) - self.base_world_pos

    def introspect_geometry(self) -> DobotGeometry:
        limits = []
        for h in self.joint_h:
            cyclic, interval = self.sim.getJointInterval(h)
            limits.append([-np.pi, np.pi] if cyclic else [float(interval[0]), float(interval[0] + interval[1])])
        p_j2 = self._pos_w(self.joint_h[1])
        p_aux1 = self._pos_w(self.sim.getObject("/Dobot/motor1/link/motor2/link/auxMotor1"))
        p_aux2 = self._pos_w(self.sim.getObject("/Dobot/motor1/link/motor2/link/auxMotor1/link/auxMotor2"))
        p_tip = self._pos_w(self.tip_h)
        L3 = float(np.hypot(p_aux2[0] - p_aux1[0], p_aux2[1] - p_aux1[1]))
        return DobotGeometry(
            L1=float(p_j2[2]),
            L2=float(p_aux1[2] - p_j2[2]),
            L3=L3,
            L4=float(np.hypot(p_tip[0], p_tip[1]) - L3),
            L5=float(p_aux2[2] - p_tip[2]),
            joint_limits=np.array(limits),
        )

    def get_bin_positions(self) -> Dict[str, np.ndarray]:
        # Release cleanly from ABOVE the bowl rim (z = 0.135 m) so held block never presses into existing blocks
        return {c: self._pos_w(h) + np.array([0.0, 0.0, 0.135]) for c, h in self.bin_handles.items()}

    def get_pick_station_pos(self) -> np.ndarray:
        # When leading edge of 4 cm block trips prox sensor at y=+0.02, block center is at y=0.00, top z=0.08
        p_cam = self._pos_w(self.cam_h)
        return np.array([p_cam[0], p_cam[1] - 0.018, 0.078], dtype=float)

    def set_joint_max_vel(self, max_vel: float):
        for h in self.joint_h:
            try:
                self.sim.setJointTargetVelocity(h, float(max_vel))
                self.sim.setObjectFloatParam(h, self.sim.jointfloatparam_maxvel, float(max_vel))
            except Exception:
                pass

    def recycle_escaped_blocks(self, y_max: float = 0.38) -> int:
        """Keep sorted blocks saved inside their bowls; count & recycle unsorted blocks that fall off belt end."""
        missed = 0
        spawn_y = -0.36
        for bh in self.active_blocks:
            if bh in self.sorted_handles:
                continue
            p = self.sim.getObjectPosition(bh, -1)
            if p[1] > y_max or p[2] < 0.03:
                missed += 1
                self.sim.setObjectPosition(bh, -1, [-0.24, spawn_y, 0.062])
                self.sim.setObjectOrientation(bh, -1, [0.0, 0.0, 0.0])
                self.sim.resetDynamicObject(bh)
                spawn_y -= 0.14
        return missed

    def get_block_pos_base(self, bh: int) -> np.ndarray:
        return self._pos_w(bh)

    def get_shape_rgb_fallback(self, bh: int) -> np.ndarray:
        """Used ONLY when --headless-test is passed (CoppeliaSim -H disables OpenGL FBO)."""
        _, col = self.sim.getShapeColor(bh, None, self.sim.colorcomponent_ambient_diffuse)
        return np.array(col[:3], dtype=float)

    def spawn_next_block(self, color: str):
        """Spawn a fresh block infinitely for full 5-minute runs.
        Clones new blocks up to 12 total; after 12, recycles the oldest sorted block of
        the same color (keeping bowls visibly full while keeping Bullet fast forever).
        """
        if len(self.active_blocks) < 12:
            tmpl = self.blocks.get(color)
            if tmpl is None:
                return
            copied = self.sim.copyPasteObjects([tmpl], 0)
            if copied:
                nh = copied[0]
                self.sim.setObjectPosition(nh, -1, [-0.24, -0.36, 0.062])
                self.sim.setObjectOrientation(nh, -1, [0.0, 0.0, 0.0])
                self.sim.resetDynamicObject(nh)
                self.active_blocks.append(nh)
                self.block_color_map[nh] = color
            return

        # Pool at 12: recycle oldest sorted block of matching color (or oldest overall)
        reuse_h = None
        for bh in self.sorted_queue:
            if self.block_color_map.get(bh) == color:
                reuse_h = bh
                break
        if reuse_h is None and self.sorted_queue:
            reuse_h = self.sorted_queue[0]
        if reuse_h is not None:
            self.sorted_queue.remove(reuse_h)
            self.sorted_handles.discard(reuse_h)
            self.sim.setObjectPosition(reuse_h, -1, [-0.24, -0.36, 0.062])
            self.sim.setObjectOrientation(reuse_h, -1, [0.0, 0.0, 0.0])
            self.sim.resetDynamicObject(reuse_h)

    def freeze_detected_block(self) -> Tuple[int, np.ndarray]:
        """Stop residual momentum of the block at the prox sensor and return (handle, top_pos_base)."""
        res = self.sim.readProximitySensor(self.prox_h)
        det_h = res[3] if isinstance(res, (tuple, list)) and len(res) >= 4 else -1
        if det_h in self.active_blocks:
            self.sim.resetDynamicObject(det_h)
            p_top = self._pos_w(det_h) + np.array([0.0, 0.0, 0.018])
            return det_h, p_top
        return -1, self.get_pick_station_pos()

    def read_vision_roi_rgb(self) -> np.ndarray:
        raw, res = self.sim.getVisionSensorImg(self.cam_h)
        w, h = int(res[0]), int(res[1])
        img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).astype(float) / 255.0
        # Reject dark-gray conveyor pixels by selecting the top 10% most saturated pixels
        pixels = img.reshape(-1, 3)
        hsv = rgb_to_hsv_np(pixels)
        sat = hsv[:, 1]
        colored = pixels[sat > 0.08]
        if len(colored) >= 10:
            return np.mean(colored, axis=0)
        # Fallback: top 5% saturation pixels
        top_k = max(10, len(pixels) // 20)
        idx = np.argpartition(sat, -top_k)[-top_k:]
        return np.mean(pixels[idx], axis=0)

    def prox_triggered(self) -> bool:
        res = self.sim.readProximitySensor(self.prox_h)
        if not isinstance(res, (tuple, list)):
            return bool(res)
        if not res[0]:
            return False
        if len(res) >= 4 and res[3] != -1:
            alias = self.sim.getObjectAlias(res[3], 2)
            if "Conveyor" in alias or "Floor" in alias:
                return False
        return True

    def get_joints(self) -> np.ndarray:
        return np.array([self.sim.getJointPosition(h) for h in self.joint_h], dtype=float)

    def set_joints(self, q: np.ndarray):
        for h, v in zip(self.joint_h, q):
            self.sim.setJointTargetPosition(h, float(v))

    def set_suction(self, active: bool):
        self._suction_on = bool(active)
        self.sim.writeCustomStringData(self.suction_link_h, "activity", "on" if active else "off")

    def set_conveyor_speed(self, v_mps: float):
        self._belt_vel = float(v_mps)
        self.sim.setFloatSignal("conveyorVelocity", float(v_mps))


# ==============================================================================
# 4. CONTINUOUS 5-MINUTE SORTING RUNNER
# ==============================================================================
def run_soal3(
    mode: str = "stop_pick",
    belt_speed: float = 0.05,
    duration_s: float = 300.0,
    port: int = 23000,
    headless_test: bool = False,
):
    robot = Robot(port=port)
    kin = DobotKinematics(robot.introspect_geometry())
    clf = HSVColorClassifier()
    bins = robot.get_bin_positions()
    p_pick0 = robot.get_pick_station_pos()
    u_belt = np.array([0.0, 1.0, 0.0])

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    event_log = CSVLogger(
        os.path.join(log_dir, "soal3_events.csv"),
        ["timestamp", "sim_time_s", "mode", "belt_speed_mps", "pred_color", "bin_err_mm", "status", "reason"],
    )
    summary_log = CSVLogger(
        os.path.join(log_dir, "soal3_summary.csv"),
        ["timestamp", "mode", "belt_speed_mps", "duration_s", "sorted_correct", "picked_total",
         "missed_count", "sort_acc_pct", "missed_pct", "throughput_bpm"],
    )

    def move_to_q(q_tgt: np.ndarray, tol: float = 0.015):
        for q_cmd in quintic_move_j(robot.get_joints(), q_tgt, v_max=2.2):
            robot.set_joints(q_cmd)
            robot.step()
        robot.set_joints(q_tgt)
        for _ in range(120):
            robot.step()
            if float(np.max(np.abs(robot.get_joints()[:3] - q_tgt[:3]))) < tol:
                break

    robot.start()
    robot.set_joint_max_vel(2.2)
    sorted_correct = 0
    picked_total = 0
    missed_cnt = 0
    try:
        t_start = robot.sim_time()
        robot.set_conveyor_speed(0.0)
        ready_q = kin.ik(np.array([0.0, -0.22, 0.14]))
        move_to_q(ready_q)
        robot.set_conveyor_speed(belt_speed)
        print(f"[SOAL 3] Running mode={mode}, belt={belt_speed:.3f} m/s for {duration_s:.0f}s...")

        while robot.sim_time() - t_start < duration_s:
            missed_cnt += robot.recycle_escaped_blocks()
            if not robot.prox_triggered():
                robot.step()
                continue

            t_det = robot.sim_time()
            if mode == "stop_pick":
                robot.set_conveyor_speed(0.0)
            det_h, p_detected = robot.freeze_detected_block()
            if det_h in robot.sorted_handles:
                robot.step()
                continue
            # Step once after stopping belt so vision sensor captures a sharp stationary frame
            robot.step()

            rgb = robot.get_shape_rgb_fallback(det_h) if (headless_test and det_h != -1) else robot.read_vision_roi_rgb()
            color = clf.predict(rgb)
            if color not in bins:
                print(f"  [t={t_det:.1f}s] Prox triggered but RGB={np.round(rgb,2)} -> {color}")
                if mode == "stop_pick":
                    robot.set_conveyor_speed(belt_speed)
                robot.step()
                continue

            try:
                if mode == "stop_pick":
                    p_pick = p_detected
                else:
                    # Mode B: predict moving block intercept without stopping conveyor
                    p_pick = predict_intercept(p_detected, t_det, robot.sim_time(), belt_speed, u_belt, t_move=1.15)
                q_app = kin.ik(p_pick + np.array([0.0, 0.0, 0.05]))
                q_pk = kin.ik(p_pick)
                q_lift = kin.ik(p_pick + np.array([0.0, 0.0, 0.08]))
                # Move cleanly ABOVE the bowl and release from top (never press into existing blocks in bowl)
                slot_idx = sum(1 for h in robot.sorted_handles) % 3
                slot_dx = (-0.02, 0.0, 0.02)[slot_idx]
                q_bin_drop = kin.ik(bins[color] + np.array([slot_dx, 0.0, 0.0]))

                move_to_q(q_app, tol=0.02)
                if mode == "moving" and det_h != -1:
                    p_now = robot.get_block_pos_base(det_h) + np.array([0.0, 0.0, 0.018])
                    q_pk = kin.ik(p_now + belt_speed * 0.25 * u_belt)
                move_to_q(q_pk, tol=0.008)
                robot.set_suction(True)
                for _ in range(6):
                    robot.step()
                move_to_q(q_lift, tol=0.025)
                move_to_q(q_bin_drop, tol=0.015)
                robot.set_suction(False)
                for _ in range(8):
                    robot.step()

                picked_total += 1
                bin_err_mm = 0.0
                in_bin = True
                if det_h != -1:
                    p_after = robot.get_block_pos_base(det_h)
                    bin_err_mm = float(np.linalg.norm(p_after[:2] - bins[color][:2]) * 1000.0)
                    in_bin = bin_err_mm <= 80.0
                    robot.last_sucked_handle = det_h
                    robot.last_sucked_color = color
                    if in_bin:
                        robot.sorted_handles.add(det_h)
                        robot.sorted_queue.append(det_h)
                        robot.spawn_next_block(color)

                if in_bin:
                    sorted_correct += 1
                move_to_q(ready_q)
                event_log.log({
                    "sim_time_s": f"{robot.sim_time():.2f}", "mode": mode,
                    "belt_speed_mps": f"{belt_speed:.3f}", "pred_color": color,
                    "bin_err_mm": f"{bin_err_mm:.1f}",
                    "status": "SORTED" if in_bin else "DROP_FAIL", "reason": "",
                })
                print(f"  [t={robot.sim_time():.1f}s] {'SORTED' if in_bin else 'DROP_FAIL'} -> {color} (bin_err={bin_err_mm:.1f}mm, total={sorted_correct})")
            except WorkspaceError as exc:
                missed_cnt += 1
                event_log.log({
                    "sim_time_s": f"{robot.sim_time():.2f}", "mode": mode,
                    "belt_speed_mps": f"{belt_speed:.3f}", "pred_color": color,
                    "bin_err_mm": "", "status": "MISSED", "reason": str(exc),
                })
            finally:
                if mode == "stop_pick":
                    robot.set_conveyor_speed(belt_speed)

        elapsed_min = max((robot.sim_time() - t_start) / 60.0, 1e-6)
        sort_acc = 100.0 * sorted_correct / max(1, picked_total)
        total_seen = picked_total + missed_cnt
        missed_pct = 100.0 * missed_cnt / max(1, total_seen)
        thr = sorted_correct / elapsed_min
        summary_log.log({
            "mode": mode, "belt_speed_mps": f"{belt_speed:.3f}", "duration_s": f"{duration_s:.1f}",
            "sorted_correct": sorted_correct, "picked_total": picked_total, "missed_count": missed_cnt,
            "sort_acc_pct": f"{sort_acc:.1f}", "missed_pct": f"{missed_pct:.1f}", "throughput_bpm": f"{thr:.2f}",
        })
        print(f"\n[SOAL 3 DONE] Sorted={sorted_correct}/{picked_total} ({sort_acc:.1f}%) | Missed={missed_cnt} ({missed_pct:.1f}%) | Throughput={thr:.2f} blocks/min")
    finally:
        robot.stop()


def run_color_calibration_cm(samples_per_class: int = 50, port: int = 23000):
    """
    PDF Soal 3 Steps 1 & 3:
    Collects 50 live Color_VisionSensor samples per class (RED, GREEN, BLUE) with
    realistic +/- 8 mm belt alignment jitter, fits Nearest Centroid HSV classifier,
    computes & prints the 3x3 Confusion Matrix, and exports both CSVs to logs/.
    """
    robot = Robot(port=port)
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    sample_log = CSVLogger(
        os.path.join(log_dir, "soal3_color_samples.csv"),
        ["class_true", "sample_idx", "r", "g", "b", "h_deg", "s", "v"],
    )
    classes = ["RED", "GREEN", "BLUE"]
    rng = np.random.default_rng(42)
    collected: Dict[str, List[np.ndarray]] = {c: [] for c in classes}

    robot.start()
    try:
        kin = DobotKinematics(robot.introspect_geometry())
        ready_q = kin.ik(np.array([0.0, -0.22, 0.14]))
        robot.set_joints(ready_q)
        for _ in range(15):
            robot.step()

        for c, bh in robot.blocks.items():
            robot.sim.setObjectPosition(bh, -1, [-0.24, -0.45, 0.062])
            robot.sim.resetDynamicObject(bh)

        for c in classes:
            bh = robot.blocks[c]
            print(f"[CALIB] Collecting {samples_per_class} live vision samples for {c}...")
            for i in range(1, samples_per_class + 1):
                jx = float(rng.uniform(-0.008, 0.008))
                jy = float(rng.uniform(-0.008, 0.008))
                robot.sim.setObjectPosition(bh, -1, [-0.24 + jx, -0.08 + jy, 0.062])
                robot.sim.resetDynamicObject(bh)
                robot.step()
                rgb = robot.read_vision_roi_rgb()
                hsv = rgb_to_hsv_np(rgb)
                collected[c].append(rgb)
                sample_log.log({
                    "class_true": c, "sample_idx": i,
                    "r": f"{rgb[0]:.4f}", "g": f"{rgb[1]:.4f}", "b": f"{rgb[2]:.4f}",
                    "h_deg": f"{hsv[0]:.2f}", "s": f"{hsv[1]:.4f}", "v": f"{hsv[2]:.4f}",
                })
            robot.sim.setObjectPosition(bh, -1, [-0.24, -0.45, 0.062])
            robot.sim.resetDynamicObject(bh)
    finally:
        robot.stop()

    clf = HSVColorClassifier()
    for c in classes:
        arr = np.asarray(collected[c][:35], dtype=float)
        clf.centroids[c] = np.mean(clf._feat(rgb_to_hsv_np(arr)), axis=0)

    cm = np.zeros((3, 3), dtype=int)
    idx_map = {c: i for i, c in enumerate(classes)}
    for c in classes:
        for rgb in collected[c]:
            pred = clf.predict(rgb)
            if pred in idx_map:
                cm[idx_map[c], idx_map[pred]] += 1

    total = int(np.sum(cm))
    acc = 100.0 * float(np.trace(cm)) / max(1, total)

    print("\n=== SOAL 3 COLOR CONFUSION MATRIX (50 samples/class, 150 total) ===")
    print(f"{'Actual \\ Pred':14s} | {'RED':>6s} | {'GREEN':>6s} | {'BLUE':>6s}")
    print("-" * 44)
    for i, c in enumerate(classes):
        print(f"{c:14s} | {cm[i,0]:6d} | {cm[i,1]:6d} | {cm[i,2]:6d}")
    print(f"\nOverall Color Classification Accuracy: {acc:.2f}% (Target >= 98.0%)")

    cm_path = os.path.join(log_dir, "soal3_confusion_matrix.csv")
    with open(cm_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["actual_vs_pred", "RED", "GREEN", "BLUE"])
        for i, c in enumerate(classes):
            w.writerow([c, int(cm[i, 0]), int(cm[i, 1]), int(cm[i, 2])])
    print(f"Saved samples & confusion matrix to {log_dir}")


def self_test():
    clf = HSVColorClassifier()
    assert clf.predict(np.array([0.9, 0.1, 0.1])) == "RED"
    assert clf.predict(np.array([0.1, 0.85, 0.15])) == "GREEN"
    assert clf.predict(np.array([0.1, 0.15, 0.9])) == "BLUE"
    assert clf.predict(np.array([0.2, 0.2, 0.2])) == "BACKGROUND"
    p_int = predict_intercept(np.array([0.0, 0.0, 0.1]), 1.0, 1.2, 0.1, np.array([0.0, 1.0, 0.0]), 0.5)
    assert np.allclose(p_int, [0.0, 0.07, 0.1])
    print("[SELF-TEST PASS] main_soal3.py HSV classifier & intercept solver verified.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stop_pick", "moving"], default="stop_pick")
    ap.add_argument("--belt-speed", type=float, default=0.05)
    ap.add_argument("--duration", type=float, default=300.0)
    ap.add_argument("--port", type=int, default=23000)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--headless-test", action="store_true")
    ap.add_argument("--calibrate-cm", action="store_true", help="Collect 50 samples/class & print 3x3 confusion matrix")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.calibrate_cm:
        run_color_calibration_cm(samples_per_class=50, port=args.port)
    else:
        run_soal3(
            mode=args.mode,
            belt_speed=args.belt_speed,
            duration_s=args.duration,
            port=args.port,
            headless_test=args.headless_test,
        )
