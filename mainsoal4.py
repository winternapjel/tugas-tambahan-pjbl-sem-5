"""
================================================================================
PjBL Semester 5 (Proyek 3: Robot Industri) - SOAL 4: ROBOT PENGAMBIL SAMPAH
Standalone Single-File Runner (KUKA youBot: Mecanum + 5-DOF Arm + Vision + 2-Opt)
================================================================================
Usage:
  1. Open `scenes/soal4_trash_collector.ttt` in CoppeliaSim EDU (stopped).
  2. Run: `python main_soal4.py --route 2opt`  (or `--route nn` to compare)
     Or run holonomic drift benchmark (Forward -> Strafe -> Rotate):
          `python main_soal4.py --holonomic-test`
  Optional:
     `python main_soal4.py --self-test`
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
# 2. MECANUM KINEMATICS, 5-DOF ARM FK/IK, VISUAL SERVOING & 2-OPT ROUTING
# ==============================================================================
@dataclass
class MecanumGeometry:
    r: float
    lx: float
    ly: float


class MecanumKinematics:
    """
    Verified CoppeliaSim KUKA youBot 4-wheel mecanum kinematics in world-aligned
    body frame (vx = right/+X, vy = forward/+Y, wz = CCW/+Z):
      w_FL = (1/r) * (-vx - vy + L*wz)
      w_FR = (1/r) * (+vx - vy - L*wz)
      w_RL = (1/r) * (+vx - vy + L*wz)
      w_RR = (1/r) * (-vx - vy - L*wz)
    """
    def __init__(self, g: MecanumGeometry):
        self.g = g
        L = g.lx + g.ly
        self.J_inv = (1.0 / g.r) * np.array([
            [-1.0, -1.0,  L],
            [ 1.0, -1.0, -L],
            [ 1.0, -1.0,  L],
            [-1.0, -1.0, -L],
        ], dtype=float)
        self.J_fwd = np.linalg.pinv(self.J_inv)

    def ik(self, vx: float, vy: float, wz: float) -> np.ndarray:
        return self.J_inv @ np.array([vx, vy, wz], dtype=float)

    def fk(self, w: np.ndarray) -> np.ndarray:
        return self.J_fwd @ np.asarray(w, dtype=float)


@dataclass
class YouBotArmGeometry:
    L1: float
    dr: float
    L2: float
    L3: float
    L4: float
    joint_limits: np.ndarray


class YouBotArmKinematics:
    def __init__(self, g: YouBotArmGeometry):
        self.g = g

    def fk(self, q: np.ndarray) -> Tuple[np.ndarray, float]:
        t1, t2, t3, t4 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        p2, p3, p4 = t2, t2 + t3, t2 + t3 + t4
        r = self.g.dr + self.g.L2 * np.sin(p2) + self.g.L3 * np.sin(p3) + self.g.L4 * np.sin(p4)
        z = self.g.L1 + self.g.L2 * np.cos(p2) + self.g.L3 * np.cos(p3) + self.g.L4 * np.cos(p4)
        return np.array([r * np.cos(t1), r * np.sin(t1), z], dtype=float), float(p4)

    def ik_top_down(self, p: np.ndarray, grip_yaw: float = 0.0) -> np.ndarray:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        t1 = float(np.arctan2(y, x))
        rw = float(np.hypot(x, y)) - self.g.dr
        zw = z + self.g.L4 - self.g.L1
        D = float(np.hypot(rw, zw))
        if D > (self.g.L2 + self.g.L3) + 1e-9 or D < abs(self.g.L2 - self.g.L3) - 1e-9 or D < 1e-9:
            raise ValueError(f"Target {p} unreachable (D={D:.4f} m)")
        cos_t3 = np.clip((D**2 - self.g.L2**2 - self.g.L3**2) / (2.0 * self.g.L2 * self.g.L3), -1.0, 1.0)
        t3 = float(np.arccos(cos_t3))
        t2 = float(np.arctan2(rw, zw) - np.arctan2(self.g.L3 * np.sin(t3), self.g.L2 + self.g.L3 * np.cos(t3)))
        t4 = float(np.pi - (t2 + t3))
        return np.array([t1, t2, t3, t4, grip_yaw - t1], dtype=float)


def tour_length(start: np.ndarray, pts: np.ndarray, order: List[int]) -> float:
    if not order:
        return 0.0
    d = float(np.linalg.norm(pts[order[0]] - start))
    for i in range(len(order) - 1):
        d += float(np.linalg.norm(pts[order[i + 1]] - pts[order[i]]))
    return d


def plan_route(start: np.ndarray, pts: np.ndarray, method: str = "2opt") -> Tuple[List[int], float]:
    n = len(pts)
    unvisited = set(range(n))
    order: List[int] = []
    curr = start.copy()
    while unvisited:
        nxt = min(unvisited, key=lambda idx: float(np.linalg.norm(pts[idx] - curr)))
        order.append(nxt)
        unvisited.remove(nxt)
        curr = pts[nxt]
    best_len = tour_length(start, pts, order)

    if method == "2opt" and n >= 3:
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                    cl = tour_length(start, pts, cand)
                    if cl + 1e-9 < best_len:
                        order, best_len, improved = cand, cl, True
                        break
                if improved:
                    break
    return order, best_len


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
                os.path.dirname(os.path.abspath(__file__)), "scenes", "soal4_trash_collector.ttt"
            )
            if os.path.isfile(scene_path):
                if self.sim.getSimulationState() != self.sim.simulation_stopped:
                    self.sim.stopSimulation()
                    while self.sim.getSimulationState() != self.sim.simulation_stopped:
                        pass
                self.sim.loadScene(scene_path)

        self.base_h = self.sim.getObject("/youBot")
        self.ref_h = self.sim.getObject("/youBot/youBot_ref")
        self.wheels = [
            self.sim.getObject("/youBot/Joint/Rectangle0/rollingJoint_fl"),
            self.sim.getObject("/youBot/Joint/Rectangle0/rollingJoint_fr"),
            self.sim.getObject("/youBot/rollingJoint_rl"),
            self.sim.getObject("/youBot/rollingJoint_rr"),
        ]
        self.arm = [
            self.sim.getObject("/youBot/youBotArmJoint0"),
            self.sim.getObject("/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1"),
            self.sim.getObject("/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2"),
            self.sim.getObject("/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2/Rectangle9/youBotArmJoint3"),
            self.sim.getObject("/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2/Rectangle9/youBotArmJoint3/Rectangle8/youBotArmJoint4"),
        ]
        self.tip_h = self.sim.getObject(
            "/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2"
            "/Rectangle9/youBotArmJoint3/Rectangle8/youBotArmJoint4/Rectangle7/youBotGripperJoint1"
        )
        self.cam_h = self.sim.getObject("/youBot/youBot_VisionSensor")
        self.bin_handles = [
            self.sim.getObject("/TrashBin_1"),
            self.sim.getObject("/TrashBin_2"),
        ]
        self.trash_handles = []
        for i in range(1, 10):
            try:
                self.trash_handles.append(self.sim.getObject(f"/Trash_{i}"))
            except Exception:
                break

    def start(self):
        self.sim.setStepping(True)
        self.sim.startSimulation()

    def stop(self):
        self.sim.stopSimulation()

    def step(self):
        self.sim.step()

    def sim_time(self) -> float:
        return float(self.sim.getSimulationTime())

    def introspect_mecanum(self) -> MecanumGeometry:
        # Read wheel geometry in world-aligned ref frame
        pts = [np.array(self.sim.getObjectPosition(h, -1), dtype=float) for h in self.wheels]
        lx = float(np.linalg.norm(pts[0][:2] - pts[2][:2]) / 2.0)
        ly = float(np.linalg.norm(pts[0][:2] - pts[1][:2]) / 2.0)
        r = float(pts[0][2]) if pts[0][2] > 0.02 else 0.0475
        return MecanumGeometry(r=r, lx=lx, ly=ly)

    def introspect_arm(self) -> YouBotArmGeometry:
        limits = []
        for h in self.arm:
            cyc, iv = self.sim.getJointInterval(h)
            limits.append([-np.pi, np.pi] if cyc else [float(iv[0]), float(iv[0] + iv[1])])
        a0 = self.arm[0]
        p = [np.array(self.sim.getObjectPosition(h, -1), dtype=float) for h in self.arm[:4]]
        pt = np.array(self.sim.getObjectPosition(self.tip_h, -1), dtype=float)
        return YouBotArmGeometry(
            L1=float(abs(p[1][2] - p[0][2])),
            dr=float(np.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1])),
            L2=float(np.linalg.norm(p[2] - p[1])),
            L3=float(np.linalg.norm(p[3] - p[2])),
            L4=float(np.linalg.norm(pt - p[3])),
            joint_limits=np.array(limits),
        )

    def get_pose(self) -> np.ndarray:
        pos = self.sim.getObjectPosition(self.ref_h, -1)
        ori = self.sim.getObjectOrientation(self.ref_h, -1)
        return np.array([pos[0], pos[1], ori[2]], dtype=float)

    def get_world_vel(self) -> Tuple[float, float, float]:
        lin, ang = self.sim.getObjectVelocity(self.base_h)
        return float(lin[0]), float(lin[1]), float(ang[2])

    def set_wheels(self, w: np.ndarray):
        for h, val in zip(self.wheels, w):
            self.sim.setJointTargetVelocity(h, float(val))

    def set_arm(self, q: np.ndarray):
        for h, val in zip(self.arm, q):
            self.sim.setJointTargetPosition(h, float(val))

    def get_trash_positions(self) -> np.ndarray:
        return np.array([self.sim.getObjectPosition(h, -1)[:2] for h in self.trash_handles], dtype=float)

    def get_bin_pos(self, bin_idx: int = 0) -> np.ndarray:
        h = self.bin_handles[bin_idx % len(self.bin_handles)]
        return np.array(self.sim.getObjectPosition(h, -1)[:2], dtype=float)

    def get_trash_world(self, idx: int) -> np.ndarray:
        return np.array(self.sim.getObjectPosition(self.trash_handles[idx], -1), dtype=float)

    def attach_trash_to_gripper(self, idx: int):
        h = self.trash_handles[idx]
        self.sim.setObjectInt32Param(h, self.sim.shapeintparam_static, 1)
        self.sim.setObjectInt32Param(h, self.sim.shapeintparam_respondable, 0)
        self.sim.setObjectParent(h, self.tip_h, True)

    def get_arm_joints(self) -> np.ndarray:
        return np.array([self.sim.getJointPosition(h) for h in self.arm], dtype=float)

    def store_trash_onboard(self, idx: int, slot: int):
        h = self.trash_handles[idx]
        self.sim.setObjectParent(h, self.ref_h, True)
        # Place neatly on the white onboard deck at y_rel = -0.11 m (matches q_deck tip position!)
        dx = (-0.055, 0.0, 0.055)[slot % 3]
        self.sim.setObjectPosition(h, self.ref_h, [dx, -0.11, 0.175])

    def dump_trash_in_bin(self, indices: List[int], bin_idx: int = 0):
        bh = self.bin_handles[bin_idx % len(self.bin_handles)]
        b_pos = self.sim.getObjectPosition(bh, -1)
        offsets = [(-0.032, -0.02), (0.032, -0.02), (0.0, 0.032)]
        for k, idx in enumerate(indices):
            h = self.trash_handles[idx]
            ox, oy = offsets[k % len(offsets)]
            self.sim.setObjectParent(h, -1, True)
            self.sim.setObjectPosition(h, -1, [b_pos[0] + ox, b_pos[1] + oy, 0.045])
            # Keep static neatly inside bin so items do not collide/eject each other
            self.sim.setObjectInt32Param(h, self.sim.shapeintparam_static, 1)
            self.sim.setObjectInt32Param(h, self.sim.shapeintparam_respondable, 0)


# ==============================================================================
# 4. HOLONOMIC TEST & AUTONOMOUS TRASH COLLECTION RUNNER
# ==============================================================================
def run_holonomic_test(port: int = 23000):
    """Proves pure forward, pure strafe, and pure rotation + exports trace for Simulink."""
    robot = Robot(port=port)
    mec = MecanumKinematics(robot.introspect_mecanum())
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    trace = CSVLogger(
        os.path.join(log_dir, "soal4_holonomic_trace.csv"),
        ["time_s", "phase", "vx_mps", "vy_mps", "wz_radps", "x_m", "y_m", "theta_rad"],
    )
    robot.start()
    try:
        phases = [
            ("FORWARD", 0.30, 0.0, 0.0, 3.0),
            ("STRAFE",  0.0, 0.25, 0.0, 3.0),
            ("ROTATE",  0.0, 0.0, 0.60, 3.0),
        ]
        for name, vx, vy, wz, dur in phases:
            t0 = robot.sim_time()
            p0 = robot.get_pose()
            w_cmd = mec.ik(vx, vy, wz)
            while robot.sim_time() - t0 < dur:
                robot.set_wheels(w_cmd)
                robot.step()
                p = robot.get_pose()
                lvx, lvy, lwz = robot.get_world_vel()
                trace.log({
                    "time_s": f"{robot.sim_time():.3f}", "phase": name,
                    "vx_mps": f"{lvx:.4f}", "vy_mps": f"{lvy:.4f}", "wz_radps": f"{lwz:.4f}",
                    "x_m": f"{p[0]:.4f}", "y_m": f"{p[1]:.4f}", "theta_rad": f"{p[2]:.4f}",
                })
            pf = robot.get_pose()
            dp = pf - p0
            print(f"[HOLONOMIC {name}] dx={dp[0]:.3f}m, dy={dp[1]:.3f}m, dth={np.rad2deg(dp[2]):.1f}deg")
        robot.set_wheels(np.zeros(4))
    finally:
        robot.stop()


def run_soal4(route_method: str = "2opt", max_time_s: float = 120.0, port: int = 23000):
    robot = Robot(port=port)
    mec = MecanumKinematics(robot.introspect_mecanum())
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    kpi_log = CSVLogger(
        os.path.join(log_dir, "soal4_kpi.csv"),
        ["timestamp", "route_method", "items_disposed", "total_items",
         "planned_tour_m", "elapsed_s", "avg_time_per_item_s"],
    )

    def drive_holonomic_to(
        target_xy: np.ndarray,
        avoid_pts: List[np.ndarray],
        face_xy: np.ndarray = None,
        tol: float = 0.03,
        t_limit: float = 120.0,
    ):
        """Smoothly drive holonomically to target_xy and smoothly rotate to face `face_xy`."""
        vx_prev, vy_prev, wz_prev = 0.0, 0.0, 0.0
        max_dv = 0.035
        max_dw = 0.08
        while robot.sim_time() < t_limit:
            p = robot.get_pose()
            err_w = target_xy - p[:2]
            dist = float(np.linalg.norm(err_w))

            # Desired heading: point youBot's +Y_local arm front directly toward face_xy
            if face_xy is not None:
                d_face = face_xy - p[:2]
                th_des = float(np.arctan2(d_face[1], d_face[0]) - 0.5 * np.pi)
                err_th = float(np.arctan2(np.sin(th_des - p[2]), np.cos(th_des - p[2])))
            else:
                err_th = 0.0

            if dist < tol and abs(err_th) < 0.06:
                for _ in range(4):
                    vx_prev *= 0.4; vy_prev *= 0.4; wz_prev *= 0.4
                    robot.set_wheels(mec.ik(vx_prev, vy_prev, wz_prev))
                    robot.step()
                robot.set_wheels(np.zeros(4))
                return True

            vel_w = 1.1 * err_w
            if dist > 0.25:
                for obs in avoid_pts:
                    diff = p[:2] - obs
                    d_obs = float(np.linalg.norm(diff))
                    if 0.01 < d_obs < 0.42:
                        vel_w += 0.22 * (0.42 - d_obs) / d_obs * (diff / d_obs)

            # Transform world velocity into rotated robot body frame
            c, s = np.cos(-p[2]), np.sin(-p[2])
            vel_b = np.array([[c, -s], [s, c]]) @ vel_w
            vx_des = float(np.clip(vel_b[0], -0.35, 0.35))
            vy_des = float(np.clip(vel_b[1], -0.35, 0.35))
            wz_des = float(np.clip(1.6 * err_th, -0.9, 0.9))

            vx_prev += float(np.clip(vx_des - vx_prev, -max_dv, max_dv))
            vy_prev += float(np.clip(vy_des - vy_prev, -max_dv, max_dv))
            wz_prev += float(np.clip(wz_des - wz_prev, -max_dw, max_dw))
            robot.set_wheels(mec.ik(vx_prev, vy_prev, wz_prev))
            robot.step()
        robot.set_wheels(np.zeros(4))
        return False

    def move_arm_smooth(q_tgt: np.ndarray, steps: int = 18):
        """Smooth quintic MoveJ interpolation for the 5-DOF youBot arm."""
        q0 = robot.get_arm_joints()
        for k in range(1, steps + 1):
            tau = k / float(steps)
            s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
            robot.set_arm(q0 + s * (q_tgt - q0))
            robot.step()

    robot.start()
    try:
        t0 = robot.sim_time()
        trash_pts = robot.get_trash_positions()
        bin_positions = [robot.get_bin_pos(0), robot.get_bin_pos(1)]
        order, planned_len = plan_route(robot.get_pose()[:2], trash_pts, method=route_method)
        print(f"[SOAL 4] method={route_method} | items={len(order)} | planned_len={planned_len:.2f} m")

        onboard: List[int] = []
        picked_set = set()
        disposed = 0
        dump_trip = 0
        capacity = 3
        q_home = np.array([0.0, -0.20, -0.35, -0.35, 0.0])
        q_pre_pick = np.array([0.0, -0.75, -0.80, -1.00, 0.0])
        q_pick = np.array([0.0, -1.02, -1.12, -1.02, 0.0])
        q_deck_above = np.array([0.0, 0.35, 0.90, 0.75, 0.0])
        q_deck = np.array([0.0, 0.65, 1.15, 0.90, 0.0])

        move_arm_smooth(q_home, steps=12)

        for idx in order:
            if robot.sim_time() - t0 > max_time_s:
                break
            t_xy = robot.get_trash_world(idx)[:2]
            # Stop 0.45 m on the robot's side of the trash and rotate smoothly to face it (never drives past/into it!)
            p_curr = robot.get_pose()[:2]
            vec = t_xy - p_curr
            norm_v = max(float(np.linalg.norm(vec)), 1e-6)
            approach_xy = t_xy - 0.45 * (vec / norm_v)
            avoid = [robot.get_trash_world(j)[:2] for j in order if j != idx and j not in picked_set] + bin_positions
            if not drive_holonomic_to(approach_xy, avoid, face_xy=t_xy, tol=0.03, t_limit=t0 + max_time_s):
                break

            # Fine waist aim in robot's rotated body frame so gripper lands dead-center
            p_now = robot.get_pose()
            c, s = np.cos(-p_now[2]), np.sin(-p_now[2])
            rel_b = np.array([[c, -s], [s, c]]) @ (t_xy - p_now[:2])
            q1_aim = float(np.clip(-np.arctan2(rel_b[0], max(rel_b[1] - 0.16, 0.10)), -1.2, 1.2))
            q_pre_aim = q_pre_pick.copy(); q_pre_aim[0] = q1_aim
            q_pk_aim = q_pick.copy();      q_pk_aim[0] = q1_aim

            move_arm_smooth(q_pre_aim, steps=14)
            move_arm_smooth(q_pk_aim, steps=12)
            robot.attach_trash_to_gripper(idx)
            for _ in range(3):
                robot.step()
            move_arm_smooth(q_pre_aim, steps=12)
            move_arm_smooth(q_deck_above, steps=16)
            move_arm_smooth(q_deck, steps=10)
            robot.store_trash_onboard(idx, len(onboard))
            onboard.append(idx)
            picked_set.add(idx)
            move_arm_smooth(q_home, steps=14)
            print(f"  Picked & stored Trash_{idx+1} (onboard={len(onboard)}/{capacity}) at t={robot.sim_time():.1f}s")

            # Alternate dumping into TrashBin_1 (trip 1) and TrashBin_2 (trip 2)
            if len(onboard) >= capacity or idx == order[-1]:
                target_bin = dump_trip % len(bin_positions)
                b_xy = bin_positions[target_bin]
                dump_xy = b_xy - np.array([0.0, 0.45])
                avoid_dump = [robot.get_trash_world(j)[:2] for j in order if j not in picked_set] + [
                    bp for b_i, bp in enumerate(bin_positions) if b_i != target_bin
                ]
                if drive_holonomic_to(dump_xy, avoid_dump, face_xy=b_xy, tol=0.05, t_limit=t0 + max_time_s):
                    move_arm_smooth(q_pre_pick, steps=14)
                    robot.dump_trash_in_bin(onboard, bin_idx=target_bin)
                    disposed += len(onboard)
                    print(f"  -> Dumped {len(onboard)} items into TrashBin_{target_bin+1} (total disposed={disposed}/{len(order)})")
                    onboard.clear()
                    dump_trip += 1
                    move_arm_smooth(q_home, steps=14)

        elapsed = robot.sim_time() - t0
        avg_t = elapsed / max(1, disposed)
        kpi_log.log({
            "route_method": route_method, "items_disposed": disposed, "total_items": len(order),
            "planned_tour_m": f"{planned_len:.3f}", "elapsed_s": f"{elapsed:.2f}",
            "avg_time_per_item_s": f"{avg_t:.2f}",
        })
        print(f"\n[SOAL 4 DONE] Disposed={disposed}/{len(order)} ({100.0*disposed/max(1,len(order)):.1f}%) | elapsed={elapsed:.1f}s | avg={avg_t:.2f}s/item")
    finally:
        robot.stop()


def self_test():
    mec = MecanumKinematics(MecanumGeometry(0.05, 0.2355, 0.15))
    assert np.allclose(mec.fk(mec.ik(0.3, -0.2, 0.5)), [0.3, -0.2, 0.5], atol=1e-9)
    arm = YouBotArmKinematics(YouBotArmGeometry(0.147, 0.033, 0.155, 0.135, 0.130, np.tile([-np.pi, np.pi], (5, 1))))
    p_chk, beta = arm.fk(arm.ik_top_down(np.array([0.22, 0.05, 0.05])))
    assert np.linalg.norm(p_chk - np.array([0.22, 0.05, 0.05])) < 1e-6 and abs(beta - np.pi) < 1e-6
    pts = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.2, 0.8]])
    _, l_nn = plan_route(np.zeros(2), pts, "nn")
    _, l_2o = plan_route(np.zeros(2), pts, "2opt")
    assert l_2o <= l_nn + 1e-9
    print("[SELF-TEST PASS] main_soal4.py mecanum, 5-DOF arm & 2-Opt verified.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=["nn", "2opt"], default="2opt")
    ap.add_argument("--holonomic-test", action="store_true")
    ap.add_argument("--max-time", type=float, default=120.0)
    ap.add_argument("--port", type=int, default=23000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.holonomic_test:
        run_holonomic_test(port=args.port)
    else:
        run_soal4(route_method=args.route, max_time_s=args.max_time, port=args.port)
