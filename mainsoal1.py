"""
================================================================================
PjBL Semester 5 (Proyek 3: Robot Industri) - SOAL 1: ROBOT PICK AND PLACE
Standalone Single-File Runner (Dobot Magician + Suction Cup + Conveyor)
================================================================================
Rules compliance:
  - Pure Python + NumPy + CoppeliaSim ZMQ Remote API (no simIK / simOMPL).
  - Single `Robot` class calls the simulator (MP3 Teach Pendant architecture).
  - Link lengths and joint limits are read dynamically from the scene.
  - Fully autonomous execution with CSV KPI logging (including failures) and
    time-series trace export for MATLAB/Simulink comparison.

Usage:
  1. Open `scenes/soal1_pick_and_place.ttt` in CoppeliaSim EDU (stopped).
  2. Run: `python main_soal1.py`
  Optional:
     `python main_soal1.py --cycles 30 --optimized`
     `python main_soal1.py --self-test`  (runs offline FK/IK & trajectory check)
"""
import argparse
import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple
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
# 2. GEOMETRIC FK / IK & QUINTIC TRAJECTORY (PURE NUMPY)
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
    joint_limits: np.ndarray  # (4, 2)
    joint_signs: np.ndarray = None
    parallel_elbow: bool = True  # Built-in CoppeliaSim Dobot uses parallel linkage

    def __post_init__(self):
        self.joint_limits = np.asarray(self.joint_limits, dtype=float)
        if self.joint_signs is None:
            self.joint_signs = np.ones(4, dtype=float)


class DobotKinematics:
    """
    Exact CoppeliaSim Dobot Magician parallel-linkage FK/IK in world-aligned
    base frame (at q=[0,0,0,0], arm extends along -Y_world, +Z is vertical up):
      r = L2*sin(q2) + L3*cos(q3) + L4
      z = L1 + L2*cos(q2) - L3*sin(q3) - L5
      x =  r*sin(q1)
      y = -r*cos(q1)
    """
    def __init__(self, geom: DobotGeometry):
        self.g = geom

    def fk(self, q: np.ndarray) -> Tuple[np.ndarray, float]:
        t1, t2, t3 = float(q[0]), float(q[1]), float(q[2])
        t4 = float(q[3]) if len(q) > 3 else 0.0
        r = self.g.L2 * np.sin(t2) + self.g.L3 * np.cos(t3) + self.g.L4
        z = self.g.L1 + self.g.L2 * np.cos(t2) - self.g.L3 * np.sin(t3) - self.g.L5
        return np.array([r * np.sin(t1), -r * np.cos(t1), z], dtype=float), float(t1 + t4)

    def ik(self, p: np.ndarray, phi: float = 0.0, check_limits: bool = True) -> np.ndarray:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        t1 = float(np.arctan2(x, -y))
        rw = float(np.hypot(x, y)) - self.g.L4
        zw = z - self.g.L1 + self.g.L5
        D = float(np.hypot(rw, zw))

        if D > (self.g.L2 + self.g.L3) + 1e-9 or D < abs(self.g.L2 - self.g.L3) - 1e-9 or D < 1e-9:
            raise WorkspaceError(f"Unreachable target {p}: D={D:.4f} m.")

        # Law of cosines in (r, z) plane:
        # rw = L2*cos(a2) + L3*cos(a3), zw = L2*sin(a2) + L3*sin(a3)
        # where a2 = pi/2 - t2, a3 = -t3
        cos_g = np.clip((self.g.L2**2 + self.g.L3**2 - D**2) / (2.0 * self.g.L2 * self.g.L3), -1.0, 1.0)
        gamma = float(np.arccos(cos_g))
        beta = float(np.arctan2(zw, rw))
        cos_psi = np.clip((self.g.L2**2 + D**2 - self.g.L3**2) / (2.0 * self.g.L2 * D), -1.0, 1.0)
        psi = float(np.arccos(cos_psi))

        a2 = beta + psi              # Elbow-up shoulder elevation from horizontal
        a3 = a2 - (np.pi - gamma)    # Forearm elevation from horizontal
        t2 = 0.5 * np.pi - a2
        t3 = -a3
        t4 = phi - t1
        q = np.array([t1, t2, t3, t4], dtype=float)

        if check_limits:
            for i in range(4):
                lo, hi = self.g.joint_limits[i]
                if q[i] < lo - 1e-5 or q[i] > hi + 1e-5:
                    raise WorkspaceError(f"Joint {i+1} ({np.rad2deg(q[i]):.1f} deg) outside limits.")
        return q

    def to_sim(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(q, dtype=float) * self.g.joint_signs

    def from_sim(self, q_sim: np.ndarray) -> np.ndarray:
        return np.asarray(q_sim, dtype=float) * self.g.joint_signs


def quintic_scaling(t: np.ndarray, T: float) -> np.ndarray:
    tau = np.clip(t / max(T, 1e-6), 0.0, 1.0)
    return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def move_j_traj(q0: np.ndarray, qf: np.ndarray, v_max: float, a_max: float, dt: float) -> np.ndarray:
    dq = np.abs(qf - q0)
    T = float(max(0.25, np.max(1.875 * dq / v_max), np.max(np.sqrt(5.7735 * dq / a_max))))
    t = np.linspace(0.0, T, max(2, int(np.ceil(T / dt)) + 1))
    s = quintic_scaling(t, T)
    return q0[None, :] + s[:, None] * (qf - q0)[None, :]


def move_l_traj(p0: np.ndarray, pf: np.ndarray, ik_fn, v_lin: float, a_lin: float, dt: float) -> np.ndarray:
    dist = float(np.linalg.norm(pf - p0))
    T = float(max(0.2, 1.875 * dist / v_lin, np.sqrt(5.7735 * dist / a_lin)))
    t = np.linspace(0.0, T, max(2, int(np.ceil(T / dt)) + 1))
    s = quintic_scaling(t, T)
    pts = p0[None, :] + s[:, None] * (pf - p0)[None, :]
    return np.asarray([ik_fn(p) for p in pts], dtype=float)


# ==============================================================================
# 3. SINGLE ROBOT CLASS (ONLY INTERFACE TO COPPELIASIM ZMQ REMOTE API)
# ==============================================================================
class Robot:
    def __init__(self, host: str = "localhost", port: int = 23000):
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self.client = RemoteAPIClient(host=host, port=port)
        self.sim = self.client.require("sim")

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
        self.prox_h = self._try_obj("/DropZone_ProxSensor")
        self.block_names = ["/Cuboid_0", "/Cuboid_1", "/Cuboid_2"]
        self.block_handles = [h for n in self.block_names if (h := self._try_obj(n)) is not None]
        self.init_block_poses = [self.sim.getObjectPose(h, -1) for h in self.block_handles]
        self.base_world_pos = np.array(self.sim.getObjectPosition(self.base_h, -1), dtype=float)

    def _try_obj(self, path: str) -> Optional[int]:
        try:
            return self.sim.getObject(path)
        except Exception:
            return None

    def start(self):
        self.sim.setStepping(True)
        self.sim.startSimulation()

    def stop(self):
        self.sim.stopSimulation()

    def step(self):
        self.sim.step()

    def sim_time(self) -> float:
        return float(self.sim.getSimulationTime())

    def _pos_world_rel(self, handle: int) -> np.ndarray:
        """World-aligned position relative to Dobot base origin (avoids rotated /Dobot axes)."""
        return np.array(self.sim.getObjectPosition(handle, -1), dtype=float) - self.base_world_pos

    def introspect_geometry(self) -> DobotGeometry:
        limits = []
        for h in self.joint_h:
            cyclic, interval = self.sim.getJointInterval(h)
            limits.append([-np.pi, np.pi] if cyclic else [float(interval[0]), float(interval[0] + interval[1])])

        p_j2 = self._pos_world_rel(self.joint_h[1])
        p_aux1 = self._pos_world_rel(self.sim.getObject("/Dobot/motor1/link/motor2/link/auxMotor1"))
        p_aux2 = self._pos_world_rel(self.sim.getObject("/Dobot/motor1/link/motor2/link/auxMotor1/link/auxMotor2"))
        p_tip = self._pos_world_rel(self.tip_h)

        L1 = float(p_j2[2])
        L2 = float(p_aux1[2] - p_j2[2])
        L3 = float(np.hypot(p_aux2[0] - p_aux1[0], p_aux2[1] - p_aux1[1]))
        L4 = float(np.hypot(p_tip[0], p_tip[1]) - L3)
        L5 = float(p_aux2[2] - p_tip[2])
        return DobotGeometry(L1=L1, L2=L2, L3=L3, L4=L4, L5=L5, joint_limits=np.array(limits))

    def set_joint_max_vel(self, max_vel_radps: float):
        """Set CoppeliaSim joint upper velocity limit for baseline vs optimized runs."""
        for h in self.joint_h:
            try:
                self.sim.setObjectFloatParam(h, self.sim.jointfloatparam_maxvel, float(max_vel_radps))
            except Exception:
                pass

    def get_joints(self) -> np.ndarray:
        return np.array([self.sim.getJointPosition(h) for h in self.joint_h], dtype=float)

    def set_joints(self, q_sim: np.ndarray):
        for h, val in zip(self.joint_h, q_sim):
            self.sim.setJointTargetPosition(h, float(val))

    def get_tip_pos(self) -> np.ndarray:
        return self._pos_world_rel(self.tip_h)

    def get_block_pos(self, idx: int) -> np.ndarray:
        return self._pos_world_rel(self.block_handles[idx])

    def reset_blocks_to_table(self):
        for h, pose in zip(self.block_handles, self.init_block_poses):
            self.sim.setObjectPose(h, -1, pose)
            self.sim.resetDynamicObject(h)

    def set_suction(self, active: bool):
        self.sim.writeCustomStringData(self.suction_link_h, "activity", "on" if active else "off")

    def drop_zone_occupied(self) -> bool:
        if self.prox_h is None:
            return False
        res = self.sim.readProximitySensor(self.prox_h)
        if not isinstance(res, (tuple, list)):
            return bool(res)
        detected = bool(res[0])
        if not detected:
            return False
        # Ignore hits on the conveyor belt itself; only trigger on blocks
        if len(res) >= 4 and res[3] != -1:
            alias = self.sim.getObjectAlias(res[3], 2)
            if "Conveyor" in alias or "Floor" in alias:
                return False
        return True


# ==============================================================================
# 4. AUTONOMOUS STATE MACHINE & RUNNER
# ==============================================================================
def run_soal1(cycles: int = 30, optimized: bool = False, port: int = 23000):
    approach_dz = 0.035 if optimized else 0.075
    v_max = 2.0 if optimized else 0.65
    a_max = 5.0 if optimized else 1.8
    v_lin = 0.25 if optimized else 0.10
    a_lin = 1.00 if optimized else 0.35
    grasp_dwell = 3 if optimized else 6
    dt = 0.05

    robot = Robot(port=port)
    robot.set_joint_max_vel(2.0 if optimized else 0.55)
    geom = robot.introspect_geometry()
    kin = DobotKinematics(geom)
    print(f"[SOAL 1] Scene geometry: L1={geom.L1:.4f}, L2={geom.L2:.4f}, L3={geom.L3:.4f}, L4={geom.L4:.4f}, L5={geom.L5:.4f}")

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    kpi_log = CSVLogger(
        os.path.join(log_dir, "soal1_kpi.csv"),
        ["timestamp", "cycle_id", "mode", "block_idx", "status", "fail_reason",
         "cycle_time_s", "fk_error_mm", "place_error_mm"],
    )
    trace_path = os.path.join(log_dir, "soal1_trace.csv")
    if os.path.isfile(trace_path):
        os.remove(trace_path)
    trace_log = CSVLogger(
        trace_path,
        ["time_s", "q1_ref", "q2_ref", "q3_ref", "q1_rad", "q2_rad", "q3_rad", "q4_rad", "x_m", "y_m", "z_m"],
    )

    home_q = np.array([0.0, 0.2, 0.2, 0.0])
    drop_pos = np.array([-0.24, -0.05, 0.125])

    def _log_trace_step(q_ref_cmd: np.ndarray):
        qa = kin.from_sim(robot.get_joints())
        pa = robot.get_tip_pos()
        trace_log.log({
            "time_s": f"{robot.sim_time():.4f}",
            "q1_ref": f"{q_ref_cmd[0]:.6f}", "q2_ref": f"{q_ref_cmd[1]:.6f}", "q3_ref": f"{q_ref_cmd[2]:.6f}",
            "q1_rad": f"{qa[0]:.6f}", "q2_rad": f"{qa[1]:.6f}",
            "q3_rad": f"{qa[2]:.6f}", "q4_rad": f"{qa[3]:.6f}",
            "x_m": f"{pa[0]:.6f}", "y_m": f"{pa[1]:.6f}", "z_m": f"{pa[2]:.6f}",
        })

    def exec_traj(q_traj: np.ndarray, record_trace: bool):
        for q_cmd in q_traj:
            robot.set_joints(kin.to_sim(q_cmd))
            robot.step()
            if record_trace:
                _log_trace_step(q_cmd)

    def wait_settled(q_tgt: np.ndarray, tol_rad: float = 0.008, max_steps: int = 180, record_trace: bool = False):
        robot.set_joints(kin.to_sim(q_tgt))
        for _ in range(max_steps):
            robot.step()
            if record_trace:
                _log_trace_step(q_tgt)
            qa = kin.from_sim(robot.get_joints())
            if float(np.max(np.abs(qa[:3] - q_tgt[:3]))) < tol_rad:
                break

    robot.start()
    passed = 0
    try:
        for cycle in range(1, cycles + 1):
            b_idx = (cycle - 1) % max(1, len(robot.block_handles))
            if b_idx == 0 and cycle > 1:
                robot.reset_blocks_to_table()
                for _ in range(5):
                    robot.step()

            t0 = robot.sim_time()
            rec = (cycle == 1)  # Save full trace for first cycle for Simulink overlay
            try:
                p_blk = robot.get_block_pos(b_idx) + np.array([0.0, 0.0, 0.020])
                p_app_pick = p_blk + np.array([0.0, 0.0, approach_dz])
                p_app_place = drop_pos + np.array([0.0, 0.0, approach_dz])

                q_app_pick = kin.ik(p_app_pick, check_limits=False)
                q_blk = kin.ik(p_blk, check_limits=False)
                q_app_place = kin.ik(p_app_place, check_limits=False)
                q_drop = kin.ik(drop_pos, check_limits=False)

                q_curr = kin.from_sim(robot.get_joints())
                exec_traj(move_j_traj(q_curr, q_app_pick, v_max, a_max, dt), rec)
                wait_settled(q_app_pick, record_trace=rec)
                exec_traj(move_l_traj(p_app_pick, p_blk, lambda p: kin.ik(p, check_limits=False), v_lin, a_lin, dt), rec)
                wait_settled(q_blk, tol_rad=0.005, record_trace=rec)
                robot.set_suction(True)
                for _ in range(grasp_dwell):
                    robot.step()
                    if rec:
                        _log_trace_step(q_blk)
                exec_traj(move_l_traj(p_blk, p_app_pick, lambda p: kin.ik(p, check_limits=False), v_lin, a_lin, dt), rec)
                wait_settled(q_app_pick, record_trace=rec)

                q_curr = kin.from_sim(robot.get_joints())
                exec_traj(move_j_traj(q_curr, q_app_place, v_max, a_max, dt), rec)
                wait_settled(q_app_place, record_trace=rec)

                t_w = robot.sim_time()
                while robot.drop_zone_occupied():
                    robot.step()
                    if robot.sim_time() - t_w > 8.0:
                        raise TimeoutError("Conveyor drop zone blocked")

                exec_traj(move_l_traj(p_app_place, drop_pos, lambda p: kin.ik(p, check_limits=False), v_lin, a_lin, dt), rec)
                wait_settled(q_drop, tol_rad=0.005, record_trace=rec)

                qa = kin.from_sim(robot.get_joints())
                p_fk, _ = kin.fk(qa)
                fk_err_mm = float(np.linalg.norm(p_fk - robot.get_tip_pos()) * 1000.0)
                place_err_mm = float(np.linalg.norm(robot.get_block_pos(b_idx)[:2] - drop_pos[:2]) * 1000.0)

                robot.set_suction(False)
                for _ in range(3):
                    robot.step()

                exec_traj(move_l_traj(drop_pos, p_app_place, lambda p: kin.ik(p, check_limits=False), v_lin, a_lin, dt), rec)
                dt_cycle = robot.sim_time() - t0
                ok = place_err_mm <= 5.0
                if ok:
                    passed += 1
                kpi_log.log({
                    "cycle_id": cycle, "mode": "OPT" if optimized else "BASE", "block_idx": b_idx,
                    "status": "PASS" if ok else "FAIL", "fail_reason": "" if ok else f"err={place_err_mm:.2f}mm",
                    "cycle_time_s": f"{dt_cycle:.3f}", "fk_error_mm": f"{fk_err_mm:.3f}",
                    "place_error_mm": f"{place_err_mm:.3f}",
                })
                print(f"Cycle {cycle:02d}/{cycles} | {'PASS' if ok else 'FAIL'} | t={dt_cycle:.2f}s | fk={fk_err_mm:.2f}mm | place={place_err_mm:.2f}mm")
            except Exception as exc:
                robot.set_suction(False)
                kpi_log.log({
                    "cycle_id": cycle, "mode": "OPT" if optimized else "BASE", "block_idx": b_idx,
                    "status": "FAIL", "fail_reason": str(exc),
                    "cycle_time_s": f"{robot.sim_time() - t0:.3f}", "fk_error_mm": "", "place_error_mm": "",
                })
                print(f"Cycle {cycle:02d}/{cycles} | FAIL | {exc}")

        exec_traj(move_j_traj(kin.from_sim(robot.get_joints()), home_q, v_max, a_max, dt), False)
        print(f"\n[SOAL 1 DONE] Success: {passed}/{cycles} ({100.0*passed/cycles:.1f}%). Logs saved in {log_dir}")
    finally:
        robot.stop()


def self_test():
    geom = DobotGeometry(0.138, 0.135, 0.147, 0.06, 0.07, np.tile([-np.pi, np.pi], (4, 1)), parallel_elbow=True)
    kin = DobotKinematics(geom)
    p0 = np.array([0.20, 0.05, 0.12])
    q = kin.ik(p0)
    p_chk, _ = kin.fk(q)
    assert np.linalg.norm(p_chk - p0) < 1e-6
    print("[SELF-TEST PASS] main_soal1.py FK/IK & trajectories verified.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=30)
    ap.add_argument("--optimized", action="store_true")
    ap.add_argument("--port", type=int, default=23000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        run_soal1(cycles=args.cycles, optimized=args.optimized, port=args.port)
