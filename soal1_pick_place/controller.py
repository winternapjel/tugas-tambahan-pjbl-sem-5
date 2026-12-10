"""
Soal 1: Autonomous Pick-and-Place State Machine Controller & CSV KPI Runner.
Uses pure NumPy FK/IK and MoveJ/MoveL trajectories; talks only to DobotRobot.
"""
import os
from typing import List
import numpy as np

from core.dobot_kinematics import DobotKinematics, WorkspaceError
from core.trajectory import generate_move_j, generate_move_l
from core.logger import CSVLogger
from soal1_pick_place.robot_dobot import DobotRobot


class PickAndPlaceController:
    def __init__(
        self,
        robot: DobotRobot,
        kin: DobotKinematics,
        drop_pos: np.ndarray,
        home_q: np.ndarray = None,
        approach_dz: float = 0.05,
        v_max: float = 1.5,
        a_max: float = 3.0,
        dt: float = 0.05,
        log_dir: str = "logs",
    ):
        self.robot = robot
        self.kin = kin
        self.drop_pos = np.asarray(drop_pos, dtype=float)
        self.home_q = np.array([0.0, 0.3, 0.5, 0.0]) if home_q is None else np.asarray(home_q, dtype=float)
        self.approach_dz = approach_dz
        self.v_max = np.ones(4) * v_max
        self.a_max = np.ones(4) * a_max
        self.dt = dt

        self.kpi_log = CSVLogger(
            os.path.join(log_dir, "soal1_kpi.csv"),
            [
                "timestamp", "cycle_id", "block_name", "status", "fail_reason",
                "cycle_time_s", "fk_error_mm", "place_error_mm", "approach_dz_m", "v_max_radps",
            ],
        )
        self.trace_log = CSVLogger(
            os.path.join(log_dir, "soal1_trace.csv"),
            ["time_s", "q1_rad", "q2_rad", "q3_rad", "q4_rad", "x_m", "y_m", "z_m"],
        )

    def _exec_joint_traj(self, q_traj: np.ndarray):
        for q_cmd in q_traj:
            self.robot.set_joint_targets(self.kin.to_sim_joints(q_cmd))
            self.robot.step()
            q_act = self.kin.from_sim_joints(self.robot.get_joint_positions())
            p_act = self.robot.get_tip_position_base()
            self.trace_log.log_row({
                "time_s": f"{self.robot.get_sim_time():.4f}",
                "q1_rad": f"{q_act[0]:.6f}",
                "q2_rad": f"{q_act[1]:.6f}",
                "q3_rad": f"{q_act[2]:.6f}",
                "q4_rad": f"{q_act[3]:.6f}",
                "x_m": f"{p_act[0]:.6f}",
                "y_m": f"{p_act[1]:.6f}",
                "z_m": f"{p_act[2]:.6f}",
            })

    def _move_j(self, q_target: np.ndarray):
        q_curr = self.kin.from_sim_joints(self.robot.get_joint_positions())
        _, q_traj, _, _ = generate_move_j(
            q_curr, q_target, dt=self.dt, v_max=self.v_max, a_max=self.a_max, profile="quintic"
        )
        self._exec_joint_traj(q_traj)

    def _move_l(self, p_target: np.ndarray):
        q_curr = self.kin.from_sim_joints(self.robot.get_joint_positions())
        p_curr, _ = self.kin.fk(q_curr)
        _, _, q_traj = generate_move_l(p_curr, p_target, self.kin.ik, dt=self.dt, profile="quintic")
        self._exec_joint_traj(q_traj)

    def _dwell(self, duration_s: float = 0.2):
        steps = max(1, int(round(duration_s / self.dt)))
        for _ in range(steps):
            self.robot.step()

    def run_single_block(self, cycle_id: int, block_path: str, timeout_wait_s: float = 10.0) -> bool:
        t_start = self.robot.get_sim_time()
        try:
            p_block = self.robot.get_object_position_base(block_path)
            p_app_pick = p_block + np.array([0.0, 0.0, self.approach_dz])
            p_app_place = self.drop_pos + np.array([0.0, 0.0, self.approach_dz])

            # 1. MoveJ to approach pick -> MoveL descend -> grasp -> MoveL lift
            self._move_j(self.kin.ik(p_app_pick))
            self._move_l(p_block)
            self.robot.set_suction(True)
            self._dwell(0.2)
            self._move_l(p_app_pick)

            # 2. MoveJ to pre-place & wait until conveyor drop zone is clear
            self._move_j(self.kin.ik(p_app_place))
            t_wait0 = self.robot.get_sim_time()
            while self.robot.is_drop_zone_occupied():
                self.robot.step()
                if self.robot.get_sim_time() - t_wait0 > timeout_wait_s:
                    raise TimeoutError("Conveyor drop zone remained occupied.")

            # 3. MoveL descend -> release -> MoveL lift
            self._move_l(self.drop_pos)
            self.robot.set_suction(False)
            self._dwell(0.2)

            # Measure FK error & placement error immediately after release
            q_act = self.kin.from_sim_joints(self.robot.get_joint_positions())
            p_fk, _ = self.kin.fk(q_act)
            p_sim = self.robot.get_tip_position_base()
            fk_err_mm = float(np.linalg.norm(p_fk - p_sim) * 1000.0)

            p_block_after = self.robot.get_object_position_base(block_path)
            place_err_mm = float(np.linalg.norm(p_block_after[:2] - self.drop_pos[:2]) * 1000.0)

            self._move_l(p_app_place)
            cycle_time = self.robot.get_sim_time() - t_start
            success = place_err_mm <= 5.0

            self.kpi_log.log_row({
                "cycle_id": cycle_id,
                "block_name": block_path,
                "status": "PASS" if success else "FAIL",
                "fail_reason": "" if success else f"place_err={place_err_mm:.2f}mm",
                "cycle_time_s": f"{cycle_time:.3f}",
                "fk_error_mm": f"{fk_err_mm:.3f}",
                "place_error_mm": f"{place_err_mm:.3f}",
                "approach_dz_m": f"{self.approach_dz:.3f}",
                "v_max_radps": f"{self.v_max[0]:.2f}",
            })
            return success
        except (WorkspaceError, TimeoutError, Exception) as exc:
            self.robot.set_suction(False)
            cycle_time = self.robot.get_sim_time() - t_start
            self.kpi_log.log_row({
                "cycle_id": cycle_id,
                "block_name": block_path,
                "status": "FAIL",
                "fail_reason": str(exc),
                "cycle_time_s": f"{cycle_time:.3f}",
                "fk_error_mm": "",
                "place_error_mm": "",
                "approach_dz_m": f"{self.approach_dz:.3f}",
                "v_max_radps": f"{self.v_max[0]:.2f}",
            })
            self._move_j(self.home_q)
            return False

    def run_batch(self, block_paths: List[str], optimize_order: bool = True):
        """Run autonomous batch; optionally order blocks by nearest base yaw to drop zone."""
        ordered = list(block_paths)
        if optimize_order:
            drop_yaw = float(np.arctan2(self.drop_pos[1], self.drop_pos[0]))
            ordered.sort(
                key=lambda bp: abs(
                    float(np.arctan2(*self.robot.get_object_position_base(bp)[1::-1])) - drop_yaw
                )
            )
        self._move_j(self.home_q)
        for idx, bp in enumerate(ordered, start=1):
            self.run_single_block(idx, bp)
        self._move_j(self.home_q)
