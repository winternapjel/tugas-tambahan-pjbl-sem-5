"""
Soal 1: Single Robot Class (MP3 Teach Pendant Architecture) for Dobot Magician.
ONLY this class is permitted to call CoppeliaSim ZMQ Remote API.
Dynamically extracts link dimensions and joint limits from the scene.
"""
from typing import List, Optional, Tuple
import numpy as np

from core.dobot_kinematics import DobotGeometry


class DobotRobot:
    def __init__(
        self,
        base_path: str = "/Dobot",
        joint_paths: Optional[List[str]] = None,
        tip_path: str = "/Dobot/motor1/link/motor2/link/auxMotor1/link/auxMotor2/link/motor4/suctionCup/suctionCup_play/suctionCup_link2/DummyA",
        prox_sensor_path: str = "/DropZone_ProxSensor",
        conveyor_path: str = "/Conveyor",
        host: str = "localhost",
        port: int = 23000,
    ):
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self.client = RemoteAPIClient(host=host, port=port)
        self.sim = self.client.require("sim")

        self.base_h = self.sim.getObject(base_path)
        if joint_paths is None:
            joint_paths = [
                f"{base_path}/motor1",
                f"{base_path}/motor1/link/motor2",
                f"{base_path}/motor1/link/motor3",
                f"{base_path}/motor1/link/motor2/link/auxMotor1/link/auxMotor2/link/motor4",
            ]
        self.joint_handles = [self.sim.getObject(p) for p in joint_paths]
        self.tip_h = self.sim.getObject(tip_path)
        self.prox_h = self._try_get_object(prox_sensor_path)
        self.conveyor_h = self._try_get_object(conveyor_path)

    def _try_get_object(self, path: str) -> Optional[int]:
        try:
            return self.sim.getObject(path)
        except Exception:
            return None

    def start(self, stepping: bool = True):
        self.sim.setStepping(stepping)
        self.sim.startSimulation()

    def stop(self):
        self.sim.stopSimulation()

    def step(self):
        self.sim.step()

    def get_sim_time(self) -> float:
        return float(self.sim.getSimulationTime())

    def introspect_geometry(self, parallel_elbow: bool = False) -> DobotGeometry:
        """Read link lengths and joint limits directly from the CoppeliaSim scene."""
        limits = []
        for jh in self.joint_handles:
            cyclic, interval = self.sim.getJointInterval(jh)
            if cyclic:
                limits.append([-np.pi, np.pi])
            else:
                lo, span = float(interval[0]), float(interval[1])
                limits.append([lo, lo + span])

        p_base = np.array(self.sim.getObjectPosition(self.base_h, self.base_h), dtype=float)
        p_j2 = np.array(self.sim.getObjectPosition(self.joint_handles[1], self.base_h), dtype=float)
        p_j3 = np.array(self.sim.getObjectPosition(self.joint_handles[2], self.base_h), dtype=float)
        p_j4 = np.array(self.sim.getObjectPosition(self.joint_handles[3], self.base_h), dtype=float)
        p_tip = np.array(self.sim.getObjectPosition(self.tip_h, self.base_h), dtype=float)

        L1 = float(p_j2[2] - p_base[2])
        L2 = float(np.linalg.norm(p_j3 - p_j2))
        L3 = float(np.linalg.norm(p_j4 - p_j3))
        L4 = float(np.hypot(p_tip[0] - p_j4[0], p_tip[1] - p_j4[1]))
        L5 = float(p_j4[2] - p_tip[2])

        return DobotGeometry(
            L1=L1, L2=L2, L3=L3, L4=L4, L5=L5,
            joint_limits=np.array(limits, dtype=float),
            parallel_elbow=parallel_elbow,
        )

    def get_joint_positions(self) -> np.ndarray:
        return np.array([self.sim.getJointPosition(h) for h in self.joint_handles], dtype=float)

    def set_joint_targets(self, q_sim: np.ndarray):
        for h, val in zip(self.joint_handles, q_sim):
            self.sim.setJointTargetPosition(h, float(val))

    def get_tip_position_base(self) -> np.ndarray:
        return np.array(self.sim.getObjectPosition(self.tip_h, self.base_h), dtype=float)

    def get_object_position_base(self, obj_path: str) -> np.ndarray:
        h = self.sim.getObject(obj_path)
        return np.array(self.sim.getObjectPosition(h, self.base_h), dtype=float)

    def set_suction(self, active: bool):
        self.sim.setInt32Signal("suctionCupActive", 1 if active else 0)

    def is_drop_zone_occupied(self) -> bool:
        if self.prox_h is None:
            return False
        res = self.sim.readProximitySensor(self.prox_h)
        detected = res[0] if isinstance(res, (tuple, list)) else res
        return bool(detected)

    def set_conveyor_velocity(self, vel_mps: float):
        self.sim.setFloatSignal("conveyorVelocity", float(vel_mps))
