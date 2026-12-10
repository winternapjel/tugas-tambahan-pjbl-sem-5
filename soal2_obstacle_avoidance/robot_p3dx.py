"""
Soal 2: Single Robot Class for Pioneer P3DX via CoppeliaSim ZMQ Remote API.
Dynamically reads wheel radius, track width, and all 16 sonar transforms.
"""
from typing import Tuple
import numpy as np

from core.transforms import coppelia_matrix_to_4x4
from soal2_obstacle_avoidance.navigation import P3DXGeometry


class P3DXRobot:
    def __init__(
        self,
        base_path: str = "/PioneerP3DX",
        left_motor_path: str = "/PioneerP3DX/leftMotor",
        right_motor_path: str = "/PioneerP3DX/rightMotor",
        sonar_prefix: str = "/PioneerP3DX/visible/ultrasonicSensor",
        host: str = "localhost",
        port: int = 23000,
    ):
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self.client = RemoteAPIClient(host=host, port=port)
        self.sim = self.client.require("sim")

        self.base_h = self.sim.getObject(base_path)
        self.left_h = self.sim.getObject(left_motor_path)
        self.right_h = self.sim.getObject(right_motor_path)
        self.sonar_handles = [self.sim.getObject(f"{sonar_prefix}[{i}]") for i in range(16)]

    def start(self, stepping: bool = True):
        self.sim.setStepping(stepping)
        self.sim.startSimulation()

    def stop(self):
        self.sim.stopSimulation()

    def step(self):
        self.sim.step()

    def get_sim_time(self) -> float:
        return float(self.sim.getSimulationTime())

    def introspect_geometry(self, wheel_shape_path: str = "/PioneerP3DX/leftWheel") -> P3DXGeometry:
        p_l = np.array(self.sim.getObjectPosition(self.left_h, self.base_h), dtype=float)
        p_r = np.array(self.sim.getObjectPosition(self.right_h, self.base_h), dtype=float)
        track_width = float(np.linalg.norm(p_l - p_r))

        wheel_h = self.sim.getObject(wheel_shape_path)
        bb = self.sim.getShapeBB(wheel_h)
        wheel_radius = float(max(bb) / 2.0)

        transforms = []
        for sh in self.sonar_handles:
            mat12 = self.sim.getObjectMatrix(sh, self.base_h)
            transforms.append(coppelia_matrix_to_4x4(mat12))

        return P3DXGeometry(
            wheel_radius=wheel_radius,
            track_width=track_width,
            sonar_transforms=np.asarray(transforms, dtype=float),
        )

    def get_pose(self) -> np.ndarray:
        pos = self.sim.getObjectPosition(self.base_h, -1)
        ori = self.sim.getObjectOrientation(self.base_h, -1)
        return np.array([pos[0], pos[1], ori[2]], dtype=float)

    def read_sonars(self) -> Tuple[np.ndarray, np.ndarray]:
        dets = np.zeros(16, dtype=bool)
        dists = np.full(16, np.inf, dtype=float)
        for i, sh in enumerate(self.sonar_handles):
            res = self.sim.readProximitySensor(sh)
            if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0]:
                dets[i] = True
                dists[i] = float(res[1])
        return dets, dists

    def set_wheel_velocities(self, w_l: float, w_r: float):
        self.sim.setJointTargetVelocity(self.left_h, float(w_l))
        self.sim.setJointTargetVelocity(self.right_h, float(w_r))
