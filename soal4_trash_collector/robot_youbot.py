"""
Soal 4: Single Robot Class for KUKA youBot via CoppeliaSim ZMQ Remote API.
Dynamically reads mecanum geometry, 5-DOF arm links/limits, and camera FOV/pose.
"""
from typing import Tuple
import numpy as np

from core.transforms import coppelia_matrix_to_4x4
from soal4_trash_collector.youbot_kinematics import MecanumGeometry, YouBotArmGeometry


class YouBotRobot:
    def __init__(
        self,
        base_path: str = "/youBot",
        wheel_paths=None,
        arm_joint_paths=None,
        tip_path: str = "/youBot/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2/Rectangle9/youBotArmJoint3/Rectangle8/youBotArmJoint4/Rectangle7/youBotGripperJoint1",
        camera_path: str = "/youBot/youBot_VisionSensor",
        host: str = "localhost",
        port: int = 23000,
    ):
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self.client = RemoteAPIClient(host=host, port=port)
        self.sim = self.client.require("sim")

        self.base_h = self.sim.getObject(base_path)
        if wheel_paths is None:
            wheel_paths = [
                f"{base_path}/Joint/Rectangle0/rollingJoint_fl",
                f"{base_path}/Joint/Rectangle0/rollingJoint_fr",
                f"{base_path}/rollingJoint_rl",
                f"{base_path}/rollingJoint_rr",
            ]
        self.wheel_handles = [self.sim.getObject(p) for p in wheel_paths]

        if arm_joint_paths is None:
            arm_joint_paths = [
                f"{base_path}/youBotArmJoint0",
                f"{base_path}/youBotArmJoint0/Rectangle22/youBotArmJoint1",
                f"{base_path}/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2",
                f"{base_path}/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2/Rectangle9/youBotArmJoint3",
                f"{base_path}/youBotArmJoint0/Rectangle22/youBotArmJoint1/Rectangle10/youBotArmJoint2/Rectangle9/youBotArmJoint3/Rectangle8/youBotArmJoint4",
            ]
        self.arm_handles = [self.sim.getObject(p) for p in arm_joint_paths]
        self.tip_h = self.sim.getObject(tip_path)
        self.cam_h = self.sim.getObject(camera_path)

    def start(self, stepping: bool = True):
        self.sim.setStepping(stepping)
        self.sim.startSimulation()

    def stop(self):
        self.sim.stopSimulation()

    def step(self):
        self.sim.step()

    def get_sim_time(self) -> float:
        return float(self.sim.getSimulationTime())

    def introspect_mecanum(self, wheel_shape_path: str = "/youBot/wheel_fl") -> MecanumGeometry:
        pts = [np.array(self.sim.getObjectPosition(h, self.base_h), dtype=float) for h in self.wheel_handles]
        lx = float(abs(pts[0][0] - pts[2][0]) / 2.0)
        ly = float(abs(pts[0][1] - pts[1][1]) / 2.0)
        bb = self.sim.getShapeBB(self.sim.getObject(wheel_shape_path))
        r = float(max(bb) / 2.0)
        return MecanumGeometry(wheel_radius=r, lx=lx, ly=ly)

    def introspect_arm(self) -> YouBotArmGeometry:
        limits = []
        for h in self.arm_handles:
            cyclic, interval = self.sim.getJointInterval(h)
            limits.append([-np.pi, np.pi] if cyclic else [float(interval[0]), float(interval[0] + interval[1])])

        a0 = self.arm_handles[0]
        p1 = np.array(self.sim.getObjectPosition(self.arm_handles[0], a0), dtype=float)
        p2 = np.array(self.sim.getObjectPosition(self.arm_handles[1], a0), dtype=float)
        p3 = np.array(self.sim.getObjectPosition(self.arm_handles[2], a0), dtype=float)
        p4 = np.array(self.sim.getObjectPosition(self.arm_handles[3], a0), dtype=float)
        pt = np.array(self.sim.getObjectPosition(self.tip_h, a0), dtype=float)

        return YouBotArmGeometry(
            L1=float(p2[2] - p1[2]),
            dr=float(np.hypot(p2[0] - p1[0], p2[1] - p1[1])),
            L2=float(np.linalg.norm(p3 - p2)),
            L3=float(np.linalg.norm(p4 - p3)),
            L4=float(np.linalg.norm(pt - p4)),
            joint_limits=np.array(limits, dtype=float),
        )

    def get_camera_params(self) -> Tuple[int, int, float, np.ndarray]:
        img, res = self.sim.getVisionSensorImg(self.cam_h)
        w, h = int(res[0]), int(res[1])
        fov = float(self.sim.getObjectFloatParam(self.cam_h, self.sim.visionfloatparam_perspective_angle))
        T_bc = coppelia_matrix_to_4x4(self.sim.getObjectMatrix(self.cam_h, self.base_h))
        return w, h, fov, T_bc

    def set_wheel_velocities(self, w_wheels: np.ndarray):
        for h, w in zip(self.wheel_handles, w_wheels):
            self.sim.setJointTargetVelocity(h, float(w))

    def set_arm_targets(self, q: np.ndarray):
        for h, val in zip(self.arm_handles, q):
            self.sim.setJointTargetPosition(h, float(val))

    def set_gripper(self, closed: bool):
        self.sim.setInt32Signal("youBotGripperClose", 1 if closed else 0)
