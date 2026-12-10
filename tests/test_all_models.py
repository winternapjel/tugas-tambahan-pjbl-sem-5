"""
Automated Verification Suite for PjBL Semester 5 (Soal 1 to Soal 4).
Verifies every analytical model and algorithm from scratch without CoppeliaSim.
"""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.dobot_kinematics import DobotGeometry, DobotKinematics
from core.trajectory import generate_move_j, generate_move_l
from soal2_obstacle_avoidance.navigation import P3DXGeometry, P3DXKinematics, APFBug2Navigator
from soal3_sorting_robot.color_classifier import (
    ColorClassifier,
    compute_confusion_matrix,
    predict_moving_intercept,
)
from soal4_trash_collector.youbot_kinematics import (
    MecanumGeometry,
    MecanumKinematics,
    YouBotArmGeometry,
    YouBotArmKinematics,
    holonomic_visual_servo,
)
from soal4_trash_collector.routing import nearest_neighbor_route, two_opt_route


def test_soal1_dobot_fk_ik_and_trajectory():
    rng = np.random.default_rng(42)
    limits = np.array([
        [-np.deg2rad(135), np.deg2rad(135)],
        [0.0, np.deg2rad(85)],
        [-np.deg2rad(10), np.deg2rad(95)],
        [-np.pi, np.pi],
    ])
    for parallel in (False, True):
        geom = DobotGeometry(L1=0.138, L2=0.135, L3=0.147, L4=0.060, L5=0.070,
                             joint_limits=limits, parallel_elbow=parallel)
        kin = DobotKinematics(geom)
        max_err = 0.0
        for _ in range(100):
            q_true = np.array([
                rng.uniform(-1.5, 1.5),
                rng.uniform(0.15, 1.1),
                rng.uniform(0.25, 1.1) if not parallel else rng.uniform(-0.3, 0.5),
                rng.uniform(-0.5, 0.5),
            ])
            p_true, phi_true = kin.fk(q_true)
            q_sol = kin.ik(p_true, phi=phi_true, check_limits=False)
            p_check, phi_check = kin.fk(q_sol)
            err = float(np.linalg.norm(p_check - p_true))
            max_err = max(max_err, err)
            assert err < 1e-6, f"Dobot FK/IK round-trip error {err}"
            assert abs(phi_check - phi_true) < 1e-6

    # MoveJ boundary check & MoveL linearity check
    geom = DobotGeometry(L1=0.138, L2=0.135, L3=0.147, L4=0.060, L5=0.070, joint_limits=limits)
    kin = DobotKinematics(geom)
    t, q, qd, qdd = generate_move_j(np.array([0.0, 0.3, 0.5, 0.0]), np.array([0.8, 0.6, 0.8, 0.2]))
    assert np.allclose(qd[0], 0.0) and np.allclose(qd[-1], 0.0)
    assert np.allclose(qdd[0], 0.0) and np.allclose(qdd[-1], 0.0)

    p0 = np.array([0.22, 0.0, 0.14])
    p1 = np.array([0.22, 0.0, 0.06])
    _, p_traj, q_traj = generate_move_l(p0, p1, lambda p: kin.ik(p, check_limits=False))
    for p_des, q_cmd in zip(p_traj, q_traj):
        p_act, _ = kin.fk(q_cmd)
        assert np.linalg.norm(p_act - p_des) < 1e-6
    print(f"[PASS] Soal 1: Dobot FK/IK (max err {max_err*1e6:.3f} um), MoveJ & MoveL verified.")


def test_soal2_p3dx_and_apf_bug2():
    sonar_T = np.tile(np.eye(4), (16, 1, 1))
    # Place front sonar pointing +X in robot frame (Z_sensor -> +X_robot)
    sonar_T[3][:3, :3] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    sonar_T[3][:3, 3] = np.array([0.20, 0.0, 0.15])
    kin = P3DXKinematics(P3DXGeometry(wheel_radius=0.0975, track_width=0.331, sonar_transforms=sonar_T))

    wl, wr = kin.ik(0.35, 0.6)
    v_chk, w_chk = kin.fk(wl, wr)
    assert abs(v_chk - 0.35) < 1e-9 and abs(w_chk - 0.6) < 1e-9

    dets = np.zeros(16, dtype=bool)
    dists = np.full(16, np.inf)
    dets[3] = True
    dists[3] = 0.50
    pts, d_valid = kin.sonars_to_robot_points(dets, dists)
    assert np.allclose(pts[0], [0.70, 0.0])

    # Verify APF+Bug2 detects stall and switches to WALL_FOLLOW
    nav = APFBug2Navigator(mode="apf_bug2", stuck_window_s=1.0)
    nav.set_goal(np.array([0.0, 0.0]), np.array([3.0, 0.0]))
    obs_pts = np.array([[0.30, 0.0], [0.30, 0.25], [0.30, -0.25]])
    obs_d = np.array([0.30, 0.39, 0.39])
    for step in range(25):
        nav.compute_cmd(np.array([0.5, 0.0, 0.0]), obs_pts, obs_d, sim_t=step * 0.1)
    assert nav.state == "WALL_FOLLOW", "Expected Bug2 wall-following trigger in U-trap"
    print("[PASS] Soal 2: P3DX kinematics, sonar transform, and APF+Bug2 trap escape trigger verified.")


def test_soal3_color_classifier_and_intercept():
    rng = np.random.default_rng(7)
    base_colors = {
        "RED": np.array([0.90, 0.12, 0.10]),
        "GREEN": np.array([0.12, 0.85, 0.15]),
        "BLUE": np.array([0.10, 0.18, 0.90]),
    }
    train = {k: np.clip(v + rng.normal(0, 0.04, (50, 3)), 0, 1) for k, v in base_colors.items()}
    clf = ColorClassifier()
    clf.fit(train)

    y_true, y_pred = [], []
    for k, v in base_colors.items():
        test_samples = np.clip(v + rng.normal(0, 0.05, (50, 3)), 0, 1)
        for s in test_samples:
            y_true.append(k)
            y_pred.append(clf.predict_rgb(s))
    cm, acc = compute_confusion_matrix(y_true, y_pred, ["RED", "GREEN", "BLUE"])
    assert acc >= 98.0, f"Color accuracy {acc:.2f}% < 98%"

    # Moving-conveyor intercept verification
    p0 = np.array([0.20, -0.15, 0.08])
    v_belt = 0.08
    u_belt = np.array([0.0, 1.0, 0.0])
    p_int, t_int = predict_moving_intercept(
        p0, t0=1.0, t_now=1.2, v_belt=v_belt, u_belt=u_belt,
        move_time_fn=lambda p: 1.0 + 0.5 * float(np.linalg.norm(p - p0))
    )
    expected_p = p0 + v_belt * (t_int - 1.0) * u_belt
    assert np.linalg.norm(p_int - expected_p) < 1e-6
    print(f"[PASS] Soal 3: Color classifier ({acc:.1f}% accuracy, 150 samples) & moving intercept verified.")


def test_soal4_youbot_mecanum_arm_vs_and_routing():
    mec = MecanumKinematics(MecanumGeometry(wheel_radius=0.05, lx=0.2355, ly=0.15))
    for cmd in ([0.3, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.7], [0.2, -0.15, 0.4]):
        w = mec.ik(*cmd)
        xi_chk = mec.fk(w)
        assert np.allclose(xi_chk, cmd, atol=1e-9)

    limits = np.tile([-np.pi, np.pi], (5, 1))
    arm = YouBotArmKinematics(YouBotArmGeometry(L1=0.147, dr=0.033, L2=0.155, L3=0.135, L4=0.130, joint_limits=limits))
    for p_target in (np.array([0.22, 0.05, 0.05]), np.array([0.18, -0.10, 0.12]), np.array([0.25, 0.0, 0.02])):
        q = arm.ik_top_down(p_target, grip_yaw=0.2)
        p_chk, beta_chk, yaw_chk = arm.fk(q)
        assert np.linalg.norm(p_chk - p_target) < 1e-6
        assert abs(beta_chk - np.pi) < 1e-6
        assert abs(yaw_chk - 0.2) < 1e-6

    vx, vy, wz, aligned = holonomic_visual_servo(np.array([0.45, 0.12, 0.0]), np.array([0.35, 0.0, 0.0]))
    assert wz == 0.0 and not aligned and vx > 0.0 and vy > 0.0

    rng = np.random.default_rng(123)
    pts = rng.uniform(-2.0, 2.0, size=(12, 2))
    start = np.array([0.0, 0.0])
    _, len_nn = nearest_neighbor_route(start, pts)
    _, len_2opt = two_opt_route(start, pts)
    assert len_2opt <= len_nn + 1e-9
    print(f"[PASS] Soal 4: Mecanum FK/IK, 5-DOF top-down arm, rotation-free VS, 2-Opt ({len_nn:.2f}m -> {len_2opt:.2f}m) verified.")


if __name__ == "__main__":
    test_soal1_dobot_fk_ik_and_trajectory()
    test_soal2_p3dx_and_apf_bug2()
    test_soal3_color_classifier_and_intercept()
    test_soal4_youbot_mecanum_arm_vs_and_routing()
    print("\nALL 4 PJBL MODELS VERIFIED SUCCESSFULLY.")
