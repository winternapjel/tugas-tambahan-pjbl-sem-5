"""
Programmatic CoppeliaSim Scene Generator for PjBL Semester 5 (Soal 1 to Soal 4).
Launches CoppeliaSim EDU headlessly, loads official built-in .ttm models,
configures sensors, obstacles, conveyors, blocks, and bins matching the PDF
assignment brief, and saves ready-to-use .ttt scenes for ZMQ Remote API control.
"""
import math
import os
import subprocess
import time
from typing import List, Tuple

COPPELIA_DIR = r"C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu"
COPPELIA_EXE = os.path.join(COPPELIA_DIR, "coppeliaSim.exe")
MODELS_DIR = os.path.join(COPPELIA_DIR, "models")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def model_path(*parts: str) -> str:
    return os.path.join(MODELS_DIR, *parts)


def connect_or_launch_headless(port: int = 23000):
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient

    proc = subprocess.Popen(
        [COPPELIA_EXE, "-H", f"-GzmqRemoteApi.rpcPort={port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Wait for ZMQ server to come online
    last_err = None
    for _ in range(40):
        try:
            client = RemoteAPIClient(host="localhost", port=port)
            sim = client.require("sim")
            sim.getInt32Param(sim.intparam_program_version)
            return proc, client, sim
        except Exception as exc:
            last_err = exc
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"Could not connect to CoppeliaSim ZMQ on port {port}: {last_err}")


def create_cuboid(
    sim,
    name: str,
    size: List[float],
    pos: List[float],
    color: List[float],
    dynamic: bool = True,
    mass: float = 0.05,
) -> int:
    h = sim.createPrimitiveShape(sim.primitiveshape_cuboid, size, 0)
    sim.setObjectAlias(h, name)
    sim.setObjectPosition(h, -1, pos)
    sim.setShapeColor(h, None, sim.colorcomponent_ambient_diffuse, color)
    sim.setObjectInt32Param(h, sim.shapeintparam_static, 0 if dynamic else 1)
    sim.setObjectInt32Param(h, sim.shapeintparam_respondable, 1)
    sim.setObjectSpecialProperty(
        h,
        sim.objectspecialproperty_collidable
        | sim.objectspecialproperty_measurable
        | sim.objectspecialproperty_detectable
        | sim.objectspecialproperty_renderable,
    )
    if dynamic:
        sim.setShapeMass(h, mass)
    return h


def create_disc_marker(sim, name: str, pos: List[float], color: List[float], radius: float = 0.08) -> int:
    h = sim.createPrimitiveShape(sim.primitiveshape_cylinder, [radius * 2, radius * 2, 0.004], 0)
    sim.setObjectAlias(h, name)
    sim.setObjectPosition(h, -1, [pos[0], pos[1], 0.002])
    sim.setShapeColor(h, None, sim.colorcomponent_ambient_diffuse, color)
    sim.setObjectInt32Param(h, sim.shapeintparam_static, 1)
    sim.setObjectInt32Param(h, sim.shapeintparam_respondable, 0)
    sim.setObjectSpecialProperty(h, sim.objectspecialproperty_renderable)
    return h


def create_ray_proximity_sensor(sim, name: str, pos: List[float], ori_deg: List[float], max_range: float = 0.25) -> int:
    int_params = [0, 0, 0, 0, 0, 0, 0, 0]
    float_params = [0.005, max_range, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    h = sim.createProximitySensor(sim.proximitysensor_ray_subtype, 16, 0, int_params, float_params)
    sim.setObjectAlias(h, name)
    sim.setObjectPosition(h, -1, pos)
    sim.setObjectOrientation(h, -1, [math.radians(a) for a in ori_deg])
    return h


def create_rgb_vision_sensor(
    sim,
    name: str,
    pos: List[float],
    ori_deg: List[float],
    res: Tuple[int, int] = (64, 64),
    fov_deg: float = 60.0,
    far_clip: float = 2.0,
    ortho_size: float = None,
) -> int:
    # bit 1 (value 2) = perspective mode; value 0 = orthographic mode (float_params[2] = ortho width in meters)
    if ortho_size is not None:
        options = 0
        size_or_fov = float(ortho_size)
    else:
        options = 2
        size_or_fov = math.radians(fov_deg)
    int_params = [res[0], res[1], 0, 0]
    float_params = [0.01, far_clip, size_or_fov, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    h = sim.createVisionSensor(options, int_params, float_params)
    sim.setObjectAlias(h, name)
    sim.setObjectPosition(h, -1, pos)
    sim.setObjectOrientation(h, -1, [math.radians(a) for a in ori_deg])
    return h


DOBOT_PARALLELOGRAM_ONLY_SCRIPT = """sim=require'sim'
function sysCall_init()
    motorHandles = {}
    for i=1,4,1 do
        motorHandles[i]=sim.getObject('../motor'..i)
    end
    auxMotor1=sim.getObject('../auxMotor1')
    auxMotor2=sim.getObject('../auxMotor2')
end
function sysCall_joint(inData)
    local err=0
    if inData.handle==auxMotor1 then
        local t2=sim.getJointPosition(motorHandles[2])
        local t3=sim.getJointPosition(motorHandles[3])
        err=t3-t2-inData.pos
    elseif inData.handle==auxMotor2 then
        local t3=sim.getJointPosition(motorHandles[3])
        err=-t3-inData.pos
    end
    local vel=math.max(-inData.maxVel, math.min(inData.maxVel, err*40))
    return {vel=vel, force=inData.maxForce}
end
"""


def disable_demo_child_script(sim, root_handle: int, is_dobot: bool = False):
    """Remove built-in demo motion script so ZMQ has full authority.
    For Dobot, keeps the parallelogram joint coupling callback without the demo loop.
    """
    alias = sim.getObjectAlias(root_handle, 2)
    try:
        sh = sim.getObject(f"{alias}/Script")
        if is_dobot:
            sim.setScriptStringParam(sh, sim.scriptstringparam_text, DOBOT_PARALLELOGRAM_ONLY_SCRIPT)
        else:
            sim.removeObjects([sh])
    except Exception:
        pass


def dump_tree_summary(sim, root_handle: int, title: str):
    objs = sim.getObjectsInTree(root_handle, sim.handle_all, 0)
    print(f"\n--- {title} ({len(objs)} objects under root) ---")
    for h in objs:
        t = sim.getObjectType(h)
        if t in (sim.sceneobject_joint, sim.sceneobject_proximitysensor, sim.sceneobject_visionsensor, sim.sceneobject_dummy):
            alias = sim.getObjectAlias(h, 2)
            print(f"  [{t}] {alias}")


def build_soal1(sim):
    sim.closeScene()
    dobot = sim.loadModel(model_path("robots", "non-mobile", "Dobot Magician.ttm"))
    sim.setObjectAlias(dobot, "Dobot")
    sim.setObjectPosition(dobot, -1, [0.0, 0.0, 0.0])
    disable_demo_child_script(sim, dobot, is_dobot=True)

    conv = sim.loadModel(model_path("equipment", "conveyors", "generic conveyor (efficient).ttm"))
    sim.setObjectAlias(conv, "Conveyor")
    sim.setObjectPosition(conv, -1, [-0.24, -0.05, 0.04])
    sim.setObjectOrientation(conv, -1, [0.0, 0.0, math.pi / 2.0])

    # Pickup blocks placed cleanly in Dobot's front workspace (-Y direction)
    block_positions = [
        [ 0.10, -0.20, 0.02],
        [ 0.02, -0.22, 0.02],
        [-0.06, -0.20, 0.02],
    ]
    for i, pos in enumerate(block_positions):
        create_cuboid(sim, f"Cuboid_{i}", [0.04, 0.04, 0.04], pos, [0.65, 0.65, 0.85], dynamic=True)

    # Horizontal thru-beam proximity sensor 2.5 cm above conveyor belt surface
    create_ray_proximity_sensor(sim, "DropZone_ProxSensor", [-0.14, -0.05, 0.11], [0.0, -90.0, 0.0], max_range=0.20)

    dump_tree_summary(sim, dobot, "Soal 1: Dobot")
    out = os.path.join(OUT_DIR, "soal1_pick_and_place.ttt")
    sim.saveScene(out)
    print(f"Saved: {out}")


def build_soal2(sim):
    sim.closeScene()
    p3dx = sim.loadModel(model_path("robots", "mobile", "pioneer p3dx.ttm"))
    sim.setObjectAlias(p3dx, "PioneerP3DX")
    sim.setObjectPosition(p3dx, -1, [-1.6, -1.2, 0.1387])
    disable_demo_child_script(sim, p3dx)

    # 4m x 4m bounded arena walls
    wall_h = 0.30
    create_cuboid(sim, "Wall_North", [4.2, 0.1, wall_h], [0.0,  2.05, wall_h / 2], [0.8, 0.8, 0.8], dynamic=False)
    create_cuboid(sim, "Wall_South", [4.2, 0.1, wall_h], [0.0, -2.05, wall_h / 2], [0.8, 0.8, 0.8], dynamic=False)
    create_cuboid(sim, "Wall_East",  [0.1, 4.0, wall_h], [ 2.05, 0.0, wall_h / 2], [0.8, 0.8, 0.8], dynamic=False)
    create_cuboid(sim, "Wall_West",  [0.1, 4.0, wall_h], [-2.05, 0.0, wall_h / 2], [0.8, 0.8, 0.8], dynamic=False)

    # Two potted plant obstacles (matching PDF page 5)
    plant1 = sim.loadModel(model_path("furniture", "plants", "indoorPlant.ttm"))
    sim.setObjectAlias(plant1, "Obstacle_Plant1")
    sim.setObjectPosition(plant1, -1, [-0.2, 0.4, 0.0])

    plant2 = sim.loadModel(model_path("furniture", "plants", "indoorPlant.ttm"))
    sim.setObjectAlias(plant2, "Obstacle_Plant2")
    sim.setObjectPosition(plant2, -1, [0.8, -0.2, 0.0])

    # U-shaped dead-end trap for mandatory Bug2 escape test
    create_cuboid(sim, "UTrap_Back",  [0.1, 1.0, wall_h], [0.2, -1.0, wall_h / 2], [0.75, 0.45, 0.35], dynamic=False)
    create_cuboid(sim, "UTrap_Left",  [0.7, 0.1, wall_h], [-0.15, -0.55, wall_h / 2], [0.75, 0.45, 0.35], dynamic=False)
    create_cuboid(sim, "UTrap_Right", [0.7, 0.1, wall_h], [-0.15, -1.45, wall_h / 2], [0.75, 0.45, 0.35], dynamic=False)

    # Sequential target waypoint markers (Blue, Yellow behind U-trap, Red)
    create_disc_marker(sim, "Target_1_Blue",   [-1.0,  1.2], [0.1, 0.2, 0.95])
    create_disc_marker(sim, "Target_2_Yellow", [ 0.75, -1.0], [0.95, 0.9, 0.1])
    create_disc_marker(sim, "Target_3_Red",    [ 1.5,  1.2], [0.95, 0.15, 0.15])

    dump_tree_summary(sim, p3dx, "Soal 2: PioneerP3DX")
    out = os.path.join(OUT_DIR, "soal2_obstacle_avoidance.ttt")
    sim.saveScene(out)
    print(f"Saved: {out}")


def build_soal3(sim):
    sim.closeScene()
    dobot = sim.loadModel(model_path("robots", "non-mobile", "Dobot Magician.ttm"))
    sim.setObjectAlias(dobot, "Dobot")
    sim.setObjectPosition(dobot, -1, [0.0, 0.0, 0.0])
    disable_demo_child_script(sim, dobot, is_dobot=True)

    conv = sim.loadModel(model_path("equipment", "conveyors", "generic conveyor (efficient).ttm"))
    sim.setObjectAlias(conv, "Conveyor")
    sim.setObjectPosition(conv, -1, [-0.24, 0.0, 0.04])
    sim.setObjectOrientation(conv, -1, [0.0, 0.0, math.pi / 2.0])
    disable_demo_child_script(sim, conv)

    # 3 bowl.ttm bins (matching PDF page 7): visual non-convex mesh made non-respondable
    # (eliminates Bullet non-convex lag & block ejection) with a clean convex catcher base inside each bowl
    bin_coords = [
        ("Bin_Red",   [0.00, -0.24, 0.0], [0.75, 0.20, 0.20]),   # q1 ~  0 deg
        ("Bin_Green", [0.16, -0.18, 0.0], [0.20, 0.72, 0.25]),   # q1 ~ +42 deg (17 cm from Red)
        ("Bin_Blue",  [0.24, -0.02, 0.0], [0.20, 0.28, 0.78]),   # q1 ~ +85 deg (18 cm from Green)
    ]
    for name, pos, col in bin_coords:
        b = sim.loadModel(model_path("household", "bowl.ttm"))
        sim.setObjectAlias(b, name)
        sim.scaleObjects([b], 0.45, False)
        sim.setObjectPosition(b, -1, pos)
        for sh in sim.getObjectsInTree(b, sim.sceneobject_shape, 0):
            sim.setObjectInt32Param(sh, sim.shapeintparam_static, 1)
            sim.setObjectInt32Param(sh, sim.shapeintparam_respondable, 0)
            sim.setShapeColor(sh, None, sim.colorcomponent_ambient_diffuse, col)
        # Clean convex static catcher disc at bottom of bowl so dropped blocks settle smoothly
        catcher = sim.createPrimitiveShape(sim.primitiveshape_cylinder, [0.11, 0.11, 0.012], 0)
        sim.setObjectAlias(catcher, f"{name}_Base")
        sim.setObjectPosition(catcher, -1, [pos[0], pos[1], 0.006])
        sim.setObjectInt32Param(catcher, sim.shapeintparam_static, 1)
        sim.setObjectInt32Param(catcher, sim.shapeintparam_respondable, 1)
        sim.setObjectInt32Param(catcher, sim.objintparam_visibility_layer, 0)

    # Vivid colored blocks resting cleanly on the conveyor belt (belt top z = 0.04m)
    create_cuboid(sim, "Block_Red",   [0.04, 0.04, 0.04], [-0.24, -0.36, 0.062], [1.0, 0.05, 0.05], dynamic=True)
    create_cuboid(sim, "Block_Green", [0.04, 0.04, 0.04], [-0.24, -0.24, 0.062], [0.05, 1.0, 0.05], dynamic=True)
    create_cuboid(sim, "Block_Blue",  [0.04, 0.04, 0.04], [-0.24, -0.12, 0.062], [0.05, 0.10, 1.0], dynamic=True)

    # Pick station at y = -0.06 (q1 = -76 deg, strictly inside Dobot [-90, +90] deg waist limit!)
    create_rgb_vision_sensor(sim, "Color_VisionSensor", [-0.24, -0.08, 0.18], [180.0, 0.0, 0.0], res=(64, 64), far_clip=0.35, ortho_size=0.035)
    create_ray_proximity_sensor(sim, "PickStation_ProxSensor", [-0.14, -0.06, 0.062], [0.0, -90.0, 0.0], max_range=0.20)

    out = os.path.join(OUT_DIR, "soal3_sorting_robot.ttt")
    sim.saveScene(out)
    print(f"Saved: {out}")


def build_soal4(sim):
    sim.closeScene()
    youbot = sim.loadModel(model_path("robots", "mobile", "KUKA YouBot.ttm"))
    sim.setObjectAlias(youbot, "youBot")
    sim.setObjectPosition(youbot, -1, [0.0, 0.0, 0.095])
    disable_demo_child_script(sim, youbot)

    # Forward-angled perspective vision sensor mounted on front of youBot (-Y front)
    cam = create_rgb_vision_sensor(sim, "youBot_VisionSensor", [0.0, -0.32, 0.30], [125.0, 0.0, 0.0], res=(128, 128), fov_deg=60.0)
    sim.setObjectParent(cam, youbot, True)

    # 2 static Trash bins spaced 60 cm apart along X (wide-open South approach, zero collision!)
    for idx, pos in enumerate([[-1.40, 1.35, 0.0], [-0.80, 1.35, 0.0]], start=1):
        bin_h = sim.loadModel(model_path("household", "cup.ttm"))
        sim.setObjectAlias(bin_h, f"TrashBin_{idx}")
        sim.scaleObjects([bin_h], 2.0, False)
        sim.setObjectPosition(bin_h, -1, pos)
        for sh in sim.getObjectsInTree(bin_h, sim.sceneobject_shape, 0):
            sim.setObjectInt32Param(sh, sim.shapeintparam_static, 1)
            sim.setObjectInt32Param(sh, sim.shapeintparam_respondable, 0)

    # 6 well-spaced trash cuboids (>= 65 cm apart, >= 80 cm margin from walls for clean South approach)
    trash_coords = [
        [-1.0,  0.15, 0.025],  # Trash_1
        [ 0.7, -0.45, 0.025],  # Trash_2
        [ 1.2,  0.45, 0.025],  # Trash_3
        [ 0.0, -0.75, 0.025],  # Trash_4
        [-0.85, -0.65, 0.025], # Trash_5 (cleanly separated from Trash_1 & Trash_4)
        [ 1.15, -0.75, 0.025], # Trash_6
    ]
    for i, pos in enumerate(trash_coords, start=1):
        create_cuboid(sim, f"Trash_{i}", [0.05, 0.05, 0.05], pos, [0.75, 0.82, 0.90], dynamic=True)

    # Arena perimeter walls (4m x 4m)
    wall_h = 0.25
    create_cuboid(sim, "Wall_North", [4.2, 0.1, wall_h], [0.0,  2.05, wall_h / 2], [0.85, 0.85, 0.85], dynamic=False)
    create_cuboid(sim, "Wall_South", [4.2, 0.1, wall_h], [0.0, -2.05, wall_h / 2], [0.85, 0.85, 0.85], dynamic=False)
    create_cuboid(sim, "Wall_East",  [0.1, 4.0, wall_h], [ 2.05, 0.0, wall_h / 2], [0.85, 0.85, 0.85], dynamic=False)
    create_cuboid(sim, "Wall_West",  [0.1, 4.0, wall_h], [-2.05, 0.0, wall_h / 2], [0.85, 0.85, 0.85], dynamic=False)

    dump_tree_summary(sim, youbot, "Soal 4: KUKA youBot")
    out = os.path.join(OUT_DIR, "soal4_trash_collector.ttt")
    sim.saveScene(out)
    print(f"Saved: {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    proc, _, sim = connect_or_launch_headless(port=23001)
    try:
        build_soal1(sim)
        build_soal2(sim)
        build_soal3(sim)
        build_soal4(sim)
        print("\nAll 4 CoppeliaSim .ttt scenes generated successfully.")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
