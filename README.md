# PjBL Semester 5 (Proyek 3: Robot Industri)

Complete modeling, CoppeliaSim ZMQ Remote API control, MATLAB/Simulink Stage 4 models, and verified KPI pipelines for all 4 Industrial Robotics tasks (D4 Teknologi Rekayasa Otomasi, Fakultas Vokasi, ITS Surabaya, Kelompok 4-15).

## Architecture Overview

Every task strictly follows the 4 assignment constraints:
1. **From-scratch algorithms**: Pure Python + `numpy` (zero `simIK`, `simOMPL`, or external robotics toolboxes).
2. **Single `Robot` class boundary (MP3 Teach Pendant)**: Only one `Robot` class per script communicates with CoppeliaSim via the **ZMQ Remote API**.
3. **Dynamic scene introspection**: Link lengths, joint limits, wheel radii, track widths, 16 sonar transforms, and camera parameters are read directly from CoppeliaSim at startup.
4. **Autonomous execution + CSV logging**: Zero human intervention; every trial (including failures) and time-series trace is saved to `logs/` for KPI reporting and MATLAB/Simulink overlay.

```mermaid
flowchart LR
    A["Pure NumPy Algorithms\n(FK/IK, Quintic MoveJ/MoveL,\nVFH/APF, HSV, 2-Opt, FSM)"] <--> B["Single Robot Class\n(ZMQ Remote API +\nScene Introspection)"]
    B <--> C["CoppeliaSim EDU 4.10\n(scenes/soal1..4.ttt)"]
    A --> D["CSV Logs\n(logs/soal1..4_kpi.csv &\ntrace.csv)"]
    D --> E["MATLAB / Simulink\n(simulink/build_and_run_soal1..4.m)"]
```

## Repository Structure

```text
pjbl_robot_industri/
├── main_soal1.py                   # Standalone runner: Soal 1 (Dobot Pick & Place)
├── main_soal2.py                   # Standalone runner: Soal 2 (Pioneer P3DX Obstacle Avoidance)
├── main_soal3.py                   # Standalone runner: Soal 3 (Dobot Sorting Robot)
├── main_soal4.py                   # Standalone runner: Soal 4 (KUKA youBot Trash Collector)
├── scenes/
│   ├── generate_scenes.py          # Programmatic CoppeliaSim .ttt scene builder
│   ├── soal1_pick_and_place.ttt
│   ├── soal2_obstacle_avoidance.ttt
│   ├── soal3_sorting_robot.ttt
│   └── soal4_trash_collector.ttt
├── simulink/
│   ├── build_and_run_soal1.m       # Builds soal1_dobot_servo.slx + overlays CoppeliaSim trace
│   ├── build_and_run_soal2.m       # Builds soal2_p3dx_unicycle.slx + overlays XY path
│   ├── soal2_unicycle_rhs.m        # Unicycle APF dynamics helper
│   ├── build_and_run_soal3.m       # Builds soal3_sorting_timing.slx + throughput sweep
│   └── build_and_run_soal4.m       # Builds soal4_youbot_mecanum.slx + holonomic overlay
├── core/                           # Modular reusable math, trajectory, Dobot FK/IK, CSV logger
├── tests/test_all_models.py        # Offline unit tests for all 4 tasks
├── report/
│   ├── Laporan_PjBL_Proyek3_Robot_Industri.tex
│   └── Laporan_PjBL_Proyek3_Robot_Industri.pdf
├── logs/                           # Recorded CSV KPI & trace logs
└── requirements.txt
```

## Task Configurations & Verified Live Performance

| Task | Robot & Sensors | Key Live Verified Results |
| :--- | :--- | :--- |
| **Soal 1: Pick & Place** | Dobot Magician + Suction + Conveyor + Prox | **30/30 (100.0%)** pass, FK error **0.226 mm** (`<= 1 mm`), placement error **0.313 mm** (`<= 5 mm`), cycle time reduced **9.77 s -> 5.49 s** |
| **Soal 2: Obstacle Avoidance** | Pioneer P3DX + 16 Sonars | **3/3 targets PASS** in `32.65 s`, path `9.99 m`, **0 collisions**, escapes U-trap via 36-sector VFH + escape logic |
| **Soal 3: Sorting Robot** | Dobot + Vision Sensor + Conveyor + 3 Bowls | **100.0%** live RGB color & sorting accuracy, **0.0%** missed blocks, `0.5 to 5.0 mm` bowl drop precision, top-release drop |
| **Soal 4: Trash Collector** | KUKA youBot (4 Mecanum + 5-DOF Arm + Cam) | **6/6 (100.0%)** disposed across `TrashBin_1` & `TrashBin_2`, **0 collisions**, smooth quintic arm + 2-Opt routing (`11.76 m -> 10.84 m`) |

### Soal 1: Robot Pick and Place (Dobot Magician)
![Soal 1 Configuration](docs/soal1_config.png)

### Soal 2: Obstacle Avoidance of Mobile Robot (Pioneer P3DX)
![Soal 2 Configuration](docs/soal2_config.png)

### Soal 3: Sorting Robot (Dobot Magician + Vision Sensor + 3 Bowls)
![Soal 3 Configuration](docs/soal3_config.png)

### Soal 4: Robot Pengambil Sampah (KUKA youBot Mobile Manipulator)
![Soal 4 Configuration](docs/soal4_config.png)

## Prerequisites and Environment Preparation

Before running any script, prepare the following tools:
1. **CoppeliaSim EDU 4.10** (Windows/Linux/macOS): Ensure the ZMQ Remote API add-on is enabled (active by default on `localhost:23000`).
2. **Python 3.10+** with packages from `requirements.txt`:
   ```powershell
   pip install -r requirements.txt
   ```
3. **MATLAB + Simulink** (R2021a or newer) for running `simulink/build_and_run_soal1.m` through `build_and_run_soal4.m`.
4. **MiKTeX / TeX Live** (optional, only if recompiling `report/Laporan_PjBL_Proyek3_Robot_Industri.tex`).

## How to Run (One-Shot Per Task)

1. Launch **CoppeliaSim EDU** (keep simulation **stopped**).
2. Run any task directly from the repo root:

```powershell
# Offline math & algorithm verification (no CoppeliaSim required)
python tests/test_all_models.py

# Soal 1: Dobot Pick and Place (open scenes/soal1_pick_and_place.ttt first)
python main_soal1.py --cycles 30              # Baseline run
python main_soal1.py --cycles 30 --optimized  # Optimized run

# Soal 2: Pioneer P3DX Obstacle Avoidance (open scenes/soal2_obstacle_avoidance.ttt first)
python main_soal2.py --mode apf_bug2          # VFH + U-trap escape
python main_soal2.py --mode apf               # Pure APF comparison

# Soal 3: Dobot Sorting Robot (auto-loads scenes/soal3_sorting_robot.ttt)
python main_soal3.py --mode stop_pick --belt-speed 0.06 --duration 300
python main_soal3.py --mode moving --belt-speed 0.06 --duration 300

# Soal 4: KUKA youBot Trash Collector (auto-loads scenes/soal4_trash_collector.ttt)
python main_soal4.py --route 2opt
python main_soal4.py --route nn
python main_soal4.py --holonomic-test
```

3. **MATLAB/Simulink Comparison (Stage 4)**: Open MATLAB in `simulink/` and run `build_and_run_soal1.m` through `build_and_run_soal4.m`. Each script programmatically builds its `.slx` model, runs it, and automatically overlays the CSV traces from `logs/`.

## Final PjBL Submission Checklist

- [x] Git repository initialized with clean commit history (record commit hashes in Logbook)
- [x] All 4 CoppeliaSim `.ttt` scenes + standalone ZMQ Python controllers
- [x] All 4 MATLAB/Simulink `.slx` builder & comparison scripts
- [x] Group Technical Report PDF (`report/Laporan_PjBL_Proyek3_Robot_Industri.pdf`)
- [ ] Record 3-minute autonomous demo video (OBS / Windows Game Bar)
- [ ] Export PPT presentation slides with Simulink vs CoppeliaSim figures
- [ ] Finalize Individual Course Correlation Report and Logbook
