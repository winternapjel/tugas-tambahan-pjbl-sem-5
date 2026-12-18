# PjBL Semester 5 (Proyek 3: Robot Industri)

Modeling, CoppeliaSim ZMQ Remote API control, and MATLAB/Simulink comparison for 4 industrial robotics tasks.
D4 Teknologi Rekayasa Otomasi, Fakultas Vokasi, ITS Surabaya, Kelompok 4-15.

| Task | Robot | Script | Scene |
| :--- | :--- | :--- | :--- |
| Soal 1: Pick and Place | Dobot Magician | `mainsoal1.py` | `scenes/soal1_pick_and_place.ttt` |
| Soal 2: Obstacle Avoidance | Pioneer P3DX (16 sonar) | `mainsoal2.py` | `scenes/soal2_obstacle_avoidance.ttt` |
| Soal 3: Color Sorting | Dobot + vision sensor + 3 bowls | `mainsoal3.py` | `scenes/soal3_sorting_robot.ttt` |
| Soal 4: Trash Collector | KUKA youBot | `mainsoal4.py` | `scenes/soal4_trash_collector.ttt` |

## Design Rules (from the assignment)

1. All algorithms (FK, IK, quintic MoveJ/MoveL, APF, VFH, Bug2, HSV classification, routing) are written from scratch with Python and `numpy`. No `simIK` or `simOMPL`.
2. One `Robot` class per script is the only code that talks to CoppeliaSim, through the ZMQ Remote API.
3. Geometry (link lengths, joint limits, wheel radius, track width, sonar poses) is read from the scene at startup, not hardcoded.
4. Runs are autonomous, and every trial (including failures) is written to `logs/*.csv`.

## Repository Structure

```text
pjbl_robot_industri/
|-- mainsoal1.py ... mainsoal4.py   # one self-contained runner per task
|-- scenes/                         # CoppeliaSim .ttt scenes (Soal 1..4)
|-- simulink/                       # build_and_run_soal1..4.m and .slx models
|-- core/                           # shared math, trajectory, Dobot FK/IK, CSV logger
|-- tests/test_all_models.py        # offline unit tests (no simulator needed)
|-- logs/                           # KPI and trace CSVs from real runs
|-- docs/                           # Simulink vs CoppeliaSim plots, confusion matrix
|-- media/                          # frames captured from the demo videos
`-- requirements.txt
```

## What Must Be Prepared Before Running

1. **CoppeliaSim EDU 4.10** installed. The ZMQ Remote API server listens on `localhost:23000` by default.
2. **Python 3.10+** and the dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **MATLAB + Simulink** (R2021a or newer), only for `simulink/build_and_run_soal*.m`.
4. Keep CoppeliaSim open with the matching `.ttt` scene loaded and the simulation **stopped**. The script starts and stops it.
5. Run from the repository root so `logs/` and `scenes/` resolve correctly.
6. The `Video/` folder is not in the repo (files are over GitHub's 100 MB limit). The frames below come from it.

## How to Run

```powershell
# Offline check, no simulator needed
python tests/test_all_models.py
python mainsoal2.py --self-test

# Soal 1
python mainsoal1.py --cycles 30              # baseline
python mainsoal1.py --cycles 30 --optimized  # optimized

# Soal 2 (modes: gtg, apf, apf_bug2, vfh; scenarios S1..S10)
python mainsoal2.py --mode vfh --scenario S9        # full 3-target patrol
python mainsoal2.py --mode vfh --run-all-10         # all 10 scenarios
python mainsoal2.py --compare                       # APF vs VFH on all 10

# Soal 3
python mainsoal3.py --mode stop_pick --belt-speed 0.06 --duration 300
python mainsoal3.py --mode moving    --belt-speed 0.035 --duration 300
python mainsoal3.py --calibrate-cm                  # 50 samples/class + confusion matrix

# Soal 4
python mainsoal4.py --route 2opt
python mainsoal4.py --route nn
python mainsoal4.py --holonomic-test
```

Use `--port 23004` (and start CoppeliaSim with `-GzmqRemoteApi.rpcPort=23004`) if port 23000 is busy.

Simulink comparison: open MATLAB in `simulink/` and run `build_and_run_soal1` ... `build_and_run_soal4`. Each script builds its `.slx`, simulates, and overlays the CSV traces from `logs/`.

---

## Soal 1: Robot Pick and Place (Dobot Magician)

Geometry read from the scene: `L1=0.1050, L2=0.1350, L3=0.1471, L4=0.0597, L5=0.0716 m`.

| KPI | Result |
| :--- | :--- |
| Success (30 cycles, optimized) | 30/30 (100%) |
| Simulator FK error | 0.226 mm mean (limit 1 mm) |
| Placement error | 0.313 mm mean (limit 5 mm) |
| Cycle time | 9.77 s to 5.49 s |

Simulink vs CoppeliaSim joint tracking and RMSE:

![Soal 1 Simulink vs CoppeliaSim](docs/soal1_simulink_vs_coppelia.png)
![Soal 1 RMSE](docs/soal1_rmse.png)

Demo frames:

![Soal 1 demo 1](media/soal1_demo1.jpg)
![Soal 1 demo 2](media/soal1_demo2.jpg)
![Soal 1 demo 3](media/soal1_demo3.jpg)

## Soal 2: Obstacle Avoidance (Pioneer P3DX)

Wheel radius `r = 0.0975 m`, track width `L = 0.3310 m`, 16 sonars (poses read from the scene).
Algorithms: go-to-goal, APF, APF + Bug2, and a 36-sector VFH with U-trap escape. 10 scenarios (`S1`..`S10`), including two U-shaped dead ends (`S7`, `S8`).

Latest live run of `--mode vfh --run-all-10` (CoppeliaSim headless):

| Result | Detail |
| :--- | :--- |
| Passed | 8/10 (`S1`-`S5`, `S7`, `S8`, `S9`) |
| U-trap dead ends | `S7` and `S8` pass |
| Full 3-target patrol (`S9`) | 3/3 targets in 35.3 s, closest sonar reading 0.094 m |
| Not passed | `S6` (timed out at 55 s), `S10` (goal sits 0.45 m from a plant, clearance dips to 0.075 m) |

Pure APF without escape logic is kept as a comparison baseline and gets trapped in the U-trap scenarios.

Simulink unicycle vs CoppeliaSim path:

![Soal 2 Simulink vs CoppeliaSim](docs/soal2_simulink_vs_coppelia.png)

Demo frames:

![Soal 2 demo 1](media/soal2_demo1.jpg)
![Soal 2 demo 2](media/soal2_demo2.jpg)
![Soal 2 demo 3](media/soal2_demo3.jpg)

## Soal 3: Color Sorting Robot (Dobot + Vision + 3 Bowls)

- Color classifier: nearest centroid on RGB samples.
- Confusion matrix from 50 samples per class (RED / GREEN / BLUE): all 150 samples on the diagonal.
- Blocks keep spawning for the whole session. A logged 300 s run in `moving` mode at 0.035 m/s sorted 49/49 blocks with 0 misses (about 9.6 blocks/min).
- Blocks are released from above the bowl, not pushed into it.

![Soal 3 confusion matrix](docs/soal3_confusion_matrix.png)
![Soal 3 throughput](docs/soal3_throughput.png)

Demo frames:

![Soal 3 demo 1](media/soal3_demo1.jpg)
![Soal 3 demo 2](media/soal3_demo2.jpg)
![Soal 3 demo 3](media/soal3_demo3.jpg)

## Soal 4: Trash Collector (KUKA youBot)

- Mecanum drive with rotate-to-face approach, smooth quintic arm motion, and routing with nearest neighbor (`--route nn`) vs 2-Opt (`--route 2opt`).
- 6/6 pieces collected and sorted into two separate bins in the logged 2-Opt and NN runs.

![Soal 4 holonomic Simulink vs CoppeliaSim](docs/soal4_simulink_vs_coppelia.png)

Demo frames:

![Soal 4 demo 1](media/soal4_demo1.jpg)
![Soal 4 demo 2](media/soal4_demo2.jpg)
![Soal 4 demo 3](media/soal4_demo3.jpg)

---

## Submission Checklist

- [x] 4 CoppeliaSim scenes and 4 standalone ZMQ Python controllers
- [x] Simulink models and comparison scripts for all 4 tasks
- [x] CSV logs of real runs in `logs/`
- [x] Final integrated report PDF in `report/`
- [x] Demo video folder on Google Drive: https://drive.google.com/drive/folders/1vLpj4nxU5db4mS-6sUT6tkdNqOdjPzss?usp=sharing
