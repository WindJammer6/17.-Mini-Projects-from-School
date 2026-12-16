# 50.047 Mobile Robotics: Search and Rescue Course Challenge

**Team 2 | Fast & Furious**: Sharon Ashok, Jafira Binte Abdul Nassar, Song Wei Jie Eddy,
Kamarul Ridwan Bin Abdul Rahim, Goh Jet Wei

This submission has two parts:

| Folder | What it is |
|---|---|
| `robot_runtime/` | The ROS 2 workspace packages that ran on the RC car (Jetson, ROS 2 Foxy, ZED2). |
| `vision_training/` | How the object-detection and classification models were built: dataset, labels, splits, training/evaluation code, and results. |

The two parts are kept separate. The robot runs only `robot_runtime/`, and `vision_training/` explains where
the robot's vision models came from.

## How the two parts connect

| Runtime file | Produced by |
|---|---|
| `robot_runtime/sar_perception/models/last.pt` (YOLO11s board detector) | `vision_training/sar_dataset/sar/train_detector.py --fold final`. Byte-identical to the original `results/detector/final/weights/last.pt` (SHA-256 `44F1FEEF67C6E42895C243EECD7290E40371E910B35CA448E25E43834F154EC1`). |
| `robot_runtime/sar_perception/models/svm_final.npz` (4-class RBF SVM) | `vision_training/sar_dataset/sar/classifier.py final` → `results/classifier/svm_final.pkl`, converted to NumPy with `robot_runtime/sar_perception/tools/convert_svm.py --verify` (the Jetson's Python 3.8 cannot load the scikit-learn pickle). |
| `robot_runtime/sar_perception/models/dinov2-small/` | Unmodified `facebook/dinov2-small` from Hugging Face (revision `ed25f3a3`), used as a frozen feature extractor. |
| `robot_runtime/sar_perception/sar_perception/team_pipeline.py` | A packaged copy of the training-side pipeline (`crop_square`, `embed`, `star_colour`, and the `infer_video.py` tracking and voting loop). |
| `robot_runtime/sar_perception/models/svm_final_v1.npz` | The earlier phone-only baseline classifier (linear SVM), kept for comparison. |

## Which algorithms are where

### Perception (`robot_runtime/sar_perception`, trained in `vision_training/sar_dataset/sar`)
- **Board detection:** YOLO11s, single class "target", at 960 px.
- **Tracking across frames:** ByteTrack (Ultralytics), which uses a Kalman filter to predict each box.
- **Classification:** a frozen DINOv2-small embedding of each box crop, fed to an SVM (RBF, C = 10) over 4 classes (`normal_survivor`, `injured`, `threat`, `hostage`).
- **Label stability:** class probabilities are summed per track. A track is reported only after at least 3 classifier votes and a winning vote share of at least 0.5 (`config/perception.yaml`).
- **Exit clue:** a colour rule on the upper-right of Normal Survivor boxes, with white balance on the board's paper and blob detection. Star votes are weighted by box height, and at least 3 are needed before the colour is published.
- **Target position:** the median registered stereo depth in the box centre is turned into a 3D camera point, then transformed to the map frame with TF.

### Navigation and mission (`robot_runtime/sar_nav`)
- **Map:** a 5 cm occupancy grid built from the Polycam 3D scan (`tools/glb_to_map.py` → `maps/map.pgm`).
- **Scan for localisation:** `obstacle_scan` turns the ZED2 depth image into 3D points, keeps the 6–40 cm band above the floor, and projects it into a 2D laser scan. `depthimage_to_laserscan` is an alternative (`scan_source:=row`).
- **Odometry:** ZED2 visual odometry, with physically impossible jumps removed by `odom_filter`.
- **Localisation:** AMCL (particle filter, likelihood-field sensor model) against the grid. The dashboard shows its covariance as σx, σy, σθ and a 2σ ellipse.
- **Checkpoint selection:** greedy maximum floor coverage (`tools/choose_viewpoints.py`) picks 10 viewpoints (default `config/viewpoints_10.yaml`). It was reduced from 33 (`viewpoints.yaml`) and then 18 (`viewpoints_fast.yaml`).
- **Path planning:** A* on the inflated grid (`grid.py`) between viewpoints, with a turn-penalised visiting order.
- **Path following:** pure pursuit (curvature = 2 sin α / L), with K-turns when the heading error is large.
- **Obstacle handling:** obstacle inflation in the planner, a footprint check along the commanded arc, a stop cone from the live scan, and short reverse and escape manoeuvres.
- **Target bookkeeping:** reports within 0.6 m are merged into one board (confidence-weighted position, label = most accumulated confidence).
- **Exit:** the mission heads for the exit before the deadline. If no star was read, it goes to the reachable non-start square with the shortest A* path.
- **Answer file:** `report_writer.py` writes `answer.csv` with the 12 highest-ranked targets (more repeat reports first, then a clearer label share), in the room frame in cm.
- **Simulation:** `fake_car_sim.py` with `launch/sim.launch.py`, a 2D bicycle model with odometry drift, a ray-cast scan and fake perception. It was used to test the mission before running on the car.

### Car interface (`robot_runtime/car_control`)
- **Car interface:** maps `/cmd_vel` to servo and throttle commands for the Arduino.

## Running on the robot
See `robot_runtime/sar_nav/README.md` and `robot_runtime/sar_perception/README.md`. In short, copy the three
packages into `~/ros2_ws/src`, `colcon build`, then:

```bash
ros2 launch car_control car_control.launch.py
ros2 launch sar_nav robot.launch.py start_color:=red
```

## Reproducing the vision training
See `vision_training/sar_dataset/README.md`. From inside `vision_training/sar_dataset/`:

```bash
pip install ultralytics scikit-learn transformers
bash run_all.sh 2>&1 | tee results/run.log
```

A GPU and internet access are needed, because the first run downloads `yolo11s.pt` and `facebook/dinov2-small`.
`vision_training/tools/record_zed_frames.py` is the ROS 2 node used to record ZED2 frames for the dataset.

**Note on split files:** the lists in `results/splits/` were saved with absolute paths from the training
machine (`C:\Users\user\Downloads\...`). Run `sar/make_splits.py` to regenerate them for your own paths. The
grouping (`frames.csv`, `group` column) is unchanged, so the folds come out the same.

## Dataset and evaluation summary

**Dataset:** 340 training and cross-validation frames, made up of:
- 75 phone video frames from the multipurpose hall (80 boxes)
- 4 supplementary photos (7 boxes)
- 261 ZED2 frames from the squash-court arena (450 boxes)

In addition, 150 ZED-style degraded copies of the phone frames are used on the training side only. A
separate locked test set holds 21 phone frames from a different video.

**Splits:** 5-fold GroupKFold by video segment. Each fold trains on 271–273 original frames and validates on
67–69. There is no overlap between test, train or fold groups.

**Baseline (`results_v1_phone/`, phone data only, linear SVM) compared with final (`results/`, phone + ZED, RBF SVM):**

| Metric | Baseline | Final |
|---|---|---|
| End-to-end correct on ZED frames (out-of-fold) | 305/457 | 419/457 |
| End-to-end correct on the locked test | 13/21 | 18/21 |

The full comparison is in `vision_training/sar_dataset/results/comparison_v1_vs_v2.md`.

## Not included (to keep the submission small)
These are in the original `hmk4_robotics_export` archive and can be added back if needed:
- the per-fold detector weights (5 × 2 × 19 MB)
- the baseline model's weights
- the annotated comparison videos
- the raw `incoming/` frame copies and review pages, which duplicate `train/`
- the pretrained `yolo11s.pt`, which downloads automatically
- the unrelated HW4 Part 2 files at the top of that archive

The final detector's weights are not duplicated in `vision_training/`. Use
`robot_runtime/sar_perception/models/last.pt`.

Two more things are left out of this GitHub copy to keep every file under GitHub's size limits:
- **DINOv2-small weights** (`robot_runtime/sar_perception/models/dinov2-small/model.safetensors`, 84 MB). Download
  `model.safetensors` from [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small) at revision
  `ed25f3a31f01632728cabb09d1542f84ab7b0056` (see `SOURCE.json` in that folder) and put it next to `config.json`.
- **The 150 degraded "ZED-looking" copies of the phone frames** (`results/degraded/`). Running `sar/make_splits.py`
  regenerates them.

## Notes on the package READMEs
Where a package README and a config file disagree, **the config file is what ran**:
- `config/perception.yaml` classifies every 2nd frame, not every 3rd.
- `config/perception.yaml` needs 3 star votes, not 2.
- The SVM is RBF, not linear.

The READMEs also mention a few things that are not part of this submission:
- a `sar_gazebo` 3D simulation package
- `maps/map_backup_2026_11_26/`
- `models/last_v1.pt`
