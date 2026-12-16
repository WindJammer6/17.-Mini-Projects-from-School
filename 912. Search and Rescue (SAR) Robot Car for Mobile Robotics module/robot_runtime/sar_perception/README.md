# sar_perception — the team's CV model as a ROS 2 node

**Model v2 installed 2026-12-09** (team export `hmk4_robotics_export (2)(1).zip`, trained Dec 2-3 on phone + 265 ZED
arena frames): `models/last.pt` = `results/detector/final/weights/last.pt`, `models/svm_final.npz` = converted
`results/classifier/svm_final.pkl` (now an **RBF** SVM; `svm_numpy.py` handles linear and rbf, checked against
scikit-learn to 5e-14), star rule = the team's new `star.py` (white balance + blobs) with height-weighted voting
from the new `infer_video.py`. Checked on the Jetson against the team's results: GT-box confusion matrix identical,
locked-test end-to-end rows identical (25/25, 18/21 boards right), star rule identical on 126 boxes, test video
13-14-38 gives the same classes; 4.7 frames/s. The v1 files are kept as `models/last_v1.pt`, `models/svm_final_v1.npz`.
Each reported track also saves a picture (`snapshot_dir`), used in sar_nav's end-of-run report
(`~/sar_reports/run_<time>/report.{csv,txt,pdf}`).

The team's pipeline (`hmk4_robotics/sar_dataset/sar`) running live on the ZED2 stream and feeding
`sar_nav`'s mission:

```
ZED rgb (1280x720) -> YOLO11s "target" detector + ByteTrack            (results/detector/final/weights/last.pt)
                   -> every 3rd frame per track: crop (+10 %, letterbox 224) -> DINOv2-small CLS+mean patch
                      -> linear SVM probabilities, summed per track (vote)      (results/classifier/svm_final.pkl)
                   -> normal_survivor tracks: star colour rule (upper-right of the box) -> exit colour
ZED depth + TF     -> where the board is on the map
```

`sar_perception/team_pipeline.py` copies the team's code line for line (`crop_square`, `embed`,
`star_colour`, the `infer_video.py` loop). The one substitution: the SVM runs from `models/svm_final.npz`
in plain numpy, because the team's pickle needs scikit-learn 1.9.1 + numpy 2, which the Jetson's
Python 3.8 can't install. Its output is the same as scikit-learn's to 1e-15.

## Verified against the team's code and results
| Check | Result |
|---|---|
| crops, DINOv2 embeddings, SVM on the locked test's ground-truth boxes | identical (embedding difference 0.0); confusion matrix = `final_test_metrics.json` |
| detector → crop → SVM on the locked test, row by row | identical to `e2e_test.json` (36/36) with Ultralytics **8.4.218** (8.4.153 adds 3 extra boxes) |
| tracking + voting on both test videos | every track seen ≥ 20 frames reproduced with the same class and star; same classes and star colours found (short tracks differ: GPU vs CPU numerics) |
| DINOv2 with transformers 5.24 / 5.20.2 / **4.46.3** | same embeddings (≤ 6e-7) and same SVM decision on all 108 ground-truth crops |
| real model in Gazebo on the simulated ZED (1280x720) | both survivor prints found (0.88–0.91), labelled right (0.93–0.95), star read as yellow / none, map position within 3 cm; hostage print labelled hostage (0.93) |

How much image the model needs (team's locked test, scene shrunk to imitate distance): boards ~100 px tall
→ 18/21 found, 12/21 right class; ~65 px → 12 found, 7 right; at the car's old 320x180 setting (~25 px)
→ 14 found, 5 right. So keep the ZED at full resolution, and the closer the viewpoints the better.

## Topics
In: `/zed/zed_node/rgb/image_rect_color`, `/zed/zed_node/depth/depth_registered`, `/zed/zed_node/rgb/camera_info`, TF `map -> camera`.

Out (`std_msgs/String`):
- `/perception/target` — JSON `{"label": "SAFE|INJURED|THREAT|HOSTAGE", "class", "confidence" (vote share),
  "x", "y" (map), "range_m", "bearing_rad", "track_id", "votes"}`, re-sent once a second per track
- `/perception/exit_color` — `red|green|blue|yellow`: the star on a Normal Survivor print, as in the arena
- `/perception/tracks` — every track in the current frame (debugging)
- `/perception/debug_image` — annotated image, like the team's videos (`debug_image:=true`)

A track is only reported once it has **≥ 3 classifier votes** (seen ≥ 7 frames) with a **vote share ≥ 0.5**;
an exit colour needs **≥ 2 star votes**. The team's locked-test run shows background boxes classified as
survivors, mostly in short tracks, so this gating keeps them from reaching the mission. Change it in
`config/perception.yaml`, not in the code.

## Install on the Jetson (Foxy, Python 3.8)
The order matters: install NVIDIA's PyTorch first, then everything else **without** letting pip replace it
with a CPU build from PyPI.

1. **PyTorch with CUDA.** Use NVIDIA's wheel for your JetPack (`cat /etc/nv_tegra_release`; Foxy means
   Ubuntu 20.04, i.e. JetPack 5). See NVIDIA's "Installing PyTorch for Jetson Platform" page, and the matching
   torchvision. Check that this prints `True`:
   ```bash
   python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```
2. **Ultralytics, the team's version**, without its torch dependency:
   ```bash
   pip3 install --user --no-deps "ultralytics==8.4.218"
   pip3 install --user "numpy>=1.23,<1.25" matplotlib opencv-python pillow requests psutil "polars>=0.20" \
                       nvidia-ml-py "ultralytics-thop>=2.2.4" "lap==0.5.14"
   ```
3. **transformers 4.46.3** (the newest for Python 3.8; verified to give the same embeddings):
   ```bash
   pip3 install --user "transformers==4.46.3" "tokenizers==0.20.3" "huggingface-hub==0.26.5" safetensors
   ```
4. **Build:**
   ```bash
   cp -r sar_perception ~/ros2_ws/src/ && cd ~/ros2_ws && colcon build --packages-select sar_perception
   ```
   Aim for ≥ 4 frames/s. If it's slow,
   make sure CUDA is used, then try a TensorRT engine (built **on** the Jetson) and point
   `detector_weights` at it:
   ```bash
   yolo export model=models/last.pt format=engine half=True imgsz=960
   ```
   FP16 changes the boxes slightly, so compare its detections against `last.pt` before using it.

Nothing needs the internet at run time: the DINOv2 weights are in `models/dinov2-small`, the unmodified
Hugging Face files, revision `ed25f3a3`.

## Run
`ros2 launch sar_nav robot.launch.py` starts it with everything else (`perception:=false` to leave it out).
On its own: `ros2 launch sar_perception perception.launch.py debug_image:=true`.

The ZED must publish full-resolution images. `sar_nav/config/zed_override.yaml` sets
`pub_resolution: NATIVE`. The car's own `common.yaml` already publishes full HD720, and the override keeps it that way.

## Updating the model
Frames from the car can be saved with
`ros2 run sar_perception save_frames --ros-args -p topic:=/zed/zed_node/rgb/image_rect_color -p period_s:=0.1 -p out_dir:=$HOME/zed_frames`.
After retraining with the team's `run_all.sh`, convert the new SVM with `tools/convert_svm.py svm_final.pkl models/svm_final.npz --verify` and
replace `models/last.pt`.

## Known limits (from the team's own results)
- Classifier on correct boxes: 71% accuracy on the locked test. Normal survivor and injured are reliable;
  **threat vs hostage are often confused** (threat recall 0.62, hostage 0.50).
- Detector recall 0.76 on the locked test: boards can be missed in some frames. Tracking and voting help.
- The star rule is the team's: share of saturated pixels in the upper-right 45% x 45% of the box.

## Files
| | |
|---|---|
| `sar_perception/team_pipeline.py` | the team's pipeline, packaged (no ROS) |
| `sar_perception/perception_node.py` | ROS 2 node: gating, depth + TF position, publishing |
| `sar_perception/svm_numpy.py` | scikit-learn `SVC(kernel='linear', probability=True)` inference in numpy |
| `models/` | `last.pt` (detector), `svm_final.npz` (converted SVM), `dinov2-small/` |
| `tools/convert_svm.py` | `.pkl` -> `.npz`, with `--verify` against scikit-learn |
