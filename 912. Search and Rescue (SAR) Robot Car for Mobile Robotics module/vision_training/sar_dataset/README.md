# Search-and-rescue target dataset and baseline pipeline

## Folders
| Folder | What it holds |
|---|---|
| `train/images`, `train/labels` | 340 frames used for training and 5-fold cross-validation: 79 original frames (64 with boxes, 15 empty) + 261 ZED frames of `arena_A1.mp4` (241 with boxes, 20 empty) |
| `test/images`, `test/labels` | 21 frames of the `new_C` video: the **locked test set**. Never train or tune on it. |
| `test_videos/` | 2 unlabelled videos, used only to look at the final model's output |
| `sar/` | Pipeline scripts |
| `frames.csv` / `frames.json` | For every image: split, group (video time segment), source video, time |

Labels are YOLO format: `class cx cy w h`, relative to the image size.
Classes: 0 `normal_survivor`, 1 `injured`, 2 `threat` (gunman + captive, one box), 3 `hostage` (tied up).
Boxes cover the whole printed board.

## How the data was made
- Frames are taken from the original videos at full size (720x1280 portrait; corridor and car photos 1280x720),
  with the boxes from the Roboflow export scaled back. The Roboflow export had stretched them to 512x512.
- 10 frames had been labelled twice under two clip names (identical pixels). One copy of each was removed;
  2 of the pairs disagreed (`threat` vs `hostage` for the robber-with-captive board) and the `threat` copy was kept.
- `photo_2026-11-23_02-40-43` (car-camera photo) was labelled by Claude as `threat`.
- `arena_A1_*` (ZED, squash-court arena, Dec 2026): 241 frames chosen and labelled in Roboflow (one box each), then
  every other board was boxed: detector pre-labels checked by hand in two rounds, then a frame-by-frame check
  (450 boxes in total). 4 frames with an unreadable board were left out. `arena_A1_null_f*` are 20 frames checked
  by eye to contain no target. Roboflow's random train/valid/test split was dropped: neighbouring frames 0.1 s apart
  sat in different splits. Working files and the review pages are in `incoming/arena_A1/`.

## Splits
Frames from one video segment are close copies, so splits are made by **group** (`group` column), never by frame.
Every frame with split `test` is the locked test set; today that is `C_test` (the whole `new_C` video, phone).
All ZED footage so far (`arena_A1`) is training only. The next ZED recording is planned as a ZED test set: import it
with `--split test` and it joins the locked test automatically.
The other 22 groups form 5 folds (GroupKFold): 12 phone groups plus 10 groups of 20 s each from `arena_A1`
(`Z_A1_000-020s` ... `Z_A1_180-200s`).

## Pipeline
0. `make_splits.py --copies 2`: grouped folds, plus ZED-looking degraded copies of phone frames
   (`degrade.py`: lower resolution, blur, motion blur, flatter colour, colour cast, noise, JPEG) on the training side only.
1. `train_detector.py`: YOLO11s, one class ("target"), 960 px. Adds small rotation/shear/perspective and stronger zoom-out.
2. `classifier.py`: frozen DINOv2-small embedding of each box crop + SVM, 4 classes. Training crops get
   mirror + 4 jittered, degraded copies each.
3. `star.py`: colour rule on the upper-right of `normal_survivor` boxes -> red / yellow / green / blue / none.
   White-balances on the board's own paper, uses blobs, and rejects cones and the shirt. Scored against
   `star_labels.csv` (hand labels; add your ZED boxes there). `star.py fit` trains an optional learned variant.
4. `infer_video.py`: detector + ByteTrack; each track's class and star are voted over frames. Star votes are
   weighted by box size; "none" only counts when the board is close.

New ZED frames: `python sar/import_frames.py <frames.json list> --prefix Z_<name> --block 20` copies the images,
writes the labels, adds the frames to `frames.json` (`"camera": "zed"`, one group per 20 s of video) and the star
colours to `star_labels.csv`. Its docstring describes the input format; `incoming/arena_A1/import_arena_A1.json` is an example.
Without the `camera` field, portrait frames count as phone and landscape frames as ZED.

Run everything: `bash run_all.sh 2>&1 | tee results/run.log` (needs `ultralytics scikit-learn transformers`, a GPU and internet
for the first download of `yolo11s.pt` and `facebook/dinov2-small`).
