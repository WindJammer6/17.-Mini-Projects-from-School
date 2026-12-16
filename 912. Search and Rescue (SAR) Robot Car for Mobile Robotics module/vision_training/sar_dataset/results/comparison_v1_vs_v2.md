# Old model (v1, phone only) vs new model (v2, phone + ZED arena_A1)

v1 files: `results_v1_phone/` (trained on Linux, 79 phone frames). v2 files: `results/` (trained 2026-12-02/03 on the laptop,
340 frames: 75 phone + 265 ZED, plus 150 degraded phone copies). Same recipe: YOLO11s single-class 960 px, 150 epochs;
DINOv2-small + SVM (CV chose rbf C=10 for v2, linear C=1 for v1).

Laptop differences: scikit-learn, Pillow and tokenizers are blocked by Windows Application Control, so the SVM is a NumPy
re-implementation of libsvm (`sklearn` shim; same predictions as the real sklearn SVC on a check refit), DINOv2 runs in plain
PyTorch, and video tracking uses a greedy IoU tracker instead of ByteTrack. Both models were scored with the same local code.

## Locked test (21 phone frames, 21 boards; never trained on)
| | v1 | v2 |
|---|---|---|
| Detector mAP50 / mAP50-95 | 0.885 / 0.616 | 0.942 / 0.867 |
| Boards found (IoU >= 0.5) | 19/21 | 21/21 |
| False boxes | 15 | 4 |
| Class right on true boxes (classifier alone) | 15/21 | 18/21 |
| End to end correct | 13/21 | 18/21 |
v2 misses only 3 hostage boards (called threat). 21 boards is a small test: one board = 5 %.

## ZED frames (arena_A1, 265 frames, 457 boards)
v1 never saw ZED footage; v2 is scored out-of-fold (each frame by the fold model that did not train on its 20 s block).
| | v1 | v2 (out-of-fold) |
|---|---|---|
| Boards found | 85.8 % | 97.6 % |
| Detection precision | 95.8 % (17 false boxes) | 92.5 % (36 false boxes) |
| Class right on found boards | 77.8 % | 93.9 % |
| End to end correct | 305/457 | 419/457 |
| End to end macro-F1 | 0.641 | 0.887 |
Caveat: the v2 folds come from the same arena session, so this is optimistic for a new layout; the planned separate ZED
test recording will give the real number.

Detector 5-fold CV (v2): mAP50 0.985 +- 0.009, mAP50-95 0.804 +- 0.033 (v1 CV: mAP50 0.90, mAP50-95 0.67, phone folds only).
Classifier 5-fold CV on true boxes (v2): accuracy 0.929, macro-F1 0.917.

## Test videos (phone, unlabelled; checked by eye)
`results/videos/<video>_{old,new}.mp4`, `_sheet.jpg`, `_tracks.json`.
- video_2026-11-24_16-03-26: v2 fixes 4 robber-with-captive tracks v1 called injured (t 0.5-3.5, 4.0-5.4, 26.7-27.3 s) and a
  gunman board v1 called normal_survivor (16.0-17.5 s), and calls the sweating tied cartoon hostage (v1: injured).
  Fewer broken tracks: 68 vs 104. Still a few false boxes on cardboard (e.g. t 9.0 s, 11.5 s).
- video_2026-11-24_13-14-38: same boards found, 9 tracks vs 23 (fewer flickering detections).
- Star colours come from the unchanged star rule; it sometimes gives a star to a board without one.

## Fixed after this run
`train_detector.py` used to read the best epoch from `best.pt`, which Ultralytics saves with epoch -1, so `--fold final`
always fell back to 150 epochs. It now reads it from each fold's `results.csv` (checked against the metrics stored in
every `best.pt`). Both v1 and v2 final detectors were trained for 150 epochs; with the fix they would have used the
median best epoch, 137 (v1) and 128 (v2). `results/detector/fold*_metrics.json` now hold the real best epochs.
