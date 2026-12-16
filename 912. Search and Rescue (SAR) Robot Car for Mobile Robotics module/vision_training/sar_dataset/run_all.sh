#!/usr/bin/env bash
# Full baseline: splits -> detector CV -> classifier CV -> final models -> locked test -> annotated test videos.
# Run from inside sar_dataset/:   bash run_all.sh  2>&1 | tee results/run.log
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p results
$PY sar/make_splits.py
$PY sar/star.py
$PY sar/train_detector.py --fold all          # 5 grouped folds -> mean and spread
$PY sar/classifier.py cv                       # DINOv2 + SVM, same folds
$PY sar/train_detector.py --fold final         # whole pool, then ONE score on the locked test
$PY sar/classifier.py final
$PY sar/classifier.py e2e
$PY sar/infer_video.py test_videos/*.mp4
echo "DONE"
