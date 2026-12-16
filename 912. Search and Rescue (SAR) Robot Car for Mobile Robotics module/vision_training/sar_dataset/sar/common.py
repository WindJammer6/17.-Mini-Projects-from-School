"""Shared paths, class names and the grouped split used by every script.

Split rules
- Group = one video time-segment or one photo set (column `group` in frames.json).
- Every frame with split "test" in frames.json is the locked test set: never used for
  training, model selection or tuning. Today that is group C_test (the whole new_C video);
  a ZED test recording joins it via `import_frames.py ... --split test`.
- The other groups are divided into 5 folds with GroupKFold, so frames from one
  segment are never in both train and validation.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the sar_dataset folder
DATA = ROOT
OUT = ROOT / "results"


def _split_of():
    return {f["file"]: f["split"] for f in json.load(open(ROOT / "frames.json"))}


_SPLIT = _split_of()
_FRAME = {f["file"]: f for f in json.load(open(ROOT / "frames.json"))}


def image_path(stem):
    return DATA / _SPLIT[stem] / "images" / f"{stem}.jpg"


def label_path(stem):
    return DATA / _SPLIT[stem] / "labels" / f"{stem}.txt"
CLASSES = ["normal_survivor", "injured", "threat", "hostage"]
TEST_GROUP = "C_test"
N_FOLDS = 5


def frames():
    """All images with their group, as a list of dicts (file, group, video, time)."""
    return json.load(open(ROOT / "frames.json"))


def camera_of(stem):
    """'zed' or 'phone'. Uses the optional `camera` field in frames.json; without it,
    portrait frames are taken as phone video (the ZED only gives landscape frames).
    Add "camera": "zed" to every new ZED frame you put in frames.json."""
    f = _FRAME[stem]
    if "camera" in f:
        return f["camera"]
    import cv2
    h, w = cv2.imread(str(image_path(stem))).shape[:2]
    return "phone" if h > w else "zed"


def read_labels(stem):
    """YOLO boxes of one image: list of (class_id, cx, cy, w, h), all relative."""
    out = []
    for line in open(label_path(stem)):
        if line.strip():
            c, *b = line.split()
            out.append((int(c), *map(float, b)))
    return out


def folds():
    """Return (pool, test, fold_list) where fold_list[k] = (train_stems, val_stems)."""
    from sklearn.model_selection import GroupKFold
    fr = frames()
    test = [f["file"] for f in fr if f["split"] == "test"]
    pool = [f for f in fr if f["split"] != "test"]
    stems = [f["file"] for f in pool]
    groups = [f["group"] for f in pool]
    fl = []
    for tr, va in GroupKFold(n_splits=N_FOLDS).split(stems, groups=groups):
        fl.append(([stems[i] for i in tr], [stems[i] for i in va]))
    return stems, test, fl
