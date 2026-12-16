"""Write image lists and Ultralytics data files for each fold, the final run and the test set.
Run once after unpacking (and again after adding frames): python sar/make_splits.py [--copies 2]

--copies N writes N "ZED-looking" degraded copies of every phone frame in the training pool
(see degrade.py) to results/degraded/ and adds them to the TRAINING side only. A copy always
follows its source frame, so it can never leak into a validation fold or the locked test.
"""
import argparse
import collections
import shutil
import cv2
import numpy as np
from common import CLASSES, OUT, camera_of, frames, folds, image_path, label_path, read_labels
from degrade import degrade

ap = argparse.ArgumentParser()
ap.add_argument("--copies", type=int, default=2, help="degraded copies per phone training frame (0 = off)")
args = ap.parse_args()

split_dir = OUT / "splits"
split_dir.mkdir(parents=True, exist_ok=True)
deg_dir = OUT / "degraded"


def make_degraded(stems, n):
    """Returns {stem: [paths of its degraded copies]} for the phone frames among stems."""
    if deg_dir.exists():
        shutil.rmtree(deg_dir)
    if n <= 0:
        return {}
    (deg_dir / "images").mkdir(parents=True); (deg_dir / "labels").mkdir(parents=True)
    rng = np.random.default_rng(0)
    copies = {}
    for s in stems:
        if camera_of(s) != "phone":
            continue
        img = cv2.imread(str(image_path(s)))
        for k in range(n):
            p = deg_dir / "images" / f"{s}__zed{k}.jpg"
            cv2.imwrite(str(p), degrade(img, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
            shutil.copy(label_path(s), deg_dir / "labels" / f"{s}__zed{k}.txt")
            copies.setdefault(s, []).append(p)
    print(f"degraded copies: {sum(map(len, copies.values()))} from {len(copies)} phone frames -> {deg_dir}")
    return copies


def write_list(name, stems, extra=None):
    p = split_dir / f"{name}.txt"
    lines = [f"{image_path(s)}\n" for s in stems]
    if extra:
        lines += [f"{q}\n" for s in stems for q in extra.get(s, [])]
    p.write_text("".join(lines))
    return p


def write_yaml(name, train, val):
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    p = split_dir / f"{name}.yaml"
    p.write_text(f"train: {train}\nval: {val}\nnames:\n{names}")
    return p


def summary(stems):
    c = collections.Counter()
    for s in stems:
        b = read_labels(s)
        c["images"] += 1
        c["empty"] += not b
        c[camera_of(s)] += 1
        for cls, *_ in b:
            c[CLASSES[cls]] += 1
    return dict(c)


pool, test, fl = folds()
group_of = {f["file"]: f["group"] for f in frames()}
deg = make_degraded(pool, args.copies)
t = write_list("test", test)
write_yaml("test", t, t)
for k, (tr, va) in enumerate(fl):
    write_yaml(f"fold{k}", write_list(f"fold{k}_train", tr, deg), write_list(f"fold{k}_val", va))
    print(f"fold{k} val groups: {sorted({group_of[s] for s in va})}  {summary(va)}")
a = write_list("all_train", pool, deg)
write_yaml("final", a, t)   # val=test is only used AFTER training (training runs with val=False)
print("train pool:", summary(pool))
print("locked test:", summary(test))
