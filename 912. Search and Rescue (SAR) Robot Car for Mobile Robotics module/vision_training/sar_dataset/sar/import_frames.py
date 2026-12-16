"""Add labelled frames from a new recording (e.g. ZED) to the dataset.

    python sar/import_frames.py incoming/arena_A1/import_arena_A1.json --prefix Z_A1 --block 20

The input JSON is a list of frames:
    {"file": stem, "image": path to the jpg, "video": "arena_A1.mp4", "frame": 655, "time": 21.8,
     "camera": "zed", "boxes": [{"cls": "threat", "box": [x, y, w, h]}, ...]}      # box in pixels
`cls` is one of hostage / injured / threat / normal_no_star / normal_<red|yellow|green|blue>_star /
normal_star_unknown (or normal_survivor). An empty `boxes` list = a checked frame with no target.

What it does (running it again replaces the frames it added before, nothing is duplicated):
- copies each image to <split>/images and writes its YOLO label to <split>/labels (4 classes),
- adds the frames to frames.json with "camera" and a time-block group, e.g. Z_A1_020-040s,
  so near-identical neighbouring frames always land in the same CV fold,
- writes the star colour of every survivor box to star_labels.csv ("?" when it can't be read),
- rebuilds frames.csv from frames.json.
The first run backs up frames.json, frames.csv and star_labels.csv to incoming/_backup/.
"""
import argparse, csv, json, shutil
from pathlib import Path
import cv2
from common import CLASSES, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("frames_json")
ap.add_argument("--prefix", required=True, help="group prefix, one per recording, e.g. Z_A1")
ap.add_argument("--block", type=float, default=20, help="seconds of video per group")
ap.add_argument("--split", default="train", help="dataset folder to put them in (train = CV pool)")
args = ap.parse_args()

STARS = {"red", "yellow", "green", "blue"}
def to_class(name):
    """-> (class index, star) ; star is None for non-survivors."""
    if name in ("hostage", "injured", "threat"):
        return CLASSES.index(name), None
    if name.startswith("normal"):
        s = name.replace("normal_", "").replace("_star", "")
        star = "none" if s == "no" else s if s in STARS else "?"
        return CLASSES.index("normal_survivor"), star
    raise ValueError(f"unknown class {name!r}")

src = ROOT / args.frames_json if not Path(args.frames_json).is_absolute() else Path(args.frames_json)
new = json.load(open(src))
stems = {f["file"] for f in new}

bk = ROOT / "incoming" / "_backup"
if not bk.exists():
    bk.mkdir(parents=True)
    for n in ("frames.json", "frames.csv", "star_labels.csv"):
        if (ROOT / n).exists(): shutil.copy(ROOT / n, bk / n)
    print("backup ->", bk)

img_dir, lab_dir = ROOT / args.split / "images", ROOT / args.split / "labels"
frames = [f for f in json.load(open(ROOT / "frames.json")) if f["file"] not in stems]
star_rows = [r for r in csv.DictReader(open(ROOT / "star_labels.csv"))] if (ROOT / "star_labels.csv").exists() else []
star_rows = [r for r in star_rows if r["file"] not in stems]

n_box = 0
for f in new:
    img = cv2.imread(str(f["image"]))
    if img is None:
        raise FileNotFoundError(f["image"])
    H, W = img.shape[:2]
    shutil.copy(f["image"], img_dir / f"{f['file']}.jpg")
    lines = []
    for b in f["boxes"]:
        c, star = to_class(b["cls"])
        x, y, w, h = b["box"]
        x, y = max(0.0, x), max(0.0, y); w, h = min(w, W - x), min(h, H - y)
        cx, cy, rw, rh = (x + w / 2) / W, (y + h / 2) / H, w / W, h / H
        lines.append(f"{c} {cx:.6f} {cy:.6f} {rw:.6f} {rh:.6f}\n")
        if star is not None:
            star_rows.append({"file": f["file"], "cx": f"{cx:.6f}", "cy": f"{cy:.6f}", "star": star,
                              "note": f"{args.prefix} import" + ("" if star != "?" else ": star not readable")})
    (lab_dir / f"{f['file']}.txt").write_text("".join(lines))
    n_box += len(lines)
    t0 = int(f["time"] // args.block * args.block)
    frames.append({"file": f["file"], "video": f["video"], "frame": f.get("frame"), "time": f["time"], "score": None,
                   "orig_split": None, "n": len(lines), "group": f"{args.prefix}_{t0:03d}-{t0 + int(args.block):03d}s",
                   "split": args.split, "camera": f.get("camera", "zed"), "labelled_by": f.get("labelled_by", "")})

json.dump(frames, open(ROOT / "frames.json", "w"), indent=1)
with open(ROOT / "star_labels.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ["file", "cx", "cy", "star", "note"]); w.writeheader(); w.writerows(star_rows)
with open(ROOT / "frames.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file", "split", "group", "source", "time_s", "n_boxes"])
    for f in frames: w.writerow([f["file"], f["split"], f["group"], f["video"], f["time"], f["n"]])

groups = sorted({f["group"] for f in frames if f["file"] in stems})
print(f"imported {len(new)} frames ({sum(1 for f in new if not f['boxes'])} empty), {n_box} boxes, into {args.split}/")
print(f"groups ({len(groups)}): {groups}")
print(f"frames.json now has {len(frames)} frames")
