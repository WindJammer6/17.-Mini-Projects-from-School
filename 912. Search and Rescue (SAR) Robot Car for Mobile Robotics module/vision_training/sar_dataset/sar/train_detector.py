"""Stage 1: single-class YOLO11 detector ("a target cutout is here").

  python sar/train_detector.py --fold 0        # one CV fold (train on 4 folds, validate on 1)
  python sar/train_detector.py --fold all      # all 5 folds, then prints mean and spread
  python sar/train_detector.py --fold final    # train on the whole pool, then score once on the locked test

single_cls=True merges the 4 classes into one, so the same label files serve both stages.
"""
import argparse
import csv
import json
import statistics
from ultralytics import YOLO
from common import N_FOLDS, OUT

p = argparse.ArgumentParser()
p.add_argument("--fold", default="all")
p.add_argument("--model", default="yolo11s.pt")
p.add_argument("--imgsz", type=int, default=960)
p.add_argument("--epochs", type=int, default=150)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--device", default="0")
p.add_argument("--final-epochs", type=int, default=0,
               help="epochs for --fold final; 0 = median best epoch from the CV runs")
a = p.parse_args()
S = OUT / "splits"
DET = OUT / "detector"
# Geometric: boards lean on cones/boxes and the car camera sits low -> small rotation + perspective;
# scale 0.8 gives zoom-out down to 0.2x, i.e. small far-away boards.
# Photometric: hue is kept tiny because hue is what separates the star colours.
# Blur / noise / JPEG / low resolution come from the offline degraded copies (make_splits.py --copies).
AUG = dict(fliplr=0.5, mosaic=1.0, close_mosaic=10, scale=0.8, translate=0.1,
           degrees=5.0, shear=2.0, perspective=0.0005,
           hsv_h=0.005, hsv_s=0.5, hsv_v=0.45, cache="ram")


def metrics_of(m):
    return {"precision": float(m.box.mp), "recall": float(m.box.mr),
            "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}


def best_epoch(run_dir):
    """Epoch (1-based) whose weights best.pt holds. best.pt itself is saved with epoch -1 once training ends,
    so this reads results.csv: Ultralytics keeps the last epoch with the highest fitness
    (fitness = mAP50-95 in Ultralytics 8.4; the column is used when present)."""
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(run_dir / "results.csv"))]
    fit = lambda r: float(r.get("fitness") or r["metrics/mAP50-95(B)"])
    top = max(map(fit, rows))
    return int(float([r for r in rows if fit(r) == top][-1]["epoch"]))


def run_fold(k):
    model = YOLO(a.model)
    model.train(data=str(S / f"fold{k}.yaml"), single_cls=True, imgsz=a.imgsz, epochs=a.epochs,
                batch=a.batch, device=a.device, workers=0, patience=150, warmup_epochs=2, project=str(DET), name=f"fold{k}",
                exist_ok=True, plots=True, seed=k, **AUG)
    best = YOLO(str(DET / f"fold{k}" / "weights" / "best.pt"))
    m = best.val(data=str(S / f"fold{k}.yaml"), single_cls=True, imgsz=a.imgsz, device=a.device, workers=0,
                 project=str(DET), name=f"fold{k}_val", exist_ok=True, plots=False)
    r = metrics_of(m)
    r["best_epoch"] = best_epoch(DET / f"fold{k}")
    (DET / f"fold{k}_metrics.json").write_text(json.dumps(r, indent=1))
    print(f"fold{k}:", r)
    return r


if a.fold == "final":
    ep = a.final_epochs
    if not ep:
        eps = [best_epoch(DET / f"fold{k}") for k in range(N_FOLDS)]   # from the CV runs' results.csv
        ep = max(20, int(statistics.median(eps)))
        print(f"best epoch per fold {eps} -> final run {ep} epochs")
    model = YOLO(a.model)
    model.train(data=str(S / "final.yaml"), single_cls=True, imgsz=a.imgsz, epochs=ep, batch=a.batch,
                device=a.device, workers=0, val=False, project=str(DET), name="final", exist_ok=True, seed=0, **AUG)
    w = DET / "final" / "weights" / "last.pt"
    m = YOLO(str(w)).val(data=str(S / "test.yaml"), single_cls=True, imgsz=a.imgsz, device=a.device, workers=0,
                         project=str(DET), name="final_test", exist_ok=True)
    r = metrics_of(m) | {"epochs": ep, "weights": str(w)}
    (DET / "final_test_metrics.json").write_text(json.dumps(r, indent=1))
    print("LOCKED TEST (detector):", r)
else:
    ks = range(N_FOLDS) if a.fold == "all" else [int(a.fold)]
    res = [run_fold(k) for k in ks]
    if len(res) > 1:
        for key in ("precision", "recall", "mAP50", "mAP50_95"):
            v = [r[key] for r in res]
            print(f"CV {key}: mean {statistics.mean(v):.3f}  sd {statistics.stdev(v):.3f}  "
                  f"min {min(v):.3f}  max {max(v):.3f}")
