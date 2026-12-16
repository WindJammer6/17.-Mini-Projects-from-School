"""Stage 2: frozen DINOv2 embeddings + SVM for the 4 target classes.

  python sar/classifier.py cv        # grouped 5-fold CV on ground-truth crops (same folds as the detector)
  python sar/classifier.py final     # fit on the whole pool, score once on locked-test ground-truth crops
  python sar/classifier.py e2e       # full pipeline on the locked test: detector boxes -> crop -> SVM

Crops are padded 10 %, letterboxed to a square (so tall boards are not cut) and resized to 224.
Training crops are augmented: mirror + N_AUG jittered, ZED-style degraded copies per box.
The embedding is the CLS token concatenated with the mean patch token, L2-normalised.
"""
import json
import pickle
import statistics
import sys
import numpy as np
import cv2
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from common import CLASSES, OUT, folds, image_path, read_labels
from degrade import degrade

MODEL_ID = "facebook/dinov2-small"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CLS_DIR = OUT / "classifier"
CLS_DIR.mkdir(parents=True, exist_ok=True)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_model = None


def crop_square(img, cx, cy, w, h, pad=0.10, size=224):
    """Cut a padded box (relative coords) and letterbox it to size x size."""
    H, W = img.shape[:2]
    bw, bh = w * W * (1 + 2 * pad), h * H * (1 + 2 * pad)
    x1, y1 = int(max(0, cx * W - bw / 2)), int(max(0, cy * H - bh / 2))
    x2, y2 = int(min(W, cx * W + bw / 2)), int(min(H, cy * H + bh / 2))
    c = img[y1:y2, x1:x2]
    s = size / max(c.shape[:2])
    c = cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 128, np.uint8)
    oy, ox = (size - c.shape[0]) // 2, (size - c.shape[1]) // 2
    out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
    return out


@torch.no_grad()
def embed(crops):
    """crops: list of BGR 224x224 images -> (N, 768) L2-normalised features."""
    global _model
    if _model is None:
        from transformers import AutoModel
        _model = AutoModel.from_pretrained(MODEL_ID).to(DEV).eval()
    feats = []
    for i in range(0, len(crops), 64):
        x = np.stack([c[..., ::-1].astype(np.float32) / 255 for c in crops[i:i + 64]])
        x = torch.from_numpy(((x - MEAN) / STD).transpose(0, 3, 1, 2)).to(DEV)
        t = _model(pixel_values=x).last_hidden_state
        feats.append(torch.cat([t[:, 0], t[:, 1:].mean(1)], 1).cpu().numpy())
    return normalize(np.concatenate(feats))


def gt_crops(stems):
    """Ground-truth crops of the given images: (crops, labels, owning stem)."""
    crops, y, owner = [], [], []
    for s in stems:
        img = cv2.imread(str(image_path(s)))
        for c, cx, cy, w, h in read_labels(s):
            crops.append(crop_square(img, cx, cy, w, h)); y.append(c); owner.append(s)
    return crops, np.array(y), owner


N_AUG = 4   # extra augmented crops per training box


def aug_crops(stems, n, seed=0):
    """n augmented crops per ground-truth box, for the TRAINING side only:
    - box jitter (the classifier trains on hand boxes but runs on detector boxes),
    - random mirror,
    - ZED-style degradation of the 224 crop, down to ~40 px of real resolution (= far away)."""
    rng = np.random.default_rng(seed)
    crops, y = [], []
    for s in stems:
        img = cv2.imread(str(image_path(s)))
        for c, cx, cy, w, h in read_labels(s):
            for _ in range(n):
                jb = (cx + rng.normal(0, 0.05) * w, cy + rng.normal(0, 0.05) * h,
                      w * rng.uniform(0.9, 1.15), h * rng.uniform(0.9, 1.15))
                cr = crop_square(img, *jb)
                if rng.random() < 0.5:
                    cr = cr[:, ::-1].copy()
                crops.append(degrade(cr, rng, scale=(0.18, 1.0))); y.append(c)
    return crops, np.array(y, int)


def features(stems, train=False):
    crops, y, owner = gt_crops(stems)
    X = embed(crops)
    if train:                      # augmentation is applied to the training side only
        X = np.vstack([X, embed([c[:, ::-1].copy() for c in crops])]); y = np.concatenate([y, y])
        if N_AUG and len(crops):
            ac, ay = aug_crops(stems, N_AUG)
            X = np.vstack([X, embed(ac)]); y = np.concatenate([y, ay])
    return X, y, owner


CANDIDATES = {"linear_C1": dict(kernel="linear", C=1.0), "linear_C10": dict(kernel="linear", C=10.0),
              "rbf_C10": dict(kernel="rbf", C=10.0, gamma="scale")}


def make_svm(params):
    return SVC(class_weight="balanced", probability=True, random_state=0, **params)


def report(y, p, title):
    cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
    r = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=range(len(CLASSES))),
         "per_class_recall": {CLASSES[i]: (cm[i, i] / cm[i].sum() if cm[i].sum() else None) for i in range(len(CLASSES))},
         "confusion(rows=true,cols=pred)": cm.tolist(), "n": int(len(y))}
    print(f"\n{title}: acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}  n={r['n']}")
    print("  confusion (rows true, cols pred):", CLASSES)
    for i, row in enumerate(cm):
        print(f"  {CLASSES[i]:>16} {row}")
    return r


def cv():
    pool, _, fl = folds()
    cache = {}
    out = {}
    for name, params in CANDIDATES.items():
        ys, ps, fold_f1 = [], [], []
        for k, (tr, va) in enumerate(fl):
            if k not in cache:
                cache[k] = (features(tr, train=True), features(va))
            (Xtr, ytr, _), (Xva, yva, _) = cache[k]
            if len(yva) == 0:
                continue
            p = make_svm(params).fit(Xtr, ytr).predict(Xva)
            ys += list(yva); ps += list(p)
            fold_f1.append(f1_score(yva, p, average="macro", labels=sorted(set(yva))))
        out[name] = report(np.array(ys), np.array(ps), f"CV {name} (pooled over folds)")
        out[name]["fold_macro_f1"] = fold_f1
        print(f"  per-fold macro-F1 mean {statistics.mean(fold_f1):.3f} sd {statistics.stdev(fold_f1):.3f}")
    best = max(out, key=lambda n: out[n]["macro_f1"])
    out["chosen"] = best
    print("\nchosen by CV:", best)
    (CLS_DIR / "cv_metrics.json").write_text(json.dumps(out, indent=1, default=float))


def final():
    pool, test, _ = folds()
    chosen = json.load(open(CLS_DIR / "cv_metrics.json"))["chosen"]
    X, y, _ = features(pool, train=True)
    svm = make_svm(CANDIDATES[chosen]).fit(X, y)
    pickle.dump({"svm": svm, "model_id": MODEL_ID, "classes": CLASSES}, open(CLS_DIR / "svm_final.pkl", "wb"))
    Xt, yt, _ = features(test)
    r = report(yt, svm.predict(Xt), f"LOCKED TEST, ground-truth boxes ({chosen})")
    (CLS_DIR / "final_test_metrics.json").write_text(json.dumps(r, indent=1, default=float))


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def e2e(conf=0.25, iou_thr=0.5):
    """Detector + classifier on the locked test. A hit needs IoU>=0.5 AND the right class."""
    from ultralytics import YOLO
    _, test, _ = folds()
    det = YOLO(json.load(open(OUT / "detector" / "final_test_metrics.json"))["weights"])
    svm = pickle.load(open(CLS_DIR / "svm_final.pkl", "rb"))["svm"]
    tp = np.zeros(4, int); fn = np.zeros(4, int); fp = np.zeros(4, int); rows = []
    for s in test:
        img = cv2.imread(str(image_path(s))); H, W = img.shape[:2]
        r = det.predict(img, conf=conf, imgsz=960, verbose=False)[0]
        boxes = [tuple(b) for b in r.boxes.xywhn.cpu().numpy()]
        pred = svm.predict(embed([crop_square(img, *b) for b in boxes])) if boxes else []
        gt = read_labels(s); used = set()
        for (b, pc) in zip(boxes, pred):
            j = max(range(len(gt)), key=lambda i: iou(b, gt[i][1:]), default=None)
            if j is not None and j not in used and iou(b, gt[j][1:]) >= iou_thr:
                used.add(j)
                if pc == gt[j][0]: tp[pc] += 1
                else: fp[pc] += 1; fn[gt[j][0]] += 1
                rows.append((s, CLASSES[gt[j][0]], CLASSES[pc]))
            else:
                fp[pc] += 1; rows.append((s, "background", CLASSES[pc]))
        for i, g in enumerate(gt):
            if i not in used:
                fn[g[0]] += 1; rows.append((s, CLASSES[g[0]], "missed"))
    res = {}
    print(f"\nLOCKED TEST end-to-end (conf {conf}, IoU {iou_thr}):")
    for i, c in enumerate(CLASSES):
        P = tp[i] / (tp[i] + fp[i]) if tp[i] + fp[i] else None
        R = tp[i] / (tp[i] + fn[i]) if tp[i] + fn[i] else None
        res[c] = {"tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i]), "precision": P, "recall": R}
        print(f"  {c:>16}: TP {tp[i]}  FP {fp[i]}  FN {fn[i]}  P {P if P is None else round(P, 2)}  R {R if R is None else round(R, 2)}")
    (CLS_DIR / "e2e_test.json").write_text(json.dumps({"per_class": res, "rows": rows}, indent=1, default=float))


if __name__ == "__main__":
    {"cv": cv, "final": final, "e2e": e2e}[sys.argv[1]]()
