"""Star colour for normal_survivor boxes: red / yellow / green / blue / none.

Rule (no training needed):
1. White-balance on the board itself: the paper is white, so the median colour of its
   unsaturated bright pixels gives per-channel gains. This removes ZED colour casts and
   exposure differences before any threshold is applied.
2. Search the upper-right of the box (plus a small margin outside it). Pixels count when
   saturation >= MIN_S and brightness >= MIN_V. The saturation threshold is low on purpose:
   a small, far-away star blends with the white paper and loses saturation.
3. Per colour, take connected blobs and throw away
   - blobs that lie mostly OUTSIDE the box (red cones / background behind the board),
   - red / yellow blobs touching the inner (left / bottom) edges of the search region
     (the figure's maroon shirt and skin).
   The largest surviving blob decides; below MIN_FRAC of the region it is "none".

Optional learned mode: `python sar/star.py fit` trains a small softmax regression on the
rule's blob features using star_labels.csv. Once results/star/star_model.npz exists,
star_colour() uses it. Fill star_labels.csv with ZED crops first; the phone labels shipped
with it are only a starting point.

  python sar/star.py          # gallery + predictions CSV; accuracy if star_labels.csv exists
  python sar/star.py fit      # train the learned variant (grouped CV accuracy is printed)
"""
import csv
import sys
from pathlib import Path
import cv2
import numpy as np

COLOURS = ["red", "yellow", "green", "blue"]
STARS = COLOURS + ["none"]
# OpenCV hue is 0-179.
HUES = {"red": [(0, 10), (160, 179)], "yellow": [(15, 38)], "green": [(38, 92)], "blue": [(92, 135)]}
MIN_S, MIN_V = 55, 90           # applied AFTER white balancing on the board
MIN_FRAC, MIN_PIX = 0.010, 5    # winning blob must cover >= 1 % of the search region and >= 5 px
REGION = (0.50, 1.0, 0.0, 0.50)  # x from, x to, y from, y to (fractions of the box)
OUT_MARGIN = 0.12               # also look this far outside the box (right / top), to spot cones
MAX_OUTSIDE = 0.35              # blobs with more than this share outside the box are background
EDGE_REJECT = {"red", "yellow"}  # only the maroon shirt / skin can touch the inner edges
PAPER_TARGET = 225.0
MODEL = Path(__file__).resolve().parent.parent / "results" / "star" / "star_model.npz"
_learned = None


def _box_px(img, cx, cy, w, h):
    H, W = img.shape[:2]
    return (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H


def board_gains(img, cx, cy, w, h):
    """Per-channel BGR gains that make the board's paper neutral grey ~PAPER_TARGET."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = _box_px(img, cx, cy, w, h)
    b = img[max(0, int(y0)):min(H, int(y1)), max(0, int(x0)):min(W, int(x1))]
    if b.size < 300:
        return np.ones(3, np.float32)
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    paper = (hsv[..., 1] < 60) & (v >= np.percentile(v, 60))
    if paper.sum() < 30:
        return np.ones(3, np.float32)
    ref = np.median(b[paper].astype(np.float32), 0)
    return np.clip(PAPER_TARGET / np.maximum(ref, 1.0), 0.6, 2.5).astype(np.float32)


def blob_features(img, cx, cy, w, h):
    """Returns (scores, feats): scores[colour] = best valid blob / region area;
    feats = vector for the learned mode."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = _box_px(img, cx, cy, w, h)
    bw, bh = x1 - x0, y1 - y0
    rx1, rx2 = int(x0 + REGION[0] * bw), int(x0 + REGION[1] * bw + OUT_MARGIN * bw)
    ry1, ry2 = int(y0 + REGION[2] * bh - OUT_MARGIN * bh), int(y0 + REGION[3] * bh)
    cx1, cx2, cy1, cy2 = max(0, rx1), min(W, rx2), max(0, ry1), min(H, ry2)
    empty = {c: 0.0 for c in COLOURS}, np.zeros(len(COLOURS) * 3 + 1, np.float32)
    if cx2 - cx1 < 3 or cy2 - cy1 < 3:
        return empty
    roi = img[cy1:cy2, cx1:cx2].astype(np.float32) * board_gains(img, cx, cy, w, h)
    hsv = cv2.cvtColor(np.clip(roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[cy1:cy2, cx1:cx2]
    inside = (xx <= x1) & (yy >= y0)
    n_in = max(int(inside.sum()), 1)
    ok = (hsv[..., 1] >= MIN_S) & (hsv[..., 2] >= MIN_V)
    # inner edges of the search region (only where they are real edges, not the image border)
    inner = np.zeros(ok.shape, bool)
    if rx1 > 0:
        inner[:, 0] = True
    if ry2 < H:
        inner[-1, :] = True
    scores, feats = {}, []
    for c in COLOURS:
        m = np.zeros(ok.shape, bool)
        for lo, hi in HUES[c]:
            m |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
        m &= ok
        n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        best = 0.0
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < MIN_PIX:
                continue
            comp = lab == i
            area_in = int((comp & inside).sum())
            if 1 - area_in / st[i, cv2.CC_STAT_AREA] > MAX_OUTSIDE:
                continue
            if c in EDGE_REJECT and (comp & inner).any():
                continue
            best = max(best, area_in / n_in)
        scores[c] = best
        sat = hsv[..., 1][m & inside]
        feats += [best, float((m & inside).sum()) / n_in, float(sat.mean()) / 255 if sat.size else 0.0]
    feats.append(np.log1p(bh) / 7)
    return scores, np.array(feats, np.float32)


def star_colour(img, cx, cy, w, h):
    """img: full BGR frame; box in relative xywh. Returns (colour, confidence 0..1)."""
    scores, feats = blob_features(img, cx, cy, w, h)
    m = _load_learned()
    if m is not None:
        p = _softmax(((feats - m["mu"]) / m["sd"]) @ m["W"] + m["b"])
        k = int(p.argmax())
        return STARS[k], float(p[k])
    best = max(scores, key=scores.get)
    if scores[best] >= MIN_FRAC:
        return best, min(1.0, scores[best] / (4 * MIN_FRAC))
    return "none", 1.0 - scores[best] / MIN_FRAC


# ---------- learned variant (numpy softmax regression, no extra dependencies) ----------
def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def _load_learned():
    global _learned
    if _learned is None:
        _learned = dict(np.load(MODEL)) if MODEL.exists() else False
    return _learned or None


def _train(X, y, l2=1e-2, iters=3000, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    K = len(STARS)
    W, b = np.zeros((Z.shape[1], K)), np.zeros(K)
    Y = np.eye(K)[y]
    cw = len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1))   # balanced class weights
    sw = cw[y][:, None]
    for _ in range(iters):
        g = (_softmax(Z @ W + b) - Y) * sw / len(y)
        W -= lr * (Z.T @ g + l2 * W); b -= lr * g.sum(0)
    return dict(W=W, b=b, mu=mu, sd=sd)


def labelled_boxes():
    """(file, box, star) for every row of star_labels.csv with a known star, matched to the labels."""
    from common import ROOT, read_labels
    p = ROOT / "star_labels.csv"
    if not p.exists():
        return []
    out = []
    for r in csv.DictReader(open(p)):
        if r["star"] not in STARS:
            continue
        for c, cx, cy, w, h in read_labels(r["file"]):
            if abs(cx - float(r["cx"])) < 2e-3 and abs(cy - float(r["cy"])) < 2e-3:
                out.append((r["file"], (cx, cy, w, h), r["star"]))
                break
    return out


def fit():
    from common import frames, image_path
    group = {f["file"]: f["group"] for f in frames()}
    rows = labelled_boxes()
    X = np.stack([blob_features(cv2.imread(str(image_path(f))), *b)[1] for f, b, _ in rows])
    y = np.array([STARS.index(s) for *_, s in rows])
    g = np.array([group[f] for f, *_ in rows])
    pred = np.empty_like(y)
    for gg in np.unique(g):                       # leave-one-group-out
        m = _train(X[g != gg], y[g != gg])
        pred[g == gg] = (_softmax(((X[g == gg] - m["mu"]) / m["sd"]) @ m["W"] + m["b"])).argmax(1)
    print(f"learned star model, leave-one-group-out accuracy: {(pred == y).mean():.3f}  (n={len(y)})")
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MODEL, **_train(X, y))
    print("saved", MODEL, "- star_colour() now uses it; delete the file to go back to the rule")


def gallery():
    from common import CLASSES, OUT, frames, image_path, read_labels
    out = OUT / "star"; out.mkdir(parents=True, exist_ok=True)
    truth = {(f, round(b[0], 3), round(b[1], 3)): s for f, b, s in labelled_boxes()}
    tiles, rows = [], []
    for f in frames():
        img = cv2.imread(str(image_path(f["file"])))
        for c, cx, cy, w, h in read_labels(f["file"]):
            if CLASSES[c] != "normal_survivor":
                continue
            col, conf = star_colour(img, cx, cy, w, h)
            t_ = truth.get((f["file"], round(cx, 3), round(cy, 3)), "")
            rows.append((f["file"], f["split"], round(cx, 3), round(cy, 3), int((h) * img.shape[0]), col,
                         round(conf, 3), t_))
            H, W = img.shape[:2]
            x1, y1 = int(max(0, (cx - w / 2) * W)), int(max(0, (cy - h / 2) * H))
            crop = img[y1:int((cy + h / 2) * H), x1:int((cx + w / 2) * W)]
            t = cv2.resize(crop, (150, 200)) if crop.size else np.zeros((200, 150, 3), np.uint8)
            bad = t_ and t_ != col
            cv2.putText(t, f"{col} {conf:.2f}", (3, 15), 0, 0.45, (0, 0, 255) if bad else (0, 140, 0), 1)
            cv2.putText(t, f"#{len(rows) - 1} {t_}", (3, 195), 0, 0.45, (255, 0, 0), 1)
            tiles.append(t)
    with open(out / "star_predictions.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["id", "file", "split", "cx", "cy", "box_h_px", "pred", "conf", "true"])
        for i, r in enumerate(rows):
            wr.writerow([i, *r])
    while len(tiles) % 10:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out / "gallery.jpg"), np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))
    print(len(rows), "survivor boxes ->", out)
    known = [r for r in rows if r[-1]]
    if known:
        acc = np.mean([r[5] == r[-1] for r in known])
        print(f"star accuracy vs star_labels.csv: {acc:.3f} (n={len(known)})")
        for r in known:
            if r[5] != r[-1]:
                print(f"  wrong: {r[0]} cx={r[2]} h={r[4]}px  pred {r[5]}  true {r[-1]}")


if __name__ == "__main__":
    {"fit": fit}.get(sys.argv[1] if len(sys.argv) > 1 else "", gallery)()
