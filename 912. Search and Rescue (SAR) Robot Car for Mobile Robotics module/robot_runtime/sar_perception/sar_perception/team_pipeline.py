"""The team's CV pipeline (hmk4_robotics/sar_dataset/sar), packaged for live use. No ROS in here.

Source of truth, copied line-for-line where noted:
  classifier.py   crop_square(), embed()            -> crop_square(), Embedder.embed()
  star.py         star_colour() and its constants   -> star_colour()   (v2 rule, Dec 2026)
  infer_video.py  detector + ByteTrack + voting     -> TeamPipeline.process()

The only substitution: the SVM is evaluated with sar_perception.svm_numpy (bit-for-bit the same
predict_proba as scikit-learn, verified by tools/convert_svm.py --verify), because the team's
pickle needs scikit-learn 1.9.1 / numpy 2.x and cannot be loaded on the Jetson's Python 3.8.
Set svm_backend='sklearn' to use the original pickle where that is possible.

Python 3.8 compatible.
"""
import collections
import os

import cv2
import numpy as np

# ---- common.py ---------------------------------------------------------------------------------
CLASSES = ["normal_survivor", "injured", "threat", "hostage"]

# ---- infer_video.py constants -------------------------------------------------------------------
CONF, IMGSZ, CLASSIFY_EVERY = 0.25, 960, 3

# ---- classifier.py ------------------------------------------------------------------------------
MODEL_ID = "facebook/dinov2-small"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_square(img, cx, cy, w, h, pad=0.10, size=224):
    """Cut a padded box (relative coords) and letterbox it to size x size.   [classifier.py, verbatim]"""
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


def _l2_normalize(X):
    """sklearn.preprocessing.normalize(X) (norm='l2', axis=1): rows with zero norm are left as is."""
    norms = np.sqrt(np.einsum('ij,ij->i', X, X))
    norms[norms == 0.0] = 1.0
    return X / norms[:, None]


class Embedder(object):
    """Frozen DINOv2-small: CLS token ++ mean patch token, L2-normalised.   [classifier.py embed()]"""

    def __init__(self, model_path=MODEL_ID, device=None):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(model_path).to(self.device).eval()

    def embed(self, crops):
        """crops: list of BGR 224x224 images -> (N, 768) L2-normalised features."""
        torch = self.torch
        feats = []
        with torch.no_grad():
            for i in range(0, len(crops), 64):
                x = np.stack([c[..., ::-1].astype(np.float32) / 255 for c in crops[i:i + 64]])
                x = torch.from_numpy(((x - MEAN) / STD).transpose(0, 3, 1, 2)).to(self.device)
                t = self.model(pixel_values=x).last_hidden_state
                feats.append(torch.cat([t[:, 0], t[:, 1:].mean(1)], 1).cpu().numpy())
        return _l2_normalize(np.concatenate(feats))


# ---- star.py (v2, Dec 2026; verbatim rule mode -- the team ships no learned star_model.npz) ------
# White-balance on the board's paper, then connected blobs in the upper-right of the box; blobs mostly
# outside the box (cones) and red/yellow blobs touching the inner edges (shirt / skin) are rejected.
STAR_COLOURS_ORDER = ["red", "yellow", "green", "blue"]
# OpenCV hue is 0-179.
HUES = {"red": [(0, 10), (160, 179)], "yellow": [(15, 38)], "green": [(38, 92)], "blue": [(92, 135)]}
MIN_S, MIN_V = 55, 90           # applied AFTER white balancing on the board
MIN_FRAC, MIN_PIX = 0.010, 5    # winning blob must cover >= 1 % of the search region and >= 5 px
REGION = (0.50, 1.0, 0.0, 0.50)  # x from, x to, y from, y to (fractions of the box)
OUT_MARGIN = 0.12               # also look this far outside the box (right / top), to spot cones
MAX_OUTSIDE = 0.35              # blobs with more than this share outside the box are background
EDGE_REJECT = {"red", "yellow"}  # only the maroon shirt / skin can touch the inner edges
PAPER_TARGET = 225.0


def _box_px(img, cx, cy, w, h):
    H, W = img.shape[:2]
    return (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H


def board_gains(img, cx, cy, w, h):
    """Per-channel BGR gains that make the board's paper neutral grey ~PAPER_TARGET.   [star.py]"""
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


def blob_scores(img, cx, cy, w, h):
    """scores[colour] = best valid blob / region area.   [star.py blob_features(), scores part]"""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = _box_px(img, cx, cy, w, h)
    bw, bh = x1 - x0, y1 - y0
    rx1, rx2 = int(x0 + REGION[0] * bw), int(x0 + REGION[1] * bw + OUT_MARGIN * bw)
    ry1, ry2 = int(y0 + REGION[2] * bh - OUT_MARGIN * bh), int(y0 + REGION[3] * bh)
    cx1, cx2, cy1, cy2 = max(0, rx1), min(W, rx2), max(0, ry1), min(H, ry2)
    if cx2 - cx1 < 3 or cy2 - cy1 < 3:
        return {c: 0.0 for c in STAR_COLOURS_ORDER}
    roi = img[cy1:cy2, cx1:cx2].astype(np.float32) * board_gains(img, cx, cy, w, h)
    hsv = cv2.cvtColor(np.clip(roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[cy1:cy2, cx1:cx2]
    inside = (xx <= x1) & (yy >= y0)
    n_in = max(int(inside.sum()), 1)
    ok = (hsv[..., 1] >= MIN_S) & (hsv[..., 2] >= MIN_V)
    inner = np.zeros(ok.shape, bool)
    if rx1 > 0:
        inner[:, 0] = True
    if ry2 < H:
        inner[-1, :] = True
    scores = {}
    for c in STAR_COLOURS_ORDER:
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
    return scores


def star_colour(img, cx, cy, w, h):
    """img: full BGR frame; box in relative xywh. Returns (colour, confidence 0..1).   [star.py, rule mode]"""
    scores = blob_scores(img, cx, cy, w, h)
    best = max(scores, key=scores.get)
    if scores[best] >= MIN_FRAC:
        return best, min(1.0, scores[best] / (4 * MIN_FRAC))
    return "none", 1.0 - scores[best] / MIN_FRAC


# ---- infer_video.py (v2) star voting ------------------------------------------------------------
# A colour reading is weighted by box height (closer = more pixels on the star); a "none" reading only
# counts when the board is close enough that a star would be visible.
NONE_MIN_H = 0.20     # board height as a fraction of the frame height (~144 px at 720p)


def star_vote(w):
    """w: {colour or 'none': summed weight}. None = not decided yet."""
    return max(w, key=w.get) if w else None


# ---- SVM ----------------------------------------------------------------------------------------
class Classifier(object):
    """predict_proba over CLASSES order. backend 'numpy' (.npz from tools/convert_svm.py) or 'sklearn' (.pkl)."""

    def __init__(self, path, backend='numpy'):
        if backend == 'sklearn':
            import pickle
            with open(path, 'rb') as f:
                obj = pickle.load(f)
            self.svm = obj['svm']
            labels = list(self.svm.classes_)
            names = obj.get('classes', CLASSES)
            self.names = [names[int(v)] for v in labels]
            self._proba = self.svm.predict_proba
        else:
            from sar_perception.svm_numpy import LinearSVC_OvO
            self.svm = LinearSVC_OvO(path)
            self.names = list(self.svm.classes)
            self._proba = self.svm.predict_proba
        # infer_video.py indexes CLASSES with the column of predict_proba; that is only valid if the
        # SVM's class order is CLASSES. Check instead of assuming.
        if self.names != CLASSES:
            raise ValueError('SVM class order %s differs from CLASSES %s' % (self.names, CLASSES))

    def predict_proba(self, X):
        return self._proba(X)


# ---- infer_video.py loop, one frame at a time ---------------------------------------------------
class TeamPipeline(object):
    """Detector + ByteTrack; per track, every CLASSIFY_EVERY frames: DINOv2 + SVM class probabilities
    (and the star rule for survivors) are added to that track's running vote.   [infer_video.py]"""

    def __init__(self, detector_weights, svm_path, dino_path=MODEL_ID, svm_backend='numpy', device=None,
                 conf=CONF, imgsz=IMGSZ, classify_every=CLASSIFY_EVERY, tracker="bytetrack.yaml"):
        from ultralytics import YOLO
        self.det = YOLO(detector_weights)
        self.embedder = Embedder(dino_path, device)
        self.clf = Classifier(svm_path, svm_backend)
        self.conf, self.imgsz, self.classify_every, self.tracker = conf, imgsz, classify_every, tracker
        self.device = device
        self.reset()

    def reset(self):
        self.prob = collections.defaultdict(lambda: np.zeros(len(CLASSES)))
        self.stars = collections.defaultdict(lambda: collections.defaultdict(float))   # track -> {colour: weight}
        self.star_reads = collections.defaultdict(collections.Counter)   # track -> {colour: readings} (not in the original)
        self.seen = collections.Counter()
        self.classified = collections.Counter()   # how many classifier votes each track has (not in the original)
        self.frame_index = 0

    def process(self, frame):
        """frame: BGR image. Returns a list of dicts, one per tracked box in this frame:
        id, xywhn (cx, cy, w, h relative), det_conf, label (voted class or None), share, votes,
        star (voted star or None), star_votes (Counter)."""
        kw = dict(persist=True, conf=self.conf, imgsz=self.imgsz, tracker=self.tracker, verbose=False)
        if self.device:
            kw['device'] = self.device
        r = self.det.track(frame, **kw)[0]
        out = []
        if r.boxes.id is not None:
            ids = r.boxes.id.int().cpu().tolist()
            xywhn = r.boxes.xywhn.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            todo = [k for k, t in enumerate(ids) if self.seen[t] % self.classify_every == 0]
            if todo:
                P = self.clf.predict_proba(self.embedder.embed([crop_square(frame, *xywhn[k]) for k in todo]))
                for k, p in zip(todo, P):
                    self.prob[ids[k]] += p
                    self.classified[ids[k]] += 1
            # star: read on every frame for tracks currently voted normal_survivor   [infer_video.py v2]
            for k, t in enumerate(ids):
                if self.prob[t].sum() and CLASSES[int(self.prob[t].argmax())] == "normal_survivor":
                    col, sc = star_colour(frame, *xywhn[k])
                    hf = float(xywhn[k][3])
                    if col != "none":
                        self.stars[t][col] += hf * sc
                        self.star_reads[t][col] += 1
                    elif hf >= NONE_MIN_H:
                        self.stars[t]["none"] += hf * sc
                        self.star_reads[t]["none"] += 1
            for k, t in enumerate(ids):
                self.seen[t] += 1
                p = self.prob[t]
                if p.sum() == 0:
                    label, share = None, 0.0
                else:
                    label, share = CLASSES[int(p.argmax())], float(p.max() / p.sum())
                star = star_vote(self.stars[t]) if label == "normal_survivor" else None
                out.append({'id': int(t), 'xywhn': tuple(float(v) for v in xywhn[k]), 'det_conf': float(confs[k]),
                            'label': label, 'share': share, 'votes': int(self.classified[t]),
                            'frames': int(self.seen[t]), 'star': star, 'star_votes': dict(self.star_reads[t]),
                            'star_weights': {c: round(v, 4) for c, v in self.stars[t].items()}})
        self.frame_index += 1
        return out

    def summary(self):
        """Same as infer_video.py's *_tracks.json."""
        return {int(t): {"class": CLASSES[int(p.argmax())], "vote_share": float(p.max() / p.sum()), "frames": self.seen[t],
                         "star": star_vote(self.stars[t])}
                for t, p in self.prob.items() if p.sum()}


COLOURS = {"normal_survivor": (60, 200, 60), "injured": (0, 165, 255), "threat": (40, 40, 230), "hostage": (200, 60, 200)}
STAR_BGR = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 200, 0), "blue": (255, 80, 0)}


def draw(frame, tracks):
    """Annotate like infer_video.py does (in place)."""
    H, W = frame.shape[:2]
    for tr in tracks:
        cx, cy, w, h = tr['xywhn']
        x1, y1, x2, y2 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
        if tr['label'] is None:
            label, col = "#%d ..." % tr['id'], (200, 200, 200)
        else:
            label, col = "#%d %s %.2f" % (tr['id'], tr['label'], tr['share']), COLOURS[tr['label']]
            if tr['star']:
                label += " star:%s" % tr['star']
                if tr['star'] in STAR_BGR:
                    cv2.circle(frame, (x2 - 10, y1 + 10), 9, STAR_BGR[tr['star']], -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
        (tw, th), _ = cv2.getTextSize(label, 0, 0.7, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, max(th + 10, y1)), col, -1)
        cv2.putText(frame, label, (x1 + 3, max(th + 4, y1 - 5)), 0, 0.7, (255, 255, 255), 2)
    return frame
