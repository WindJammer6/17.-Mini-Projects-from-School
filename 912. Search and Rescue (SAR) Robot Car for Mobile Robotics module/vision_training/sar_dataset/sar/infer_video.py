"""Run the full pipeline on a video and write an annotated copy.

  python sar/infer_video.py test_videos/*.mp4

Per frame: detector -> ByteTrack ids. Per track, every CLASSIFY_EVERY frames:
DINOv2 + SVM class probabilities (and the star rule for survivors) are added to that
track's running vote. Each box is drawn with its voted class, so a single bad frame
does not flip the label.
"""
import collections
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from common import CLASSES, OUT
from classifier import CLS_DIR, crop_square, embed
from star import star_colour

CONF, IMGSZ, CLASSIFY_EVERY, MIN_VOTES = 0.25, 960, 3, 1
# Star voting. A colour reading is weighted by box height (closer = more pixels on the star = more
# reliable). A "none" reading only counts when the board is close enough that a star would be visible,
# so a long far-away approach can no longer outvote the few close frames that see the colour.
NONE_MIN_H = 0.20     # board height as a fraction of the frame height (~144 px at 720p)
COLOURS = {"normal_survivor": (60, 200, 60), "injured": (0, 165, 255), "threat": (40, 40, 230), "hostage": (200, 60, 200)}
STAR_BGR = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 200, 0), "blue": (255, 80, 0)}

def star_vote(w):
    """w: {colour or 'none': summed weight}. None = not decided yet (only far-away frames so far)."""
    return max(w, key=w.get) if w else None


det = YOLO(json.load(open(OUT / "detector" / "final_test_metrics.json"))["weights"])
svm = pickle.load(open(CLS_DIR / "svm_final.pkl", "rb"))["svm"]
vid_out = OUT / "videos"; vid_out.mkdir(parents=True, exist_ok=True)

for path in sys.argv[1:]:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    raw = vid_out / (Path(path).stem + "_raw.mp4")
    wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    prob = collections.defaultdict(lambda: np.zeros(len(CLASSES)))
    stars = collections.defaultdict(lambda: collections.defaultdict(float))   # track -> {colour: weight}
    seen = collections.Counter()
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = det.track(frame, persist=True, conf=CONF, imgsz=IMGSZ, tracker="bytetrack.yaml", verbose=False)[0]
        if r.boxes.id is not None:
            ids = r.boxes.id.int().cpu().tolist()
            xywhn = r.boxes.xywhn.cpu().numpy()
            todo = [k for k, t in enumerate(ids) if seen[t] % CLASSIFY_EVERY == 0]
            if todo:
                P = svm.predict_proba(embed([crop_square(frame, *xywhn[k]) for k in todo]))
                for k, p in zip(todo, P):
                    prob[ids[k]] += p
            # star: read on every frame (cheap) for tracks currently voted normal_survivor,
            # before anything is drawn on the frame
            for k, t in enumerate(ids):
                if prob[t].sum() and CLASSES[int(prob[t].argmax())] == "normal_survivor":
                    col, conf = star_colour(frame, *xywhn[k])
                    hf = float(xywhn[k][3])
                    if col != "none":
                        stars[t][col] += hf * conf
                    elif hf >= NONE_MIN_H:
                        stars[t]["none"] += hf * conf
            for k, t in enumerate(ids):
                seen[t] += 1
                cx, cy, w, h = xywhn[k]
                x1, y1, x2, y2 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)
                if prob[t].sum() == 0:
                    label, col = f"#{t} ...", (200, 200, 200)
                else:
                    c = CLASSES[int(prob[t].argmax())]
                    share = prob[t].max() / prob[t].sum()
                    label, col = f"#{t} {c} {share:.2f}", COLOURS[c]
                    s = star_vote(stars[t])
                    if c == "normal_survivor" and s:
                        label += f" star:{s}"
                        if s in STAR_BGR:
                            cv2.circle(frame, (x2 - 10, y1 + 10), 9, STAR_BGR[s], -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
                (tw, th), _ = cv2.getTextSize(label, 0, 0.7, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, max(th + 10, y1)), col, -1)
                cv2.putText(frame, label, (x1 + 3, max(th + 4, y1 - 5)), 0, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"frame {i}", (10, H - 15), 0, 0.8, (255, 255, 255), 2)
        wr.write(frame); i += 1
    wr.release()
    final = vid_out / (Path(path).stem + "_annotated.mp4")
    if shutil.which("ffmpeg"):   # H.264 so it plays in a browser
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", str(final)], check=True)
        raw.unlink()
    else:
        raw.rename(final)
    summary = {int(t): {"class": CLASSES[int(p.argmax())], "vote_share": float(p.max() / p.sum()), "frames": seen[t],
                        "star": star_vote(stars[t])} for t, p in prob.items() if p.sum()}
    (vid_out / (Path(path).stem + "_tracks.json")).write_text(json.dumps(summary, indent=1))
    print(final, "|", len(summary), "tracks:", summary)
