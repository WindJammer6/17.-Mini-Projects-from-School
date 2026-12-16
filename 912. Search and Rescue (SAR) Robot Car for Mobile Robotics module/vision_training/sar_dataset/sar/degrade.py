"""Make sharp phone images look like ZED2 HD720 frames seen from the car.

Used in two places:
- make_splits.py writes degraded copies of phone frames for the detector (labels unchanged:
  every step keeps the image size, so YOLO boxes stay valid).
- classifier.py degrades box crops before embedding them.

Hue is never shifted, so star colours keep their meaning. Saturation is only lowered,
because the ZED picture is flatter than Samsung's processed video.
"""
import cv2
import numpy as np


def _motion_kernel(k, angle):
    m = np.zeros((k, k), np.float32)
    m[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    m = cv2.warpAffine(m, rot, (k, k))
    return m / max(m.sum(), 1e-6)


def degrade(img, rng, scale=(0.3, 0.8)):
    """img: BGR uint8. rng: np.random.Generator. scale: range of the down-sampling factor
    (smaller = fewer real pixels on the target = 'further away'). Returns same-size BGR uint8."""
    H, W = img.shape[:2]
    out = img
    # 1. resolution loss: shrink, then enlarge back to the same size
    s = rng.uniform(*scale)
    if s < 0.98:
        small = cv2.resize(out, (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    # 2. blur: defocus or motion of the moving car
    r = rng.random()
    if r < 0.35:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.6))
    elif r < 0.65:
        k = int(rng.integers(2, 6)) * 2 + 1                     # 5..11 px
        out = cv2.filter2D(out, -1, _motion_kernel(k, rng.uniform(-30, 30)))
    f = out.astype(np.float32)
    # 3. colour: flatter saturation, white-balance cast, exposure/gamma, contrast
    gray = f.mean(2, keepdims=True)
    f = gray + (f - gray) * rng.uniform(0.55, 1.0)
    f *= rng.uniform(0.88, 1.12, size=3).astype(np.float32)
    f = 255 * (np.clip(f, 0, 255) / 255) ** rng.uniform(0.75, 1.35)
    f = (f - 128) * rng.uniform(0.8, 1.1) + 128 + rng.uniform(-25, 25)
    # 4. sensor noise
    f += rng.normal(0, rng.uniform(1.5, 7.0), f.shape).astype(np.float32)
    out = np.clip(f, 0, 255).astype(np.uint8)
    # 5. compression
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 91))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out
