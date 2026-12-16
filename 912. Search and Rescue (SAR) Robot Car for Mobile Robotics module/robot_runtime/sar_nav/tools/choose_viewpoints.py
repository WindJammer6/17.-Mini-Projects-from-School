#!/usr/bin/env python3
"""Pick N viewpoints (default 10) that together see as much of the arena floor as possible.

Floor to cover: free floor (5 cm from obstacles) inside the arena, at least TARGET_ZONE_GAP_M from every corner
square (scoring sheet: targets stand >= 1 m from any zone). A viewpoint (rear-axle pose, camera 0.32 m ahead) sees a
floor point within RANGE_M of the camera, inside HFOV_DEG, with a clear line of sight on the map. Candidates: every
0.25 m where the car fits comfortably (map clearance >= CAND_CLEAR_M), 12 headings each. Greedy max coverage.

    python3 -I tools/choose_viewpoints.py [N]      # writes config/viewpoints_10.yaml (or _N) and a picture
"""
import math
import os
import sys

import cv2
import numpy as np
import yaml
from scipy import ndimage

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
RANGE_M, RANGE_MIN_M, HFOV_DEG, CAM_OFF = 3.0, 0.4, 90.0, 0.32
TARGET_ZONE_GAP_M = 1.0
CAND_CLEAR_M = 0.60           # map clearance at a viewpoint (rear axle): the car can get there and turn
CAND_STEP, TGT_STEP = 0.25, 0.15

M = yaml.safe_load(open(os.path.join(SRC, 'maps/map.yaml')))
img = cv2.imread(os.path.join(SRC, 'maps/map.pgm'), cv2.IMREAD_UNCHANGED)
res = M['resolution']
ox, oy = M['origin'][:2]
H, W = img.shape
free = img == 254
occ = img == 0
clear = ndimage.distance_transform_edt(free) * res
WPS = yaml.safe_load(open(os.path.join(SRC, 'config/waypoints.yaml')))['waypoints']

# arena = free component containing the squares' centres
lab, _ = ndimage.label(free)
ids = set()
for w in WPS.values():
    ix, iy = int((w['x'] - ox) / res), H - 1 - int((w['y'] - oy) / res)
    if lab[iy, ix]:
        ids.add(lab[iy, ix])
arena = np.isin(lab, list(ids))
xs_all = [w['x'] for w in WPS.values()]
ys_all = [w['y'] for w in WPS.values()]
X0, X1, Y0, Y1 = min(xs_all) - 0.6, max(xs_all) + 0.6, min(ys_all) - 0.7, max(ys_all) + 0.7


def cell(x, y):
    return int((x - ox) / res), H - 1 - int((y - oy) / res)


def ok(x, y, mask):
    ix, iy = cell(x, y)
    return 0 <= ix < W and 0 <= iy < H and mask[iy, ix]


def clear_at(x, y):
    ix, iy = cell(x, y)
    return clear[iy, ix] if 0 <= ix < W and 0 <= iy < H else 0.0


def zone_dist(x, y):
    d = 9.0
    for w in WPS.values():
        sw, sh = w.get('square_size_m', [0.9, 0.9])
        dx = max(abs(x - w['x']) - sw / 2, 0)
        dy = max(abs(y - w['y']) - sh / 2, 0)
        d = min(d, math.hypot(dx, dy))
    return d


T = np.array([(x, y) for x in np.arange(X0, X1, TGT_STEP) for y in np.arange(Y0, Y1, TGT_STEP)
              if ok(x, y, arena) and clear_at(x, y) >= 0.05 and zone_dist(x, y) >= TARGET_ZONE_GAP_M])
C = [(x, y) for x in np.arange(X0, X1, CAND_STEP) for y in np.arange(Y0, Y1, CAND_STEP)
     if ok(x, y, arena) and clear_at(x, y) >= CAND_CLEAR_M]
YAWS = [math.radians(30 * k) for k in range(12)]


def visible(cx, cy, yaw):
    """Indices of target points seen from a camera at (cx, cy) facing yaw."""
    d = np.hypot(T[:, 0] - cx, T[:, 1] - cy)
    b = np.arctan2(T[:, 1] - cy, T[:, 0] - cx) - yaw
    b = np.abs(np.arctan2(np.sin(b), np.cos(b)))
    idx = np.where((d <= RANGE_M) & (d >= RANGE_MIN_M) & (b <= math.radians(HFOV_DEG / 2)))[0]
    if len(idx) == 0:
        return idx
    # line of sight: march every ray at 3 cm, stop 10 cm short of the point
    n = 100
    t = np.linspace(0.0, 1.0, n)[None, :]
    px = cx + (T[idx, 0:1] - cx) * t
    py = cy + (T[idx, 1:2] - cy) * t
    ix = ((px - ox) / res).astype(int)
    iy = H - 1 - ((py - oy) / res).astype(int)
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    hit = np.zeros_like(inside)
    hit[inside] = occ[iy[inside], ix[inside]]
    hit &= (t * d[idx, None] < d[idx, None] - 0.10)
    return idx[~hit.any(axis=1)]


def view_set(x, y, yaw):
    cx, cy = x + CAM_OFF * math.cos(yaw), y + CAM_OFF * math.sin(yaw)
    if not ok(cx, cy, free):
        return np.array([], int)
    return visible(cx, cy, yaw)


def main():
    print('floor points to cover: %d (%.1f m2), candidates: %d positions x %d headings'
          % (len(T), len(T) * TGT_STEP ** 2, len(C), len(YAWS)))
    cand = []
    for x, y in C:
        for yaw in YAWS:
            v = view_set(x, y, yaw)
            if len(v):
                cand.append((x, y, yaw, set(v.tolist())))
    covered, chosen = set(), []
    for k in range(N):
        best = max(cand, key=lambda c: (len(c[3] - covered), clear_at(c[0], c[1])))
        gain = len(best[3] - covered)
        covered |= best[3]
        chosen.append(best)
        print('  %2d: (%.2f, %.2f) facing %4.0f deg: +%d points, total %.0f%%' % (
            k + 1, best[0], best[1], math.degrees(best[2]), gain, 100.0 * len(covered) / len(T)))

    # comparison: the current 18 viewpoints (each seen facing its yaw)
    old = yaml.safe_load(open(os.path.join(SRC, 'config/viewpoints_fast.yaml')))['viewpoints']
    old_cov = set()
    for v in old:
        old_cov |= set(view_set(v['x'], v['y'], v['yaw']).tolist())
    print('current viewpoints_fast.yaml (%d viewpoints): %.0f%% of the floor; new %d: %.0f%%'
          % (len(old), 100.0 * len(old_cov) / len(T), N, 100.0 * len(covered) / len(T)))

    out = {'generated_by': 'tools/choose_viewpoints.py (greedy floor coverage)',
           'note': '%d viewpoints, %.0f%% of the target floor (>= %.1f m from the squares) seen from them, range %.1f m, '
                   'hfov %.0f deg' % (N, 100.0 * len(covered) / len(T), TARGET_ZONE_GAP_M, RANGE_M, HFOV_DEG),
           'map': 'maps/map.yaml', 'viewpoints': []}
    for i, (x, y, yaw, vs) in enumerate(chosen):
        pts = T[list(vs)]
        look = pts.mean(axis=0) if len(pts) else np.array([x + 1.5 * math.cos(yaw), y + 1.5 * math.sin(yaw)])
        out['viewpoints'].append({'id': i + 1, 'x': round(float(x), 3), 'y': round(float(y), 3),
                                  'yaw': round(float(math.atan2(math.sin(yaw), math.cos(yaw))), 3),
                                  'looks_at': [[round(float(look[0]), 3), round(float(look[1]), 3)]]})
    path = os.path.join(SRC, 'config', 'viewpoints_%d.yaml' % N)
    with open(path, 'w') as f:
        f.write('# %s\n' % out['note'])
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None)
    print(path)
    draw(chosen, covered, old, old_cov)


def draw(chosen, covered, old, old_cov):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SQ = {'red': '#e5484d', 'blue': '#3b82f6', 'green': '#22c55e', 'yellow': '#eab308'}
    fig, axs = plt.subplots(1, 2, figsize=(15, 10))
    for ax, vps, cov, title in ((axs[0], [(v['x'], v['y'], v['yaw']) for v in old], old_cov,
                                 'current: %d viewpoints, %.0f%% of floor seen' % (len(old), 100.0 * len(old_cov) / len(T))),
                                (axs[1], [(c[0], c[1], c[2]) for c in chosen], covered,
                                 'new: %d viewpoints, %.0f%% of floor seen' % (len(chosen), 100.0 * len(covered) / len(T)))):
        ax.imshow(img, cmap='gray', extent=[ox, ox + W * res, oy, oy + H * res], vmin=0, vmax=255,
                  interpolation='nearest')
        for c, w in WPS.items():
            sw, sh = w.get('square_size_m', [0.9, 0.9])
            ax.add_patch(plt.Rectangle((w['x'] - sw / 2, w['y'] - sh / 2), sw, sh, color=SQ[c], alpha=0.5, lw=0))
        seen = np.array(sorted(cov), int)
        unseen = np.setdiff1d(np.arange(len(T)), seen)
        ax.scatter(T[unseen, 0], T[unseen, 1], s=5, c='#ef4444', alpha=0.5, label='not seen')
        if len(seen):
            ax.scatter(T[seen, 0], T[seen, 1], s=5, c='#22c55e', alpha=0.5, label='seen')
        for i, (x, y, yaw) in enumerate(vps):
            ax.annotate('', xy=(x + 0.6 * math.cos(yaw), y + 0.6 * math.sin(yaw)), xytext=(x, y),
                        arrowprops=dict(arrowstyle='-|>', color='#1d4ed8', lw=2))
            ax.plot(x, y, 'o', ms=12, mfc='white', mec='#1d4ed8', zorder=5)
            ax.text(x, y, str(i + 1), ha='center', va='center', fontsize=8, weight='bold', zorder=6)
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-5.2, 4.9)
        ax.set_aspect('equal')
        ax.set_title(title)
        ax.legend(loc='lower center', fontsize=8)
    out = os.path.expanduser('~/sar_reports/viewpoints_%d.png' % len(chosen))
    plt.savefig(out, dpi=75, bbox_inches='tight')
    print(out)


if __name__ == '__main__':
    main()
