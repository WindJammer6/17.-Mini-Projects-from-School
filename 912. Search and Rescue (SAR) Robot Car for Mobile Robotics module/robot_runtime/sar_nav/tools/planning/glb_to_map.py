#!/usr/bin/env python3
"""
Convert the 3D scan (GLB) into the 'robot_map_package' format that planner.py reads.

What it does, in plain words
  1. Reads the 3D model and scatters ~1.5 million points over its surface (with colours).
  2. Finds the floor (it is tilted ~0.5 degrees) and levels it so floor height = 0.
  3. Converts to map axes: x = right, y = forward (up in the picture), z = up.
  4. Looks at everything between 12 cm and 1.2 m above the floor: that is "something the car
     could hit". Dense points in a 5 cm cell -> occupied cell.
  5. Everything outside the arena's inner wall faces becomes wall / unknown.
  6. Finds the four coloured squares from the floor colours.
  7. Writes map.pgm + map.yaml (Nav2 format), waypoints.yaml, obstacles.yaml and preview PNGs.

Usage:  python3 glb_to_map.py scan.glb out_dir
"""
import sys, os, math
import numpy as np, yaml, trimesh
from PIL import Image
from scipy import ndimage as ndi

RES = 0.05
# Inner faces of the arena walls (map frame, metres). Measured from the scan:
#   left wall face x=-3.12, right wall face x=3.10, bottom wall y=-5.00, top barrier y=4.45
ARENA = dict(x0=-3.12, x1=3.10, y0=-5.00, y1=4.45)
GRID  = dict(ox=-3.60, oy=-5.50, w_m=7.2, h_m=10.5)
OBJ_Z = (0.12, 1.2)       # height band that counts as "an obstacle"
MIN_PTS_PER_CELL = 4
MIN_INSPECT_HEIGHT = 0.15  # lower than this cannot hold a picture -> avoid only
MIN_INSPECT_AREA = 0.035
# Hand-checked scan artefacts: (x, y, radius). Sparse floating points over the GREEN square
# (only ~6% of columns are tall, versus a dense solid for real objects). Treated as NOT an obstacle.
# Set to [] if you physically find an object there.
ARTEFACTS = [(2.78, -4.50, 0.75)]


def load_cloud(path, n_total=1_500_000, seed=0):
    scene = trimesh.load(path)
    tot = sum(m.area for m in scene.geometry.values())
    P, C = [], []
    for m in scene.geometry.values():
        n = int(n_total * m.area / tot)
        p, fi = trimesh.sample.sample_surface(m, n, seed=seed)
        tri = m.vertices[m.faces[fi]]
        bary = trimesh.triangles.points_to_barycentric(tri, p)
        puv = (m.visual.uv[m.faces[fi]] * bary[:, :, None]).sum(1)
        img = np.array(m.visual.material.baseColorTexture.convert("RGB"))
        h, w = img.shape[:2]
        px = np.clip((puv[:, 0] * (w - 1)).round().astype(int), 0, w - 1)
        py = np.clip(((1 - puv[:, 1]) * (h - 1)).round().astype(int), 0, h - 1)
        P.append(p); C.append(img[py, px])
    return np.vstack(P), np.vstack(C)


def level_floor(P):
    """RANSAC the biggest plane (the floor), rotate it flat, return map-frame points (z up)."""
    rng = np.random.default_rng(1)
    sub = P[rng.choice(len(P), 60000, replace=False)]
    best = None
    for _ in range(3000):
        a = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(a[1] - a[0], a[2] - a[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n /= nn
        inl = (np.abs((sub - a[0]) @ n) < 0.03).sum()
        if best is None or inl > best[0]: best = (inl, n, a[0])
    _, n, p0 = best
    if n[1] < 0: n = -n                      # make the plane normal point "up" (glTF +Y)
    v = np.cross(n, [0, 1, 0]); c = float(n @ [0, 1, 0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K / (1 + c)
    Q = P @ R.T
    floor_y = np.median(Q[np.abs(Q[:, 1] - (p0 @ R.T)[1]) < 0.03, 1])
    Q[:, 1] -= floor_y
    return np.c_[Q[:, 0], -Q[:, 2], Q[:, 1]]          # x=X, y=-Z, z=up


def classify_hsv(rgb):
    rgb = rgb / 255.0
    mx, mn = rgb.max(1), rgb.min(1); dl = mx - mn
    sat = np.where(mx > 0, dl / np.maximum(mx, 1e-6), 0)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    hue = np.zeros(len(rgb)); safe = np.maximum(dl, 1e-6)
    m = dl > 1e-6
    sel = m & (mx == r); hue[sel] = ((g - b) / safe)[sel] % 6
    sel = m & (mx == g) & (mx != r); hue[sel] = (((b - r) / safe) + 2)[sel]
    sel = m & (mx == b) & (mx != r) & (mx != g); hue[sel] = (((r - g) / safe) + 4)[sel]
    hue *= 60
    vivid = (sat > 0.45) & (mx > 0.35)
    return {"red": vivid & ((hue < 15) | (hue > 345)), "yellow": vivid & (hue > 40) & (hue < 75),
            "green": vivid & (hue > 100) & (hue < 170), "blue": vivid & (hue > 200) & (hue < 260)}


def find_squares(P, C):
    A = ARENA
    fl = (P[:, 2] < 0.10) & (P[:, 0] > A["x0"]) & (P[:, 0] < A["x1"]) & (P[:, 1] > A["y0"]) & (P[:, 1] < A["y1"])
    cls = classify_hsv(C[fl].astype(float))
    fx, fy = P[fl, 0], P[fl, 1]
    res = 0.03
    W, H = int(7 / res), int(11 / res); x0, y0 = -3.5, -5.5
    out = {}
    for name, sel in cls.items():
        a = np.zeros((H, W)); ix = ((fx[sel] - x0) / res).astype(int); iy = ((fy[sel] - y0) / res).astype(int)
        np.add.at(a, (iy, ix), 1)
        a = ndi.gaussian_filter(a, 2)
        m = a > 0.25 * np.percentile(a[a > 0], 95)
        m = ndi.binary_opening(m, iterations=2)
        lab, n = ndi.label(m)
        k = 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
        yy, xx = np.where(lab == k)
        lo_x, hi_x = np.percentile(xx, [1, 99]); lo_y, hi_y = np.percentile(yy, [1, 99])
        x_lo, x_hi = x0 + lo_x * res, x0 + (hi_x + 1) * res
        y_lo, y_hi = y0 + lo_y * res, y0 + (hi_y + 1) * res
        out[name] = dict(x=float((x_lo + x_hi) / 2), y=float((y_lo + y_hi) / 2),
                         square_size_m=[round(float(x_hi - x_lo), 2), round(float(y_hi - y_lo), 2)])
    return out


def main(glb, out):
    os.makedirs(f"{out}/occupancy_map", exist_ok=True); os.makedirs(f"{out}/waypoints", exist_ok=True)
    print("sampling mesh..."); P0, C = load_cloud(glb)
    print("levelling floor..."); P = level_floor(P0)
    g = GRID; W, H = int(round(g["w_m"] / RES)), int(round(g["h_m"] / RES))
    ox, oy = g["ox"], g["oy"]
    ix = np.floor((P[:, 0] - ox) / RES).astype(int); iy = np.floor((P[:, 1] - oy) / RES).astype(int)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (P[:, 2] > OBJ_Z[0]) & (P[:, 2] < OBJ_Z[1])
    cnt = np.zeros((H, W), int); np.add.at(cnt, (iy[ok], ix[ok]), 1)
    mxh = np.zeros((H, W)); np.maximum.at(mxh, (iy[ok], ix[ok]), P[ok, 2])
    xs = ox + (np.arange(W) + .5) * RES; ys = oy + (np.arange(H) + .5) * RES
    A = ARENA
    inside = (xs[None, :] > A["x0"]) & (xs[None, :] < A["x1"]) & (ys[:, None] > A["y0"]) & (ys[:, None] < A["y1"])

    # solid-ness test per blob: dense = real object, sparse = scan smear
    raw = (cnt >= MIN_PTS_PER_CELL) & inside
    raw = ndi.binary_closing(raw, iterations=1) & inside
    lab, n = ndi.label(ndi.binary_dilation(raw, iterations=2) & inside)
    occ = np.zeros((H, W), bool); objects = []
    for k in range(1, n + 1):
        m = (lab == k) & raw
        if not m.any(): continue
        area = m.sum() * RES ** 2; npts = cnt[m].sum(); dens = npts / area
        yy, xx = np.where(m); cx = ox + (xx.mean() + .5) * RES; cy = oy + (yy.mean() + .5) * RES
        rec = dict(centroid=[round(float(cx), 3), round(float(cy), 3)],
                   size_m=[round(float((np.ptp(xx) + 1) * RES), 2), round(float((np.ptp(yy) + 1) * RES), 2)],
                   area_m2=round(float(area), 3), max_height_m=round(float(mxh[m].max()), 2),
                   density_pts_per_m2=int(dens))
        if any(math.hypot(cx - ax, cy - ay) < ar for ax, ay, ar in ARTEFACTS):
            rec.update(role="ignored_artefact", note="sparse floating points over the green square; looks like a scan smear, not a solid object - CHECK PHYSICALLY")
        else:
            occ |= m
            if rec["max_height_m"] >= MIN_INSPECT_HEIGHT and area >= MIN_INSPECT_AREA:
                rec.update(role="inspect", note="")
            else:
                rec.update(role="avoid_only", note="too low/small to hold a picture; the car still steers around it")
        objects.append(rec)
    objects.sort(key=lambda r: (r["centroid"][1], r["centroid"][0]))
    for i, r in enumerate(objects): r["id"] = i + 1

    grid = np.full((H, W), 205, np.uint8)
    grid[inside] = 254
    grid[occ] = 0
    wall = ~inside & ndi.binary_dilation(inside, iterations=8)     # 40 cm wall band, beyond = unknown
    grid[wall] = 0
    Image.fromarray(grid[::-1]).save(f"{out}/occupancy_map/map.pgm")
    yaml.safe_dump(dict(image="map.pgm", mode="trinary", resolution=RES, origin=[ox, oy, 0.0], negate=0,
                        occupied_thresh=0.65, free_thresh=0.25), open(f"{out}/occupancy_map/map.yaml", "w"), sort_keys=False)

    sq = find_squares(P, C)
    wp = {k: dict(x=round(v["x"], 3), y=round(v["y"], 3), yaw=0.0, square_size_m=v["square_size_m"]) for k, v in sq.items()}
    yaml.safe_dump(dict(frame_id="map", arena_inner_bounds=ARENA, waypoints=wp), open(f"{out}/waypoints/waypoints.yaml", "w"), sort_keys=False)
    yaml.safe_dump(dict(frame_id="map", objects=objects), open(f"{out}/waypoints/obstacles.yaml", "w"), sort_keys=False)

    print("\nsquares:", {k: (v["x"], v["y"]) for k, v in wp.items()})
    for r in objects:
        print(f"  #{r['id']:2d} {r['role']:14s} c={r['centroid']} size={r['size_m']} h={r['max_height_m']} dens={r['density_pts_per_m2']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
