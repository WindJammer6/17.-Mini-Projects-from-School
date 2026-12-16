#!/usr/bin/env python3
"""Lawnmower lane route that the car can actually drive: straight lanes joined by arcs of the car's planning turn
radius, checked against the map with the real body outline. Writes one plan file per start colour (the coverage
planner's JSON format, which mission_node already follows leg by leg) and a picture.

    python3 -I tools/lane_route.py            # check + write config/plans_lanes/plan_start_<colour>.json
    ros2 launch sar_nav robot.launch.py start_color:=blue plan:=lanes

Route (blue start; the others are the same pattern mirrored onto their corner): up lane 1, U-turn, down lane 2,
U-turn, up lane 3, U-turn, down lane 4 to the upper crossing, west along it, south on lane 1, east along the lower
crossing, south to the end of lane 4. Only left/right 90 deg turns and U-turns between lanes >= 2R apart.
"""
import json
import math
import os
import sys

import cv2
import numpy as np
import yaml
from scipy import ndimage

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
P = list(yaml.safe_load(open(os.path.join(SRC, 'config/mission.yaml'))).values())[0]['ros__parameters']
R = float(P.get('fwd_turn_radius_m', 0.65))          # planning turn radius (measured full lock: 0.49 m)
FRONT, REAR, HALF = P['body_front_m'], P['body_rear_m'], P['body_half_width_m']
MARGIN = float(P.get('body_margin_m', 0.09))
POINT_EVERY = 2.0                                     # a plan point (leg end) about every this many metres

LX = [-2.4, -0.9, 1.2, 2.65]          # vertical lanes (map analysis: widest free columns)
YB, YT = -3.9, 3.7                    # lane ends (bottom, top)
YC_LO, YC_HI = -2.0, 1.0              # crossings
# U-turn between lanes 1 and 2 at the bottom: above obstacle O1, not through the narrow gap under it (the car's
# obstacle-ahead check stops it there; the gap is within 1 m of the blue square, where there are no targets)
Y_UTURN_12_BOTTOM = -2.3

M = yaml.safe_load(open(os.path.join(SRC, 'maps/map.yaml')))
img = cv2.imread(os.path.join(SRC, 'maps/map.pgm'), cv2.IMREAD_UNCHANGED)
res = M['resolution']
ox, oy = M['origin'][:2]
H, W = img.shape
dist = ndimage.distance_transform_edt(img == 254) * res        # metres to the nearest occupied / unknown cell
WP = yaml.safe_load(open(os.path.join(SRC, 'config/waypoints.yaml')))['waypoints']


def _dp_line(along0, along1, base, lo, hi, vertical, ends=None, step=0.5, dx=0.05, max_shift=0.15):
    """Best gently-bending line: offset o(s) per knot s (step m apart) within [lo, hi], changing at most max_shift
    per knot, maximising the smallest body clearance. vertical: s = y, offset = x; else s = x, offset = y.
    ends = (lo_end, hi_end) range forced within END_M of both ends (room for U-turns)."""
    S = np.arange(along0, along1 + 1e-6, step)
    O = np.round(np.arange(lo, hi + 1e-6, dx), 3)
    th = math.pi / 2 if vertical else 0.0
    C = np.array([[clearance(o, s, th) if vertical else clearance(s, o, th) for o in O] for s in S])
    if ends:
        for i, s in enumerate(S):
            if s - along0 < END_M or along1 - s < END_M:
                C[i, (O < ends[0]) | (O > ends[1])] = -1
    # cost per knot: grows fast as the body gets closer than WANT to the map; small pull towards the base line
    cost = np.where(C < 0, 1e6, 100 * np.maximum(0, WANT - C) ** 2 + 0.02 * np.abs(O - base)[None, :])
    k = int(round(max_shift / dx))
    best = cost[0].copy()
    back = np.zeros(C.shape, int)
    for i in range(1, len(S)):
        nb = np.full(len(O), 1e9)
        for j in range(len(O)):
            kk = 0 if (S[i] - along0 < END_M or along1 - S[i - 1] < END_M) else k   # straight near the ends
            js = slice(max(0, j - kk), min(len(O), j + kk + 1))
            m = js.start + int(np.argmin(best[js] + 0.01 * np.abs(np.arange(js.start, js.stop) - j)))
            back[i, j] = m
            nb[j] = best[m] + cost[i, j]
        best = nb
    j = int(np.argmin(best))
    off = [0.0] * len(S)
    for i in range(len(S) - 1, -1, -1):
        off[i] = O[j]
        j = back[i, j]
    return [(o, s) if vertical else (s, o) for s, o in zip(S, off)]


WANT = 0.35         # body clearance the lane search aims for (m)
END_M = 0.9          # near a lane end the lane stays where the U-turn needs it


def lanes():
    """Vertical lanes (bottom -> top) and crossings (west -> east) as point lists."""
    L = {}
    gap = 2 * R + 0.15                                # U-turn between neighbouring lanes: 2R + slack (tracking)
    L[1] = _dp_line(YB, YT, LX[0], LX[0] - 0.3, LX[0] + 0.3, True)
    L[4] = _dp_line(YB, YT, LX[3], LX[3] - 0.3, LX[3] + 0.3, True)
    x1e = max(x for x, y in L[1] if YB + END_M > y or y > YT - END_M)
    L[3] = _dp_line(YB, YT, LX[2], LX[2] - 0.5, LX[2] + 0.4, True)
    x3e = min(x for x, y in L[3] if YB + END_M > y or y > YT - END_M)
    x4e = min(x for x, y in L[4] if YB + END_M > y or y > YT - END_M)
    L[3] = _dp_line(YB, YT, LX[2], LX[2] - 0.5, LX[2] + 0.4, True, ends=(x1e + 2 * gap, x4e - gap))
    x3e = min(x for x, y in L[3] if YB + END_M > y or y > YT - END_M)
    L[2] = _dp_line(YB, YT, LX[1], LX[1] - 0.7, LX[1] + 0.7, True, ends=(x1e + gap, x3e - gap))
    L['lo'] = _dp_line(LX[0], LX[3], YC_LO, YC_LO - 0.5, YC_LO + 0.5, False)
    L['hi'] = _dp_line(LX[0], LX[3], YC_HI, YC_HI - 0.5, YC_HI + 0.5, False)
    return L


_LANES = None


def _part(pts, a, b, vertical):
    """Points of a lane between coordinates a and b (along it), in the direction a -> b, with exact ends."""
    k = 1 if vertical else 0
    import bisect
    s = [p[k] for p in pts]

    def at(v):
        i = min(max(bisect.bisect_left(s, v), 1), len(s) - 1)
        t = (v - s[i - 1]) / (s[i] - s[i - 1])
        o = pts[i - 1][1 - k] + t * (pts[i][1 - k] - pts[i - 1][1 - k])
        return (o, v) if vertical else (v, o)
    inner = [p for p in pts if min(a, b) < p[k] < max(a, b)]
    if a > b:
        inner = inner[::-1]
    return [at(a)] + inner + [at(b)]


def corners(colour, variant=0):
    """The route polyline for a start colour (blue pattern mirrored onto the other corners: same lanes)."""
    global _LANES
    if _LANES is None:
        _LANES = lanes()
    L = _LANES
    # blue: lanes 1..4 bottom-up first; yellow: top-down; green: lanes 4..1 bottom-up; red: 4..1 top-down
    order = [1, 2, 3, 4] if colour in ('blue', 'yellow') else [4, 3, 2, 1]
    up = colour in ('blue', 'green')
    y0, y1 = (YB, YT) if up else (YT, YB)
    yc_first, yc_second = (YC_HI, YC_LO) if up else (YC_LO, YC_HI)
    if variant:                  # the other crossing first (the last lane runs past it), finish at the near one
        yc_first, yc_second = yc_second, yc_first
    def uturn_y(a, b, end):
        """Height of the U-turn between lanes a and b at the bottom (YB) or top (YT) end."""
        if end == YB and {a, b} == {1, 2}:
            return Y_UTURN_12_BOTTOM
        return end

    route = []
    d = True                     # True: this lane runs y0 -> y1 (away from the start's end of the arena)
    ys = y0
    for n, lane in enumerate(order[:3]):
        end = y1 if d else y0
        ye = uturn_y(lane, order[n + 1], end)
        route += _part(L[lane], ys, ye, True)
        ys = ye
        d = not d
    last, first = order[3], order[0]
    cf = L['hi' if yc_first == YC_HI else 'lo']
    cs = L['lo' if yc_first == YC_HI else 'hi']

    def meet(lane, cross, yc):
        """Where a (bent) lane and a (bent) crossing intersect: (x, y)."""
        y = yc
        for _ in range(6):
            x = _part(lane, y, y, True)[0][0]
            y = _part(cross, x, x, False)[0][1]
        return x, y
    (xl, yl), (xf, yf) = meet(L[last], cf, yc_first), meet(L[first], cf, yc_first)
    # the second crossing ends at the 3rd lane, in the open middle of the arena (not in a corner pocket or facing
    # a wall: the exit takes over from there, 2026-12-11 green start got wedged at the end of the last lane)
    (xf2, yf2), (xl2, yl2) = meet(L[first], cs, yc_second), meet(L[order[2]], cs, yc_second)
    route += _part(L[last], ys, yl, True)                           # 4th lane to the far crossing
    route += _part(cf, xl, xf, False)                                # crossing back to the first lane
    route += _part(L[first], yf, yf2, True)                          # along the first lane to the other crossing
    route += _part(cs, xf2, xl2, False)

    out = [route[0]]
    for q in route[1:]:
        if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) > 0.02:
            out.append(q)
    return out


def simplify(poly, tol=0.04):
    """Douglas-Peucker: drop points within tol of the line through their neighbours (fewer, longer segments so
    the turning arcs fit)."""
    P = np.array(poly, float)

    def rec(i, j):
        a, b = P[i], P[j]
        ab = b - a
        n = np.hypot(*ab)
        if j <= i + 1 or n < 1e-9:
            return [i]
        d = np.abs(ab[0] * (P[i + 1:j, 1] - a[1]) - ab[1] * (P[i + 1:j, 0] - a[0])) / n
        k = int(np.argmax(d))
        if d[k] <= tol:
            return [i]
        return rec(i, i + 1 + k) + rec(i + 1 + k, j)
    keep = rec(0, len(P) - 1) + [len(P) - 1]
    return [tuple(P[i]) for i in keep]


def drive_sim(poly, step=0.03, look=0.55):
    """Pure pursuit along the polyline with curvature limited to 1/R (the car cannot turn tighter): the path the
    car would really drive. Returns [(x, y, heading)] of the rear axle."""
    P = np.array(poly, float)
    seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]

    def point_at(s):
        s = min(max(s, 0), total)
        i = min(int(np.searchsorted(cum, s, side='right')) - 1, len(seg) - 1)
        t = (s - cum[i]) / seg[i] if seg[i] > 0 else 0
        return P[i] + t * (P[i + 1] - P[i])
    x, y = P[0]
    th = math.atan2(P[1][1] - P[0][1], P[1][0] - P[0][0])
    s_prog, out = 0.0, [(x, y, th)]
    for _ in range(int(total / step * 3)):
        # progress = closest point within a window ahead
        win = np.linspace(s_prog, min(s_prog + 0.5, total), 26)
        pts = np.array([point_at(v) for v in win])
        s_prog = win[int(np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))]
        if total - s_prog < 0.05 and math.hypot(P[-1][0] - x, P[-1][1] - y) < 0.1:
            break
        gx, gy = point_at(s_prog + look)
        a = wrap(math.atan2(gy - y, gx - x) - th)
        d = max(math.hypot(gx - x, gy - y), 1e-3)
        k = max(-1 / R, min(1 / R, 2 * math.sin(a) / d))
        th += k * step
        x += step * math.cos(th)
        y += step * math.sin(th)
        out.append((x, y, th))
    return out


DROPPED = []
VARIANT = {}


def fillet(poly, step=0.05):
    """Sample a polyline with every corner replaced by an arc of radius R. A corner whose segments are too short
    for its arc is dropped (its neighbours joined directly) and the result checked by clearance like the rest.
    Returns [(x, y, heading)]."""
    P0 = [np.array(p, float) for p in poly]
    while True:
        arcs, bad, T, turns = [], None, [0.0], [0.0]
        for i in range(1, len(P0) - 1):
            u, v = P0[i] - P0[i - 1], P0[i + 1] - P0[i]
            u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
            turn = math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v))
            t = R * math.tan(abs(turn) / 2)
            T.append(t)
            turns.append(abs(turn))
            arcs.append((P0[i] - u * t, u, turn, P0[i] + v * t))
        T.append(0.0)
        turns.append(0.0)
        for i in range(len(P0) - 1):              # segment i -> i+1 must hold both arcs' tangents
            if T[i] + T[i + 1] > np.linalg.norm(P0[i + 1] - P0[i]) + 1e-6:
                j = i if (0 < i and (i + 1 == len(P0) - 1 or turns[i] <= turns[i + 1])) else i + 1
                bad = (j, turns[j])
                break
        if bad is None:
            break
        DROPPED.append((round(float(P0[bad[0]][0]), 2), round(float(P0[bad[0]][1]), 2),
                        round(math.degrees(bad[1]))))
        del P0[bad[0]]
    out = []
    cur = P0[0].copy()
    heading = math.atan2(P0[1][1] - P0[0][1], P0[1][0] - P0[0][0])

    def line(a, b, th):
        n = max(1, int(np.linalg.norm(b - a) / step))
        for k in range(n):
            q = a + (b - a) * k / n
            out.append((q[0], q[1], th))
    for a0, u, turn, a1 in arcs:
        line(cur, a0, heading)
        sgn = 1 if turn > 0 else -1
        centre = a0 + sgn * R * np.array([-u[1], u[0]])
        ang0 = math.atan2(a0[1] - centre[1], a0[0] - centre[0])
        n = max(2, int(abs(turn) * R / step))
        for k in range(n):
            ang = ang0 + turn * k / n
            out.append((centre[0] + R * math.cos(ang), centre[1] + R * math.sin(ang), heading + turn * k / n))
        heading += turn
        cur = a1
    line(cur, P0[-1], heading)
    out.append((P0[-1][0], P0[-1][1], heading))
    return out


def outline():
    pts = []
    for i in range(9):
        x = -REAR + (FRONT + REAR) * i / 8
        pts += [(x, HALF), (x, -HALF)]
    for j in range(1, 6):
        y = -HALF + 2 * HALF * j / 6
        pts += [(-REAR, y), (FRONT, y)]
    return pts


OUT = outline()


def clearance(x, y, th):
    c, s = math.cos(th), math.sin(th)
    worst = 9.0
    for bx, by in OUT:
        px, py = x + bx * c - by * s, y + bx * s + by * c
        ix, iy = int((px - ox) / res), H - 1 - int((py - oy) / res)
        if not (0 <= ix < W and 0 <= iy < H):
            return 0.0
        worst = min(worst, dist[iy, ix])
    return worst


def start_pose(colour):
    """Rear-axle pose at the start: car centred on its square, facing along the long wall (as mission_node's
    start_yaw 'wall': blue/green face +y, yellow/red face -y)."""
    w = WP[colour]
    yaw = math.pi / 2 if w['y'] < 0 else -math.pi / 2
    back = (FRONT - REAR) / 2                       # rear axle is this far behind the middle of the car
    return w['x'] - back * math.cos(yaw), w['y'] - back * math.sin(yaw), yaw


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def with_start(colour, poly):
    """Prefix the route with the start pose: straight ahead out of the square, then an S-bend onto the first
    lane (the lane's first stretch is skipped where the S-bend needs it). Picks the shortest lead-in whose
    arcs fit and whose first heading is the car's start heading."""
    sx, sy, syaw = start_pose(colour)
    hx, hy = math.cos(syaw), math.sin(syaw)
    del DROPPED[:]
    fillet(poly)
    usual = set(DROPPED)                       # small bends the route smooths over anyway
    # the lane's first stretch: points up to 1.5 m along, plus interpolated join points every 0.1 m
    dense, along = [poly[0]], 0.0
    for p0, p1 in zip(poly, poly[1:]):
        n = max(1, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 0.1))
        for i in range(1, n + 1):
            q = (p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n)
            along += math.hypot(q[0] - dense[-1][0], q[1] - dense[-1][1])
            dense.append(q)
            if along > 1.5:
                break
        if along > 1.5:
            break
    for ahead in (0.2, 0.3, 0.4, 0.5, 0.6):
        a = (sx + ahead * hx, sy + ahead * hy)
        for j, q in enumerate(dense):
            # join at q, then continue with the route from the first original point beyond it
            rest = [p for p in poly if math.hypot(p[0] - poly[0][0], p[1] - poly[0][1]) >
                    math.hypot(q[0] - poly[0][0], q[1] - poly[0][1]) + 0.05]
            k = poly.index(rest[0])
            cand = [(sx, sy), a, q] + poly[k:]
            del DROPPED[:]
            path = fillet(cand)
            if set(DROPPED) <= usual and abs(wrap(path[0][2] - syaw)) < math.radians(3):
                return cand
    raise ValueError('no lead-in fits from the %s start' % colour)


def build(colour):
    best = None
    for variant in (0, 1):
        poly = with_start(colour, simplify(corners(colour, variant), tol=0.06))
        del DROPPED[:]
        path = fillet(poly)
        cl = [clearance(*q) for q in path]
        if best is None or min(cl) > min(best[1]) + 0.02:
            best = (path, cl, variant, list(DROPPED))
    path, cl, variant, dropped = best
    DROPPED[:] = dropped
    VARIANT[colour] = variant
    # plan points: about every POINT_EVERY m, and the end
    pts, along = [], 0.0
    for i in range(1, len(path)):
        along += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        if along >= POINT_EVERY or i == len(path) - 1:
            pts.append(i)
            along = 0.0
    L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
    return path, cl, pts, L


def main():
    out_dir = os.path.join(SRC, 'config/plans_lanes')
    os.makedirs(out_dir, exist_ok=True)
    ok = True
    for colour in ('blue', 'yellow', 'green', 'red'):
        path, cl, idx, L = build(colour)
        worst = min(cl)
        bad = [i for i, c in enumerate(cl) if c < MARGIN]
        print('%-6s variant %d, length %.1f m, %d points, min body clearance %.2f m %s' % (
            colour, VARIANT[colour], L, len(idx), worst, 'OK' if not bad else '<-- %d samples below %.2f m, e.g. at (%.2f, %.2f)' % (
                len(bad), MARGIN, path[bad[0]][0], path[bad[0]][1])))
        ok &= not bad
        if DROPPED:
            print('       corners too tight for R, smoothed over (x, y, turn deg): %s' % DROPPED)
            del DROPPED[:]
        plan = {
            'frame_id': 'map', 'start_colour': colour, 'route': 'lanes',
            'assumptions': {'pose': 'rear_axle', 'turn_radius': R},
            'checks': {'path_length_m': round(L, 1), 'min_body_clearance_m': round(worst, 3), 'turn_radius_m': R},
            'pass_through': True,
            'viewpoints': [{'order': 0, 'x': round(path[0][0], 3), 'y': round(path[0][1], 3),
                            'yaw': round(path[0][2], 4)}] +
                          [{'order': k + 1, 'x': round(path[i][0], 3), 'y': round(path[i][1], 3),
                            'yaw': round(path[i][2], 4)} for k, i in enumerate(idx)],
            'exploration_path': [[round(x, 3), round(y, 3), round(wrap(th), 4)] for x, y, th in path],
            'exit_paths': {},
        }
        json.dump(plan, open(os.path.join(out_dir, 'plan_start_%s.json' % colour), 'w'))
    draw(out_dir)
    return 0 if ok else 1


def draw(out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SQ = {'red': '#e5484d', 'blue': '#3b82f6', 'green': '#22c55e', 'yellow': '#eab308'}
    box = [(-REAR, -HALF), (FRONT, -HALF), (FRONT, HALF), (-REAR, HALF), (-REAR, -HALF)]
    fig, axs = plt.subplots(2, 2, figsize=(15, 20))
    for ax, colour in zip(axs.flat, ('yellow', 'red', 'blue', 'green')):
        path, cl, idx, L = build(colour)
        ax.imshow(img, cmap='gray', extent=[ox, ox + W * res, oy, oy + H * res], vmin=0, vmax=255,
                  interpolation='nearest')
        for c, w in WP.items():
            sw, sh = w.get('square_size_m', [0.9, 0.9])
            ax.add_patch(plt.Rectangle((w['x'] - sw / 2, w['y'] - sh / 2), sw, sh, color=SQ[c],
                                       alpha=0.75 if c == colour else 0.3, lw=0))
            ax.text(w['x'], w['y'] + (0.75 if w['y'] < 0 else -0.75), c + (' (START)' if c == colour else ''),
                    ha='center', va='center', fontsize=10, weight='bold')
        xs, ys = [q[0] for q in path], [q[1] for q in path]
        sc = ax.scatter(xs, ys, c=np.minimum(cl, 0.4), cmap='RdYlGn', vmin=0, vmax=0.4, s=7, zorder=3)
        # direction arrows every ~1 m
        for i in range(10, len(path) - 2, 20):
            ax.annotate('', xy=(xs[i + 2], ys[i + 2]), xytext=(xs[i], ys[i]), zorder=4,
                        arrowprops=dict(arrowstyle='-|>', color='black', lw=1.3, mutation_scale=16))
        # route points (what the mission drives through), numbered in order
        for k, i in enumerate(idx):
            ax.plot(xs[i], ys[i], 'o', ms=13, mfc='white', mec='black', zorder=5)
            ax.text(xs[i], ys[i], str(k + 1), ha='center', va='center', fontsize=7, weight='bold', zorder=6)
        # car at the start (rear axle on the path start) and at the end
        for q, col in ((path[0], '#1d4ed8'), (path[-1], '#6b7280')):
            c, s_ = math.cos(q[2]), math.sin(q[2])
            ax.fill([q[0] + bx * c - by * s_ for bx, by in box], [q[1] + bx * s_ + by * c for bx, by in box],
                    color=col, alpha=0.85, zorder=6)
        ax.text(path[-1][0], path[-1][1] - 0.45, 'end', ha='center', fontsize=9, color='#374151', weight='bold')
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-5.2, 4.9)
        ax.set_aspect('equal')
        ax.set_title('Start %s: %.0f m, %d route points\nturn radius %.2f m, closest %.2f m to obstacles'
                     % (colour.upper(), L, len(idx), R, min(cl)), fontsize=11)
    fig.colorbar(sc, ax=axs, shrink=0.4, label='car body clearance to the map (m)')
    out = os.path.expanduser('~/sar_reports/lane_route.png')
    plt.savefig(out, dpi=80, bbox_inches='tight')
    print(out)


if __name__ == '__main__':
    sys.exit(main())
