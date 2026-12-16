#!/usr/bin/env python3
"""Full coverage plan for one start colour, using planner.py (same folder).

planner.py's main() stops after choosing viewpoints. This runs the remaining steps from its docstring and
writes the same files as the original plan_start_red.json:
  6. open tour from the start pose (Dubins-length costs, solve_tour)
  7. legs between consecutive poses (plan_leg: Dubins, else hybrid A*, else via hubs)
  8. coverage achieved along the driven path + clearance + curvature checks
  9. exit leg from the final pose to each coloured square

Start pose = centre of the start square, facing the arena centre (same as exit_pose()).

Usage:
  MAP_DIR=<robot_map_package> python3 make_plan.py <colour> <out_dir>
  (robot_map_package = output of glb_to_map.py for the 2_12_2026 scan)
"""
import json
import math
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planner as P  # noqa: E402

# Optional overrides of planner.py's car assumptions (planner.py itself is left unchanged), e.g. the measured
# car (2026-12-04): PLAN_TURN_R=0.51 PLAN_ROBOT_R=0.265 PLAN_MARGIN=0.06 PLAN_CAM_FWD=0.185
for _env, _name in (('PLAN_TURN_R', 'MIN_TURN_R'), ('PLAN_ROBOT_R', 'ROBOT_RADIUS'),
                    ('PLAN_MARGIN', 'SAFETY_MARGIN'), ('PLAN_CAM_FWD', 'CAM_FORWARD')):
    if os.environ.get(_env):
        setattr(P, _name, float(os.environ[_env]))
P.INFLATE = P.ROBOT_RADIUS + P.SAFETY_MARGIN
print('car: turn radius %.3f, robot radius %.3f, margin %.3f (inflate %.3f), camera forward %.3f' % (
    P.MIN_TURN_R, P.ROBOT_RADIUS, P.SAFETY_MARGIN, P.INFLATE, P.CAM_FORWARD))


def curvature_max(pts):
    a = np.asarray(pts)
    ds = np.hypot(np.diff(a[:, 0]), np.diff(a[:, 1]))
    dth = np.abs((np.diff(a[:, 2]) + math.pi) % P.TWO_PI - math.pi)
    ok = ds > 1e-4
    return float((dth[ok] / ds[ok]).max()) if ok.any() else 0.0


def path_len(pts):
    a = np.asarray(pts)
    return float(np.hypot(np.diff(a[:, 0]), np.diff(a[:, 1])).sum())


def min_clear(pl, pts):
    a = np.asarray(pts)
    iy, ix = pl.g.w2g(a[:, 0], a[:, 1])
    return float(pl.dist[iy, ix].min())


def quick_tour(C, idx):
    """Nearest neighbour + 2-opt over the pose indices idx (idx[0] = start, fixed). For pruning only."""
    rest = list(idx[1:])
    t = [idx[0]]
    while rest:
        nxt = min(rest, key=lambda j: C[t[-1], j])
        t.append(nxt)
        rest.remove(nxt)
    L = lambda r: sum(C[r[i], r[i + 1]] for i in range(len(r) - 1))  # noqa: E731
    improved = True
    while improved:
        improved = False
        for i in range(1, len(t) - 1):
            for j in range(i + 1, len(t)):
                t2 = t[:i] + t[i:j + 1][::-1] + t[j + 1:]
                if L(t2) < L(t) - 1e-9:
                    t, improved = t2, True
    return t


class Legs(object):
    """plan_leg and the coverage seen along each leg, computed once per ordered pose pair."""

    def __init__(self, pl, names, T, poses):
        self.pl, self.names, self.T, self.poses = pl, names, T, poses
        self.legs, self.cov = {}, {}

    def leg(self, i, j):
        if (i, j) not in self.legs:
            pts, kind = self.pl.plan_leg(self.poses[i], self.poses[j])
            pts = None if pts is None else [tuple(map(float, p)) for p in pts]
            self.legs[(i, j)] = (pts, kind)
            self.cov[(i, j)] = (np.zeros(len(self.T), bool) if pts is None
                                else P.verify_path_coverage(self.pl, self.names, self.T, pts))
        return self.legs[(i, j)]

    def tour_cover(self, tour):
        c = np.zeros(len(self.T), bool)
        for a, b in zip(tour[:-1], tour[1:]):
            if self.leg(a, b)[0] is None:
                return None
            c |= self.cov[(a, b)]
        return c


def prune(C, legs, coverable, n):
    """Drop viewpoints whose faces the camera already sees while driving the rest of the route.
    Greedy: each round removes the viewpoint whose removal gives the shortest route that still covers every
    coverable face."""
    keep = list(range(n))
    tour = quick_tour(C, keep)
    while True:
        best = None
        for k in keep[1:]:
            sub = [i for i in keep if i != k]
            t = quick_tour(C, sub)
            c = legs.tour_cover(t)
            if c is None or not (c[coverable]).all():
                continue
            L = sum(C[t[i], t[i + 1]] for i in range(len(t) - 1))
            if best is None or L < best[0]:
                best = (L, k, t)
        if best is None:
            return keep, tour
        keep.remove(best[1])
        tour = best[2]
        print('  pruned a viewpoint -> %d left, tour cost %.1f m' % (len(keep) - 1, best[0]))


def exit_leg(pl, q0, colour):
    """Exit leg to exit_pose(); if that pose can't be reached, nearby poses on the square (other headings)."""
    g = pl.g
    x, y, yaw0 = P.exit_pose(g, colour)
    cands = [(x, y, yaw0)]
    for r in (0.0, 0.05, 0.1, 0.15):
        for a in np.linspace(0, P.TWO_PI, 8, endpoint=False) if r else [0.0]:
            for th in np.linspace(0, P.TWO_PI, 24, endpoint=False):
                cands.append((x + r * math.cos(a), y + r * math.sin(a), float(th)))
    cands.sort(key=lambda q: math.hypot(q[0] - x, q[1] - y) + 0.05 * abs(math.atan2(math.sin(q[2] - yaw0), math.cos(q[2] - yaw0))))
    for q in cands[:60]:
        if not pl.pose_free(np.array([q[0]]), np.array([q[1]]))[0]:
            continue
        r = pl.dubins_free(q0, q, 0.05)
        if r is not None:
            return r[1], 'dubins'
    for q in cands[:12]:
        if not pl.pose_free(np.array([q[0]]), np.array([q[1]]))[0]:
            continue
        pts, kind = pl.plan_leg(q0, q)
        if pts is not None:
            return pts, kind
    return None, 'fail'


def main(colour, out_dir):
    t0 = time.time()
    pl, names, T, vps, coverable = P.main(colour)
    g = pl.g
    start = P.exit_pose(g, colour)
    poses = [start] + list(vps)
    print('cost matrix over %d poses ... (%.0f s)' % (len(poses), time.time() - t0))
    C = P.cost_matrix(pl, poses)
    legs = Legs(pl, names, T, poses)
    print('pruning viewpoints covered along the route ... (%.0f s)' % (time.time() - t0))
    keep, _ = prune(C, legs, coverable, len(poses))
    sub = np.array(keep)
    order = P.solve_tour(C[np.ix_(sub, sub)], start=0)
    tour_idx = [keep[i] for i in order]
    if legs.tour_cover(tour_idx) is None or not legs.tour_cover(tour_idx)[coverable].all():
        tour_idx = quick_tour(C, keep)          # the full solver's order lost a leg / coverage: keep the checked one
    tour = [poses[i] for i in tour_idx]
    vps = tour[1:]

    path, kinds = [], []
    for a, b in zip(tour_idx[:-1], tour_idx[1:]):
        pts, kind = legs.leg(a, b)
        if pts is None:
            raise RuntimeError('no leg %s -> %s' % (poses[a], poses[b]))
        kinds.append(kind)
        path += pts if not path else pts[1:]
    print('legs: %s (%.0f s)' % ({k: kinds.count(k) for k in set(kinds)}, time.time() - t0))

    covered = P.verify_path_coverage(pl, names, T, path)
    checks = {
        'path_length_m': round(path_len(path), 1),
        'viewpoints': len(vps),
        'faces_covered': '%d/%d' % ((covered & coverable).sum(), coverable.sum()),
        'min_clearance_to_obstacle_m': round(min_clear(pl, path), 3),
        'max_curvature_1_per_m': round(curvature_max(path), 3),
        'curvature_limit': round(1 / P.MIN_TURN_R, 3),
        'exit_legs': {},
    }
    exits = {}
    for col in g.squares:
        pts, kind = exit_leg(pl, tour[-1], col)
        if pts is None:
            print('  exit %s: no leg' % col)
            continue
        pts = [tuple(map(float, p)) for p in pts]
        exits[col] = [[round(x, 3), round(y, 3), round(t, 4)] for x, y, t in pts]
        checks['exit_legs'][col] = {'kind': kind, 'length_m': round(path_len(pts), 1),
                                    'min_clearance_m': round(min_clear(pl, pts), 3)}

    out = {
        'frame_id': 'map',
        'start_colour': colour,
        'assumptions': {'robot_radius': P.ROBOT_RADIUS, 'safety_margin': P.SAFETY_MARGIN,
                        'min_turn_radius': P.MIN_TURN_R, 'camera_forward_offset': P.CAM_FORWARD,
                        'camera_hfov_deg': math.degrees(P.CAM_HFOV),
                        'camera_range': [P.CAM_MIN_RANGE, P.CAM_MAX_RANGE]},
        'checks': checks,
        'viewpoints': [{'order': i, 'x': round(p[0], 3), 'y': round(p[1], 3), 'yaw': round(p[2], 4)}
                       for i, p in enumerate(tour)],
        'exploration_path': [[round(x, 3), round(y, 3), round(t, 4)] for x, y, t in path],
        'exit_paths': exits,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'plan_start_%s.json' % colour), 'w') as f:
        json.dump(out, f)
    with open(os.path.join(out_dir, 'viewpoints_start_%s.yaml' % colour), 'w') as f:
        yaml.safe_dump({'frame_id': 'map', 'start': colour,
                        'poses': [{'x': v['x'], 'y': v['y'], 'yaw': v['yaw']} for v in out['viewpoints']]},
                       f, sort_keys=False)
    print('checks:', json.dumps(checks))
    print('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main(sys.argv[1].lower(), sys.argv[2])
