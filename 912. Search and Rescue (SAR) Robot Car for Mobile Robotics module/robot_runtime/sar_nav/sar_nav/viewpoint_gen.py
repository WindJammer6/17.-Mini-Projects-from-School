"""Offline tool: choose camera viewpoints that together see every side of every obstacle.

Targets are boards leaned against the fixed obstacles, on an unknown side. So each obstacle
gets N "faces" (directions it could be seen from). A viewpoint (x, y, yaw) covers a face if
  * it is within [min_range, max_range] of the obstacle,
  * it stands on that face's side (within +-face_half_angle of the face normal),
  * the obstacle centre is inside the camera's horizontal field of view,
  * the line of sight is not blocked by another obstacle.
A greedy set cover then picks few viewpoints covering all faces.

Usage:
  ros2 run sar_nav viewpoint_gen --map maps/map.yaml --out config/viewpoints.yaml --png viewpoints.png
"""
import argparse
import math
from collections import deque

import numpy as np
import yaml

from sar_nav.grid import (Planner, distance_field, load_map_yaml, write_png, grid_to_rgb, draw_disc, draw_line)


def find_obstacles(grid, min_area_m2, max_extent_m, min_free_ring, min_unknown_dist_m=0.0):
    occ = grid.occ == 100
    h, w = occ.shape
    unk_r = int(math.ceil(min_unknown_dist_m / grid.res)) if min_unknown_dist_m > 0 else 0
    unk_dist = distance_field(grid.occ == -1, unk_r) if unk_r else None
    seen = np.zeros_like(occ)
    obstacles = []
    for iy in range(h):
        for ix in range(w):
            if not occ[iy, ix] or seen[iy, ix]:
                continue
            q = deque([(ix, iy)])
            seen[iy, ix] = True
            cells = []
            while q:
                cx, cy = q.popleft()
                cells.append((cx, cy))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and occ[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((nx, ny))
            xs = np.array([c[0] for c in cells])
            ys = np.array([c[1] for c in cells])
            area = len(cells) * grid.res ** 2
            extent = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * grid.res
            # ring of cells just outside the blob: interior obstacles are surrounded by free space
            ring = set()
            for cx, cy in cells:
                for dx in (-2, 0, 2):
                    for dy in (-2, 0, 2):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and not occ[ny, nx]:
                            ring.add((nx, ny))
            free_frac = (sum(1 for c in ring if grid.occ[c[1], c[0]] == 0) / float(len(ring))) if ring else 0.0
            if area < min_area_m2 or extent > max_extent_m or free_frac < min_free_ring:
                continue
            # wall fragments sit at the edge of the scanned area, next to unknown space
            if unk_dist is not None and float(unk_dist[ys, xs].min()) <= unk_r:
                continue
            x, y = grid.cell_to_world(float(xs.mean()), float(ys.mean()))
            # radius: farthest cell from the centroid
            r = float(np.max(np.hypot(xs - xs.mean(), ys - ys.mean()))) * grid.res + grid.res
            obstacles.append({'id': len(obstacles), 'x': round(x, 3), 'y': round(y, 3), 'radius': round(r, 3),
                              'area_m2': round(area, 3), 'cells': set(cells)})
    return obstacles


def los_clear(grid, blocked, a, b, ignore_cells, stop_dist_m):
    """True if the segment a->b crosses no blocked cell other than the target obstacle's own cells,
    ignoring the last `stop_dist_m` before b."""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(int(L / (grid.res * 0.5)), 1)
    for i in range(n + 1):
        t = i / float(n)
        if L * (1 - t) < stop_dist_m:
            break
        ix, iy = grid.world_to_cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        if not grid.inside(ix, iy):
            return False
        if blocked[iy, ix] and (ix, iy) not in ignore_cells:
            return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--map', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--png', default='')
    ap.add_argument('--faces', type=int, default=8, help='board directions per obstacle (boards can face any way)')
    ap.add_argument('--view-angle', type=float, default=45.0,
                    help='max deg between the line of sight and a board normal (with 8 faces, worst case is '
                         'this + 22.5 deg off a real board)')
    ap.add_argument('--min-range', type=float, default=0.8, help='m, camera to board')
    ap.add_argument('--max-range', type=float, default=2.2,
                    help='m, camera to board: ~100 px tall boards on the 1280x720 ZED, where the CV model is reliable')
    ap.add_argument('--fov', type=float, default=70.0, help='usable horizontal FOV in deg (ZED2 ~100-110, keep margin)')
    ap.add_argument('--cam-offset', type=float, default=0.40, help='camera distance ahead of the control point (m)')
    ap.add_argument('--clearance', type=float, default=0.45, help='min distance from a viewpoint to any obstacle')
    ap.add_argument('--unknown-clearance', type=float, default=1.2,
                    help='min distance from a viewpoint to unscanned (grey) space')
    ap.add_argument('--grid-step', type=float, default=0.4)
    ap.add_argument('--yaw-steps', type=int, default=16)
    ap.add_argument('--min-area', type=float, default=0.03)
    ap.add_argument('--max-extent', type=float, default=2.0)
    ap.add_argument('--min-free-ring', type=float, default=0.7)
    ap.add_argument('--min-unknown-dist', type=float, default=0.9,
                    help='drop blobs closer than this to unknown space (wall fragments at the scan edge)')
    ap.add_argument('--exclude', default='', help='obstacle ids to ignore, comma separated')
    ap.add_argument('--add', action='append', default=[],
                    help='extra obstacle as --add=x0,y0,x1,y1 (map m): the occupied cells in that rectangle, '
                         'e.g. one joined to the wall. Repeatable.')
    a = ap.parse_args(argv)

    grid = load_map_yaml(a.map)
    planner = Planner(grid, lethal_m=0.2, inflate_m=a.clearance, soft_m=a.clearance + 0.2)
    blocked = grid.blocked_mask(True)
    obstacles = find_obstacles(grid, a.min_area, a.max_extent, a.min_free_ring, a.min_unknown_dist)
    excl = set(int(s) for s in a.exclude.split(',') if s.strip())
    obstacles = [o for o in obstacles if o['id'] not in excl]
    # Obstacles joined to the wall are not separate blobs; --add gives them as a rectangle whose
    # occupied cells are the obstacle.
    for rect in a.add:
        x0, y0, x1, y1 = [float(v) for v in rect.split(',')]
        (i0, j0), (i1, j1) = grid.world_to_cell(x0, y0), grid.world_to_cell(x1, y1)
        cells = set((ix, iy) for iy in range(j0, j1 + 1) for ix in range(i0, i1 + 1)
                    if grid.inside(ix, iy) and grid.occ[iy, ix] == 100)
        if not cells:
            raise SystemExit('--add %s: no occupied cells in that rectangle' % rect)
        xs = np.array([c[0] for c in cells], float)
        ys = np.array([c[1] for c in cells], float)
        x, y = grid.cell_to_world(float(xs.mean()), float(ys.mean()))
        r = float(np.max(np.hypot(xs - xs.mean(), ys - ys.mean()))) * grid.res + grid.res
        obstacles.append({'id': max([o['id'] for o in obstacles] + [-1]) + 1, 'x': round(x, 3), 'y': round(y, 3),
                          'radius': round(r, 3), 'area_m2': round(len(cells) * grid.res ** 2, 3), 'cells': cells})
    print('obstacles found: %d' % len(obstacles))
    for o in obstacles:
        print('  #%d  (%.2f, %.2f)  r=%.2f m  area=%.2f m2' % (o['id'], o['x'], o['y'], o['radius'], o['area_m2']))

    # Possible board placements: for each obstacle, `faces` directions; the board sits on the obstacle's
    # actual outline in that direction (march out from the centre to the first free cell) and faces outward.
    faces = []  # (obstacle index, normal angle, board x, board y)
    for oi, o in enumerate(obstacles):
        for k in range(a.faces):
            nrm = 2 * math.pi * k / a.faces
            r = 0.0
            while r < 3.0:
                ix, iy = grid.world_to_cell(o['x'] + r * math.cos(nrm), o['y'] + r * math.sin(nrm))
                if not grid.inside(ix, iy) or (ix, iy) not in o['cells'] and grid.occ[iy, ix] != 100:
                    break
                r += grid.res / 2
            r += 0.05
            faces.append((oi, nrm, o['x'] + r * math.cos(nrm), o['y'] + r * math.sin(nrm)))

    # candidate positions
    # keep viewpoints away from unscanned space: AMCL has little to match there
    ur = int(math.ceil(a.unknown_clearance / grid.res))
    unk = distance_field(grid.occ == -1, ur)
    cands = []
    x0, y0 = grid.cell_to_world(0, 0)
    x1, y1 = grid.cell_to_world(grid.w - 1, grid.h - 1)
    for x in np.arange(x0, x1, a.grid_step):
        for y in np.arange(y0, y1, a.grid_step):
            ix, iy = grid.world_to_cell(x, y)
            if planner.clearance_m(x, y) >= a.clearance and unk[iy, ix] > ur:
                cands.append((float(x), float(y)))
    print('candidate positions: %d' % len(cands))

    # A viewpoint (x, y, yaw) sees a board if, from the CAMERA (cam_offset ahead of the control point):
    # the board is within [min_range, max_range], inside the usable FOV, viewed within view_angle of
    # its normal (not too oblique to classify), and nothing blocks the line of sight.
    fov2 = math.radians(a.fov) / 2
    vmax = math.radians(a.view_angle)
    los_cache = {}
    options = []
    for pi, (x, y) in enumerate(cands):
        for k in range(a.yaw_steps):
            yaw = 2 * math.pi * k / a.yaw_steps - math.pi
            cx, cy = x + a.cam_offset * math.cos(yaw), y + a.cam_offset * math.sin(yaw)
            cov = set()
            for fi, (oi, nrm, bx, by) in enumerate(faces):
                d = math.hypot(bx - cx, by - cy)
                if d < a.min_range or d > a.max_range:
                    continue
                to_b = math.atan2(by - cy, bx - cx)
                if abs(math.atan2(math.sin(to_b - yaw), math.cos(to_b - yaw))) > fov2:
                    continue
                from_b = to_b + math.pi
                if abs(math.atan2(math.sin(from_b - nrm), math.cos(from_b - nrm))) > vmax:
                    continue
                key = (pi, k, fi)
                if key not in los_cache:
                    los_cache[key] = los_clear(grid, blocked, (cx, cy), (bx, by), obstacles[oi]['cells'], 0.25)
                if los_cache[key]:
                    cov.add(fi)
            if cov:
                options.append((x, y, yaw, cov))

    uncovered = set(range(len(faces)))
    coverable = set()
    for o in options:
        coverable |= o[3]
    impossible = uncovered - coverable
    uncovered &= coverable
    chosen = []
    while uncovered:
        best = max(options, key=lambda o: (len(o[3] & uncovered), -0.0))
        gain = best[3] & uncovered
        if not gain:
            break
        chosen.append(best)
        uncovered -= gain

    out = {'generated_by': 'sar_nav viewpoint_gen', 'map': a.map,
           'obstacles': [{'id': o['id'], 'x': o['x'], 'y': o['y'], 'radius': o['radius']} for o in obstacles],
           'viewpoints': []}
    for i, (x, y, yaw, cov) in enumerate(chosen):
        looked = sorted(set(faces[f][0] for f in cov))
        out['viewpoints'].append({'id': i, 'x': round(x, 3), 'y': round(y, 3), 'yaw': round(yaw, 3),
                                  'looks_at': [[obstacles[j]['x'], obstacles[j]['y']] for j in looked],
                                  'obstacle_ids': [obstacles[j]['id'] for j in looked]})
    with open(a.out, 'w') as f:
        f.write('# Generated viewpoints. Edit freely: x, y (m, map frame), yaw (rad, 0 = +x).\n')
        f.write('# looks_at = obstacle centres seen from here (used as the fallback target position).\n')
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None)
    print('viewpoints chosen: %d covering %d/%d obstacle faces' % (len(chosen), len(coverable & set(range(len(faces)))) , len(faces)))
    if impossible:
        bad = sorted(set((obstacles[faces[f][0]]['id'], round(math.degrees(faces[f][1]))) for f in impossible))
        print('faces no viewpoint can see (obstacle id, side deg): %s' % bad)

    if a.png:
        s = 3
        img = grid_to_rgb(grid, s)
        for (x, y, yaw, cov) in chosen:
            for f in cov:
                draw_line(img, grid, (x, y), (faces[f][2], faces[f][3]), (190, 190, 255), s)
        for o in obstacles:
            draw_disc(img, grid, o['x'], o['y'], 0.08, (255, 120, 0), s)
        for f in faces:
            draw_disc(img, grid, f[2], f[3], 0.03, (0, 170, 0), s)
        for (x, y, yaw, cov) in chosen:
            draw_line(img, grid, (x, y), (x + 0.6 * math.cos(yaw), y + 0.6 * math.sin(yaw)), (140, 40, 220), s)
            draw_disc(img, grid, x, y, 0.12, (140, 40, 220), s)
        write_png(a.png, img)
        print('preview: %s' % a.png)


if __name__ == '__main__':
    main()
