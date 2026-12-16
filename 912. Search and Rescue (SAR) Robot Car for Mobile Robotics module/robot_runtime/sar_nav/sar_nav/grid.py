"""Occupancy grid helpers: map loading, distance field, A*, line of sight, PNG output.

Pure numpy + stdlib so it runs on the Jetson (Foxy, Python 3.8) and on a PC.
Grid indexing follows ROS OccupancyGrid: grid[iy, ix], iy = 0 is the map origin row (bottom).
Cell values: 0 free, 100 occupied, -1 unknown.
"""
import heapq
import math
import os
import struct
import zlib

import numpy as np
import yaml


# --------------------------------------------------------------------------- loading
def _read_pgm(path):
    with open(path, 'rb') as f:
        data = f.read()
    tokens = []
    i = 0
    # header: magic, width, height, maxval (comments allowed)
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b'#':
            while data[i:i + 1] not in (b'\n', b''):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    i += 1  # single whitespace after maxval
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic != b'P5' or maxval > 255:
        raise ValueError('only binary 8-bit PGM (P5) supported: %s' % path)
    img = np.frombuffer(data[i:i + w * h], dtype=np.uint8).reshape(h, w)
    return img


def load_map_yaml(yaml_path):
    """Load a map_server style map. Returns GridMap."""
    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    img_path = meta['image']
    if not os.path.isabs(img_path):
        img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), img_path)
    img = _read_pgm(img_path).astype(np.float32)
    negate = int(meta.get('negate', 0))
    p = img / 255.0 if negate else (255.0 - img) / 255.0
    occ = np.full(img.shape, -1, dtype=np.int8)
    occ[p > float(meta.get('occupied_thresh', 0.65))] = 100
    occ[p < float(meta.get('free_thresh', 0.25))] = 0
    occ = np.flipud(occ).copy()  # image row 0 is the top; grid row 0 is the bottom
    origin = meta.get('origin', [0.0, 0.0, 0.0])
    return GridMap(occ, float(meta['resolution']), float(origin[0]), float(origin[1]))


def grid_from_msg(msg):
    info = msg.info
    occ = np.array(msg.data, dtype=np.int8).reshape(info.height, info.width)
    occ = np.where(occ < 0, -1, np.where(occ >= 50, 100, 0)).astype(np.int8)
    return GridMap(occ, info.resolution, info.origin.position.x, info.origin.position.y)


# --------------------------------------------------------------------------- map
class GridMap(object):
    def __init__(self, occ, resolution, origin_x, origin_y):
        self.occ = occ
        self.res = resolution
        self.ox = origin_x
        self.oy = origin_y
        self.h, self.w = occ.shape

    # coordinates
    def world_to_cell(self, x, y):
        return int(math.floor((x - self.ox) / self.res)), int(math.floor((y - self.oy) / self.res))

    def cell_to_world(self, ix, iy):
        return self.ox + (ix + 0.5) * self.res, self.oy + (iy + 0.5) * self.res

    def inside(self, ix, iy):
        return 0 <= ix < self.w and 0 <= iy < self.h

    def blocked_mask(self, unknown_is_blocked=True):
        if unknown_is_blocked:
            return self.occ != 0
        return self.occ == 100


# --------------------------------------------------------------------------- distance field
def _offsets(max_r):
    offs = []
    for dy in range(-max_r, max_r + 1):
        for dx in range(-max_r, max_r + 1):
            d2 = dx * dx + dy * dy
            if 0 < d2 <= max_r * max_r:
                offs.append((math.sqrt(d2), dx, dy))
    offs.sort()
    return offs


def distance_field(blocked, max_r):
    """Distance (in cells) from every cell to the nearest blocked cell, capped at max_r + 1.
    Cells outside the grid count as blocked."""
    h, w = blocked.shape
    cap = float(max_r) + 1.0
    dist = np.full((h, w), cap, dtype=np.float32)
    dist[blocked] = 0.0
    pad = max_r
    padded = np.pad(blocked, pad, mode='constant', constant_values=True)
    for d, dx, dy in _offsets(max_r):
        sub = padded[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
        np.minimum(dist, np.where(sub, np.float32(d), np.float32(cap)), out=dist)
    return dist


def stamp_points(dist, cells, max_r):
    """Add point obstacles (list of (ix, iy)) into an existing distance field, in place."""
    h, w = dist.shape
    r = max_r
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = np.sqrt(xx * xx + yy * yy).astype(np.float32)
    for ix, iy in cells:
        x0, x1 = max(ix - r, 0), min(ix + r + 1, w)
        y0, y1 = max(iy - r, 0), min(iy + r + 1, h)
        if x0 >= x1 or y0 >= y1:
            continue
        sub = disc[y0 - (iy - r):y1 - (iy - r), x0 - (ix - r):x1 - (ix - r)]
        np.minimum(dist[y0:y1, x0:x1], sub, out=dist[y0:y1, x0:x1])


# --------------------------------------------------------------------------- planning
class Planner(object):
    """8-connected A* on a distance field.

    lethal_m:   cells closer than this to an obstacle are never entered (except to escape the start)
    inflate_m:  cells closer than this get a heavy cost
    soft_m:     cells closer than this get a gradual cost (keeps the car mid-corridor)
    """

    def __init__(self, grid, lethal_m=0.22, inflate_m=0.38, soft_m=0.8, unknown_is_blocked=True):
        self.grid = grid
        self.lethal = lethal_m / grid.res
        self.inflate = inflate_m / grid.res
        self.soft = max(soft_m / grid.res, self.inflate + 1)
        self.max_r = int(math.ceil(self.soft)) + 1
        self.static_blocked = grid.blocked_mask(unknown_is_blocked)
        self.dist = distance_field(self.static_blocked, self.max_r)
        self.static_dist = self.dist.copy()

    def reset_dynamic(self):
        self.dist = self.static_dist.copy()

    def add_obstacles_world(self, pts):
        cells = []
        for x, y in pts:
            ix, iy = self.grid.world_to_cell(x, y)
            if self.grid.inside(ix, iy):
                cells.append((ix, iy))
        if cells:
            stamp_points(self.dist, cells, self.max_r)

    def clearance_m(self, x, y):
        ix, iy = self.grid.world_to_cell(x, y)
        if not self.grid.inside(ix, iy):
            return 0.0
        return float(self.dist[iy, ix]) * self.grid.res

    def cell_cost(self, d):
        if d < self.lethal:
            return None
        if d < self.inflate:
            return 1.0 + 20.0 * (self.inflate - d) / max(self.inflate - self.lethal, 1e-6)
        if d < self.soft:
            return 1.0 + 2.0 * (self.soft - d) / (self.soft - self.inflate)
        return 1.0

    def nearest_free(self, ix, iy, min_d=None, max_search=30):
        if min_d is None:
            min_d = self.inflate
        g = self.grid
        if g.inside(ix, iy) and self.dist[iy, ix] >= min_d:
            return ix, iy
        best = None
        for r in range(1, max_search + 1):
            for dy in range(-r, r + 1):
                for dx in (-r, r) if abs(dy) != r else range(-r, r + 1):
                    jx, jy = ix + dx, iy + dy
                    if g.inside(jx, jy) and self.dist[jy, jx] >= min_d:
                        d2 = dx * dx + dy * dy
                        if best is None or d2 < best[0]:
                            best = (d2, jx, jy)
            if best is not None:
                return best[1], best[2]
        return None

    def plan(self, start_xy, goal_xy):
        """Returns list of (x, y) world points from start to goal, or None."""
        g = self.grid
        sx, sy = g.world_to_cell(*start_xy)
        gc = self.nearest_free(*g.world_to_cell(*goal_xy))
        if gc is None or not g.inside(sx, sy):
            return None
        gx, gy = gc
        w, h = g.w, g.h
        dist = self.dist
        start = sy * w + sx
        goal = gy * w + gx
        INF = float('inf')
        gscore = {start: 0.0}
        came = {}
        closed = set()
        heap = [(0.0, start)]
        nbrs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
        start_d = dist[sy, sx]
        while heap:
            _, cur = heapq.heappop(heap)
            if cur == goal:
                break
            if cur in closed:
                continue
            closed.add(cur)
            cy, cx = divmod(cur, w)
            gcur = gscore[cur]
            cur_d = dist[cy, cx]
            for dx, dy, step in nbrs:
                nx, ny = cx + dx, cy + dy
                if nx < 0 or ny < 0 or nx >= w or ny >= h:
                    continue
                nd = float(dist[ny, nx])
                c = self.cell_cost(nd)
                if c is None:
                    # allow escaping from a start that is inside the lethal zone, as long as we move outward
                    if not (cur_d < self.lethal and start_d < self.lethal and nd >= cur_d and nd > 0):
                        continue
                    c = 40.0
                n = ny * w + nx
                ng = gcur + step * c
                if ng < gscore.get(n, INF):
                    gscore[n] = ng
                    came[n] = cur
                    hx, hy = gx - nx, gy - ny
                    heapq.heappush(heap, (ng + math.hypot(hx, hy), n))
        if goal not in came and goal != start:
            return None
        cells = [goal]
        while cells[-1] != start:
            cells.append(came[cells[-1]])
        cells.reverse()
        pts = [g.cell_to_world(c % w, c // w) for c in cells]
        pts[0] = tuple(start_xy)
        return self.smooth(pts)

    def line_clear(self, a, b, min_d=None):
        if min_d is None:
            min_d = self.inflate
        g = self.grid
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(int(L / (g.res * 0.5)), 1)
        for i in range(n + 1):
            t = i / float(n)
            ix, iy = g.world_to_cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if not g.inside(ix, iy) or self.dist[iy, ix] < min_d:
                return False
        return True

    def smooth(self, pts, spacing=0.1):
        if len(pts) <= 2:
            return resample(pts, spacing)
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.line_clear(pts[i], pts[j], min_d=self.soft * 0.75):
                j -= 1
            if j == i + 1:
                # nothing long is comfortably clear; fall back to the inflate threshold
                j2 = len(pts) - 1
                while j2 > i + 1 and not self.line_clear(pts[i], pts[j2]):
                    j2 -= 1
                j = j2
            out.append(pts[j])
            i = j
        return resample(out, spacing)


def resample(pts, spacing):
    if len(pts) < 2:
        return list(pts)
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(int(L / spacing), 1)
        for k in range(1, n + 1):
            t = k / float(n)
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return out


def path_length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


# --------------------------------------------------------------------------- PNG (no PIL needed)
def write_png(path, rgb):
    """rgb: HxWx3 uint8 array, row 0 = top of the image."""
    h, w, _ = rgb.shape
    raw = b''.join(b'\x00' + rgb[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)

    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)


def grid_to_rgb(grid, scale=1):
    img = np.full((grid.h, grid.w, 3), 205, dtype=np.uint8)
    img[grid.occ == 0] = (255, 255, 255)
    img[grid.occ == 100] = (0, 0, 0)
    img = np.flipud(img)
    if scale > 1:
        img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    return img.copy()


def draw_disc(img, grid, x, y, r_m, color, scale=1):
    ix, iy = grid.world_to_cell(x, y)
    px, py = ix * scale + scale // 2, (grid.h - 1 - iy) * scale + scale // 2
    r = max(int(r_m / grid.res * scale), 1)
    H, W, _ = img.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r and 0 <= px + dx < W and 0 <= py + dy < H:
                img[py + dy, px + dx] = color


def draw_line(img, grid, a, b, color, scale=1):
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(int(L / (grid.res / scale * 0.5)), 1)
    H, W, _ = img.shape
    for i in range(n + 1):
        t = i / float(n)
        ix, iy = grid.world_to_cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        px, py = ix * scale + scale // 2, (grid.h - 1 - iy) * scale + scale // 2
        if 0 <= px < W and 0 <= py < H:
            img[py, px] = color
