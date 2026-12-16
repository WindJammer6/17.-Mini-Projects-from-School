"""Forward-only path planner for a car that should not reverse (2026-12-08).

Searches over drivable motions only: short forward arcs (full left, straight, full right) at a turning radius the
car can really follow, so every path can be driven without stopping or backing up, and it ends at the goal already
facing the goal heading (within a tolerance). Collision: the car body (as three circles along the rear axle ->
front bumper line) must keep `clear_m` from the planner's distance field (map + obstacles stamped in it).

Heading is kept on a lattice (n_head bins); each turning arc turns exactly one bin, so primitives can be
precomputed per heading. Position stays continuous. Heuristic: obstacle-aware 2D distance (Dijkstra from the goal).
"""
import heapq
import math

import numpy as np


class ForwardPlanner:
    def __init__(self, planner, body_front=0.33, body_rear=0.06, half_width=0.18, clear_m=0.04,
                 turn_radius=0.65, n_head=16, xy_res=0.1, sample=0.05):
        self.p = planner                      # grid.Planner: .grid, .dist (cells), .clearance_m()
        self.g = planner.grid
        self.n = n_head
        self.dth = 2 * math.pi / n_head
        self.R = turn_radius
        self.L = turn_radius * self.dth       # arc length that turns exactly one heading bin
        self.xy_res = xy_res
        # body as circles centred on the rear axle -> front line
        length = body_front + body_rear
        k = 3
        seg = length / k
        self.circ_x = np.array([-body_rear + seg * (i + 0.5) for i in range(k)])
        self.circ_r = math.hypot(seg / 2, half_width)
        self.need = self.circ_r + clear_m      # metres of clearance at every circle centre
        # primitives per heading bin: list of (dhead, end_dx, end_dy, sample points (m x 2) of circle centres)
        ns = max(2, int(math.ceil(self.L / sample)))
        self.prims = []
        for h in range(n_head):
            th0 = h * self.dth
            lst = []
            for turn in (-1, 0, 1):
                pts = []
                for i in range(1, ns + 1):
                    s = self.L * i / ns
                    if turn == 0:
                        x, y, th = s * math.cos(th0), s * math.sin(th0), th0
                    else:
                        a = turn * s / self.R
                        x = self.R * (math.sin(th0 + a) - math.sin(th0)) * turn
                        y = -self.R * (math.cos(th0 + a) - math.cos(th0)) * turn
                        th = th0 + a
                    for cx in self.circ_x:
                        pts.append((x + cx * math.cos(th), y + cx * math.sin(th)))
                path = []
                for i in range(1, ns + 1):
                    s = self.L * i / ns
                    if turn == 0:
                        path.append((s * math.cos(th0), s * math.sin(th0)))
                    else:
                        a = turn * s / self.R
                        path.append((self.R * (math.sin(th0 + a) - math.sin(th0)) * turn,
                                     -self.R * (math.cos(th0 + a) - math.cos(th0)) * turn))
                lst.append((turn, path[-1][0], path[-1][1], np.array(pts), np.array(path)))
            self.prims.append(lst)
        self.stacked = [np.concatenate([pr[3] for pr in lst]) for lst in self.prims]
        self.m = len(self.prims[0][0][3])
        self._h_cache = None
        self._pad = None

    # ---------------------------------------------------------------- helpers
    PAD = 40

    def _prepare(self):
        """padded copy of the distance field in metres (zeros outside), so lookups need no bounds checks"""
        g = self.g
        D = np.zeros((g.h + 2 * self.PAD, g.w + 2 * self.PAD))
        D[self.PAD:self.PAD + g.h, self.PAD:self.PAD + g.w] = self.p.dist * g.res
        self._pad = D

    def _clear3(self, h, x, y):
        """min clearance along each of the 3 primitives from (x, y) at heading bin h"""
        g = self.g
        P = self.stacked[h]
        ix = ((P[:, 0] + (x - g.ox)) / g.res).astype(np.int64) + self.PAD
        iy = ((P[:, 1] + (y - g.oy)) / g.res).astype(np.int64) + self.PAD
        # no bounds clipping needed: outside the map the field is 0, so the search never gets further out than
        # one primitive (0.26 m) beyond the map edge, well inside the PAD (2 m) border
        return self._pad[iy, ix].reshape(3, self.m).min(axis=1)

    def _clear_at(self, P):
        """distance-field clearance (m) at world points P (m x 2); outside the grid = 0"""
        g = self.g
        ix = np.floor((P[:, 0] - g.ox) / g.res).astype(np.int64)
        iy = np.floor((P[:, 1] - g.oy) / g.res).astype(np.int64)
        ok = (ix >= 0) & (iy >= 0) & (ix < g.w) & (iy < g.h)
        out = np.zeros(len(P))
        out[ok] = self.p.dist[iy[ok], ix[ok]] * g.res
        return out

    def body_clearance(self, x, y, th):
        P = np.array([(x + cx * math.cos(th), y + cx * math.sin(th)) for cx in self.circ_x])
        return float(self._clear_at(P).min())

    def _heuristic(self, goal_xy):
        """Dijkstra distance (m) from the goal over cells with enough clearance for the body's centre."""
        key = (round(goal_xy[0], 2), round(goal_xy[1], 2), id(self.p.dist), float(self.p.dist.sum()))
        if self._h_cache is not None and self._h_cache[0] == key:
            return self._h_cache[1]
        g = self.g
        free = self.p.dist * g.res >= self.need * 0.7
        H = np.full((g.h, g.w), np.inf)
        gx = int(math.floor((goal_xy[0] - g.ox) / g.res))
        gy = int(math.floor((goal_xy[1] - g.oy) / g.res))
        if not (0 <= gx < g.w and 0 <= gy < g.h):
            return None
        H[gy, gx] = 0.0
        heap = [(0.0, gy, gx)]
        nb = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
              (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
        w, h = g.w, g.h
        while heap:
            d, y, x = heapq.heappop(heap)
            if d > H[y, x]:
                continue
            for dx, dy, c in nb:
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and free[ny, nx]:
                    nd = d + c
                    if nd < H[ny, nx]:
                        H[ny, nx] = nd
                        heapq.heappush(heap, (nd, ny, nx))
        H *= g.res
        self._h_cache = (key, H)
        return H

    def adjust_goal(self, x, y, yaw, targets=(), max_back=0.8, max_range=2.6):
        """Move a viewpoint back along its viewing direction (so it still faces the same obstacle) until the car
        body has the planner's clearance there and can drive away forward. Returns (x, y, metres moved) or None."""
        if self._pad is None:
            self._prepare()
        h = int(round(yaw / self.dth)) % self.n
        c, s = math.cos(yaw), math.sin(yaw)
        k = 0.0
        while k <= max_back + 1e-9:
            for side in ((0.0,) if k == 0 else (0.0, 0.1, -0.1)):
                px, py = x - k * c - side * s, y - k * s + side * c
                if targets and min(math.hypot(tx - px, ty - py) for tx, ty in targets) > max_range:
                    continue
                if self.body_clearance(px, py, yaw) >= self.need and self.has_exit(px, py, h):
                    return px, py, math.hypot(px - x, py - y)
            k += 0.05
        return None

    def standoffs(self, x, y, yaw, targets=(), rmin=0.6, rmax=2.2, max_turn_deg=45, step_deg=15, n=6):
        """Other spots that look at the same target from about the same side (bearing within max_turn_deg of the
        original viewpoint's, rmin..rmax away), with body clearance and a forward exit. Best first: closest to the
        original side and distance. Returns [(x, y, yaw)]."""
        if self._pad is None:
            self._prepare()
        if targets:
            tx, ty = targets[0]
        else:
            tx, ty = x + 0.9 * math.cos(yaw), y + 0.9 * math.sin(yaw)
        b0 = math.atan2(y - ty, x - tx)
        r0 = min(max(math.hypot(x - tx, y - ty), rmin), rmax)
        cand = []
        for d in range(-max_turn_deg, max_turn_deg + 1, step_deg):
            b = b0 + math.radians(d)
            r = rmin
            while r <= rmax + 1e-9:
                px, py, pyaw = tx + r * math.cos(b), ty + r * math.sin(b), b + math.pi
                cost = abs(d) / step_deg * 0.3 + abs(r - r0)
                cand.append((cost, px, py, pyaw))
                r += 0.1
        cand.sort()
        out = []
        for cost, px, py, pyaw in cand:
            if any(math.hypot(px - qx, py - qy) < 0.3 for qx, qy, _ in out):
                continue
            if self.body_clearance(px, py, pyaw) < self.need:
                continue
            # line of sight: nothing on the map between here and (0.5 m short of) the target
            L = math.hypot(tx - px, ty - py) - 0.5
            if L > 0:
                k = np.arange(0.0, L, 0.05)
                P = np.stack([px + k * math.cos(pyaw), py + k * math.sin(pyaw)], 1)
                if len(P) and float(self._clear_at(P).min()) < 0.03:
                    continue
            h = int(round(pyaw / self.dth)) % self.n
            if not self.has_exit(px, py, h):
                continue
            out.append((px, py, math.atan2(math.sin(pyaw), math.cos(pyaw))))
            if len(out) >= n:
                break
        return out

    # ---------------------------------------------------------------- search
    def has_exit(self, x, y, h, dist=1.2, max_expand=600):
        """True if the car can drive forward from (x, y, heading bin h) to somewhere `dist` metres away: a goal
        pose must never be a dead end that only reversing gets out of."""
        if self._pad is None:
            self._prepare()
        seen = {(int(x / self.xy_res), int(y / self.xy_res), h)}
        stack = [(x, y, h)]
        n = 0
        while stack and n < max_expand:
            cx, cy, ch = stack.pop()
            n += 1
            cl3 = self._clear3(ch, cx, cy)
            for j, (turn, ex, ey, C, _) in enumerate(self.prims[ch]):
                if cl3[j] < self.need:
                    continue
                nx, ny, nh = cx + ex, cy + ey, (ch + turn) % self.n
                if math.hypot(nx - x, ny - y) >= dist:
                    return True
                k = (int(nx / self.xy_res), int(ny / self.xy_res), nh)
                if k not in seen:
                    seen.add(k)
                    stack.append((nx, ny, nh))
        return False

    def _exit_cached(self, x, y, h):
        k = (int(x / 0.05), int(y / 0.05), h)
        if k not in self._exit_cache:
            self._exit_cache[k] = self.has_exit(x, y, h)
        return self._exit_cache[k]

    def plan(self, start, goal_xy, goal_yaw=None, pos_tol=0.25, yaw_tol_deg=12.0, max_expand=15000,
             start_free_m=0.6, need_exit=True, weight=1.6):
        """start (x, y, th) of the rear axle. Returns (list of (x, y), final heading) or None.
        Near the start the body may be closer than `need` (the car can start next to a wall); there the clearance
        only has to stay above what it is at the start, minus 2 cm, for the first `start_free_m` of travel."""
        self._prepare()
        self._exit_cache = {}
        self.last_expanded = 0
        if goal_yaw is not None and need_exit:
            gh = int(round(goal_yaw / self.dth)) % self.n
            if not self.has_exit(goal_xy[0], goal_xy[1], gh):
                return None      # facing that way there, only reversing gets out: don't even try
        H = self._heuristic(goal_xy)
        if H is None:
            return None
        g = self.g
        sx, sy, sth = start
        h0 = int(round(sth / self.dth)) % self.n
        c0 = self.body_clearance(sx, sy, sth)
        yaw_tol = math.radians(yaw_tol_deg)

        def hval(x, y):
            ix = int(math.floor((x - g.ox) / g.res))
            iy = int(math.floor((y - g.oy) / g.res))
            if 0 <= ix < g.w and 0 <= iy < g.h:
                v = H[iy, ix]
                return v if np.isfinite(v) else math.hypot(goal_xy[0] - x, goal_xy[1] - y) + 3.0
            return 1e9

        def key(x, y, h):
            return (int(math.floor(x / self.xy_res)), int(math.floor(y / self.xy_res)), h)

        # node: (x, y, h, travelled, parent_index, turn)
        nodes = [(sx, sy, h0, 0.0, -1, 0)]
        best_g = {key(sx, sy, h0): 0.0}
        heap = [(weight * hval(sx, sy), 0.0, 0)]
        res = self.g.res
        expanded = 0
        while heap and expanded < max_expand:
            f, gc, idx = heapq.heappop(heap)
            x, y, h, trav, _, last_turn = nodes[idx]
            k = key(x, y, h)
            if gc > best_g.get(k, float('inf')) + 1e-9:
                continue
            expanded += 1
            if math.hypot(goal_xy[0] - x, goal_xy[1] - y) <= pos_tol:
                th = h * self.dth
                if (goal_yaw is None or abs(math.atan2(math.sin(th - goal_yaw), math.cos(th - goal_yaw))) <= yaw_tol) \
                        and (not need_exit or self._exit_cached(x, y, h)):
                    self.last_expanded = expanded
                    return self._extract(nodes, idx, start), th
            cl3 = self._clear3(h, x, y)
            lim = self.need if trav + self.L > start_free_m else min(self.need, c0 - 0.02)
            for j, (turn, ex, ey, C, _) in enumerate(self.prims[h]):
                cmin = float(cl3[j])
                if cmin < lim:
                    continue
                nx, ny = x + ex, y + ey
                nh = (h + turn) % self.n
                # cost: length, extra for turning and for switching turn direction, and for hugging obstacles
                cost = self.L * (1.0 + (0.15 if turn else 0.0) + (0.3 if turn != last_turn and turn and last_turn else 0.0))
                if cmin < 0.45:
                    cost += self.L * 1.5 * (0.45 - cmin) / 0.45
                ng = gc + cost
                nk = key(nx, ny, nh)
                if ng < best_g.get(nk, float('inf')):
                    best_g[nk] = ng
                    nodes.append((nx, ny, nh, trav + self.L, idx, turn))
                    heapq.heappush(heap, (ng + weight * hval(nx, ny), ng, len(nodes) - 1))
        self.last_expanded = expanded
        return None

    def _extract(self, nodes, idx, start):
        chain = []
        while idx > 0:
            chain.append(idx)
            idx = nodes[idx][4]
        chain.reverse()
        pts = [(start[0], start[1])]
        for i in chain:
            x, y, h, _, parent, turn = nodes[i]
            px, py, ph = nodes[parent][0], nodes[parent][1], nodes[parent][2]
            for t, ex, ey, _, path in self.prims[ph]:
                if t == turn:
                    pts += [(px + dx, py + dy) for dx, dy in path]
                    break
        return pts
