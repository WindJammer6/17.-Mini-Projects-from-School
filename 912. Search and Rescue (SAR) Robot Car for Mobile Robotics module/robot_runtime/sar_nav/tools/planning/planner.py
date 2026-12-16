#!/usr/bin/env python3
"""
Search-and-rescue coverage planner for a car-like robot with a front camera.

Pipeline
  1. Load Nav2 occupancy map, split it into inspectable obstacles / walls.
  2. Inflate by robot radius (unknown cells are treated as blocked).
  3. Sample "picture targets" all around every obstacle (a card can lie on any face).
  4. Generate candidate camera poses (x, y, heading) and compute which targets each
     can see (range + field-of-view + incidence angle + line of sight).
  5. Greedy set cover -> small set of viewpoints that sees every face of every obstacle.
  6. Order viewpoints (open TSP with Dubins-length costs, so heading matters).
  7. Connect with kinematically feasible paths: Dubins if collision-free, else Hybrid A*.
  8. Verify the coverage actually achieved *along the driven path* and the clearance.
  9. Pre-plan the exit leg from the final pose to each coloured exit square.

All numbers in ROBOT/CAMERA are ASSUMPTIONS - edit them to match your car.
"""
import heapq, json, math, sys, os, itertools
import numpy as np
import yaml
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

# ----------------------------------------------------------------------------
# PARAMETERS  (metres / radians, map frame)  -- EDIT THESE
# ----------------------------------------------------------------------------
ROBOT_RADIUS   = 0.22     # circumscribed radius of the car body
SAFETY_MARGIN  = 0.08     # extra clearance
MIN_TURN_R     = 0.45     # minimum turning radius (wheelbase / tan(max steer))
CAM_FORWARD    = 0.15     # camera is this far ahead of the pose reference point
CAM_HFOV       = math.radians(60)
CAM_MIN_RANGE  = 0.35     # closer than this the card is cut off / out of focus
CAM_MAX_RANGE  = 1.50     # farther than this the star is too small to classify
MAX_INCIDENCE  = math.radians(65)   # card must be viewed no more oblique than this
CARD_OFFSET    = 0.12     # card lies this far out from the obstacle face
HEAD_STEPS     = 24
POS_STEP       = 0.10

MAP_DIR = os.environ.get("MAP_DIR", "./robot_map_package")
OUT_DIR = os.environ.get("OUT_DIR", "./out")

INFLATE = ROBOT_RADIUS + SAFETY_MARGIN

# ----------------------------------------------------------------------------
# Map
# ----------------------------------------------------------------------------
class Grid:
    def __init__(self):
        meta = yaml.safe_load(open(f"{MAP_DIR}/occupancy_map/map.yaml"))
        self.res = meta["resolution"]
        self.ox, self.oy = meta["origin"][:2]
        im = np.array(Image.open(f"{MAP_DIR}/occupancy_map/map.pgm"))[::-1]  # y up
        self.H, self.W = im.shape
        self.occ = im < 50
        self.unk = (im > 100) & (im < 240)
        self.free = im >= 240
        wpf = yaml.safe_load(open(f"{MAP_DIR}/waypoints/waypoints.yaml"))
        wp = wpf["waypoints"]
        self.squares = {k: (v["x"], v["y"], v["square_size_m"]) for k, v in wp.items()}
        self.bounds = wpf["arena_inner_bounds"]          # inner faces of the arena walls
        b = self.bounds
        self.centre = ((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2)
        self.objects = yaml.safe_load(open(f"{MAP_DIR}/waypoints/obstacles.yaml"))["objects"]

    def w2g(self, x, y):
        return (np.floor((np.asarray(y) - self.oy) / self.res).astype(int),
                np.floor((np.asarray(x) - self.ox) / self.res).astype(int))

    def g2w(self, iy, ix):
        return (self.ox + (np.asarray(ix) + .5) * self.res,
                self.oy + (np.asarray(iy) + .5) * self.res)

    def inside(self, iy, ix):
        return (iy >= 0) & (iy < self.H) & (ix >= 0) & (ix < self.W)


def build(g):
    """Match the objects listed in obstacles.yaml to blobs of the occupancy grid.

    role 'inspect'   -> a pin-set is placed around it (a picture may lie against it)
    role 'avoid_only'-> stays in the map as an obstacle, but is not inspected
    """
    main_lab, n = ndi.label(g.free)
    sizes = ndi.sum(g.free, main_lab, range(1, n + 1))
    main = main_lab == (1 + int(np.argmax(sizes)))

    b = g.bounds
    xs, ys = g.g2w(np.arange(g.H)[:, None], np.arange(g.W)[None, :])
    inside = (xs > b["x0"]) & (xs < b["x1"]) & (ys > b["y0"]) & (ys < b["y1"])
    interior_occ = g.occ & inside                       # everything that is not the wall band
    lab, n = ndi.label(ndi.binary_dilation(interior_occ, iterations=2) & inside)
    # nearest labelled cell for every cell (to match each listed object to its blob)
    _, (ny, nx) = ndi.distance_transform_edt(lab == 0, return_indices=True)

    obstacles = []
    for rec in g.objects:
        if rec["role"] != "inspect":
            continue
        iy, ix = g.w2g(np.array([rec["centroid"][0]]), np.array([rec["centroid"][1]]))
        k = lab[ny[iy[0], ix[0]], nx[iy[0], ix[0]]]
        m = (lab == k) & g.occ
        iy2, ix2 = np.where(m)
        ext = max(np.ptp(ix2), np.ptp(iy2)) * g.res
        obstacles.append(dict(id=rec["id"], name=f"O{len(obstacles)+1}", mask=m, area=m.sum() * g.res ** 2,
                              centroid=tuple(rec["centroid"]), extent=float(ext), height=rec["max_height_m"]))
    ambiguous = []
    return obstacles, ambiguous, main


def inflate_map(g, r):
    blocked = g.occ | g.unk
    # unknown cells are blocked; also block anything not connected to main free region
    dist = ndi.distance_transform_edt(~blocked) * g.res
    return dist < r, dist


# ----------------------------------------------------------------------------
# Dubins (forward-only, car-like)
# ----------------------------------------------------------------------------
TWO_PI = 2 * math.pi
mod2pi = lambda a: a % TWO_PI


def dubins_words(q0, q1, rho):
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    D = math.hypot(dx, dy); d = D / rho
    th = mod2pi(math.atan2(dy, dx)) if D > 1e-9 else 0.0
    a = mod2pi(q0[2] - th); b = mod2pi(q1[2] - th)
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    cab = math.cos(a - b)
    out = []
    # LSL
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        t1 = math.atan2(cb - ca, d + sa - sb)
        out.append(("LSL", (mod2pi(-a + t1), math.sqrt(p2), mod2pi(b - t1))))
    # RSR
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        t1 = math.atan2(ca - cb, d - sa + sb)
        out.append(("RSR", (mod2pi(a - t1), math.sqrt(p2), mod2pi(-b + t1))))
    # LSR
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        t2 = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        out.append(("LSR", (mod2pi(-a + t2), p, mod2pi(-b + t2))))
    # RSL
    p2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        t2 = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        out.append(("RSL", (mod2pi(a - t2), p, mod2pi(b - t2))))
    # RLR
    tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(tmp) <= 1:
        p = mod2pi(TWO_PI - math.acos(tmp))
        t = mod2pi(a - math.atan2(ca - cb, d - sa + sb) + p / 2)
        out.append(("RLR", (t, p, mod2pi(a - b - t + p))))
    # LRL
    tmp = (6 - d * d + 2 * cab + 2 * d * (-sa + sb)) / 8
    if abs(tmp) <= 1:
        p = mod2pi(TWO_PI - math.acos(tmp))
        t = mod2pi(-a - math.atan2(ca - cb, d + sa - sb) + p / 2)
        out.append(("LRL", (t, p, mod2pi(b - a - t + p))))
    return out


def dubins_best(q0, q1, rho):
    best = None
    for w, (t, p, q) in dubins_words(q0, q1, rho):
        L = (t + p + q) * rho
        if best is None or L < best[0]:
            best = (L, w, (t, p, q))
    return best


def dubins_all(q0, q1, rho):
    """Every valid Dubins path, shortest first."""
    out = [((t + p + q) * rho, w, (t, p, q)) for w, (t, p, q) in dubins_words(q0, q1, rho)]
    return sorted(out, key=lambda r: r[0])


def dubins_sample(q0, word, params, rho, step=0.05):
    x, y, th = q0
    pts = [(x, y, th)]
    for typ, seg in zip(word, params):
        L = seg * rho
        n = max(1, int(math.ceil(L / step)))
        for _ in range(n):
            s = L / n
            if typ == "S":
                x += s * math.cos(th); y += s * math.sin(th)
            elif typ == "L":
                nth = th + s / rho
                x += rho * (math.sin(nth) - math.sin(th)); y += rho * (-math.cos(nth) + math.cos(th)); th = nth
            else:
                nth = th - s / rho
                x += rho * (-math.sin(nth) + math.sin(th)); y += rho * (math.cos(nth) - math.cos(th)); th = nth
            pts.append((x, y, th))
    return pts


# ----------------------------------------------------------------------------
# Planner
# ----------------------------------------------------------------------------
class Planner:
    def __init__(self):
        self.g = Grid()
        self.obstacles, self.ambiguous, self.main = build(self.g)
        self.blocked, self.dist = inflate_map(self.g, INFLATE)
        self.blocked_lowclear = self.blocked      # alias
        self._graph()
        self._make_hubs()

    # ---- roomy 'hub' poses: places a car can always get to and leave from ----
    def _make_hubs(self):
        b = self.g.bounds
        hubs = []
        for x in np.arange(b["x0"] + 0.5, b["x1"], 0.8):
            for y in np.arange(b["y0"] + 0.5, b["y1"], 0.8):
                iy, ix = self.g.w2g(np.array([x]), np.array([y]))
                if self.g.inside(iy, ix)[0] and self.dist[iy[0], ix[0]] >= INFLATE + 0.25 and self.main[iy[0], ix[0]]:
                    for th in np.linspace(0, TWO_PI, 8, endpoint=False):
                        hubs.append((float(x), float(y), float(th)))
        self.hubs = np.array(hubs)

    def dubins_free(self, q0, q1, step=0.1):
        """Shortest collision-free Dubins path (tries all six path types). -> (length, pts) or None"""
        for L, w, prm in dubins_all(q0, q1, MIN_TURN_R):
            pts = dubins_sample(q0, w, prm, MIN_TURN_R, step=step)
            if self.path_free(pts):
                return L, pts
        return None

    def approachable(self, p, n_try=60):
        """Can a forward-only car both ARRIVE at pose p and LEAVE it?  (checked against hubs)"""
        H = self.hubs
        order = np.argsort(np.hypot(H[:, 0] - p[0], H[:, 1] - p[1]))[:n_try]
        ok_in = ok_out = False
        for i in order:
            h = tuple(H[i])
            if not ok_in and self.dubins_free(h, p, 0.05):
                ok_in = True
            if not ok_out and self.dubins_free(p, h, 0.05):
                ok_out = True
            if ok_in and ok_out:
                return True
        return False

    # ---- collision -----------------------------------------------------
    def pose_free(self, x, y):
        iy, ix = self.g.w2g(x, y)
        ok = self.g.inside(iy, ix)
        res = np.zeros_like(ok)
        res[ok] = ~self.blocked[iy[ok], ix[ok]]
        return res

    def path_free(self, pts):
        a = np.asarray(pts)
        return bool(self.pose_free(a[:, 0], a[:, 1]).all())

    # ---- geodesic distance on inflated grid ---------------------------
    def _graph(self):
        g = self.g
        free = ~self.blocked
        idx = -np.ones(free.shape, int)
        idx[free] = np.arange(free.sum())
        rows, cols, w = [], [], []
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            a = free[max(0, -dy):g.H - max(0, dy), max(0, -dx):g.W - max(0, dx)]
            b = free[max(0, dy):, max(0, dx):][:a.shape[0], :a.shape[1]] if dx >= 0 else free[dy:, :g.W + dx][:a.shape[0], :a.shape[1]]
            if dx < 0:
                a = free[:g.H - dy, -dx:]
                ia = idx[:g.H - dy, -dx:]; ib = idx[dy:, :g.W + dx]
                b = free[dy:, :g.W + dx]
            else:
                ia = idx[:g.H - dy, :g.W - dx]; ib = idx[dy:, dx:]
                a = free[:g.H - dy, :g.W - dx]; b = free[dy:, dx:]
            m = a & b
            rows.append(ia[m]); cols.append(ib[m]); w.append(np.full(m.sum(), math.hypot(dy, dx) * g.res))
        r = np.concatenate(rows); c = np.concatenate(cols); ww = np.concatenate(w)
        n = free.sum()
        self.gidx = idx
        self.gmat = coo_matrix((np.r_[ww, ww], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()

    def reachable_from(self, x, y):
        iy, ix = self.g.w2g(np.array([x]), np.array([y]))
        s = self.gidx[iy[0], ix[0]]
        if s < 0:
            return None
        d = dijkstra(self.gmat, indices=s, limit=1e9)
        return d

    def geodesic_field(self, x, y):
        iy, ix = self.g.w2g(np.array([x]), np.array([y]))
        s = self.gidx[iy[0], ix[0]]
        if s < 0:
            return None
        d = dijkstra(self.gmat, indices=int(s))
        field = np.full(self.blocked.shape, np.inf)
        field[~self.blocked] = d
        return field

    # ---- targets (where a card might be) -------------------------------
    def make_targets(self, obstacles):
        g = self.g
        T = []
        for o in obstacles:
            m = o["mask"]
            sm = ndi.gaussian_filter(m.astype(float), 1.5)
            gy, gx = np.gradient(sm)
            bnd = m & ~ndi.binary_erosion(m)
            iy, ix = np.where(bnd)
            seen = set()
            for y, x in zip(iy, ix):
                key = (y // 2, x // 2)
                if key in seen:
                    continue
                seen.add(key)
                n = np.array([-gx[y, x], -gy[y, x]])
                nn = np.linalg.norm(n)
                if nn < 1e-9:
                    continue
                n /= nn
                sx, sy = g.g2w(y, x)
                T.append((o["name"], float(sx), float(sy), float(n[0]), float(n[1])))
        names = [t[0] for t in T]
        arr = np.array([t[1:] for t in T])
        return names, arr           # arr: sx, sy, nx, ny

    # ---- visibility ----------------------------------------------------
    def los_clear(self, c, t):
        """c,t: (M,2) arrays. True if straight segment crosses no occupied/unknown cell."""
        g = self.g
        d = t - c
        L = np.linalg.norm(d, axis=1)
        nstep = int(CAM_MAX_RANGE / (g.res * 0.5)) + 2
        ok = np.ones(len(c), bool)
        solid = g.occ | g.unk
        for k in range(1, nstep):
            f = np.minimum(k * g.res * 0.5 / np.maximum(L, 1e-9), 1.0)
            p = c + d * f[:, None]
            iy, ix = g.w2g(p[:, 0], p[:, 1])
            inside = g.inside(iy, ix)
            hit = np.zeros(len(c), bool)
            hit[inside] = solid[iy[inside], ix[inside]]
            hit[~inside] = True
            ok &= ~hit
        return ok

    def coverage(self, names, T, pos_xy, headings):
        """Return boolean cover[P, H, Ntargets]."""
        S = T[:, :2]; N = T[:, 2:4]
        tpos = S + CARD_OFFSET * N
        P = len(pos_xy); H = len(headings)
        cover = np.zeros((P, H, len(S)), bool)
        for h, th in enumerate(headings):
            cam = pos_xy + CAM_FORWARD * np.array([math.cos(th), math.sin(th)])
            v = tpos[None, :, :] - cam[:, None, :]
            dist = np.linalg.norm(v, axis=2)
            ang = np.arctan2(v[..., 1], v[..., 0]) - th
            ang = (ang + math.pi) % TWO_PI - math.pi
            vs = cam[:, None, :] - S[None, :, :]
            cosinc = (vs * N[None]).sum(2) / np.maximum(np.linalg.norm(vs, axis=2), 1e-9)
            m = (dist >= CAM_MIN_RANGE) & (dist <= CAM_MAX_RANGE) & (np.abs(ang) <= CAM_HFOV / 2) & (cosinc >= math.cos(MAX_INCIDENCE))
            pi, ti = np.where(m)
            if len(pi):
                clear = self.los_clear(cam[pi], tpos[ti])
                m2 = np.zeros_like(m)
                m2[pi[clear], ti[clear]] = True
                cover[:, h, :] = m2
        return cover

    # ---- viewpoint selection ------------------------------------------
    def select_viewpoints(self, names, T, banned=()):
        g = self.g
        headings = np.linspace(0, TWO_PI, HEAD_STEPS, endpoint=False)
        # candidate positions: free (inflated) cells on a lattice, near some target
        step = int(round(POS_STEP / g.res))
        iy, ix = np.mgrid[0:g.H:step, 0:g.W:step]
        iy, ix = iy.ravel(), ix.ravel()
        ok = ~self.blocked[iy, ix] & self.main[iy, ix]
        iy, ix = iy[ok], ix[ok]
        x, y = g.g2w(iy, ix)
        pos = np.c_[x, y]
        d = np.linalg.norm(pos[:, None, :] - T[None, :, :2], axis=2).min(1)
        near = d < CAM_MAX_RANGE + CAM_FORWARD
        pos = pos[near]
        print(f"  candidate positions: {len(pos)}  x headings {len(headings)}  x targets {len(T)}")
        cover = self.coverage(names, T, pos, headings)
        coverable = cover.any(axis=(0, 1))
        print(f"  targets coverable by at least one pose: {coverable.sum()}/{len(T)}")
        flat = cover.reshape(-1, len(T))
        # clearance bonus so the greedy prefers roomier poses on ties
        iy2, ix2 = g.w2g(pos[:, 0], pos[:, 1])
        clr = np.repeat(self.dist[iy2, ix2], len(headings))
        remaining = coverable.copy()
        chosen = []
        banned = set(banned)
        n_rej = 0
        while remaining.any():
            gain = (flat & remaining[None, :]).sum(1).astype(float)
            score = gain + 0.001 * clr
            if banned:
                score[list(banned)] = -1
            k = int(np.argmax(score))
            if gain[k] == 0 or score[k] < 0:
                break
            p, h = divmod(k, len(headings))
            if not self.approachable((float(pos[p, 0]), float(pos[p, 1]), float(headings[h]))):
                banned.add(k); n_rej += 1
                continue
            chosen.append(k)
            remaining &= ~flat[k]
        print(f"  rejected {n_rej} poses a forward-only car cannot drive into/out of")
        coverable = coverable & ~remaining
        print(f"  targets coverable once approachability is required: {coverable.sum()}/{len(T)}")
        # redundancy prune
        changed = True
        while changed:
            changed = False
            for k in list(chosen):
                rest = [c for c in chosen if c != k]
                if rest and flat[rest].any(0)[coverable].all():
                    chosen = rest; changed = True; break
        vps = []
        for k in chosen:
            p, h = divmod(k, len(headings))
            vps.append((float(pos[p, 0]), float(pos[p, 1]), float(headings[h])))
        return vps, coverable

    # ---- path between two poses ---------------------------------------
    def plan_leg(self, q0, q1, allow_hybrid=True):
        r = self.dubins_free(q0, q1, 0.05)
        if r is not None:
            return r[1], "dubins"
        if allow_hybrid:
            pts = self.hybrid_astar(q0, q1)
            if pts is not None:
                return pts, "hybrid"
        # last resort: q0 -> hub -> hub -> q1 (all simple Dubins legs through roomy hub poses)
        H = self.hubs
        def reachable_hubs(q, outgoing, want=8, tries=120):
            res = []
            for i in np.argsort(np.hypot(H[:, 0] - q[0], H[:, 1] - q[1]))[:tries]:
                h = tuple(H[i])
                r = self.dubins_free(q, h, 0.05) if outgoing else self.dubins_free(h, q, 0.05)
                if r is not None:
                    res.append((h, r[1]))
                    if len(res) >= want:
                        break
            return res
        outs, ins = reachable_hubs(q0, True), reachable_hubs(q1, False)
        for h1, p1 in outs:
            for h2, p2 in ins:
                if h1 == h2:
                    return p1 + p2[1:], "via_hub"
                m = self.dubins_free(h1, h2, 0.05)
                if m is not None:
                    return p1 + m[1][1:] + p2[1:], "via_hub"
        return None, "fail"

    def hybrid_astar(self, q0, q1, max_exp=20000):
        g = self.g
        field = self.geodesic_field(q1[0], q1[1])
        if field is None:
            return None
        STEP = 0.20
        kappas = [-1 / MIN_TURN_R, -0.5 / MIN_TURN_R, 0.0, 0.5 / MIN_TURN_R, 1 / MIN_TURN_R]
        n_h = 72

        def key(s):
            return (int(s[0] / 0.10), int(s[1] / 0.10), int((s[2] % TWO_PI) / TWO_PI * n_h))

        def hval(s):
            iy, ix = g.w2g(np.array([s[0]]), np.array([s[1]]))
            geo = field[iy[0], ix[0]] if g.inside(iy, ix)[0] else np.inf
            db = dubins_best(s, q1, MIN_TURN_R)
            dl = db[0] if db else 1e9
            return max(geo, math.hypot(q1[0] - s[0], q1[1] - s[1]))

        def arc(s, kap):
            x, y, th = s
            pts = []
            n = int(STEP / 0.05)
            ds = STEP / n
            for _ in range(n):
                if abs(kap) < 1e-9:
                    x += ds * math.cos(th); y += ds * math.sin(th)
                else:
                    nth = th + ds * kap
                    x += (math.sin(nth) - math.sin(th)) / kap
                    y += (-math.cos(nth) + math.cos(th)) / kap
                    th = nth
                pts.append((x, y, th))
            return pts

        open_ = [(hval(q0), 0.0, 0, q0)]
        parent = {key(q0): (None, [q0])}
        best_g = {key(q0): 0.0}
        cnt = itertools.count(1)
        exp = 0
        while open_ and exp < max_exp:
            f, gc, _, s = heapq.heappop(open_)
            k = key(s)
            if gc > best_g.get(k, 1e9) + 1e-9:
                continue
            exp += 1
            # analytic expansion (Dubins shot) towards the goal
            if exp % 5 == 0 or math.hypot(s[0] - q1[0], s[1] - q1[1]) < 3.0:
                db = dubins_best(s, q1, MIN_TURN_R)
                if db is not None:
                    pts = dubins_sample(s, db[1], db[2], MIN_TURN_R)
                    if self.path_free(pts):
                        out = []
                        kk = k
                        chain = []
                        while kk is not None:
                            pk, seg = parent[kk]
                            chain.append(seg)
                            kk = pk
                        for seg in reversed(chain):
                            out.extend(seg)
                        out.extend(pts[1:])
                        return out
            for kap in kappas:
                seg = arc(s, kap)
                if not self.path_free(seg):
                    continue
                ns = seg[-1]
                nk = key(ns)
                ng = gc + STEP * (1.0 + 0.15 * (abs(kap) > 0) + 0.2 * (abs(kap) * MIN_TURN_R > 0.9))
                if ng < best_g.get(nk, 1e9):
                    best_g[nk] = ng
                    parent[nk] = (k, seg)
                    heapq.heappush(open_, (ng + 1.2 * hval(ns), ng, next(cnt), ns))
        return None


# ----------------------------------------------------------------------------
# Tour ordering (open asymmetric TSP, Dubins-length costs)
# ----------------------------------------------------------------------------
def cost_matrix(pl, poses):
    n = len(poses)
    C = np.zeros((n, n))
    fields = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            r = pl.dubins_free(poses[i], poses[j], 0.1)
            if r is not None:
                C[i, j] = r[0]
                continue
            if j not in fields:
                fields[j] = pl.geodesic_field(poses[j][0], poses[j][1])
            f = fields[j]
            iy, ix = pl.g.w2g(np.array([poses[i][0]]), np.array([poses[i][1]]))
            geo = f[iy[0], ix[0]] if f is not None else np.inf
            C[i, j] = geo * 1.25 + 2.0 if np.isfinite(geo) else 1e4
    return C


def solve_tour(C, start=0):
    n = len(C)

    def tlen(t):
        return sum(C[t[i], t[i + 1]] for i in range(len(t) - 1))

    best = None
    rng = np.random.default_rng(0)
    for trial in range(40):
        rest = [i for i in range(n) if i != start]
        t = [start]
        if trial == 0:
            while rest:
                nxt = min(rest, key=lambda j: C[t[-1], j]); t.append(nxt); rest.remove(nxt)
        else:
            while rest:
                cand = sorted(rest, key=lambda j: C[t[-1], j])[:3]
                nxt = cand[rng.integers(len(cand))]; t.append(nxt); rest.remove(nxt)
        improved = True
        while improved:
            improved = False
            L = tlen(t)
            # 2-opt (with reversal) and or-opt, all evaluated exactly (asymmetric)
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    t2 = t[:i] + t[i:j + 1][::-1] + t[j + 1:]
                    l2 = tlen(t2)
                    if l2 < L - 1e-9:
                        t, L, improved = t2, l2, True
            for seglen in (1, 2, 3):
                for i in range(1, n - seglen + 1):
                    seg = t[i:i + seglen]; rem = t[:i] + t[i + seglen:]
                    for j in range(1, len(rem) + 1):
                        t2 = rem[:j] + seg + rem[j:]
                        l2 = tlen(t2)
                        if l2 < L - 1e-9:
                            t, L, improved = t2, l2, True; break
        if best is None or tlen(t) < tlen(best):
            best = t
    return best


# ----------------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------------
def verify_path_coverage(pl, names, T, path):
    cover_any = np.zeros(len(T), bool)
    pts = np.asarray(path)
    sub = pts[::2]                      # every 0.1 m
    for lo in range(0, len(sub), 400):
        chunk = sub[lo:lo + 400]
        ths = chunk[:, 2]
        for k in range(len(chunk)):
            c = chunk[k:k + 1, :2]
            cov = pl.coverage(names, T, c, [ths[k]])
            cover_any |= cov[0, 0]
    return cover_any


def exit_pose(g, col, start_xy=None):
    x, y, _ = g.squares[col]
    # arrive heading towards the arena centre (pointing out of the corner would
    # push the car against the wall); user can override
    cx, cy = g.centre
    return (x, y, math.atan2(cy - y, cx - x))


def main(start_colour="red"):
    pl = Planner()
    g = pl.g
    print("Required obstacles:")
    for o in pl.obstacles:
        print(f"  {o['name']}  centroid=({o['centroid'][0]:.2f},{o['centroid'][1]:.2f})  area={o['area']:.2f} m2  ext={o['extent']:.2f} m  height={o['height']:.2f} m")
    
    names, T = pl.make_targets(pl.obstacles)
    print(f"Target points around obstacles: {len(T)}")
    vps, coverable = pl.select_viewpoints(names, T)
    print(f"Selected viewpoints: {len(vps)}")
    return pl, names, T, vps, coverable


if __name__ == "__main__":
    main()
