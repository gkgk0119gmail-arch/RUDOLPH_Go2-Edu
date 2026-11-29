"""Live 2.5D clearance map + creep-aware path planner for the HiPAN depth nav (NX: python 3.8, numpy 1.17, scipy 1.3).

The nav student only sees 4 m of depth and a goal clipped at 5 m: alone it wanders and gets stuck behind walls. This
module gives it a path: FAST-LIO /cloud_registered -> per-cell height histogram -> clearance classes -> Dijkstra with
the SAME cost as the sim reference paths (sim/go2_lab/nav_world.py plan_tasks) -> a carrot waypoint 2 m ahead, which
is what the nav teacher was trained on (PGCL sub-goals along a reference path).

Cell classes (heights above the floor; robot: standing passes a gap >= 0.51 m, fully crouched >= 0.31 m):
  BLOCK   ground obstacle in [step_max, 0.31) m, or overhead gap < 0.31 m
  CREEP   lowest overhead obstacle in [0.31, 0.51) m   (passable, costs more: the student has to crouch)
  FREE    floor seen, nothing below 0.51 m
  UNKNOWN never observed (allowed, with a cost: frontier goals lie there)
Noise cleaning (a raw FAST-LIO map has single-scan specks, the person walking behind the robot, edge mixed pixels):
  * a height bin counts as occupied only if >= min_scans different scans hit it (not >= N points of one scan)
  * obstacle blobs smaller than min_blob cells are dropped unless very confirmed
  * cells under the robot's own trajectory (body footprint) are forced free
"""
import math

import numpy as np

BLOCK, CREEP, FREE, UNKNOWN = 0, 1, 2, 3
GAP_STAND, GAP_CROUCH = 0.51, 0.31


class ClearanceGrid:
    def __init__(self, size_m=40.0, res=0.1, center_xy=(0.0, 0.0), floor_z=None, body_h=0.30, step_max=0.14,
                 top=1.0, bin_h=0.05, min_scans=3, min_blob=3, max_range=10.0, use_trail=True):
        self.res, self.n = res, int(round(size_m / res))
        self.x0, self.y0 = center_xy[0] - size_m / 2, center_xy[1] - size_m / 2
        self.floor_z, self.body_h, self.step_max, self.top, self.bin_h = floor_z, body_h, step_max, top, bin_h
        self.lo = 0.4  # bins from floor - lo to floor + top (room for the floor estimate's error)
        self.nb = int(round((top + self.lo) / bin_h))
        self.hits = np.zeros((self.n, self.n, self.nb), np.uint16)  # number of scans that hit each bin
        self.trail = np.zeros((self.n, self.n), bool)
        self.min_scans, self.min_blob, self.max_range = min_scans, min_blob, max_range
        self.use_trail = use_trail  # False (safety filter): a person may stand on the robot's old path
        # local floor: LIO z drifts (a saved 11-25 map: 0.5 m over the run) and the XT16 sees no floor within ~2 m,
        # so the floor comes from the robot itself (pose z - body height, or the feet by FK) on a 0.5 m grid,
        # nearest trajectory sample everywhere else
        self.fres, self.fn = 0.5, int(math.ceil(size_m / 0.5))
        self.fz = np.full((self.fn, self.fn), np.nan)
        self.fgrid, self._fdirty = None, True

    # ---------------------------------------------------------------------------------------------------- input
    def cell(self, x, y):
        return int((y - self.y0) / self.res), int((x - self.x0) / self.res)  # (row = y, col = x)

    def world(self, r, c):
        return self.x0 + (c + 0.5) * self.res, self.y0 + (r + 0.5) * self.res

    def floor_at(self, x, y):
        """Floor z at map points (arrays)."""
        if self.floor_z is not None:
            return np.full(np.shape(x), self.floor_z)
        if self._fdirty:
            from scipy import ndimage

            have = np.isfinite(self.fz)
            if not have.any():
                return np.full(np.shape(x), -self.body_h)
            _, (ii, jj) = ndimage.distance_transform_edt(~have, return_indices=True)
            self.fgrid, self._fdirty = self.fz[ii, jj], False
        r = np.clip(((np.asarray(y) - self.y0) / self.fres).astype(np.int64), 0, self.fn - 1)
        c = np.clip(((np.asarray(x) - self.x0) / self.fres).astype(np.int64), 0, self.fn - 1)
        return self.fgrid[r, c]

    def add_pose(self, x, y, z, yaw, floor_z=None):
        """Robot body pose (FAST-LIO body = IMU): floor sample (floor_z, else z - body_h) and trail (forced free)."""
        r, c = int((y - self.y0) / self.fres), int((x - self.x0) / self.fres)
        if 0 <= r < self.fn and 0 <= c < self.fn:
            f = z - self.body_h if floor_z is None else floor_z
            old = self.fz[r, c]
            self.fz[r, c] = f if not np.isfinite(old) else 0.8 * old + 0.2 * f
            self._fdirty = True
        c, s = math.cos(yaw), math.sin(yaw)
        for fx in np.arange(-0.30, 0.35, self.res / 2):
            for fy in np.arange(-0.12, 0.13, self.res / 2):
                r, cc = self.cell(x + c * fx - s * fy, y + s * fx + c * fy)
                if 0 <= r < self.n and 0 <= cc < self.n:
                    self.trail[r, cc] = True

    def add_scan(self, pts, sensor_xy=None, weight=1, per_point=False):
        """pts [N, 3] in the map frame; every (cell, height bin) hit by this scan gets +weight once
        (per_point=True: +1 per point, for an already merged map such as a saved PCD)."""
        if len(pts) == 0:
            return
        if sensor_xy is not None:
            d = np.hypot(pts[:, 0] - sensor_xy[0], pts[:, 1] - sensor_xy[1])
            pts = pts[d < self.max_range]
        r = ((pts[:, 1] - self.y0) / self.res).astype(np.int64)
        c = ((pts[:, 0] - self.x0) / self.res).astype(np.int64)
        b = ((pts[:, 2] - self.floor_at(pts[:, 0], pts[:, 1]) + self.lo) / self.bin_h).astype(np.int64)
        ok = (r >= 0) & (r < self.n) & (c >= 0) & (c < self.n) & (b >= 0) & (b < self.nb)
        key = (r[ok] * self.n + c[ok]) * self.nb + b[ok]
        flat = self.hits.reshape(-1)
        if per_point:
            cnt = np.bincount(key, minlength=flat.size)
            np.minimum(flat.astype(np.int64) + cnt, 65000, out=cnt)
            flat[:] = cnt.astype(np.uint16)
            return
        key = np.unique(key)
        flat[key] = np.minimum(flat[key].astype(np.int64) + weight, 65000).astype(np.uint16)
        return key

    def remove_scan(self, key, weight=1):
        """Undo add_scan (its returned keys): short-memory grids (safety_filter.py) forget scans after a few seconds."""
        flat = self.hits.reshape(-1)
        flat[key] = np.maximum(flat[key].astype(np.int64) - weight, 0).astype(np.uint16)

    # --------------------------------------------------------------------------------------------------- output
    def _occupied(self, r0, r1, c0, c1):
        """(cell, height bin) occupied: hit by >= min_scans different scans (terrain.TerrainMap adds free-space
        evidence on top)."""
        return self.hits[r0:r1, c0:c1] >= self.min_scans

    def classes(self, win=None):
        """Cell class + overhead gap (m, inf = none below `top`) for the window (r0, r1, c0, c1), default: all."""
        from scipy import ndimage

        r0, r1, c0, c1 = win if win is not None else (0, self.n, 0, self.n)
        n0, n1 = r1 - r0, c1 - c0
        occ = self._occupied(r0, r1, c0, c1)
        z0 = (np.arange(self.nb) + 0.5) * self.bin_h - self.lo  # bin centre above the trajectory floor
        # refine the floor per 1 m block from the points themselves: the lowest occupied bin within +-0.35 m of the
        # trajectory floor in each cell, block median (cells without floor points take their block's value)
        cand = occ & (np.abs(z0) <= 0.35)[None, None, :]
        low = np.where(cand.any(2), z0[cand.argmax(2)], np.nan)
        B = max(1, int(round(1.0 / self.res)))
        nb0, nb1 = int(math.ceil(n0 / B)), int(math.ceil(n1 / B))
        pad = np.full((nb0 * B, nb1 * B), np.nan)
        pad[:n0, :n1] = low
        blk = pad.reshape(nb0, B, nb1, B).transpose(0, 2, 1, 3).reshape(nb0, nb1, B * B)
        with np.errstate(all="ignore"):
            cnt = np.isfinite(blk).sum(2)
            med = np.where(cnt >= 3, np.nanmedian(np.where(cnt[..., None] >= 3, blk, 0.0), 2), 0.0)
        off = np.repeat(np.repeat(med, B, 0), B, 1)[:n0, :n1]
        z = z0[None, None, :] - off[..., None] - self.bin_h / 2  # [n, n, nb] bin bottom above the local floor
        floor_b = (occ & (z > -0.1) & (z < self.step_max * 0.6)).any(2)
        ground = (occ & (z >= self.step_max) & (z < GAP_CROUCH)).any(2)
        over = occ & (z >= GAP_CROUCH) & (z < self.top)
        first = np.where(over.any(2), over.argmax(2), -1)
        gap = np.where(first >= 0, np.take_along_axis(z, np.maximum(first, 0)[..., None], 2)[..., 0], np.inf)
        # noise: small, weakly confirmed blobs of ground obstacles
        lab, k = ndimage.label(ground, structure=np.ones((3, 3)))
        if k:
            size = np.bincount(lab.ravel())
            strong = ndimage.maximum(self.hits[r0:r1, c0:c1].max(2), lab, index=np.arange(k + 1))
            drop = (size < self.min_blob) & (strong < 4 * self.min_scans)
            drop[0] = False
            ground &= ~drop[lab]
        cls = np.full((n0, n1), UNKNOWN, np.int8)
        cls[floor_b | ground | np.isfinite(gap)] = FREE
        cls[np.isfinite(gap) & (gap < GAP_STAND)] = CREEP
        cls[ground | (gap < GAP_CROUCH)] = BLOCK
        tr = self.trail[r0:r1, c0:c1] if self.use_trail else np.zeros((n0, n1), bool)
        cls[tr] = np.where(np.isfinite(gap[tr]) & (gap[tr] < GAP_STAND), CREEP, FREE)
        return cls, gap


def plan(cls, start_rc, goal_rc, res=0.1, robot_r=0.22, unknown_cost=3.0, window_m=None):
    """Dijkstra on the 8-connected grid, cost like sim plan_tasks: 1 + 2*creep + 2*exp(-(d_obs - r)/0.3) (+unknown).
    Returns the path as [(r, c), ...] from start to goal, or None. The goal snaps to the nearest passable cell."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n0, n1 = cls.shape
    if window_m is not None:  # plan in a box around start and goal (speed on the NX)
        m = int(window_m / res)
        r0 = max(0, min(start_rc[0], goal_rc[0]) - m); r1 = min(n0, max(start_rc[0], goal_rc[0]) + m + 1)
        c0 = max(0, min(start_rc[1], goal_rc[1]) - m); c1 = min(n1, max(start_rc[1], goal_rc[1]) + m + 1)
    else:
        r0, r1, c0, c1 = 0, n0, 0, n1
    sub = cls[r0:r1, c0:c1]
    d_obs = ndimage.distance_transform_edt(sub != BLOCK) * res
    ok = d_obs >= robot_r
    s = (start_rc[0] - r0, start_rc[1] - c0)
    g = (goal_rc[0] - r0, goal_rc[1] - c0)
    ok[s] = True  # start from where we are even if the inflated map says otherwise
    if not ok[g]:  # snap the goal to the nearest passable cell
        rr, cc = np.nonzero(ok)
        if len(rr) == 0:
            return None
        i = np.argmin((rr - g[0]) ** 2 + (cc - g[1]) ** 2)
        g = (rr[i], cc[i])
    cost = 1.0 + 2.0 * (sub == CREEP) + unknown_cost * (sub == UNKNOWN) + 2.0 * np.exp(-np.maximum(d_obs - robot_r, 0) / 0.3)
    h, w = sub.shape
    idx = -np.ones((h, w), np.int64)
    idx[ok] = np.arange(ok.sum())
    rows, cols, wts = [], [], []
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = np.zeros_like(ok)
        rs = slice(0, h - dr)
        cs = slice(max(0, -dc), w - max(0, dc))
        a[rs, cs] = ok[rs, cs] & ok[dr:h, max(0, -dc) + dc:w - max(0, dc) + dc]
        i, j = np.nonzero(a)
        u, v = idx[i, j], idx[i + dr, j + dc]
        ww = math.hypot(dr, dc) * res * 0.5 * (cost[i, j] + cost[i + dr, j + dc])
        rows += [u, v]; cols += [v, u]; wts += [ww, ww]
    m = int(ok.sum())
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m)).tocsr()
    D, P = dijkstra(G, indices=idx[s], return_predecessors=True)
    gi = idx[g]
    if not np.isfinite(D[gi]):
        return None
    cells = np.argwhere(ok)
    path = [gi]
    while path[-1] != idx[s]:
        path.append(P[path[-1]])
    return [(int(cells[k][0]) + r0, int(cells[k][1]) + c0) for k in path[::-1]]


def carrot(path_xy, robot_xy, ahead=2.0):
    """The path point `ahead` metres (along the path) past the point nearest to the robot."""
    p = np.asarray(path_xy, float)
    i = int(np.argmin(np.hypot(p[:, 0] - robot_xy[0], p[:, 1] - robot_xy[1])))
    seg = np.hypot(*np.diff(p[i:], axis=0).T) if len(p) - i > 1 else np.zeros(0)
    acc = np.concatenate([[0.0], np.cumsum(seg)])
    j = i + int(np.searchsorted(acc, ahead))
    return tuple(p[min(j, len(p) - 1)])


class LivePlanner:
    """Background thread for run_hipan_nav.py: scans in, every `period` s classes + Dijkstra -> path and a carrot.

    push_scan(xyz) / set_pose(x, y, z, yaw, floor_z) from ROS callbacks (cheap); get() -> (carrot_xy or None, path_xy,
    age_s). The grid is a size_m square centred on the first pose."""

    def __init__(self, size_m=80.0, res=0.1, carrot_m=2.0, period=1.0, min_scans=3, window_m=8.0):
        import threading

        self.size_m, self.res, self.carrot_m, self.period, self.min_scans, self.window_m = (
            size_m, res, carrot_m, period, min_scans, window_m)
        self.grid, self.goal, self.pose = None, None, None
        self.scans, self.out, self.cls = [], (None, [], 0.0), None
        self.n_scans, self.plan_ms, self.fails, self.margin = 0, 0.0, 0, 0.22
        self.lock = threading.Lock()
        self.alive = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def set_pose(self, x, y, z, yaw, floor_z=None):
        with self.lock:
            self.pose = (x, y, z, yaw, floor_z)

    def set_goal(self, xy):
        with self.lock:
            self.goal = None if xy is None else (float(xy[0]), float(xy[1]))
            self.out = (None, [], 0.0)

    def push_scan(self, xyz):
        with self.lock:
            self.scans.append(xyz)
            del self.scans[:-5]  # keep up with 10 Hz: drop the oldest if the thread falls behind

    def get(self):
        import time

        with self.lock:
            c, p, t = self.out
        return c, p, (time.time() - t) if t else float("inf")

    def _run(self):
        import time

        last = 0.0
        while self.alive:
            with self.lock:
                scans, self.scans = self.scans, []
                pose, goal = self.pose, self.goal
            if pose is None:
                time.sleep(0.05)
                continue
            x, y, z, yaw, fz = pose
            if self.grid is None:
                self.grid = ClearanceGrid(size_m=self.size_m, res=self.res, center_xy=(x, y), min_scans=self.min_scans)
            g = self.grid
            g.add_pose(x, y, z, yaw, fz)
            for s in scans:
                g.add_scan(s, sensor_xy=(x, y))
                self.n_scans += 1
            if goal is None or time.time() - last < self.period:
                time.sleep(0.02)
                continue
            last = time.time()
            t0 = time.time()
            s_rc, g_rc = g.cell(x, y), g.cell(*goal)
            inside = all(0 <= v < g.n for v in s_rc + g_rc)
            path = None
            if inside:
                m = int(self.window_m / g.res)
                r0, r1 = max(0, min(s_rc[0], g_rc[0]) - m), min(g.n, max(s_rc[0], g_rc[0]) + m + 1)
                c0, c1 = max(0, min(s_rc[1], g_rc[1]) - m), min(g.n, max(s_rc[1], g_rc[1]) + m + 1)
                cls, _ = g.classes((r0, r1, c0, c1))
                self.cls, self.cls_off = cls, (r0, c0)
                for rr in (0.22, 0.15, 0.10):  # narrow spot / noise boxed the robot in: shrink the margin
                    sub = plan(cls, (s_rc[0] - r0, s_rc[1] - c0), (g_rc[0] - r0, g_rc[1] - c0), res=g.res, robot_r=rr)
                    if sub is not None:
                        break
                self.margin = rr
                path = None if sub is None else [(r + r0, c + c0) for r, c in sub]
            self.plan_ms = (time.time() - t0) * 1e3
            with self.lock:
                if path is None:
                    self.fails += 1
                    self.out = (None, [], time.time())
                else:
                    xy = [g.world(r, c) for r, c in path]
                    self.out = (carrot(xy, (x, y), self.carrot_m), xy, time.time())
