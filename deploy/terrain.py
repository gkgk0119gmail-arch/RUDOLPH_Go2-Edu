"""Shared 2.5D terrain for exploration: one loop-closure-consistent, cleaned clearance grid for the path planner and the
search goal selector (NX: python 3.8, numpy 1.17, scipy 1.3).

    TerrainMap   : FAST-LIO scans attached to go2_pgo keyframes -> 0.1 m (cell, 5 cm height bin) hit / miss counts ->
                   clearance classes BLOCK / CREEP / FREE / UNKNOWN (clearance_map.ClearanceGrid rules)
    TerrainPlanner: drop-in for clearance_map.LivePlanner in run_hipan_nav.py that plans on the published terrain

Why keyframes: a scan added straight into a global grid keeps its drift forever; after a loop closure the corrected
map (/pgo/map) and the grid disagree and walls come out twice. Every scan is stored in the frame of the PGO keyframe that
was newest when it arrived; when go2_pgo moves keyframes (loop closure) the grid is rebuilt from the stores at the new
poses, so the terrain always matches the PGO map.

Noise cleaning (no phantom obstacles -> no detours, no blocked frontiers):
  1. multi-scan: a (cell, bin) is occupied only if >= min_scans different scans hit it (single-scan specks, edge pixels)
  2. free space: rays from the LiDAR to its points mark the (cell, bin)s they pass through (not the last 0.15 m);
     a bin is occupied only while hits >= carve_ratio * misses. Something that was there and is later seen through
     (a person walking by, a moved chair) fades; walls are never seen through.
  3. small weakly confirmed ground blobs are dropped, the robot's trail is free (ClearanceGrid.classes)
  4. the robot's own body is cropped from the scans (terrain_node.py), the floor is estimated per 1 m block
"""
import math
import threading
import time

import numpy as np

from clearance_map import BLOCK, CREEP, FREE, UNKNOWN, ClearanceGrid, carrot, plan

OCC_VALUES = np.array([100, 60, 0, -1], np.int8)          # OccupancyGrid encoding of BLOCK, CREEP, FREE, UNKNOWN


def decode(values):
    """OccupancyGrid data (100 / 60 / 0 / -1) -> classes."""
    v = np.asarray(values, np.int16)
    cls = np.full(v.shape, UNKNOWN, np.int8)
    cls[v == 0] = FREE
    cls[v == 60] = CREEP
    cls[v == 100] = BLOCK
    return cls


def _pack(q):
    q = q.astype(np.int64) + 32768
    return (q[:, 0] << 32) | (q[:, 1] << 16) | q[:, 2]


def _unpack(k):
    return np.stack([(k >> 32) & 0xFFFF, (k >> 16) & 0xFFFF, k & 0xFFFF], 1).astype(np.int64) - 32768


def _sum_keys(keys, counts):
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, weights=counts).astype(np.int64)


class TerrainMap(ClearanceGrid):
    def __init__(self, size_m=80.0, res=0.1, center_xy=(0.0, 0.0), body_h=0.30, min_scans=3, carve_ratio=0.5,
                 hit_cap=20, carve_every=2, max_rays=6000, ray_range=7.0, surface=0.2, mres=0.2, mz=0.1, **kw):
        super().__init__(size_m=size_m, res=res, center_xy=center_xy, body_h=body_h, min_scans=min_scans, **kw)
        self.miss = np.zeros_like(self.hits)
        self.carve_ratio, self.carve_every, self.max_rays, self.ray_range = carve_ratio, carve_every, max_rays, ray_range
        self.hit_cap, self.surface = hit_cap, surface   # hits counted up to hit_cap against misses; rays stop surface m short
        self.mres, self.mz = mres, mz
        self.carve_min_h = 0.10   # free-space evidence only >= 10 cm above the floor (ground obstacles start at 0.14)
        self.kf = {}          # k -> dict(pose=placed (x, y, z, yaw), hk, hn, mk, mn: stored keys / counts, pend lists)
        self.n_scan, self.n_rebuild = 0, 0
        self.bb = None        # observed window [r0, r1, c0, c1)
        self.rng = np.random.RandomState(0)

    # ------------------------------------------------------------------------------------------------ geometry
    @staticmethod
    def _to_local(p, pose):
        x, y, z, a = pose
        c, s = math.cos(a), math.sin(a)
        dx, dy = p[:, 0] - x, p[:, 1] - y
        return np.stack([c * dx + s * dy, -s * dx + c * dy, p[:, 2] - z], 1)

    @staticmethod
    def _to_world(l, pose):
        x, y, z, a = pose
        c, s = math.cos(a), math.sin(a)
        return np.stack([x + c * l[:, 0] - s * l[:, 1], y + s * l[:, 0] + c * l[:, 1], z + l[:, 2]], 1)

    def _flat(self, w):
        """World points -> flat (cell, bin) index, valid mask."""
        r = np.floor((w[:, 1] - self.y0) / self.res).astype(np.int64)
        c = np.floor((w[:, 0] - self.x0) / self.res).astype(np.int64)
        b = np.floor((w[:, 2] - self.floor_at(w[:, 0], w[:, 1]) + self.lo) / self.bin_h).astype(np.int64)
        ok = (r >= 0) & (r < self.n) & (c >= 0) & (c < self.n) & (b >= 0) & (b < self.nb)
        if ok.any():
            rr, cc = r[ok], c[ok]
            bb = [int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1]
            self.bb = bb if self.bb is None else [min(self.bb[0], bb[0]), max(self.bb[1], bb[1]),
                                                  min(self.bb[2], bb[2]), max(self.bb[3], bb[3])]
        return (r * self.n + c) * self.nb + b, ok

    def _place(self, keys, counts, pose, miss, unique=False):
        """Stored keys of one keyframe at `pose` -> add counts into the global hit / miss grid."""
        if len(keys) == 0:
            return
        q = _unpack(keys).astype(np.float64)
        if miss:     # coarse free-space voxel -> its 2 x 2 x 2 fine (cell, bin) sub-voxels
            l = (q + 0.5) * np.array([self.mres, self.mres, self.mz])
            o = np.array([[dx, dy, dz] for dx in (-0.25, 0.25) for dy in (-0.25, 0.25) for dz in (-0.25, 0.25)])
            l = (l[:, None, :] + o[None] * np.array([self.mres, self.mres, self.mz])).reshape(-1, 3)
            counts = np.repeat(counts, 8)
        else:
            l = (q + 0.5) * np.array([self.res, self.res, self.bin_h])
        w = self._to_world(l, pose)
        flat, ok = self._flat(w)
        if miss:     # rays toward floor points skim the floor: never carve the floor itself (obstacle bins only)
            ok &= (w[:, 2] - self.floor_at(w[:, 0], w[:, 1])) >= self.carve_min_h
        flat, counts = flat[ok], np.asarray(counts)[ok]
        if unique:
            flat, i = np.unique(flat, return_index=True)
            counts = counts[i]
        else:
            flat, counts = _sum_keys(flat, counts)
        g = (self.miss if miss else self.hits).reshape(-1)
        g[flat] = np.minimum(g[flat].astype(np.int64) + counts, 65000).astype(np.uint16)

    # --------------------------------------------------------------------------------------------------- input
    def add_scan_kf(self, k, kf_pose, pts, sensor):
        """pts [N, 3] map frame (robot body already cropped), sensor = LiDAR origin (map frame), k = PGO keyframe id
        newest when the scan arrived, kf_pose = its pose now (map frame)."""
        e = self.kf.get(k)
        if e is None:
            e = self.kf[k] = dict(pose=tuple(kf_pose), hk=np.zeros(0, np.int64), hn=np.zeros(0, np.int64),
                                  mk=np.zeros(0, np.int64), mn=np.zeros(0, np.int64), ph=[], pm=[])
        pose = e["pose"]
        d = np.hypot(pts[:, 0] - sensor[0], pts[:, 1] - sensor[1])
        pts = pts[(d < self.max_range) & np.isfinite(pts).all(1)]
        if len(pts) == 0:
            return
        # hits: one count per scan per (cell, bin) in the keyframe frame
        loc = self._to_local(pts, pose)
        hk = np.unique(_pack(np.floor(loc / np.array([self.res, self.res, self.bin_h]))))
        e["ph"].append(hk)
        self._place(hk, np.ones(len(hk), np.int64), pose, miss=False, unique=True)
        # free space: every carve_every-th scan, rays to (a sample of) its points, weighted carve_every
        self.n_scan += 1
        if self.n_scan % self.carve_every == 0:
            mk = self._carve_keys(pts, sensor, pose)
            if len(mk):
                e["pm"].append(mk)
                self._place(mk, np.full(len(mk), self.carve_every, np.int64), pose, miss=True)
        if len(e["ph"]) >= 8:
            self._compact(e)

    def _carve_keys(self, pts, o, pose):
        # one ray per 0.1 m target voxel (all of them: a random subset carved too slowly to clear a person who had
        # stood there for seconds)
        tv = pts[np.unique(np.floor(pts / self.res).astype(np.int64), axis=0, return_index=True)[1]]
        v = tv - np.asarray(o)[None]
        L = np.hypot(v[:, 0], v[:, 1])
        keep = np.flatnonzero((L > self.surface + 0.2) & (L < self.ray_range))
        if len(keep) > self.max_rays:
            keep = self.rng.choice(keep, self.max_rays, replace=False)
        if len(keep) == 0:
            return np.zeros(0, np.int64)
        v, L = v[keep], L[keep]
        step = self.res
        nmax = int(np.ceil(L.max() / step))
        t = np.arange(1, nmax + 1)[None, :] * step / L[:, None]                 # along-ray fraction
        ok = t < (1.0 - self.surface / L[:, None])                            # stop short of the surface (walls safe)
        s = np.asarray(o)[None, None, :] + t[..., None] * v[:, None, :]
        s = s[ok]
        loc = self._to_local(s, pose)
        return np.unique(_pack(np.floor(loc / np.array([self.mres, self.mres, self.mz]))))

    @staticmethod
    def _compact(e):
        """Pending per-scan key lists -> (unique key, number of scans) per keyframe. Miss counts are carving scans;
        the carve weight is applied when placing."""
        for kk, nn, p in (("hk", "hn", "ph"), ("mk", "mn", "pm")):
            if e[p]:
                keys = np.concatenate([e[kk]] + e[p])
                cnt = np.concatenate([e[nn]] + [np.ones(len(a), np.int64) for a in e[p]])
                e[kk], e[nn] = _sum_keys(keys, cnt)
                e[p] = []

    def add_robot(self, x, y, z, yaw, floor_z=None):
        """Robot body pose (map frame): floor sample and trail (forced free)."""
        self.add_pose(x, y, z, yaw, floor_z)

    # ------------------------------------------------------------------------------------------- loop closure
    def maybe_rebuild(self, poses, trail_poses=(), tol_m=0.10, tol_rad=0.026):
        """poses: {k: (x, y, z, yaw)} optimized keyframe poses now. If any stored keyframe moved (> 10 cm / 1.5 deg),
        rebuild the whole grid at the new poses. trail_poses: (x, y, z, yaw[, floor_z]) for the floor and the trail.
        Returns True when rebuilt."""
        moved = False
        for k, e in self.kf.items():
            p = poses.get(k)
            if p is None:
                continue
            q = e["pose"]
            if math.hypot(p[0] - q[0], p[1] - q[1]) > tol_m or abs(p[2] - q[2]) > tol_m or \
                    abs(math.remainder(p[3] - q[3], 2 * math.pi)) > tol_rad:
                moved = True
                break
        if not moved:
            return False
        for k, e in self.kf.items():
            if k in poses:
                e["pose"] = tuple(poses[k])
        self.hits[:] = 0
        self.miss[:] = 0
        self.trail[:] = False
        self.fz[:] = np.nan
        self._fdirty = True
        self.bb = None
        for p in trail_poses:
            self.add_pose(*p[:5])
        for e in self.kf.values():
            self._compact(e)
            self._place(e["hk"], e["hn"], e["pose"], miss=False)
            self._place(e["mk"], e["mn"] * self.carve_every, e["pose"], miss=True)
        self.n_rebuild += 1
        return True

    # ------------------------------------------------------------------------------------------------- output
    def _occupied(self, r0, r1, c0, c1):
        h = self.hits[r0:r1, c0:c1].astype(np.int32)
        return (h >= self.min_scans) & (np.minimum(h, self.hit_cap) >= self.carve_ratio * self.miss[r0:r1, c0:c1])

    def classes(self, win=None):
        """ClearanceGrid classes + free where the LiDAR saw through: a 16-beam scan puts floor points on rings, so
        'floor seen' alone leaves the cells between the rings UNKNOWN and the free space falls apart into islands
        (11-29 corridor run: 154 free pieces, the robot's own cell unknown -> no reachable goal). A cell crossed by
        rays at obstacle heights (>= 2 carving scans) with nothing occupied is free."""
        cls, gap = super().classes(win)
        r0, r1, c0, c1 = win if win is not None else (0, self.n, 0, self.n)
        seen = self.miss[r0:r1, c0:c1].max(2) >= 2 * self.carve_every
        empty = ~self._occupied(r0, r1, c0, c1).any(2)
        cls[(cls == UNKNOWN) & seen & empty] = FREE
        return cls, gap

    def heights(self, cls, gap, win):
        """2.5D view of a classes() window: one (x, y, z, class) per known cell, map frame.
        z = top of the obstacle (BLOCK), the overhead gap (CREEP), the floor (FREE)."""
        r0, r1, c0, c1 = win
        rr, cc = np.nonzero(cls != UNKNOWN)
        if len(rr) == 0:
            return np.zeros((0, 4), np.float32)
        x = self.x0 + (cc + c0 + 0.5) * self.res
        y = self.y0 + (rr + r0 + 0.5) * self.res
        fl = self.floor_at(x, y)
        k = cls[rr, cc]
        z = fl.copy()
        cr = k == CREEP
        z[cr] = fl[cr] + gap[rr[cr], cc[cr]]
        bl = np.flatnonzero(k == BLOCK)
        if len(bl):
            occ = self._occupied(r0, r1, c0, c1)[rr[bl], cc[bl]]               # [m, nb]
            zb = (np.arange(self.nb) + 1) * self.bin_h - self.lo               # bin top above the floor
            top = np.where(occ.any(1), zb[self.nb - 1 - np.argmax(occ[:, ::-1], 1)], self.step_max)
            z[bl] = fl[bl] + np.minimum(top, self.top)
        return np.stack([x, y, z, k], 1).astype(np.float32)

    def window(self, margin=10):
        if self.bb is None:
            return None
        r0, r1, c0, c1 = self.bb
        return max(0, r0 - margin), min(self.n, r1 + margin), max(0, c0 - margin), min(self.n, c1 + margin)


class TerrainPlanner:
    """run_hipan_nav.py planner on the shared terrain (/rudolph/terrain, map frame). Same interface as
    clearance_map.LivePlanner: set_pose / set_goal / push_scan in the odometry frame (camera_init), get() -> carrot and
    path in the odometry frame. set_terrain(cls, x0, y0, res) from the topic, set_T(T) = map <- odom (x, y, z, yaw)."""

    def __init__(self, carrot_m=2.0, period=1.0, window_m=8.0):
        self.carrot_m, self.period, self.window_m = carrot_m, period, window_m
        self.pose, self.goal, self.T, self.ter = None, None, (0.0, 0.0, 0.0, 0.0), None
        self.out, self.cls, self.grid = (None, [], 0.0), None, None   # cls/grid None: the nav publishes no clearance
        self.n_scans, self.plan_ms, self.fails, self.margin, self.ter_t = 0, 0.0, 0, 0.22, 0.0
        self.lock = threading.Lock()
        self.alive = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def set_pose(self, x, y, z, yaw, floor_z=None):
        with self.lock:
            self.pose = (x, y, yaw)

    def set_goal(self, xy):
        with self.lock:
            self.goal = None if xy is None else (float(xy[0]), float(xy[1]))
            self.out = (None, [], 0.0)

    def push_scan(self, xyz):
        pass

    def set_terrain(self, cls, x0, y0, res):
        with self.lock:
            self.ter, self.ter_t = (cls, float(x0), float(y0), float(res)), time.time()
            self.n_scans += 1

    def set_T(self, T):
        with self.lock:
            self.T = tuple(T)

    def get(self):
        with self.lock:
            c, p, t = self.out
        return c, p, (time.time() - t) if t else float("inf")

    def _to_map(self, x, y):
        tx, ty, _, a = self.T
        c, s = math.cos(a), math.sin(a)
        return tx + c * x - s * y, ty + s * x + c * y

    def _to_odom(self, x, y):
        tx, ty, _, a = self.T
        c, s = math.cos(a), math.sin(a)
        dx, dy = x - tx, y - ty
        return c * dx + s * dy, -s * dx + c * dy

    def _run(self):
        last = 0.0
        while self.alive:
            with self.lock:
                pose, goal, ter = self.pose, self.goal, self.ter
            if pose is None or goal is None or ter is None or time.time() - last < self.period:
                time.sleep(0.05)
                continue
            last = time.time()
            t0 = time.time()
            cls, x0, y0, res = ter
            sx, sy = self._to_map(pose[0], pose[1])
            gx, gy = self._to_map(*goal)
            s_rc = (int((sy - y0) / res), int((sx - x0) / res))
            g_rc = (int((gy - y0) / res), int((gx - x0) / res))
            h, w = cls.shape
            path = None
            if 0 <= s_rc[0] < h and 0 <= s_rc[1] < w:
                # goal outside the observed terrain: clip it to the window edge (unknown is allowed, at a cost)
                g_rc = (min(max(g_rc[0], 0), h - 1), min(max(g_rc[1], 0), w - 1))
                m = int(self.window_m / res)
                r0, r1 = max(0, min(s_rc[0], g_rc[0]) - m), min(h, max(s_rc[0], g_rc[0]) + m + 1)
                c0, c1 = max(0, min(s_rc[1], g_rc[1]) - m), min(w, max(s_rc[1], g_rc[1]) + m + 1)
                sub_cls = cls[r0:r1, c0:c1]
                sub = None
                for rr in (0.22, 0.15, 0.10):
                    sub = plan(sub_cls, (s_rc[0] - r0, s_rc[1] - c0), (g_rc[0] - r0, g_rc[1] - c0), res=res, robot_r=rr)
                    if sub is not None:
                        break
                self.margin = rr
                if sub is not None:
                    path = [self._to_odom(x0 + (c + c0 + 0.5) * res, y0 + (r + r0 + 0.5) * res) for r, c in sub]
            self.plan_ms = (time.time() - t0) * 1e3
            with self.lock:
                if path is None:
                    self.fails += 1
                    self.out = (None, [], time.time())
                else:
                    path[-1] = goal if math.hypot(path[-1][0] - goal[0], path[-1][1] - goal[1]) < 0.3 else path[-1]
                    self.out = (carrot(path, pose[:2], self.carrot_m), path, time.time())
