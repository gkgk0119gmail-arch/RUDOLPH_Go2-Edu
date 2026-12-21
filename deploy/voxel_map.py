"""3D voxel map for RUDOLPH exploration (renewal of the 2.5D terrain.py; NX: python 3.8, numpy 1.17, scipy 1.3).

Why 3D: the 2.5D terrain has one floor per cell (the robot's trajectory floor) -- it cannot hold two floors, a stair or
a balcony edge, and it calls a cell FREE when LiDAR rays crossed it at obstacle heights even if no floor was ever seen
(terrain.py classes(): the see-through rule). That rule is how the robot was pulled through glass and would walk out of
an open window: the space behind glass / beyond an edge looks like free, unexplored floor.

Layers
  VoxelMap      sparse 0.1 x 0.1 x 0.05 m voxels in 32^3 blocks: hits / misses (ray carving) per scan, glass evidence
                (glass.py), bump evidence (collisions felt by the walker), the robot trail. Scans are stored per PGO
                keyframe and the map is rebuilt when keyframes move (loop closure), as in terrain.TerrainMap.
  Layer         planning layer at 0.2 m columns (2 x 2 voxels pooled, 0.05 m vertical):
                supports  surfaces with >= 0.1 m of empty space above; up to 6 per column (multi-floor). Supports
                          are observed (LiDAR hits), the trail (where the feet were), or inferred: an unobserved strip
                          between two observed supports at the same height within 1 m on OPPOSITE sides, seen empty above
                          and never seen through below (fills the gaps between the 16 rings on a floor; never
                          extrapolates past an edge, so nothing beyond a window / balcony edge becomes floor)
                classes   posture-dependent body check over the 3 x 3 column neighbourhood (0.6 m): lowest obstacle
                          above the support (ignoring <= 0.20 m: steps the feet take) -> BLOCK < 0.31 m, CREEP < 0.51 m
                          (the walker crouches), FREE; GLASS = BLOCK caused by glass; PENDING = body volume mostly
                          unobserved (not traversable yet: an observation frontier); RIM = a 4-neighbour column has
                          neither a support within a step nor an obstacle (a drop, or floor not seen yet): the body
                          centre never goes there, so 2 cm of range noise cannot put it over an edge
                graph     directed edges between traversable supports of 8-neighbour columns: step up <= h_up, down
                          <= h_down, local slope <= max_slope; a larger drop is no edge (cliffs, windows, atrium holes
                          and stairwells are unreachable from above). Edge time = length / speed (stand 0.6 m/s, crouch
                          or stairs 0.3 m/s) x (1 + boundary penalty), boundary = distance to the nearest node with a
                          missing edge (R-EDF-like, Quad-Explorer)
"""
import math

import numpy as np

BS, BZ = 32, 32                       # block size in voxels (xy, z)
SH = 5                                # log2(BS)
F_FREE, F_OCC, F_GLASS, F_BUMP = 1, 2, 4, 8
BLOCK, CREEP, FREE, PENDING, GLASS, RIM = 0, 1, 2, 3, 4, 5
CLASS_NAMES = {BLOCK: "BLOCK", CREEP: "CREEP", FREE: "FREE", PENDING: "PENDING", GLASS: "GLASS", RIM: "RIM"}
GAP_STAND, GAP_CROUCH = 0.51, 0.31
_OFF = 1 << 20


def pack3(q):
    q = np.asarray(q, np.int64) + _OFF
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def unpack3(k):
    k = np.asarray(k, np.int64)
    return np.stack([(k >> 42) & 0x1FFFFF, (k >> 21) & 0x1FFFFF, k & 0x1FFFFF], 1) - _OFF


def _sum_keys(keys, counts):
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, weights=counts).astype(np.int64)


def multi_source(G, sources, directed=True):
    """Shortest distance from the nearest source and which source it was (index into sources, -1: unreached).
    (scipy 1.3 on the NX has no dijkstra(min_only=True): a super-source with 1e-6 edges does the same.)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    N, sources = G.shape[0], np.asarray(sources, np.int64)
    own = np.full(N, -1, np.int64)
    if len(sources) == 0:
        return np.full(N, np.inf), own
    g = G.tocoo()
    H = coo_matrix((np.concatenate([g.data, np.full(len(sources), 1e-6)]),
                    (np.concatenate([g.row, np.full(len(sources), N)]), np.concatenate([g.col, sources]))),
                   shape=(N + 1, N + 1)).tocsr()
    d, p = dijkstra(H, directed=directed, indices=N, return_predecessors=True)
    d, p = d[:N], p[:N].astype(np.int64)
    root = np.where(p == N, np.arange(N), p)                # pointer jumping to the source node
    root[p < 0] = -1
    ok = root >= 0
    while True:
        r2 = root.copy()
        r2[ok] = root[root[ok]]
        if (r2 == root).all():
            break
        root = r2
    idx = np.full(N, -1, np.int64)
    idx[sources] = np.arange(len(sources))
    own[ok] = idx[root[ok]]
    return d, own


class VoxelMap:
    def __init__(self, res=0.1, zres=0.05, min_scans=3, carve_ratio=0.5, hit_cap=20, max_range=12.0, ray_range=9.0,
                 surface=0.15, carve_every=1, max_rays=6000, glass_min=2, body_h=0.30):
        self.res, self.zres = res, zres
        self.min_scans, self.carve_ratio, self.hit_cap = min_scans, carve_ratio, hit_cap
        self.max_range, self.ray_range, self.surface = max_range, ray_range, surface
        self.carve_every, self.max_rays, self.glass_min, self.body_h = carve_every, max_rays, glass_min, body_h
        self.slots = {}
        self.cap, self.n = 0, 0
        self.bc = np.zeros((0, 3), np.int64)                    # block coords per slot
        self.hits = np.zeros((0, BS, BS, BZ), np.uint8)
        self.miss = np.zeros((0, BS, BS, BZ), np.uint8)
        self.glass = np.zeros((0, BS, BS, BZ), np.uint8)
        self.bump = np.zeros((0, BS, BS, BZ), np.uint8)
        self.coarse = np.zeros((0, BS // 2, BS // 2, BZ), np.uint8)   # per-slot pooled state (F_* bits)
        self.dirty = set()
        self.kf = {}                                              # keyframe store (loop-closure rebuild)
        self.trail = []                                           # (x, y, z_feet)
        self.n_scan, self.n_rebuild = 0, 0
        self.rng = np.random.RandomState(0)

    # ------------------------------------------------------------------------------------------------ storage
    def _grow(self, need):
        if need <= self.cap:
            return
        cap = max(64, self.cap * 2, need)
        for name in ("hits", "miss", "glass", "bump", "coarse"):
            a = getattr(self, name)
            b = np.zeros((cap,) + a.shape[1:], a.dtype)
            b[:len(a)] = a
            setattr(self, name, b)
        bc = np.zeros((cap, 3), np.int64)
        bc[:len(self.bc)] = self.bc
        self.bc, self.cap = bc, cap

    def _slots_for(self, vox, create=True):
        """Voxel coords [N, 3] -> slot per voxel (-1: block not allocated and create False)."""
        b = vox >> SH
        bk = pack3(b)
        ub, first, inv = np.unique(bk, return_index=True, return_inverse=True)
        su = np.empty(len(ub), np.int64)
        new = []
        for i, k in enumerate(ub.tolist()):
            s = self.slots.get(k)
            if s is None and create:
                s = self.n + len(new)
                new.append((k, s, b[first[i]]))
            su[i] = -1 if s is None else s
        if new:
            self._grow(self.n + len(new))
            for k, s, c in new:
                self.slots[k] = s
                self.bc[s] = c
            self.n += len(new)
        return su[inv]

    def _add(self, field, vox, counts, sub=False):
        if len(vox) == 0:
            return
        sl = self._slots_for(vox, create=not sub)
        ok = sl >= 0
        vox, sl, counts = vox[ok], sl[ok], np.asarray(counts)[ok]
        loc = vox & (BS - 1)
        flat = ((sl * BS + loc[:, 0]) * BS + loc[:, 1]) * BZ + loc[:, 2]
        u, c = _sum_keys(flat, counts)
        a = getattr(self, field).reshape(-1)
        v = a[u].astype(np.int64) + (-c if sub else c)
        a[u] = np.clip(v, 0, 255).astype(np.uint8)
        self.dirty.update(np.unique(sl).tolist())

    def vox_of(self, p):
        p = np.asarray(p, float).reshape(-1, 3)
        return np.stack([np.floor(p[:, 0] / self.res), np.floor(p[:, 1] / self.res), np.floor(p[:, 2] / self.zres)],
                        1).astype(np.int64)

    def center_of(self, v):
        v = np.asarray(v, np.int64)
        return np.stack([(v[:, 0] + 0.5) * self.res, (v[:, 1] + 0.5) * self.res, (v[:, 2] + 0.5) * self.zres], 1)

    # -------------------------------------------------------------------------------------------------- input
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

    def _kf_entry(self, k, kf_pose):
        e = self.kf.get(k)
        if e is None:
            e = self.kf[k] = dict(pose=tuple(kf_pose), pend={"hits": [], "miss": [], "glass": [], "bump": []},
                                  keys={}, cnt={})
        return e

    def _store(self, k, kf_pose, field, vox, counts):
        """Remember (field, voxels, counts) in keyframe k's frame for the loop-closure rebuild."""
        if k is None:
            return
        e = self._kf_entry(k, kf_pose)
        loc = self._to_local(self.center_of(vox), e["pose"])
        q = np.floor(loc / np.array([self.res, self.res, self.zres])).astype(np.int64)
        e["pend"][field].append((pack3(q), np.asarray(counts, np.int64)))
        if len(e["pend"][field]) >= 8:
            self._compact(e)

    @staticmethod
    def _compact(e):
        for f, lst in e["pend"].items():
            if lst:
                keys = np.concatenate([e["keys"].get(f, np.zeros(0, np.int64))] + [a for a, _ in lst])
                cnt = np.concatenate([e["cnt"].get(f, np.zeros(0, np.int64))] + [b for _, b in lst])
                e["keys"][f], e["cnt"][f] = _sum_keys(keys, cnt)
                e["pend"][f] = []

    def add_scan(self, pts, sensor, kf=None, kf_pose=None):
        """pts [N, 3] map frame (robot body cropped), sensor = LiDAR origin. kf / kf_pose: PGO keyframe the scan is
        attached to (None: no loop-closure store). Returns the hit voxels of this scan."""
        pts = np.asarray(pts, float)
        if len(pts) == 0:
            return np.zeros((0, 3), np.int64)
        sensor = np.asarray(sensor, float)
        d = np.linalg.norm(pts - sensor[None], axis=1)
        pts = pts[(d < self.max_range) & (d > 0.3) & np.isfinite(pts).all(1)]
        hv = np.unique(self.vox_of(pts), axis=0)                   # one count per scan per voxel
        self._add("hits", hv, np.ones(len(hv), np.int64))
        self._store(kf, kf_pose, "hits", hv, np.ones(len(hv), np.int64))
        self.n_scan += 1
        if self.n_scan % self.carve_every == 0:
            mv = self._carve(pts, sensor)
            if len(mv):
                w = np.full(len(mv), self.carve_every, np.int64)
                self._add("miss", mv, w)
                self._store(kf, kf_pose, "miss", mv, w)
        return hv

    def mirror_mask(self, pts, sensor, z_floor, below=0.15, band=(-0.20, 0.05), nb=1, r_keep=3.0):
        """Points below the floor that are reflections, not a drop -> bool [N]. A glossy floor (NX 12-21 basement
        corridor) mirrors the beam: the return lies below the floor, and its ray carved the floor away and free space
        under it, so the whole corridor became a DROP (OCC) and only the strip under the robot's own trail was walkable.
        A ray that goes below the floor crosses the floor plane first; if floor was already hit there (any count, +-nb
        voxels), the floor is real and the point is its mirror image. A real stairwell or hole has no floor at the
        crossing and keeps its points, if the crossing is within r_keep: farther out nothing has hit the floor yet (low
        beams graze a glossy floor) and a mirror looks the same as a drop. Those points are left out: the space stays
        unknown (a frontier) until the robot is close enough to tell."""
        pts = np.asarray(pts, float)
        out = np.zeros(len(pts), bool)
        sensor = np.asarray(sensor, float)
        low = np.flatnonzero(pts[:, 2] < z_floor - below)
        if len(low) == 0 or self.n == 0 or sensor[2] <= z_floor:
            return out
        p = pts[low]
        t = (sensor[2] - z_floor) / np.maximum(sensor[2] - p[:, 2], 1e-6)
        c = sensor[None, :2] + t[:, None] * (p[:, :2] - sensor[None, :2])
        k0 = int(np.floor((z_floor + band[0]) / self.zres))
        k1 = int(np.floor((z_floor + band[1]) / self.zres))
        ci = np.floor(c / self.res).astype(np.int64)
        offs = np.array([(dx, dy, dz) for dx in range(-nb, nb + 1) for dy in range(-nb, nb + 1)
                         for dz in range(k0, k1 + 1)], np.int64)
        v = np.c_[ci, np.zeros(len(ci), np.int64)][:, None, :] + offs[None]
        v = v.reshape(-1, 3)
        sl = self._slots_for(v, create=False)
        h = np.zeros(len(v), bool)
        ok = sl >= 0
        loc = v[ok] & np.array([BS - 1, BS - 1, BZ - 1])
        h[ok] = self.hits[sl[ok], loc[:, 0], loc[:, 1], loc[:, 2]] > 0
        far = np.hypot(c[:, 0] - sensor[0], c[:, 1] - sensor[1]) > r_keep
        out[low] = h.reshape(len(low), -1).any(1) | far
        return out

    def _carve(self, pts, o):
        """Voxels the rays crossed (free space), stopping `surface` m short of the hit. One ray per 0.1 m target."""
        q = np.floor(pts / self.res).astype(np.int64)
        _, i = np.unique(pack3(q), return_index=True)
        tv = pts[i]
        v = tv - o[None]
        L = np.linalg.norm(v, axis=1)
        keep = np.flatnonzero((L > self.surface + 0.1) & (L < self.ray_range))
        if len(keep) > self.max_rays:
            keep = self.rng.choice(keep, self.max_rays, replace=False)
        if len(keep) == 0:
            return np.zeros((0, 3), np.int64)
        v, L = v[keep], L[keep]
        out = []
        step = self.res * 0.7
        for s in range(0, len(v), 1500):
            vv, LL = v[s:s + 1500], L[s:s + 1500]
            nmax = int(np.ceil(LL.max() / step))
            t = np.arange(1, nmax + 1)[None, :] * step / LL[:, None]
            ok = t < (1.0 - self.surface / LL[:, None])
            smp = o[None, None, :] + t[..., None] * vv[:, None, :]
            out.append(np.unique(pack3(self.vox_of(smp[ok]))))
        return unpack3(np.unique(np.concatenate(out)))

    def add_glass(self, pts, weight=1, kf=None, kf_pose=None, thick=1):
        """Glass evidence at points (glass.py): voxels with >= glass_min count as occupied whatever the carving says.
        thick: also the voxels +-thick along x / y (a pane is thinner than a voxel and its points jitter)."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        if len(pts) == 0:
            return
        v = self.vox_of(pts)
        if thick:
            off = np.array([[dx, dy, 0] for dx in range(-thick, thick + 1) for dy in range(-thick, thick + 1)])
            v = (v[:, None, :] + off[None]).reshape(-1, 3)
        v = np.unique(v, axis=0)
        w = np.full(len(v), weight, np.int64)
        self._add("glass", v, w)
        self._store(kf, kf_pose, "glass", v, w)

    def add_bump(self, x, y, z_feet, yaw, ahead=0.35, half_w=0.35, kf=None, kf_pose=None):
        """The walker pushed against something it could not see (cmd vs measured velocity, glass.BumpDetector):
        a 0.2 m thick, 0.7 m wide wall patch ahead of the body, 0.10-0.60 m above the feet, becomes occupied."""
        c, s = math.cos(yaw), math.sin(yaw)
        pts = []
        for a in np.arange(ahead, ahead + 0.21, self.res / 2):
            for b in np.arange(-half_w, half_w + 1e-6, self.res / 2):
                for h in np.arange(0.10, 0.61, self.zres):
                    pts.append((x + c * a - s * b, y + s * a + c * b, z_feet + h))
        v = np.unique(self.vox_of(np.array(pts)), axis=0)
        w = np.full(len(v), 255, np.int64)
        self._add("bump", v, w)
        self._store(kf, kf_pose, "bump", v, w)
        return v

    def clear_bumps(self):
        """Forget every bump wall (also in the loop-closure store). Exploration looked done, but a bump wall may be what
        closed the way: a person who stood in the corridor, a chair that was moved, a push the walker felt on a slope.
        -> number of blocks that had one"""
        if self.n == 0:
            return 0
        s = np.flatnonzero(self.bump[:self.n].reshape(self.n, -1).any(1))
        if len(s) == 0:
            return 0
        self.bump[s] = 0
        for e in self.kf.values():
            e["pend"]["bump"] = []
            e["keys"].pop("bump", None)
            e["cnt"].pop("bump", None)
        self.dirty.update(s.tolist())
        return len(s)

    def add_pose(self, x, y, z_feet):
        """Where the feet were: forced support (and an empty body volume) under the trail."""
        if not self.trail or math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) > 0.1 or \
                abs(z_feet - self.trail[-1][2]) > 0.05:
            self.trail.append((float(x), float(y), float(z_feet)))

    # ------------------------------------------------------------------------------------------- loop closure
    def maybe_rebuild(self, poses, tol_m=0.10, tol_rad=0.026):
        """poses {k: (x, y, z, yaw)}: rebuild when any stored keyframe moved (> 10 cm / 1.5 deg). -> rebuilt?"""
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
        for name in ("hits", "miss", "glass", "bump", "coarse"):
            getattr(self, name)[:] = 0
        self.dirty = set(range(self.n))
        for k, e in self.kf.items():
            if k in poses:
                e["pose"] = tuple(poses[k])
            self._compact(e)
            for f, keys in e["keys"].items():
                if len(keys) == 0:
                    continue
                l = (unpack3(keys) + 0.5) * np.array([self.res, self.res, self.zres])
                v = self.vox_of(self._to_world(l, e["pose"]))
                self._add(f, v, e["cnt"][f])
        self.n_rebuild += 1
        return True

    # ------------------------------------------------------------------------------------------------- state
    def _pool_slots(self, slots):
        """Fine voxels of the slots -> pooled 0.2 m state bits (F_FREE / F_OCC / F_GLASS / F_BUMP)."""
        if not len(slots):
            return
        s = np.asarray(sorted(slots), np.int64)
        h, m = self.hits[s].astype(np.int16), self.miss[s].astype(np.int16)
        g, b = self.glass[s] >= self.glass_min, self.bump[s] > 0
        occ = ((h >= self.min_scans) & (np.minimum(h, self.hit_cap) >= self.carve_ratio * m)) | g | b
        free = (m > 0) & ~occ
        k = len(s)

        def pool(a):
            return a.reshape(k, BS // 2, 2, BS // 2, 2, BZ).any(4).any(2)
        po = pool(occ)
        st = np.where(po, F_OCC, np.where(pool(free), F_FREE, 0)).astype(np.uint8)
        st |= np.where(pool(g), F_GLASS, 0).astype(np.uint8)
        st |= np.where(pool(b), F_BUMP, 0).astype(np.uint8)
        self.coarse[s] = st

    def coarse_dense(self, margin_blocks=0):
        """-> (state [X, Y, Z] uint8 at 0.2 x 0.2 x zres, origin index (cx0, cy0, cz0) in coarse cells)."""
        if self.dirty:
            self._pool_slots(self.dirty)
            self.dirty = set()
        if self.n == 0:
            return np.zeros((0, 0, 0), np.uint8), (0, 0, 0)
        bc = self.bc[:self.n]
        lo, hi = bc.min(0) - margin_blocks, bc.max(0) + margin_blocks
        ext = (hi - lo + 1)
        X, Y, Z = ext[0] * BS // 2, ext[1] * BS // 2, ext[2] * BZ
        st = np.zeros((X, Y, Z), np.uint8)
        rel = bc - lo
        for s in range(self.n):
            bx, by, bz = rel[s]
            st[bx * 16:(bx + 1) * 16, by * 16:(by + 1) * 16, bz * BZ:(bz + 1) * BZ] = self.coarse[s]
        return st, (int(lo[0]) * 16, int(lo[1]) * 16, int(lo[2]) * BZ)

    def fine_state(self, vox):
        """Occupancy of fine voxels [N, 3]: 0 unknown, 1 free, 2 occupied (glass / bump count as occupied)."""
        vox = np.asarray(vox, np.int64).reshape(-1, 3)
        out = np.zeros(len(vox), np.uint8)
        if len(vox) == 0 or self.n == 0:
            return out
        sl = self._slots_for(vox, create=False)
        ok = sl >= 0
        loc = vox[ok] & (BS - 1)
        i = (sl[ok], loc[:, 0], loc[:, 1], loc[:, 2])
        h, m = self.hits[i].astype(np.int16), self.miss[i].astype(np.int16)
        occ = ((h >= self.min_scans) & (np.minimum(h, self.hit_cap) >= self.carve_ratio * m)) | \
              (self.glass[i] >= self.glass_min) | (self.bump[i] > 0)
        out[ok] = np.where(occ, 2, np.where(m > 0, 1, 0))
        return out

    def occupied_points(self, glass_only=False):
        """Centres of occupied fine voxels (rviz) -> [N, 3], flag glass [N]."""
        if self.n == 0:
            return np.zeros((0, 3)), np.zeros(0, bool)
        h, m = self.hits[:self.n].astype(np.int16), self.miss[:self.n].astype(np.int16)
        g = self.glass[:self.n] >= self.glass_min
        occ = ((h >= self.min_scans) & (np.minimum(h, self.hit_cap) >= self.carve_ratio * m)) | g | (self.bump[:self.n] > 0)
        if glass_only:
            occ &= g
        s, a, b, c = np.nonzero(occ)
        v = self.bc[s] * np.array([BS, BS, BZ]) + np.stack([a, b, c], 1)
        return self.center_of(v), g[s, a, b, c]

    def layer(self, **kw):
        st, org = self.coarse_dense()
        return Layer(st, org, self.zres, self.trail, fine=self.fine_state, **kw)


class Layer:
    """Supports, classes and the motion graph of a coarse state volume (see the module docstring)."""

    def __init__(self, st, org, zres, trail=(), fine=None, cres=0.2,
                 h_up=0.18, h_down=0.18, max_slope_deg=40.0, step_ignore=0.20,
                 fill_reach=5, n_levels=6, pending_frac=0.6, v_stand=0.6, v_slow=0.3, boundary_w=1.5,
                 boundary_l=0.25, v_creep=None):
        from scipy.sparse import coo_matrix

        self.cres, self.zres, self.org = cres, zres, org
        self.h_up, self.h_down = h_up, h_down
        X, Y, Z = st.shape
        self.shape = (X, Y, Z)
        occ = (st & F_OCC) > 0
        free = (st & F_FREE) > 0
        glass = (st & F_GLASS) > 0
        # trail: support where the feet were, body volume empty
        tr = np.zeros((X, Y, Z), bool)
        for x, y, z in self._dense(trail):
            i, j, k = int(math.floor(x / cres)) - org[0], int(math.floor(y / cres)) - org[1], \
                int(math.floor((z - 1e-3) / zres)) - org[2]
            if 0 <= i < X and 0 <= j < Y and 0 <= k < Z:
                w0 = max(k - 4, 0)               # a surface already mapped within 0.2 m of the feet is the support
                h = np.flatnonzero(occ[i, j, w0:k + 5] & ~glass[i, j, w0:k + 5])
                if len(h):
                    k = w0 + int(h[-1])
                occ[i, j, k] = True
                occ[i, j, k + 1:k + 7] = False
                free[i, j, k + 1:k + 7] = True
                tr[i, j, k] = True
        # where the body has been there is no glass, whatever a reflective sign in a doorway looked like
        for i, j, k in np.argwhere(tr):
            w = (slice(max(i - 1, 0), i + 2), slice(max(j - 1, 0), j + 2), slice(k + 1, k + 11))
            occ[w] &= ~glass[w]
            glass[w] = False
        self.occ, self.free, self.glass = occ, free, glass

        def up(a, n):        # a[z + n]
            out = np.zeros_like(a)
            if n < Z:
                out[:, :, :Z - n] = a[:, :, n:]
            return out

        def down(a, n):      # a[z - n]
            out = np.zeros_like(a)
            if n < Z:
                out[:, :, n:] = a[:, :, :Z - n]
            return out
        sup = occ & ~up(occ, 1) & ~up(occ, 2) & ~glass
        # inferred supports between the rings: observed support at the same height (+-1 voxel) within fill_reach
        # columns on two opposite sides, empty above, not seen through below
        S1 = sup | up(sup, 1) | down(sup, 1)
        k = fill_reach

        def within(a, axis, sign):
            c = np.cumsum(a, axis=axis, dtype=np.int16)
            pad = [(0, 0)] * 3
            pad[axis] = (k + 1, k + 1)
            cp = np.pad(c, pad, mode="edge")
            n = a.shape[axis]
            sl = lambda s, e: tuple(slice(s, e) if d == axis else slice(None) for d in range(3))  # noqa: E731
            if sign > 0:      # any in (i, i + k]
                return cp[sl(k + 1 + k, k + 1 + k + n)] - cp[sl(k + 1, k + 1 + n)] > 0
            return cp[sl(k + 1 - 1, k + 1 - 1 + n)] - cp[sl(k + 1 - 1 - k, k + 1 - 1 - k + n)] > 0
        pair = (within(S1, 0, 1) & within(S1, 0, -1)) | (within(S1, 1, 1) & within(S1, 1, -1))
        above = up(free, 2) | up(free, 3) | up(free, 4) | up(free, 6)
        below_seen = free | down(free, 1) | down(free, 2) | down(free, 3)
        inf = pair & ~occ & ~below_seen & above & ~S1
        near = sup.copy()                                  # no second floor is guessed within 0.35 m of a seen one
        for q in range(2, 8):
            near |= up(sup, q) | down(sup, q)
        inf &= ~near
        # one inferred voxel per column near a height: keep the lowest of a vertical run
        inf &= ~down(inf, 1)
        patch = np.zeros(0, np.int64)
        if len(trail):
            patch = np.r_[self._start_patch(trail[0], sup, inf, occ, below_seen),
                          self._landing_patch(trail, sup, inf, occ, free)]
        sup_all = sup | inf
        self.n_inferred = int(inf.sum())
        # up to n_levels supports per column (ascending z)
        L = n_levels
        zi = np.full((L, X, Y), -1, np.int32)
        isinf = np.zeros((L, X, Y), bool)
        rem = sup_all.copy()
        for l in range(L):
            has = rem.any(2)
            f = rem.argmax(2)
            zi[l] = np.where(has, f, -1)
            ii, jj = np.nonzero(has)
            isinf[l, ii, jj] = inf[ii, jj, f[ii, jj]]
            rem[ii, jj, f[ii, jj]] = False
        self.zi, self.isinf = zi, isinf
        valid = zi >= 0
        # next occupied voxel at or above each z
        BIG = np.int32(Z + 100)
        idx = np.where(occ, np.arange(Z, dtype=np.int32)[None, None, :], BIG)
        nxt = np.minimum.accumulate(idx[:, :, ::-1], axis=2)[:, :, ::-1]
        cg = np.concatenate([np.zeros((X, Y, 1), np.int16), np.cumsum(glass, 2, dtype=np.int16)], 2)
        unk = ~occ & ~free
        cu = np.concatenate([np.zeros((X, Y, 1), np.int16), np.cumsum(unk, 2, dtype=np.int16)], 2)
        ks = int(math.ceil(step_ignore / zres)) + 1       # support top = top of voxel zz: zz + 1 .. zz + 4 is 0-0.20 m
        lv, ii, jj = np.nonzero(valid)
        zz = zi[lv, ii, jj]
        gap = np.full(len(zz), np.inf)
        gl_near = np.zeros(len(zz), bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                a, b = ii + dx, jj + dy
                inb = (a >= 0) & (a < X) & (b >= 0) & (b < Y)
                z0 = zz + ks
                if dx or dy:     # on stairs the body rises with the next tread: clearance counts from that tread
                    q = np.where(inb, zi[:, np.clip(a, 0, X - 1), np.clip(b, 0, Y - 1)], -1)
                    q = np.where((q > zz) & (q <= zz + ks), q, -1).max(0)
                    z0 = np.maximum(z0, q + 3)
                z0 = np.minimum(z0, Z - 1)
                n = np.full(len(zz), BIG)
                n[inb] = nxt[a[inb], b[inb], z0[inb]]
                g = np.where(n >= Z, np.inf, (n - zz - 1) * zres)
                gap = np.minimum(gap, g)
                z1 = np.minimum(zz + 1 + int(0.5 / zres), Z)
                c = np.zeros(len(zz), np.int64)
                c[inb] = cg[a[inb], b[inb], z1[inb]] - cg[a[inb], b[inb], np.minimum(zz[inb] + 1, Z)]
                gl_near |= c > 0
        z2, z3 = np.minimum(zz + 2, Z), np.minimum(zz + 2 + int(0.4 / zres), Z)
        ufrac = (cu[ii, jj, z3] - cu[ii, jj, z2]) / np.maximum(z3 - z2, 1)
        # floor rounded up, obstacle rounded down: a voxel gap of 0.30 m is 0.30-0.40 m in truth, so 0.30 passes for 0.31
        g = gap + 0.3 * zres
        cls = np.where(g < GAP_CROUCH, BLOCK, np.where(g < GAP_STAND, CREEP, FREE)).astype(np.int8)
        cls[(cls == BLOCK) & gl_near] = GLASS
        trail_here = tr[ii, jj, np.clip(zz, 0, Z - 1)]
        on_patch = np.isin(ii * Y + jj, patch)             # the beams pass over the start patch at 0.1-0.4 m only
        rim = np.zeros(len(zz), bool)
        tol = int(round(0.25 / zres))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = np.clip(ii + dx, 0, X - 1), np.clip(jj + dy, 0, Y - 1)
            near = ((zi[:, a, b] >= 0) & (np.abs(zi[:, a, b] - zz[None, :]) <= tol)).any(0)
            # an obstacle the body cannot pass under keeps the robot in; one overhead does not
            rim |= ~near & ~(nxt[a, b, np.minimum(zz + 1, Z - 1)] <= zz + int(GAP_CROUCH / zres))
        # diagonal neighbours count when a drop was seen there (the corner where a ramp meets a stage: the cell is only
        # partly covered and its centre may hang over the side)
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            a, b = np.clip(ii + dx, 0, X - 1), np.clip(jj + dy, 0, Y - 1)
            v = zi[:, a, b]
            near = ((v >= 0) & (np.abs(v - zz[None, :]) <= tol)).any(0)
            drop = ((v >= 0) & (v < zz[None, :] - tol)).any(0) | free[a, b, np.maximum(zz - 2, 0)]
            rim |= ~near & drop & ~(nxt[a, b, np.minimum(zz + 1, Z - 1)] <= zz + int(GAP_CROUCH / zres))
        rim |= self._side_face(zz, ii, jj, fine)
        cls[((cls == FREE) | (cls == CREEP)) & rim & ~trail_here] = RIM
        cls[((cls == FREE) | (cls == CREEP) | (cls == RIM)) & (ufrac > pending_frac) & ~trail_here & ~on_patch] = PENDING
        cls[trail_here & (cls == PENDING)] = FREE
        C = np.full((L, X, Y), -1, np.int8)
        C[lv, ii, jj] = cls
        G = np.full((L, X, Y), np.inf)
        G[lv, ii, jj] = gap
        self.cls, self.gap = C, G
        # nodes: traversable supports
        trav = (C == FREE) | (C == CREEP)
        nid = np.full((L, X, Y), -1, np.int64)
        nl, ni, nj = np.nonzero(trav)
        nid[nl, ni, nj] = np.arange(len(nl))
        self.nid = nid
        self.node_l, self.node_i, self.node_j = nl, ni, nj
        self.node_zi = zi[nl, ni, nj]
        self.node_cls = C[nl, ni, nj]
        N = len(nl)
        self.N = N
        # edges: 8 neighbours, matched to the level with the nearest height
        rows, cols, wts, nb_cnt = [], [], [], np.zeros(N, np.int64)
        zf = np.where(valid, zi, -10 ** 6).astype(np.int64)
        okn = np.zeros((N, 3, 3), bool)
        dzs = {}
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                a, b = ni + dx, nj + dy
                inb = (a >= 0) & (a < X) & (b >= 0) & (b < Y)
                ac, bc_ = np.clip(a, 0, X - 1), np.clip(b, 0, Y - 1)
                cand = zf[:, ac, bc_]                                    # [L, N]
                d = np.abs(cand - self.node_zi[None, :]) + 1000 * (nid[:, ac, bc_] < 0)     # standable levels first
                best = d.argmin(0)
                zt = cand[best, np.arange(N)]
                tgt = nid[best, ac, bc_]
                dz = (zt - self.node_zi) * zres
                ok = inb & (tgt >= 0) & (dz <= h_up + 0.6 * zres) & (dz >= -h_down - 0.6 * zres)   # height is quantized
                okn[:, dx + 1, dy + 1] = ok
                dzs[(dx, dy)] = (ok, tgt, dz)
        for (dx, dy), (ok, tgt, dz) in dzs.items():
            if dx != 0 and dy != 0:      # no corner cutting
                ok = ok & okn[:, dx + 1, 1] & okn[:, 1, dy + 1]
            nb_cnt += ok
            dist = math.hypot(dx, dy) * cres
            src = np.flatnonzero(ok)
            dst = tgt[src]
            slope = np.degrees(np.arctan2(np.abs(dz[src]), dist))
            keep = slope <= max_slope_deg + 1e-6
            keep |= np.abs(dz[src]) <= 0.06              # flat enough whatever the angle (noise)
            keep |= np.abs(dz[src]) >= 0.08               # a step (stairs): the step limit decides, not the slope
            src, dst, dzz = src[keep], dst[keep], dz[src][keep]
            creep = (self.node_cls[src] == CREEP) | (self.node_cls[dst] == CREEP)
            slow = creep | (np.abs(dzz) > 0.06)
            t = dist / np.where(slow, v_slow, v_stand)
            if v_creep is not None:                       # under furniture: only when there is no other way
                t = np.where(creep, dist / v_creep, t)
            rows.append(src)
            cols.append(dst)
            wts.append(t)
            dzs[(dx, dy)] = (ok, tgt, dz)
        self.boundary = nb_cnt < 8
        rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        cols = np.concatenate(cols) if cols else np.zeros(0, np.int64)
        wts = np.concatenate(wts) if wts else np.zeros(0)
        self.e_src, self.e_dst, self.e_t = rows, cols, wts
        # boundary distance (graph metres) -> penalty
        Gd = coo_matrix((wts * v_stand, (rows, cols)), shape=(N, N)).tocsr()
        db = multi_source(Gd, np.flatnonzero(self.boundary), directed=False)[0] if N else np.zeros(0)
        self.d_bound = db
        pen = 1.0 + boundary_w * np.exp(-np.minimum(db, 10.0) / boundary_l)
        w = wts * 0.5 * (pen[rows] + pen[cols]) if N else wts
        self.G = coo_matrix((w, (rows, cols)), shape=(N, N)).tocsr()
        self.edge_ok = okn

    def _side_face(self, zz, ii, jj, fine=None, span=0.40):
        """Points on the side of a stair or a stage spill into the next column and look like a step half way down: a
        0.33 m drop turned into two small steps (one fall in the sim). Not a place to stand: a support without any
        4-neighbour at its own height (a tread has one across the stair), or one between a higher and a lower
        neighbour more than span apart (two 0.17 m risers + rounding). Where the two are 0.25 m to span apart, the 0.1 m
        voxels decide: a tread is at least two of them deep, the smear of a face only one."""
        X, Y, _ = self.shape
        big = 10 ** 6

        def nb(dx, dy):                                               # height of the nearest support there, relative
            a, b = np.clip(ii + dx, 0, X - 1), np.clip(jj + dy, 0, Y - 1)
            q = np.where(self.zi[:, a, b] >= 0, self.zi[:, a, b] - zz[None], big)
            return q[np.abs(q).argmin(0), np.arange(len(zz))]
        n = {k: nb(*k) for k in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        bad = np.min([np.abs(v) for v in n.values()], 0) > 1
        lim, far = span / self.zres + 1e-6, 0.6 / self.zres
        for p, q in (((1, 0), (-1, 0)), ((0, 1), (0, -1))):
            u, v = n[p], n[q]
            ok = (np.abs(u) < far) & (np.abs(v) < far)
            ok &= u * v < 0
            bad |= ok & (np.abs(u - v) > lim)
            if fine is None:
                continue
            t = np.flatnonzero(ok & ~bad & (np.abs(u - v) * self.zres > 0.25 - 1e-6) &
                               (np.minimum(np.abs(u), np.abs(v)) > 1))
            if len(t) == 0:
                continue
            # fine cells -1 .. 2 along the axis (own column: 0, 1), both rows across; surface = occupied at this height
            # and nothing 0.10-0.15 m above it; in the higher neighbour also SEEN empty 0.10 m above (else it may be the
            # face of a higher surface whose top has not been hit there)
            along = np.arange(-1, 3)
            surf = np.zeros((len(t), 4), bool)
            x0, y0, z0 = 2 * (ii[t] + self.org[0]), 2 * (jj[t] + self.org[1]), zz[t] + self.org[2]
            for row in (0, 1):
                fx = x0[:, None] + (along if p[0] else row)
                fy = y0[:, None] + (row if p[0] else along)
                fx, fy = np.broadcast_to(fx, surf.shape), np.broadcast_to(fy, surf.shape)
                f = np.stack([fine(np.stack([fx, fy, np.broadcast_to((z0 + dz)[:, None], surf.shape)], -1))
                              for dz in range(-1, 4)]).reshape(5, len(t), 4)
                on = (f[:3] == 2).any(0) & ~(f[3:] == 2).any(0)
                hi = np.where(u[t] > 0, 3, 0)                         # the fine cell that lies in the higher column
                q = np.arange(len(t))
                on[q, hi] &= (f[3, q, hi] == 1) & (f[2, q, hi] != 2)
                surf |= on
            bad[t[~(surf[:, :-1] & surf[:, 1:]).any(1)]] = True
        return bad

    @staticmethod
    def _dense(trail, step=0.1, jump=0.8):
        """Trail with points every step m: the body crossed the columns between two stored poses too."""
        out = []
        for a, b in zip(trail[:-1], trail[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(int(math.ceil(d / step)), 1) if d < jump and abs(b[2] - a[2]) < 0.06 else 1
            out += [tuple(a[q] + (b[q] - a[q]) * u / n for q in range(3)) for u in range(n)]
        return out + [tuple(q) for q in trail[-1:]]

    def _start_patch(self, p, sup, inf, occ, below_seen, r_max=2.6):
        """The lowest ring meets the floor 1.7 m away, so at the start the robot's own cell is an island. In each
        direction where floor is seen at foot height within r_max, the strip between the feet and that floor is
        inferred (nothing occupied on it, not seen through below). Directions without floor (an edge) stay unknown."""
        X, Y, Z = self.shape
        k = int(math.floor((p[2] - 1e-3) / self.zres)) - self.org[2]
        out = []
        if not 1 <= k < Z - 12:
            return np.zeros(0, np.int64)
        for a in np.arange(0, 2 * math.pi, math.pi / 60):
            r = np.arange(0.1, r_max, 0.1)
            i = np.floor((p[0] + np.cos(a) * r) / self.cres).astype(int) - self.org[0]
            j = np.floor((p[1] + np.sin(a) * r) / self.cres).astype(int) - self.org[1]
            ok = (i >= 0) & (i < X) & (j >= 0) & (j < Y)
            i, j = i[ok], j[ok]
            fl = sup[i, j, k - 1:k + 2].any(1) & (r[ok] > 0.4)
            bad = occ[i, j, k + 3:k + 12].any(1) | below_seen[i, j, k - 1]
            if not fl.any():
                continue
            e = int(fl.argmax())
            if bad[:e].any():
                continue
            m = ~sup[i[:e], j[:e], k - 1:k + 2].any(1) & ~inf[i[:e], j[:e], k - 1:k + 2].any(1)
            inf[i[:e][m], j[:e][m], k] = True
            out.append(i[:e] * Y + j[:e])
        return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)

    def _landing_patch(self, trail, sup, inf, occ, free, r_max=1.4, climbed=0.4):
        """On the last steps the pitched-up beams pass over the landing. While the robot is climbing, cells within r_max
        at the height of the highest step in reach are inferred as floor where the slab itself was seen (from below: its
        underside within 0.35 m under that height), with nothing standing on it and nothing seen through it."""
        X, Y, Z = self.shape
        none = np.zeros(0, np.int64)
        x, y, z = trail[-1]
        low = min(q[2] for q in trail[-30:])                          # the last ~3 m walked
        if z - low < climbed:
            return none
        i0, j0, k0 = int(math.floor(x / self.cres)) - self.org[0], int(math.floor(y / self.cres)) - self.org[1], \
            int(math.floor((z - 1e-3) / self.zres)) - self.org[2]
        n = int(r_max / self.cres)
        a, b = max(i0 - n, 0), min(i0 + n + 1, X)
        c, d = max(j0 - n, 0), min(j0 + n + 1, Y)
        hi = k0 + int(round(0.55 / self.zres))
        if a >= b or c >= d or k0 < 8 or k0 + 1 >= Z:
            return none
        o8 = np.cumsum(np.pad(occ[a:b, c:d], ((0, 0), (0, 0), (1, 9))), 2, dtype=np.int32)
        open_ = (o8[:, :, 9:] - o8[:, :, 1:-8])[:, :, :Z] == 0        # nothing in the 8 voxels above
        near = (sup[a:b, c:d] & open_)[:, :, k0 + 1:hi].sum((0, 1))
        top = np.flatnonzero(near >= 3)                               # the highest step edge, not a stray voxel or a rail
        if len(top) == 0:
            return none
        k = k0 + 1 + int(top[-1])
        w = (slice(a, b), slice(c, d))
        slab = occ[w][:, :, k - 7:k + 1].any(2)
        clear = ~occ[w][:, :, k + 3:k + 12].any(2)
        through = free[w][:, :, k - 3:k].any(2)
        have = sup[w][:, :, k - 1:k + 2].any(2)
        new = slab & clear & ~through & ~have
        f = np.pad(new | (have & clear), 2)                           # the joint of stair and slab is in their shadow:
        cc = (slice(2, -2), slice(2, -2))                             # a gap of one or two cells between floor is floor
        w1, e1 = f[1:-3, 2:-2] | f[:-4, 2:-2], f[3:-1, 2:-2] | f[4:, 2:-2]
        s1, n1 = f[2:-2, 1:-3] | f[2:-2, :-4], f[2:-2, 3:-1] | f[2:-2, 4:]
        new |= ~f[cc] & clear & ~through & ~have & ((w1 & e1) | (s1 & n1))
        m = np.argwhere(new) + [a, c]
        for q in range(1, 8):
            inf[m[:, 0], m[:, 1], k - q] = False                      # one floor per column here
        inf[m[:, 0], m[:, 1], k] = True
        e = np.argwhere((slab & clear) | new) + [a, c]
        return e[:, 0] * Y + e[:, 1]

    # ------------------------------------------------------------------------------------------------ helpers
    def node_xyz(self, ids=None):
        ids = np.arange(self.N) if ids is None else np.asarray(ids)
        x = (self.node_i[ids] + self.org[0] + 0.5) * self.cres
        y = (self.node_j[ids] + self.org[1] + 0.5) * self.cres
        z = (self.node_zi[ids] + self.org[2] + 1) * self.zres                # top of the support voxel
        return np.stack([x, y, z], 1)

    def col(self, x, y):
        return int(math.floor(x / self.cres)) - self.org[0], int(math.floor(y / self.cres)) - self.org[1]

    def nearest_node(self, x, y, z_feet, r=0.6, dz=0.35):
        """Traversable node nearest to the feet (within r m, |dz| < dz) or -1."""
        if self.N == 0:
            return -1
        p = self.node_xyz()
        d = np.hypot(p[:, 0] - x, p[:, 1] - y)
        ok = (d < r) & (np.abs(p[:, 2] - z_feet) < dz)
        if not ok.any():
            return -1
        i = np.flatnonzero(ok)
        return int(i[np.argmin(d[i] + 0.5 * np.abs(p[i, 2] - z_feet))])

    def support_points(self):
        """All supports (x, y, z, class, inferred) for rviz / tests."""
        l, i, j = np.nonzero(self.zi >= 0)
        x = (i + self.org[0] + 0.5) * self.cres
        y = (j + self.org[1] + 0.5) * self.cres
        z = (self.zi[l, i, j] + self.org[2] + 1) * self.zres
        return np.stack([x, y, z, self.cls[l, i, j], self.isinf[l, i, j]], 1)


class VerticalLock:
    """Feet height on the map. FAST-LIO z is good over seconds (stairs show up) but drifts over minutes; one floor drawn
    at two heights would become a step. Each scan's floor points near the robot are compared with the supports already in
    the map under them and the offset follows with a small gain, only while the disagreement is below half a step."""

    def __init__(self, gain=0.3, max_err=0.09, r=3.0, min_cells=25):
        self.off, self.gain, self.max_err, self.r, self.min_cells = 0.0, gain, max_err, r, min_cells
        self.n, self.err = 0, 0.0

    def correct(self, layer, pts, x, y, z_feet):
        """pts map frame with the current offset applied, z_feet likewise. -> offset change made."""
        if layer is None or layer.N == 0:
            return 0.0
        p = pts[(np.hypot(pts[:, 0] - x, pts[:, 1] - y) < self.r) & (np.abs(pts[:, 2] - z_feet) < 0.12)]
        if len(p) < self.min_cells:
            return 0.0
        X, Y, _ = layer.shape
        i = np.floor(p[:, 0] / layer.cres).astype(int) - layer.org[0]
        j = np.floor(p[:, 1] / layer.cres).astype(int) - layer.org[1]
        ok = (i >= 0) & (i < X) & (j >= 0) & (j < Y)
        i, j, z = i[ok], j[ok], p[ok, 2]
        zs = np.where(layer.zi[:, i, j] >= 0, (layer.zi[:, i, j] + layer.org[2] + 0.5) * layer.zres, np.nan)
        zs = np.where(layer.isinf[:, i, j], np.nan, zs)
        d = zs - z[None]
        d = np.where(np.abs(d) < 0.15, d, np.nan)
        d = d[np.isfinite(d)]
        if len(d) < self.min_cells:
            return 0.0
        self.err = float(np.median(d))
        if abs(self.err) > self.max_err:
            return 0.0
        self.n += 1
        step = self.gain * self.err if abs(self.err) > 0.01 else 0.0
        self.off += step
        return step
