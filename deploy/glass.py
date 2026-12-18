"""Glass walls for the voxel map (NX: python 3.8, numpy 1.17, scipy 1.3).

A LiDAR mostly sees THROUGH glass. What it does give (TOPGN 2408.05608, Cartographer_glass 2212.08633, 1909.12483):
  (a) spike   near normal incidence the pane itself answers, much brighter than a painted wall: a bright patch around the
              foot of the perpendicular from the sensor to the pane, while the beams a few degrees beside it go through.
              Both conditions are required: a bright patch seen at a slant, or with solid returns beside it on the same
              plane, is a reflective sign, not glass.
  (b) dual    with a dual-return mode, a first (pane) and a second (behind it) return on one beam
  (c) mirror  beams reflected by the pane create a mirrored copy of the room behind it: points behind a known pane whose
              mirror image falls on something mapped in front of it are dropped before they reach the map. OFF by
              default (mirror=True turns it on): in the sim only about a quarter of the dropped points were reflections,
              because a corridor continuing behind a glass door is its own mirror image
  (d) memory  evidence goes to VoxelMap.add_glass: a voxel with enough of it stays occupied however many beams pass
              through it, and glass is marked only where it was seen (the marks grow as the robot moves along the pane;
              an open door beside it stays open). Panes are kept as (line, extent) for (c).
  (e) bump    BumpDetector: walking command but no motion = something the sensors missed -> VoxelMap.add_bump

What the LiDAR must be set to (see docs/voxel3d_design.md): the "last return" mode drops the spike whenever something
stands behind the glass; "strongest" keeps (a); a dual mode that includes the first / strongest return keeps (a) + (b).
I_SPIKE has to be calibrated on the real XT16 (point the robot at a pane and at white walls, compare intensity).
"""
import math

import numpy as np

I_SPIKE = 150.0


class Pane:
    """Vertical plane n . p = c (n horizontal), extent [s0, s1] along t = (-ny, nx)."""
    __slots__ = ("n", "c", "s0", "s1", "z0", "z1", "k")

    def __init__(self, n, c, s0, s1, z0, z1):
        self.n, self.c, self.s0, self.s1, self.z0, self.z1, self.k = np.asarray(n, float), float(c), s0, s1, z0, z1, 1

    def t(self):
        return np.array([-self.n[1], self.n[0]])


def _components(xy, r):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    p = cKDTree(xy).query_pairs(r, output_type="ndarray")
    if len(p) == 0:
        return np.arange(len(xy))
    g = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(xy), len(xy)))
    return connected_components(g, directed=False)[1]


def _line(xy):
    """Total least squares line -> unit normal, offset, rms."""
    m = xy.mean(0)
    w, v = np.linalg.eigh(np.cov((xy - m).T))
    n = v[:, 0]
    return n, float(n @ m), math.sqrt(max(w[0], 0.0))


class GlassDetector:
    def __init__(self, i_spike=I_SPIKE, max_inc_deg=14.0, min_pts=5, rms=0.05, side_deg=8.0, max_solid=0.35,
                 max_dist=8.0, fill_z=(0.10, 0.60), mirror=False, dual=True):
        self.mirror, self.dual = mirror, dual
        self.i_spike, self.max_inc, self.min_pts, self.rms = i_spike, math.radians(max_inc_deg), min_pts, rms
        self.side, self.max_solid, self.max_dist, self.fill_z = math.radians(side_deg), max_solid, max_dist, fill_z
        self.panes = []
        self.n_drop = 0

    def detect(self, xyz, intensity, ring, az, ret, origin, z_feet):
        """One scan (arrays per point: position, intensity, ring, azimuth index, return index). ->
        evidence points [K, 3] on glass and their weights."""
        xyz, o = np.asarray(xyz, float), np.asarray(origin, float)
        if len(xyz) == 0:
            return np.zeros((0, 3)), np.zeros(0, int)
        rel = xyz - o[None]
        rng = np.linalg.norm(rel, axis=1)
        out, wts = [], []
        bright = np.flatnonzero((np.asarray(intensity) >= self.i_spike) & (rng < self.max_dist))
        naz = int(np.max(az)) + 1
        bearing = np.arctan2(rel[:, 1], rel[:, 0])
        if len(bright) >= self.min_pts:
            lab = _components(xyz[bright, :2], 0.35)
            for c in np.unique(lab):
                q = bright[lab == c]
                if len(q) < self.min_pts:
                    continue
                n, off, rms = _line(xyz[q, :2])
                if rms > self.rms:
                    continue
                # (1) near-normal incidence only, around the foot of the perpendicular
                inc = np.arccos(np.clip(np.abs(rel[q, :2] @ n) / rng[q], 0, 1))
                if np.median(inc) > self.max_inc:
                    continue
                # (2) beside the patch the beams do not stop on the same plane
                f = (off - o[:2] @ n) * n                          # sensor -> foot of the perpendicular
                b0 = math.atan2(f[1], f[0])
                db = np.abs(np.angle(np.exp(1j * (bearing - b0))))
                hw = np.percentile(db[q], 90)
                rings = np.unique(ring[q])
                side = (db > hw + 0.02) & (db < hw + self.side) & np.isin(ring, rings)
                on = side & (np.abs(xyz[:, :2] @ n - off) < 0.12)
                expect = len(rings) * naz * 2 * (self.side - 0.02) / (2 * math.pi)
                if on.sum() > self.max_solid * expect:
                    continue
                self._emit(xyz[q], n, off, z_feet, out, wts, 2)
        # (b) two returns on one beam, the nearer one on a plane. Needs the driver's own ring + firing time: in a cloud
        # whose beams were rebuilt from angles, two neighbouring beams at a corner look the same as one beam twice
        if not self.dual:
            return (np.concatenate(out), np.concatenate(wts)) if out else (np.zeros((0, 3)), np.zeros(0, int))
        key = np.asarray(ring, np.int64) * naz + np.asarray(az, np.int64)
        order = np.lexsort((rng, key))
        k = key[order]
        first = np.flatnonzero((k[1:] == k[:-1]) & (rng[order][1:] - rng[order][:-1] > 0.3))
        near = order[first]
        near = near[(rng[near] < self.max_dist) & (np.asarray(intensity)[near] < self.i_spike)]
        if len(near) >= self.min_pts:
            lab = _components(xyz[near, :2], 0.5)
            for c in np.unique(lab):
                q = near[lab == c]
                if len(q) < self.min_pts:
                    continue
                n, off, rms = _line(xyz[q, :2])
                if rms <= self.rms and np.ptp(xyz[q, :2] @ np.array([-n[1], n[0]])) > 0.2:
                    self._emit(xyz[q], n, off, z_feet, out, wts, 1)
        if not out:
            return np.zeros((0, 3)), np.zeros(0, int)
        return np.concatenate(out), np.concatenate(wts)

    def _emit(self, p, n, off, z_feet, out, wts, w):
        """Evidence at the points and down / up the same columns through the body height."""
        t = np.array([-n[1], n[0]])
        s = np.unique(np.round(p[:, :2] @ t / 0.1).astype(int)) * 0.1
        xy = off * n[None] + s[:, None] * t[None]
        zs = z_feet + np.arange(self.fill_z[0], self.fill_z[1] + 1e-6, 0.05)
        col = np.concatenate([np.repeat(xy, len(zs), 0), np.tile(zs, len(xy))[:, None]], 1)
        out += [p, col]
        wts += [np.full(len(p), w), np.full(len(col), w)]
        self._remember(Pane(n, off, float(s.min()), float(s.max()), float(p[:, 2].min()), float(p[:, 2].max())))

    def _remember(self, p):
        for q in self.panes:
            s = 1.0 if p.n @ q.n >= 0 else -1.0
            if abs(p.n @ q.n) < math.cos(math.radians(6)) or abs(s * p.c - q.c) > 0.15 + 0.1 * (q.k < 3):
                continue
            a, b = sorted((s * p.s0, s * p.s1))
            if a > q.s1 + 0.6 or b < q.s0 - 0.6:
                continue
            q.s0, q.s1, q.z0, q.z1 = min(a, q.s0), max(b, q.s1), min(p.z0, q.z0), max(p.z1, q.z1)
            q.k += 1
            return
        self.panes.append(p)

    def mirror_mask(self, xyz, origin, vmap, z_feet):
        """True for points that are reflections: behind a known pane, mirror image on something occupied in front."""
        xyz, o = np.asarray(xyz, float), np.asarray(origin, float)
        bad = np.zeros(len(xyz), bool)
        for p in self.panes:
            if p.k < 3 or abs(0.5 * (p.z0 + p.z1) - o[2]) > 1.5:
                continue
            d0 = float(o[:2] @ p.n - p.c)
            d1 = xyz[:, :2] @ p.n - p.c
            # (a mirrored floor / ceiling lies in the real floor plane: harmless, and dropping it would cost real floor)
            i = np.flatnonzero((d0 * d1 < 0) & (np.abs(d1) > 0.2) & (xyz[:, 2] > z_feet + 0.1) & (xyz[:, 2] < z_feet + 2.0))
            if len(i) == 0 or abs(d0) < 0.05:
                continue
            u = d0 / (d0 - d1[i])
            hit = o[None] + u[:, None] * (xyz[i] - o[None])
            s = hit[:, :2] @ p.t()
            i = i[(s > p.s0 - 0.3) & (s < p.s1 + 0.3)]
            if len(i) == 0:
                continue
            img = xyz[i].copy()
            img[:, :2] -= 2 * d1[i][:, None] * p.n[None]
            v = vmap.vox_of(img)
            occ = np.zeros(len(i), bool)
            for dx, dy, dz in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                occ |= vmap.fine_state(v + np.array([[dx, dy, dz]])) == 2
            bad[i[occ]] = True
        self.n_drop += int(bad.sum())
        return bad

    def process(self, vmap, xyz, intensity, ring, az, ret, origin, z_feet, kf=None, kf_pose=None):
        """detect + mirror removal + map update for one scan."""
        g, w = self.detect(xyz, intensity, ring, az, ret, origin, z_feet)
        bad = self.mirror_mask(xyz, origin, vmap, z_feet) if self.mirror else np.zeros(len(xyz), bool)
        vmap.add_scan(np.asarray(xyz)[~bad], origin, kf, kf_pose)
        for k in np.unique(w):
            vmap.add_glass(g[w == k], weight=int(k), kf=kf, kf_pose=kf_pose, thick=0)
        return g, bad


class BumpDetector:
    """Walking command without motion. update(t, cmd_vx, cmd_vy, vx, vy) with the body-frame command and the measured
    body-frame velocity (the low-level policy estimates it; FAST-LIO odometry as a cross-check) -> None or the bearing
    (body frame) of the contact. The real walker does 0.7 x the command, so 'blocked' = below ratio 0.3 for hold s."""

    def __init__(self, v_min=0.15, ratio=0.3, hold=0.6, refractory=2.0):
        self.v_min, self.ratio, self.hold, self.refractory = v_min, ratio, hold, refractory
        self.t0, self.t_last = None, -1e9

    def update(self, t, cx, cy, vx, vy):
        c = math.hypot(cx, cy)
        blocked = c >= self.v_min and (vx * cx + vy * cy) / c < self.ratio * c
        if not blocked or t - self.t_last < self.refractory:
            self.t0 = None
            return None
        if self.t0 is None:
            self.t0 = t
        if t - self.t0 + 1e-9 < self.hold:
            return None
        self.t0, self.t_last = None, t
        return math.atan2(cy, cx)
