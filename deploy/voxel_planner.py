"""Where to go next on the voxel map: clue-weighted tour over frontiers the robot can really stand at, and the path there
(NX: python 3.8, numpy 1.17, scipy 1.3). Uses voxel_map.Layer (supports, motion graph) and sim/clue/belief3d.py.

  goals      only nodes the robot can reach on the motion graph, i.e. on floor that was seen, next to space the camera has
             not searched or the LiDAR has not mapped. Nothing unknown is ever walked on, so a drop needs no
             detector. Glass does (glass.py): the floor behind it is seen through it and looks connected.
  floor maps per floor, projected from the layer: FREE (traversable), OCC (wall / furniture / glass at body height, or a
             DROP: no floor and the LiDAR looked through below floor level), UNK (the rest, including floor whose edge or
             body volume is not settled yet). Unsearched space belongs to the goal that gets to it first through non-OCC
             cells (geodesic), so space behind glass or outside an open window counts for nobody once it is recognised.
  value      E_k = a * rest * G_k / sum G + sum_j w_j m_jk  (as in clue/search2d.py; w_j trust, m_jk clue mass owned by k)
             + pooled mass of clues that name a floor nobody has seen: to goals on stairs going that way, else by G
  order      open tour through up to 9 goal clusters minimising sum E_k * arrival time: exact (Held-Karp over subsets),
             first leg + turn_s per radian. Working band: a goal on another floor costs band_s more, so a floor is
             finished first unless the clue mass upstairs is worth the trip.
  path       shortest time on the motion graph (crouch / stairs at half speed, penalty near edges and obstacles)
"""
import math
import sys
from pathlib import Path

import numpy as np

from voxel_map import BLOCK, GLASS, PENDING, Layer, multi_source  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from clue.belief3d import Belief3D  # noqa: E402
from clue.search2d import CELL, FREE, OCC, UNK  # noqa: E402

CAM_R, CAM_FOV = 4.0, math.radians(90)


def tour_dp(start, T, w):
    """Order minimising sum w_k * arrival_k (exact). start [n], T [n, n] times. -> (order, cost)."""
    n = len(w)
    W = np.array([sum(w[i] for i in range(n) if not s >> i & 1) for s in range(1 << n)])     # weight still waiting
    J = np.full((1 << n, n), np.inf)
    par = np.full((1 << n, n), -1, int)
    for k in range(n):
        J[1 << k, k] = start[k] * W[0]
    for s in range(1, 1 << n):
        for k in range(n):
            if s >> k & 1 and s != 1 << k:
                p = s ^ (1 << k)
                c = J[p] + T[:, k] * W[p]
                i = int(c.argmin())
                J[s, k], par[s, k] = c[i], i
    s, k = (1 << n) - 1, int(J[-1].argmin())
    cost, seq = float(J[-1].min()), []
    while k >= 0:
        seq.append(k)
        k, s = par[s, k], s ^ (1 << k)
    return seq[::-1], cost


class VoxelPlanner:
    def __init__(self, belief, a=1.0, turn_s=6.0, band_s=20.0, cluster_m=2.0, max_clusters=9, t0=10.0, stuck_s=30.0,
                 arrive=0.5, keep=0.6, keep_clue=0.85, hold_r=1.5, fail_s=180.0, fail_r=1.5, layer_kw=None):
        self.b, self.a, self.turn_s, self.band_s = belief, a, turn_s, band_s
        self.cluster_m, self.max_clusters, self.t0, self.stuck_s, self.arrive = cluster_m, max_clusters, t0, stuck_s, arrive
        self.layer_kw, self.keep, self.keep_clue, self.hold_r = layer_kw or {}, keep, keep_clue, hold_r
        self.fail_s, self.fail_r, self.failed, self.failed_at = fail_s, fail_r, [], []
        # a goal given up dead_after times at the same place (one retry) is never chosen again, forgive() or not (12-22 basement-map
        # sim: a gap the body did not fit through was retried every few minutes, back and forth along the corridor)
        self.dead, self.dead_after = [], 2
        # a spot the robot stood at arrive_dead times that is still a frontier is never chosen again: open cells it cannot
        # resolve (under tables, behind a partition) were revisited every few minutes after full coverage (12-22 sim)
        self.arrivals, self.arrive_dead, self._last_arr, self.wide_goals = [], 2, None, []
        self.exhaust_r, self.exhaust_s, self._exh_q, self.exh_log = 0.0, 2.0, [], []
        self.L, self.seen_floor, self.exclude, self.goal, self.path = None, None, [], None, []
        self.gave_up = []
        self.info = {}
        self.drop_band = (-0.45, -0.20)
        # gain = open cells within gain_r (geodesic) of a goal: unlimited, the frontier that floods first into the unknown
        # around the building owned all of it and won every time (12-21 basement: 12 m back to the first room while the
        # corridor ahead was open). Clusters owning fewer than min_gain open cells (clutter shadows) are not worth a trip
        self.gain_r, self.min_gain, self.look_r360 = 4.0, 3, 1.5
        # corridor-straight exploration (12-22 basement: it went to the wall, back and sideways for 3-5 open cells while
        # the corridor ahead was open). wall_band: open cells this close to a wall do not count as gain (the glossy floor
        # at a wall's foot is never seen; walking the corridor middle marks them explored within pend_r anyway).
        # rel_gain: plain exploration (no clue mass) leaves clusters below this share of the biggest for later.
        # centre_s: a cluster's goal is its node furthest from walls among those at most this much further [s]
        self.wall_band, self.rel_gain, self.centre_s, self.goal_clear = 0.0, 0.0, 0.0, 0.0
        self.mix_gain, self._mix, self.front_band, self.plain_rate = 0, False, 0.0, False

    # -- map ------------------------------------------------------------------------------------------------------
    def update_map(self, vmap, pose):
        """New layer + per-floor maps. pose = (x, y, z_feet, yaw)."""
        L = self.L = vmap.layer(**self.layer_kw)
        b = self.b
        if L.N:
            on = L.node_xyz()
            flat = ~L.boundary                                        # inner cells of large surfaces, not furniture tops
            b.levels.update(on[flat, 2])
        b.levels.add(pose[2]) if self._standing(vmap, pose) else None
        b.sync_floors()
        F, n = len(b.floors), b.n
        X, Y, Z = L.shape
        oi, oj = L.org[0] - b.g0[0], L.org[1] - b.g0[1]               # layer index + o = belief index
        i0, i1, j0, j1 = max(0, -oi), min(X, n - oi), max(0, -oj), min(Y, n - oj)
        known = np.full((F, n, n), UNK, np.int8)
        sup = np.zeros((F, n, n), bool)
        pend = np.zeros((F, n, n), bool)
        glass = np.zeros((F, n, n), bool)
        zt = (L.zi + L.org[2] + 1) * L.zres
        val = L.zi >= 0
        fl = np.full(L.zi.shape, -1)
        fl[val] = b.fidx(zt[val])
        ch = np.concatenate([np.zeros((X, Y, 1), np.int32), np.cumsum(L.occ, 2, dtype=np.int32)], 2)
        cg = np.concatenate([np.zeros((X, Y, 1), np.int32), np.cumsum(L.glass, 2, dtype=np.int32)], 2)
        cf = np.concatenate([np.zeros((X, Y, 1), np.int32), np.cumsum(L.free, 2, dtype=np.int32)], 2)
        ii, jj = np.mgrid[0:X, 0:Y]

        def count(c, z, lo, hi):
            """Cells set between heights z + lo and z + hi (per column)."""
            k0 = np.clip(np.round((z + lo) / L.zres).astype(int) - L.org[2], 0, Z)
            k1 = np.clip(np.round((z + hi) / L.zres).astype(int) - L.org[2], 0, Z)
            return c[ii, jj, k1] - c[ii, jj, np.minimum(k0, k1)]
        self.win = (slice(i0 + oi, i1 + oi), slice(j0 + oj, j1 + oj))
        loc = (slice(i0, i1), slice(j0, j1))
        for f, num in enumerate(b.floors):
            z = np.full((X, Y), b.levels.z[num])
            s = np.zeros((X, Y), bool)
            trav = np.zeros((X, Y), bool)
            pd = np.zeros((X, Y), bool)
            near = np.full((X, Y), np.inf)                           # local floor height: nearest support to the floor
            for l in range(L.zi.shape[0]):
                m = (fl[l] == f) & ((np.abs(zt[l] - b.levels.z[num]) < near) | (L.nid[l] >= 0)) & ~(trav & (L.nid[l] < 0))
                # furniture tops above a floor surface do not count as the floor
                m &= (np.abs(zt[l] - b.levels.z[num]) < 0.35) | (L.nid[l] >= 0)
                z[m], near[m], s[m] = zt[l][m], np.abs(zt[l] - b.levels.z[num])[m], True
                trav |= m & (L.nid[l] >= 0)
                pd |= m & (L.cls[l] == PENDING)
            wall = count(ch, z, 0.25, 0.60) > 0
            gl = count(cg, z, 0.25, 0.60) > 0
            # a drop is free space well under the floor: grazing beams over a glossy floor that returns nothing far out
            # carve the floor voxel itself (-0.15..-0.10), which made the 12-21 basement corridor a DROP
            drop = ~s & (count(cf, z, self.drop_band[0], self.drop_band[1]) > 0)
            k = np.full((X, Y), UNK, np.int8)
            k[trav] = FREE
            k[((wall | gl) & ~trav) | drop] = OCC
            known[f][self.win] = k[loc]
            sup[f][self.win] = (s & ~wall)[loc]
            glass[f][self.win] = gl[loc]
            pend[f][self.win] = (pd & ~trav & ~wall & ~gl & ~drop)[loc]
        b.known = known
        # floor whose body volume nobody has seen yet (PENDING): open for exploration even where the camera looked over
        # it (12-22 basement-map sim: the camera 'searched' 4 m of corridor the graph could not enter yet, the frontier
        # nodes touched no open cell -> 'exploration complete' with 3/4 of the corridor never walked)
        self.sup, self.glassm, self.pend = sup, glass, pend
        b._wkey = None

    def _standing(self, vmap, pose):
        t = vmap.trail[-12:]
        return len(t) >= 12 and max(abs(q[2] - pose[2]) for q in t) < 0.08

    def look(self, pose, fov=CAM_FOV, rng=CAM_R):
        """Camera footprint on the robot's floor: rays stop at walls and at floor nobody has seen, pass glass. Plus a
        look_r360 disk all round (the LiDAR sees it, and the robot walked by: the 90 deg camera alone left everything
        beside and behind the walked path open, so the robot turned back to look at where it had just been)."""
        b = self.b
        f = int(b.fidx(pose[2]))
        i0, j0 = b.cell(pose[0], pose[1])
        ang = pose[3] + np.linspace(-fov / 2, fov / 2, int(91 * fov / CAM_FOV))
        r = np.arange(0.5, rng / CELL, 0.5)
        r360 = getattr(self, "look_r360", 0.0)
        if r360 > 0:
            a2 = pose[3] + np.linspace(-math.pi, math.pi, 180, endpoint=False)
            ang = np.r_[ang, a2]
            rr = np.full((len(ang), len(r)), np.inf)
            rr[:len(ang) - len(a2)] = r[None]
            rr[len(ang) - len(a2):] = np.where(r * CELL <= r360, r, np.inf)[None]
        else:
            rr = np.broadcast_to(r[None], (len(ang), len(r)))
        fin = np.isfinite(rr)
        r_ = np.where(fin, rr, 0.0)
        ii = np.clip(np.floor(pose[0] / CELL - b.g0[0] + np.cos(ang)[:, None] * r_).astype(int), 0, b.n - 1)
        jj = np.clip(np.floor(pose[1] / CELL - b.g0[1] + np.sin(ang)[:, None] * r_).astype(int), 0, b.n - 1)
        ok = self.sup[f][ii, jj] | self.glassm[f][ii, jj] | ((np.abs(ii - i0) <= 1) & (np.abs(jj - j0) <= 1))
        vis = np.logical_and.accumulate(ok, axis=1) & fin
        seen = np.zeros((b.n, b.n), bool)
        seen[ii[vis], jj[vis]] = True
        seen[i0, j0] = True
        b.look(f, seen)
        # where the robot has been (pend_r all round, no ray test): unseen-body floor there will not resolve by coming back
        vis = getattr(self, "visited", None)
        if vis is None or vis.shape != b.known.shape:
            v = np.zeros(b.known.shape, bool)
            if vis is not None:
                v[:min(len(vis), len(v))] = vis[:min(len(vis), len(v))]
            vis = self.visited = v
        rp = getattr(self, "pend_r", 1.5) / CELL
        k = int(math.ceil(rp))
        di, dj = np.mgrid[-k:k + 1, -k:k + 1]
        m = di ** 2 + dj ** 2 <= rp ** 2
        ii, jj = i0 + di[m], j0 + dj[m]
        ok = (ii >= 0) & (ii < b.n) & (jj >= 0) & (jj < b.n)
        vis[f, ii[ok], jj[ok]] = True
        return seen

    # -- goals ----------------------------------------------------------------------------------------------------
    def _candidates(self, d):
        """Reachable nodes beside open space, one per 1 m block and floor; who owns which open cell."""
        from scipy import ndimage
        from scipy.sparse import coo_matrix

        b, L = self.b, self.L
        open_ = (b.known != OCC) & ~b.searched
        po = int(getattr(self, "pend_open", 2))
        if po and getattr(self, "pend", None) is not None:
            # 2: only where the robot has not been within pend_r: unseen-body floor along walls and under clutter stays
            # unseen from close by too, and as an endless frontier it sent the robot up and down the corridor (12-22
            # basement-map sim, 400 m walked at 0.78 coverage)
            # 3: also unknown cells with a support seen (not a node yet: glossy floor with too few returns, a rim): the camera
            # 'searched' them (its rays pass over seen support), and that band of searched-unknown cells cut the nodes off
            # the frontier: the goal went back to the first room with the corridor ahead unwalked (run-3 bag A replay).
            # 4: any unknown cell (also beyond edges: costs a look at every window bay, sim edge worlds 0.85 -> 0.74)
            vis = getattr(self, "visited", None)
            if po >= 2 and vis is not None and vis.shape == self.pend.shape:
                unk = b.known == UNK
                more = {2: self.pend, 3: self.pend | (unk & self.sup), 4: unk}[min(po, 4)]
                open_ |= more & ~vis
            else:
                open_ |= self.pend
        if getattr(self, "near_done", True) and getattr(self, "visited", None) is not None and \
                self.visited.shape == open_.shape:
            # within pend_r of where the robot walked counts as explored: wall cells that flicker OCC <-> unknown (carved
            # by grazing beams, never camera-searched because rays stop at walls) were a frontier again after every pass
            open_ &= ~self.visited
        # only while still unknown: the LiDAR's blind ring round the legs is unknown too while the robot stands there,
        # and floor seen later from further away must be open again for the camera (box worlds 0.79 -> 0.74 without)
        open_ &= ~(self._exhausted(open_) & (b.known == UNK))
        r = np.flatnonzero(np.isfinite(d))
        p = L.node_xyz(r)
        nf = b.fidx(p[:, 2])
        ni, nj = b.cell(p[:, 0], p[:, 1])
        ins = (ni >= 0) & (ni < b.n) & (nj >= 0) & (nj < b.n)
        fr = getattr(self, "frontier_r", 0.0)
        rc = max(int(round(fr / CELL)), 1)
        st = np.hypot(*np.mgrid[-rc:rc + 1, -rc:rc + 1]) <= rc + 0.01
        # frontier_r: a node within this of open space is a frontier. With 1 cell (old) a band of cells the camera looked
        # over, or the robot passed near, between the last nodes and the open space left no frontier at all on the real
        # glossy corridor ('1 frontier node, owns 1 cell' -> exploration complete at 11 m, run-3 bag B replay)
        fb = getattr(self, "front_band", 0.0)
        if fb > 0:
            # open space continued through unknown cells for front_band: the robot at the end of the glossy floor it saw
            # has its own pend_r disk counted as explored, and that disk put the open space ahead 1.5 m beyond the last
            # node, out of reach of any frontier look -> the corridor ahead had no goal, it turned back (12-22 replay)
            unk = b.known == UNK
            band = np.stack([ndimage.binary_dilation(o, structure=np.ones((3, 3), bool), iterations=int(round(fb / CELL)),
                                                     mask=u | o) for o, u in zip(open_, unk)])
            near = np.stack([ndimage.binary_dilation(o, structure=st) for o in band])
        else:
            near = np.stack([ndimage.binary_dilation(o, structure=st) for o in open_])
        sel = ins.copy()
        sel[ins] = near[nf[ins], ni[ins], nj[ins]]
        nar = np.ones(len(r), bool)
        if getattr(self, "_mix", False):
            # mixed look: which of these nodes the narrow look (1 cell) would have found too
            n1 = np.stack([ndimage.binary_dilation(o, structure=np.ones((3, 3), bool)) for o in open_])
            nar[ins] = n1[nf[ins], ni[ins], nj[ins]]
        gc = getattr(self, "goal_clear", 0.0)
        if gc > 0 and not b.clues:
            # no goal at a wall's foot, and no share of the open space for one: stray nodes along a wall (sparse returns,
            # the glossy foot) owned the open space beside them and drew the robot to the wall (12-22 basement; corridor
            # test: a node outside the wall took the corridor ahead). Before ownership, so the middle owns it instead
            k = np.flatnonzero(sel)
            clr_n = np.zeros(len(k))
            for f in np.unique(nf[k]):
                kk = k[nf[k] == f]
                i0, i1, j0, j1 = ni[kk].min() - 3, ni[kk].max() + 4, nj[kk].min() - 3, nj[kk].max() + 4
                sub = b.known[f, max(i0, 0):i1, max(j0, 0):j1]
                from scipy import ndimage as _nd
                e = _nd.distance_transform_edt(sub != OCC) * CELL
                clr_n[nf[k] == f] = e[ni[kk] - max(i0, 0), nj[kk] - max(j0, 0)]
            sel[k[clr_n < gc]] = False
        r, nf, ni, nj, p, nar = r[sel], nf[sel], ni[sel], nj[sel], p[sel], nar[sel]
        if len(r) == 0:
            return None
        key = (nf * 10 ** 8 + (ni // 5) * 10 ** 4 + nj // 5).astype(np.int64)
        o = np.lexsort((d[r], key))
        first = np.r_[True, key[o][1:] != key[o][:-1]]
        c = o[first]
        # geodesic ownership of the open cells, window = mapped area + 2 m on every floor
        m = 10
        ws = (slice(max(self.win[0].start - m, 0), min(self.win[0].stop + m, b.n)),
              slice(max(self.win[1].start - m, 0), min(self.win[1].stop + m, b.n)))
        any_known = np.argwhere((b.known != UNK).any(0))              # trim the window to where anything is known
        if len(any_known):
            lo, hi = any_known.min(0) - m, any_known.max(0) + m + 1
            ws = (slice(max(lo[0], 0), min(hi[0], b.n)), slice(max(lo[1], 0), min(hi[1], b.n)))
        ow = open_[:, ws[0], ws[1]]
        F, H, W = ow.shape
        # ownership spreads through open cells only (old), or also through the band of non-wall cells around them
        pas = ow | (b.known[:, ws[0], ws[1]] != OCC) if rc > 1 else ow.copy()
        cf, ci, cj = nf[c], ni[c] - ws[0].start, nj[c] - ws[1].start
        inw = (ci >= 0) & (ci < H) & (cj >= 0) & (cj < W)
        c, cf, ci, cj = c[inw], cf[inw], ci[inw], cj[inw]
        pas[cf, ci, cj] = True
        idx = np.arange(F * H * W).reshape(F, H, W)
        rows, cols = [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            A = (slice(None), slice(0, H - di), slice(max(0, -dj), W - max(0, dj)))
            Bb = (slice(None), slice(di, H), slice(max(0, dj), W - max(0, -dj)))
            ok = pas[A] & pas[Bb]
            if di and dj:
                ok &= pas[A[0], A[1], Bb[2]] & pas[Bb[0], Bb[1], A[2]]
            rows.append(idx[A][ok])
            cols.append(idx[Bb][ok])
        # a candidate owns every open cell around it, diagonal ones too: candidates are picked by an 8-neighbour test, and
        # with the corner rule alone a node touching open space only diagonally owned nothing -> 'none worth going'
        # (NX 12-21 20:29 replay: 2 frontier nodes, 0 open cells owned, robot idle 'nothing reachable left unsearched')
        for di in ((-1, 0, 1) if getattr(self, "own_diag", True) else ()):
            for dj in (-1, 0, 1):
                if di or dj:
                    ii, jj = ci + di, cj + dj
                    k = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
                    k[k] = ow[cf[k], ii[k], jj[k]]
                    rows.append(idx[cf[k], ci[k], cj[k]])
                    cols.append(idx[cf[k], ii[k], jj[k]])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(idx.size, idx.size)).tocsr()
        dist, own = multi_source(g, idx[cf, ci, cj], directed=False)
        own = own.reshape(F, H, W)
        own[~ow] = -1
        return dict(node=r[c], floor=cf, xyz=p[c], own=own, ws=ws, rc=(ni[c], nj[c]), dist=dist.reshape(F, H, W),
                    narrow=nar[c])

    def next_goal(self, pose, t):
        """-> (goal xyz or None, path [M, 3]). Keeps excluding goals the robot reached without resolving them.

        Nothing within frontier_r of open space: look again with frontier_far before saying nothing is left. On the real
        glossy corridor the last nodes ended 0.8 m short of the open cells ('exploration complete' at 11 m, run-3 bag B
        replay); a wide band all the time walked 30-80 % more in the basement-map sim (goals beside seen space)."""
        g0 = self.goal
        far, fr = getattr(self, "frontier_far", 0.0), getattr(self, "frontier_r", 0.0)
        if getattr(self, "mix_gain", 0) > 0 and far > fr:
            # narrow and wide in one look (12-22 basement replay): the glossy corridor ahead shows only to the wide look
            # (its seen floor ends ~1 m short of the open space), and the narrow look found some side pocket nearly
            # every time, so the wide look never ran and the robot went sideways and back. A cluster only the wide
            # look finds must own mix_gain open cells: a corridor or a room, not the space beside seen floor
            self.frontier_r, self._mix = far, True
            try:
                g, path = self._next_goal(pose, t)
            finally:
                self.frontier_r, self._mix = fr, False
            if g is not None and self.info.get("wide"):
                if not any(np.linalg.norm(np.subtract(g[:2], q[:2])) < 0.5 for q in self.wide_goals):
                    self.wide_goals = (self.wide_goals + [tuple(g)])[-200:]
            return g, path
        g, path = self._next_goal(pose, t)
        if g is None and far > fr:
            # the narrow look cleared self.goal: give it back, or the wide look never holds the goal it chose last time
            # and picks afresh every plan (NX 12-22 basement: wide almost always on, goal north-south-north in 2 s)
            self.goal = g0
            why, mg = self.info.get("why", ""), getattr(self, "min_gain", 0)
            # wide: only a big open area (a corridor the band hid) is worth it; small leftovers at both ends of a long
            # corridor made it walk 50 m back and forth after full coverage (basement-map sim, 157 -> 330 m walked)
            self.frontier_r, self.min_gain = far, max(mg, getattr(self, "far_gain", 0))
            try:
                g, path = self._next_goal(pose, t)
            finally:
                self.frontier_r, self.min_gain = fr, mg
            if g is None:
                self.info["why"] = why
            else:
                self.info["wide"] = True
                if not any(np.linalg.norm(np.subtract(g[:2], q[:2])) < 0.5 for q in self.wide_goals):
                    self.wide_goals = (self.wide_goals + [tuple(g)])[-200:]
        return g, path

    def _next_goal(self, pose, t, _again=False):
        from scipy.sparse.csgraph import dijkstra

        b, L = self.b, self.L
        self.info, self._now = {}, t
        s = L.nearest_node(pose[0], pose[1], pose[2])
        if s < 0:
            s = L.nearest_node(pose[0], pose[1], pose[2], r=1.2, dz=0.5)
        if s < 0:
            self.goal, self.path = None, []
            self.info["why"] = "robot not on a walkable node (%d nodes)" % L.N
            return None, []
        d, pred = dijkstra(L.G, directed=True, indices=s, return_predecessors=True)
        if np.isfinite(d).sum() < min(40, max(5, L.N // 20)):
            # the robot's node is cut off (clutter right around the legs, a crouch under a table edge): plan from the best
            # connected node within 0.7 m instead (NX 12-21 20:54 replay: 'no frontier among 1 reachable nodes')
            xyz = L.node_xyz(np.arange(L.N))
            dd = np.hypot(xyz[:, 0] - pose[0], xyz[:, 1] - pose[1])
            # (sim glass seed 5: 15 of 3413 nodes reachable from a pocket among chairs, 'nothing reachable' for 200 s)
            near = np.flatnonzero((dd < 1.0) & (np.abs(xyz[:, 2] - pose[2]) < 0.5))
            best = np.isfinite(d).sum()
            for s2 in near[np.argsort(dd[near])][:12]:
                d2, p2 = dijkstra(L.G, directed=True, indices=int(s2), return_predecessors=True)
                if np.isfinite(d2).sum() > max(best, 4):
                    s, d, pred, best = int(s2), d2, p2, np.isfinite(d2).sum()
        c = self._candidates(d)
        if c is None:
            self.goal, self.path = None, []
            self.info["why"] = "no frontier among %d reachable nodes" % int(np.isfinite(d).sum())
            return None, []
        n, own = len(c["node"]), c["own"]
        sel = own >= 0
        gr = getattr(self, "gain_r", None)
        selg = sel & (c["dist"] <= gr / CELL) if gr else sel                # steps of 1 cell (diagonals too)
        clr, cn = None, None
        if getattr(self, "wall_band", 0.0) > 0 or getattr(self, "centre_s", 0.0) > 0 or getattr(self, "goal_clear", 0.0) > 0:
            from scipy import ndimage
            ws = c["ws"]
            clr = np.stack([ndimage.distance_transform_edt(k != OCC) for k in b.known[:, ws[0], ws[1]]]) * CELL
            if self.wall_band > 0:
                selg = selg & (clr >= self.wall_band)
            ci, cj = c["rc"][0] - ws[0].start, c["rc"][1] - ws[1].start
            okc = (ci >= 0) & (ci < clr.shape[1]) & (cj >= 0) & (cj < clr.shape[2])
            cn = np.zeros(n)
            cn[okc] = clr[c["floor"][okc], ci[okc], cj[okc]]
        G = np.bincount(own[selg], minlength=n).astype(float)
        M = np.zeros(n)
        bl = b.beliefs()
        for w, m in bl:
            mk = np.bincount(own[sel], weights=m[:, c["ws"][0], c["ws"][1]][sel], minlength=n)
            M += w * mk
        rest = max(sum(f is None for f in b.found) - len(bl), 0) + sum(1 - w for w, _ in bl)
        gsh = G / max(G.sum(), 1e-9)
        E = self.a * rest * gsh + M
        self.exclude = [(q, u) for q, u in self.exclude if u > t]
        skip = np.zeros(n, bool)                                      # not even as the stop of a cluster beside it
        for q, _ in self.exclude:
            skip |= np.linalg.norm(c["xyz"] - np.asarray(q)[None], axis=1) < 0.7
        self.failed = [(q, u) for q, u in self.failed if u > t]
        if self.failed:
            skip |= self._through_failed(c["node"], s, pred, d, pose)
        for q in self.dead:
            skip |= np.linalg.norm(c["xyz"][:, :2] - np.asarray(q[:2])[None], axis=1) < self.fail_r
        skip |= self._arrived_often(c["xyz"])
        # pooled clues: goals on the way to that floor (off every floor height, in the right direction)
        here = int(b.levels.floor_of(pose[2]))
        for w, p, tf in b.pools():
            up = np.sign(tf - here)
            z = c["xyz"][:, 2]
            lv = np.array([b.levels.z[b.floors[f]] for f in c["floor"]])
            dz = (z - b.levels.z[here]) * up
            stair = dz > 0.25
            stair &= (np.abs(z - lv) > 0.25) | (np.array([b.floors[f] for f in c["floor"]]) != here)
            # further up counts more, and steps that go on count more than a stage or a table-high landing
            q = np.where(stair & ~skip, dz ** 2 * (1 + 4 * self._goes_on(c["node"], up)), 0.0)
            E += w * p * (q / q.sum() if q.sum() > 0 else gsh)
        C = d[c["node"]]
        Ec = E - self.a * rest * gsh                                    # clue part (belief, pooled)
        # clusters (same floor, within cluster_m)
        cl, mem = [], {}
        for i in np.argsort(C):
            if skip[i]:
                continue
            for k in cl:
                if c["floor"][k["rep"]] == c["floor"][i] and \
                        np.linalg.norm(c["xyz"][k["rep"]] - c["xyz"][i]) <= self.cluster_m:
                    k["E"] += E[i]
                    k["G"] += G[i]
                    k["Ec"] += Ec[i]
                    k["m"].append(i)
                    mem[i] = k
                    break
            else:
                cl.append(dict(rep=i, E=float(E[i]), G=float(G[i]), Ec=float(Ec[i]), m=[i]))
                mem[i] = cl[-1]
        if clr is not None and getattr(self, "centre_s", 0.0) > 0:
            # the nearest node of a frontier is usually at the wall the robot is closer to: aim at the middle instead
            ok = okc
            kn = b.known[:, c["ws"][0], c["ws"][1]]
            for k in cl:
                r0 = k["rep"]
                m_ = np.array(k["m"])
                m_ = m_[(C[m_] <= C[r0] + self.centre_s) & ok[m_] & (np.abs(c["xyz"][m_, 2] - c["xyz"][r0, 2]) < 0.15)]
                # only nodes the nearest one sees without a wall between: a stray node outside a sparsely seen wall has
                # unknown space (no wall) all round and looked like the middle (corridor test: the goal behind the wall)
                inside = []
                for q in m_:
                    t_ = np.linspace(0, 1, max(int(abs(ci[q] - ci[r0]) + abs(cj[q] - cj[r0])) + 1, 2))
                    ii = np.round(ci[r0] + (ci[q] - ci[r0]) * t_).astype(int)
                    jj = np.round(cj[r0] + (cj[q] - cj[r0]) * t_).astype(int)
                    if ok[r0] and not (kn[c["floor"][q], ii, jj] == OCC).any():
                        inside.append(q)
                if inside:
                    inside = np.array(inside)
                    k["rep"] = int(inside[np.argmax(cn[inside])])
        # exploration done where only clutter shadows are left: a cluster must own min_gain open cells or clue mass
        mg = getattr(self, "min_gain", 0)
        n_small = sum(1 for k in cl if k["G"] < mg and k["Ec"] <= 1e-6)
        cl = [k for k in cl if k["G"] >= mg or k["Ec"] > 1e-6]
        if getattr(self, "_mix", False):
            mixg = self.mix_gain
            for k in cl:
                k["nar"] = bool(np.any(c["narrow"][k["m"]]))
            n_small += sum(1 for k in cl if not k["nar"] and k["G"] < mixg and k["Ec"] <= 1e-6)
            cl = [k for k in cl if k["nar"] or k["G"] >= mixg or k["Ec"] > 1e-6]
        rg = getattr(self, "rel_gain", 0.0)
        if rg > 0 and cl:
            # biggest open space first: a small pocket beside the way is walked past (and marked explored) on the way,
            # or is the biggest left later
            gmax = max(k["G"] for k in cl)
            for k in cl:
                k["late"] = k["G"] < rg * gmax and k["Ec"] <= 1e-6
            cl = [k for k in cl if not k["late"]]
        # the goal the robot walks to stays where it is while its frontier is open (within hold_r): the nearest-in-time
        # node of its cluster moves with the robot, and a goal that moved > 1 m lost the 'keep' test (12-21 hallway: a
        # new goal every few seconds, back and forth between rooms)
        held = None
        sig = (len(b.clues), sum(f is not None for f in b.found), len(b.floors))
        news, self._sig = sig != getattr(self, "_sig", sig), sig    # a clue, a find or a new floor: choose afresh
        if self.goal is not None and not news:
            dq = np.linalg.norm(c["xyz"] - np.asarray(self.goal)[None], axis=1)
            dq[skip] = np.inf
            i = int(dq.argmin())
            if dq[i] < self.hold_r and i in mem:
                held = mem[i]
                held["rep"] = i
        cl = [k for k in cl if k["E"] > 1e-9]
        if not cl and self.exclude and not _again:                   # only given-up goals are left: try them again
            self.exclude, self.gave_up = [], []
            return self._next_goal(pose, t, _again=True)
        if not cl:
            self.goal, self.path = None, []
            self.info["why"] = ("%d frontier nodes, %d skipped (given up %d, reached %d), none worth going: open cells "
                                "owned %d, %d clusters below %d cells, unfound %.2f, belief %.3f") % (
                n, int(skip.sum()), len(self.failed), len(self.exclude), int(G.sum()), n_small, mg, rest, float(M.sum()))
            return None, []
        cross = np.array([b.floors[f] != here for f in c["floor"]]) * self.band_s
        cl = sorted(cl, key=lambda k: -k["E"] / (C[k["rep"]] + cross[k["rep"]] + self.t0))
        if held is not None and held["E"] > 1e-9 and (held["G"] >= mg or held["Ec"] > 1e-6) and not held.get("late") and \
                not any(k is held for k in cl[:self.max_clusters]):
            cl = cl[:self.max_clusters - 1] + [held]
        cl = cl[:self.max_clusters]
        reps = np.array([k["rep"] for k in cl])
        w = np.array([k["E"] for k in cl])
        start = C[reps] + cross[reps]
        v = c["xyz"][reps, :2] - np.array(pose[:2])
        nv = np.hypot(v[:, 0], v[:, 1])
        turn = np.arccos(np.clip((v @ np.array([math.cos(pose[3]), math.sin(pose[3])])) / np.maximum(nv, 1e-6), -1, 1))
        start = start + self.turn_s * turn * (nv > 1e-6)
        if len(reps) > 1 and getattr(self, "plain_rate", False) and not b.clues and not any(k["Ec"] > 1e-6 for k in cl):
            # plain exploration: the best gain per time (gain / (walk + turn + t0)), not a tour. The tour minimising the
            # gain-weighted arrival times took the small pocket beside the way first ('pick it up on the way'), which on
            # a corridor is the sideways and back walking of 12-22 (replay: pocket E 0.12 before the corridor ahead 0.38)
            rate = w / (start + self.t0)
            seq = [int(np.argmax(rate))] + [j for j in np.argsort(-rate) if j != int(np.argmax(rate))]
            cost = float(start[seq[0]])
            hk = [j for j, k in enumerate(cl) if k is held]
            if hk and hk[0] != seq[0] and rate[hk[0]] >= self.keep * rate[seq[0]]:
                seq = [hk[0]] + [j for j in seq if j != hk[0]]                 # keep the goal unless 1/keep x better
        elif len(reps) > 1:
            T = dijkstra(L.G, directed=True, indices=c["node"][reps])[:, c["node"][reps]]
            T[~np.isfinite(T)] = 1e4
            T += (c["floor"][reps][:, None] != c["floor"][reps][None]) * self.band_s
            seq, cost = tour_dp(start, T, w)
            # keep walking to the goal the robot already has unless another tour is clearly better: two goals of equal
            # worth on either side would otherwise make it turn back and forth on the spot
            hk = [j for j, k in enumerate(cl) if k is held]
            if hk:
                k = hk[0]
                if k != seq[0]:
                    only = np.full(len(reps), 1e6)
                    only[k] = start[k]
                    s2, c2 = tour_dp(only, T, w)
                    # plain exploration: switch only for a 40 % better tour (12-21: robot turned back every few s).
                    # With clues the stronger hold found fewer people upstairs in the sim (multi 0.97 -> 0.84): 0.85
                    keep = self.keep_clue if b.clues else self.keep
                    if s2[0] == k and cost > keep * c2:
                        seq, cost = s2, c2
        else:
            seq, cost = [0], 0.0
        g = int(c["node"][reps[seq[0]]])
        path = [g]
        while path[-1] != s and pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        self.path = L.node_xyz(path[::-1])
        self.goal = self.path[-1]
        self.info = dict(n_cand=n, E=w[seq], G=np.array([cl[j]["G"] for j in seq]), order=c["xyz"][reps[seq]],
                         floor=here, cost=cost, time=float(d[g]))
        if getattr(self, "_mix", False) and not cl[seq[0]].get("nar", True):
            self.info["wide"] = True
        return self.goal, self.path

    def path_to(self, pose, xyz):
        """Path on the motion graph to the reachable node nearest to xyz (exploration done: back to the start).
        -> (goal, path) or (None, [])"""
        from scipy.sparse.csgraph import dijkstra

        L = self.L
        if L is None or L.N == 0:
            return None, []
        s = L.nearest_node(pose[0], pose[1], pose[2])
        if s < 0:
            s = L.nearest_node(pose[0], pose[1], pose[2], r=1.2, dz=0.5)
        if s < 0:
            return None, []
        d, pred = dijkstra(L.G, directed=True, indices=s, return_predecessors=True)
        r = np.flatnonzero(np.isfinite(d))
        p = L.node_xyz(r)
        e = np.hypot(p[:, 0] - xyz[0], p[:, 1] - xyz[1]) + 2.0 * np.abs(p[:, 2] - xyz[2])
        g = int(r[int(e.argmin())])
        path = [g]
        while path[-1] != s and pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        path = L.node_xyz(path[::-1])
        return path[-1], path

    def arrived(self, pose, goal):
        """On stairs the next step shows only from close by: go right up to the goal there."""
        off = abs(goal[2] - min(self.b.levels.z.values(), key=lambda z: abs(z - goal[2]))) > 0.25
        # on a floor: 1.2 m height tolerance (0.6 before 12-22 evening). SLAM height drifted 0.9 m in the real basement, the
        # robot stood at its goal and was never 'there', so it gave the goal and the corridor behind it up as 'not moving'.
        # Floors are > 2.5 m apart, so a goal on another floor is still not here
        return math.hypot(goal[0] - pose[0], goal[1] - pose[1]) < (min(0.35, self.arrive) if off else self.arrive) and \
            abs(goal[2] - pose[2]) < (0.35 if off else getattr(self, "arrive_dz", 1.2))

    def give_up(self, goal, t):
        """Walking brought the robot no closer (clutter the map calls open: chair legs, a gap too narrow for the body):
        skip goals within fail_r of it and goals whose path runs through there for fail_s, twice as long every time it
        happens at the same place (at most 8x); the dead_after-th time there: never again (inf). -> seconds"""
        k = sum(np.linalg.norm(np.subtract(goal[:2], q[:2])) < self.fail_r for q in self.failed_at)
        self.failed_at.append(tuple(goal))
        dur = self.fail_s * 2 ** min(k, 3)
        self.failed.append((tuple(goal), t + dur))
        if self.dead_after and k + 1 >= self.dead_after:
            self.dead.append(tuple(goal))
            dur = math.inf
        if self.goal is not None and np.linalg.norm(np.subtract(self.goal[:2], goal[:2])) < self.fail_r:
            self.goal, self.path = None, []
        return dur

    def forgive(self):
        """Nothing reachable but goals were given up: try them again (a robot that was itself wedged gives up every goal
        from the same spot). failed_at stays, so the next failure at the same place is skipped twice as long. -> n"""
        n = len(self.failed)
        self.failed = []
        return n

    def _through_failed(self, cand, s, pred, d, pose):
        """Candidates within fail_r of a given-up goal, or whose shortest path passes within 0.6 fail_r of one (not
        counting the part within 1.2 m of the robot: it often stands right where it gave up)."""
        xyz = self.L.node_xyz(np.arange(self.L.N))
        bad = np.zeros(self.L.N, bool)
        for q, _ in self.failed:
            bad |= np.linalg.norm(xyz[:, :2] - np.asarray(q[:2])[None], axis=1) < 0.6 * self.fail_r
        bad &= np.hypot(xyz[:, 0] - pose[0], xyz[:, 1] - pose[1]) > 1.2
        thr = bad.copy()
        order = np.argsort(d)
        for n in order[np.isfinite(d[order])]:                    # a tree node is reached after its parent
            p = pred[n]
            if p >= 0 and thr[p]:
                thr[n] = True
        out = thr[cand]
        for q, _ in self.failed:
            out |= np.linalg.norm(xyz[cand, :2] - np.asarray(q[:2])[None], axis=1) < self.fail_r
        return out

    def _exhausted(self, open_):
        """Unknown cells within exhaust_r (line of sight) of a goal the robot stood at that are still unknown exhaust_s
        later: it went there and looked, nothing comes back from them (a room floor without returns: dark or glossy, a void) -> done.
        The same room was a goal again from every node along its door, 36 m back each time after full coverage
        (basement-map sim, side rooms seen as walls only). Known floor the camera has not looked at stays open."""
        ex = getattr(self, "exh", None)
        if ex is None or ex.shape != open_.shape:
            v = np.zeros(open_.shape, bool)
            if ex is not None:
                v[:min(len(ex), len(v))] = ex[:min(len(ex), len(v))]
            ex = self.exh = v
        r, now, b = getattr(self, "exhaust_r", 0.0), getattr(self, "_now", None), self.b
        if r <= 0 or now is None:
            return ex
        keep = []
        for g, ta in self._exh_q:
            if now - ta < getattr(self, "exhaust_s", 2.0):
                keep.append((g, ta))
                continue
            try:
                f = int(b.fidx(np.array([g[2]]))[0])
            except (TypeError, ValueError):                             # a floor not in the map any more
                continue
            ci, cj = b.cell(np.array([g[0]]), np.array([g[1]]))
            # in line of sight only (rays stop at a wall cell): a room behind a wall was not looked at from here
            ang = np.linspace(-math.pi, math.pi, 240, endpoint=False)
            st = np.arange(1, int(math.ceil(r / CELL)) + 1)
            ii = np.floor(ci[0] + 0.5 + np.cos(ang)[:, None] * st).astype(int)
            jj = np.floor(cj[0] + 0.5 + np.sin(ang)[:, None] * st).astype(int)
            ins = (ii >= 0) & (ii < b.n) & (jj >= 0) & (jj < b.n) & (f < len(ex))
            ii, jj = np.clip(ii, 0, b.n - 1), np.clip(jj, 0, b.n - 1)
            clear = np.logical_and.accumulate(ins & (b.known[f][ii, jj] != OCC), axis=1)
            ii, jj = ii[clear], jj[clear]
            new = open_[f, ii, jj] & (b.known[f, ii, jj] == UNK) & ~ex[f, ii, jj]
            ex[f, ii[new], jj[new]] = True
            self.exh_log.append((g, int(new.sum())))
        self._exh_q = keep
        return ex

    def note_arrival(self, goal):
        """The robot stands at goal (once per goal)."""
        if self._last_arr is not None and np.linalg.norm(np.subtract(goal[:2], self._last_arr[:2])) < 0.3:
            return
        self._last_arr = tuple(goal)
        # a goal only the wide look found counts as arrive_dead arrivals: stood there once and still open, it is a spot
        # the camera cannot clear (basement-map sim: 50 m trips between leftovers at both ends after full coverage)
        wide = any(np.linalg.norm(np.subtract(goal[:2], q[:2])) < 0.5 for q in self.wide_goals)
        # not with the mixed look: wide goals are most goals there (the end of the glossy floor seen), and one arrival
        # at each blacklisted the corridor ahead within 1 m for good (12-22 replay: 9 of 13 frontier nodes skipped)
        mix = getattr(self, "mix_gain", 0) > 0
        self.arrivals += [tuple(goal)] * (max(self.arrive_dead, 1) if wide and not mix else 1)
        if wide or getattr(self, "exhaust_all", False):
            # only after the wide look (the frontier beside the walked nodes is used up): with every goal it cost sim box
            # worlds 0.78 -> 0.73 (unknown floor the robot would have seen from the next goal anyway)
            self._exh_q.append((tuple(goal), getattr(self.b, "t", None) or getattr(self, "_now", 0.0)))

    def _arrived_often(self, xyz):
        """Candidates within 1 m of a spot the robot stood at arrive_dead times."""
        out = np.zeros(len(xyz), bool)
        if not self.arrive_dead or len(self.arrivals) < self.arrive_dead:
            return out
        a = np.array(self.arrivals)[:, :2]
        for q in a:
            if (np.linalg.norm(a - q[None], axis=1) < 1.0).sum() >= self.arrive_dead:
                out |= np.linalg.norm(xyz[:, :2] - q[None], axis=1) < 1.0
        return out

    def reached_unresolved(self, goal, t):
        """The robot stands at goal but it is still the best one (the camera never faced the rest): skip it a while,
        twice as long every time it happens at the same place."""
        k = sum(np.linalg.norm(np.subtract(goal, q)) < 0.7 for q in self.gave_up)
        self.gave_up.append(tuple(goal))
        self.exclude.append((tuple(goal), t + self.stuck_s * 2 ** min(k, 5)))

    def _goes_on(self, nodes, up):
        """Does a support (seen, whatever its class) lie one more step up (or down) beside the node?"""
        L = self.L
        i, j, z = L.node_i[nodes], L.node_j[nodes], L.node_zi[nodes]
        out = np.zeros(len(nodes), bool)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
            a, b = np.clip(i + dx, 0, L.shape[0] - 1), np.clip(j + dy, 0, L.shape[1] - 1)
            q = L.zi[:, a, b]
            dz = (q - z[None]) * up * L.zres
            out |= ((q >= 0) & (dz > 0.09) & (dz < 0.26)).any(0)
        return out
