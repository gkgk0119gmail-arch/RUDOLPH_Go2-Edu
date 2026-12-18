"""Clue belief on the voxel map: one 2D belief per floor, floors found by the robot, and what the sentence says about the
floor ("3층", "위층") -- which the 2D belief (belief.py, live.py) ignores.

The parser is unchanged (its JSON already has floor / floor_rel): only the projection onto the map is new.

  Levels    floor number <-> height. The robot starts on start_floor; another floor is added when the map shows a large
            flat surface >= 2 m above / below the known ones, or when the robot stands there. Heights between two floors
            (stairs) belong to the nearer one.
  Belief3D  arrays [floor, x, y] at 0.2 m over a fixed square: known (FREE / OCC / UNK; a seen drop counts as OCC: no one
            to look for in a hole), searched (camera), nodet (missed looks). Trust in the speaker, Bayes updates and
            normalisation are Search's (search2d.py), which do not care about the number of dimensions.
            prior of a clue = direction x distance (belief.clue_prior around the place where it was said) x floor factor
              floor said     certainty r on that floor, 1 - r on the other known ones
              not said       P_SAME on the speaker's floor, the rest on the others
            A named floor that nobody has seen yet cannot hold a map: its share waits in a pool. The planner gives the
            pool to what can lead there (stairs going that way; before any are known, to exploring at all).
  spread    people who move: diffusion on each floor (belief.spread), and from floor to floor only through stair links.
"""
from __future__ import annotations

import math

import numpy as np

from . import belief as B
from .search2d import CELL, FREE, OCC, UNK, Search  # noqa: F401

P_SAME = 0.85
P_DETECT_MODEL = 0.8


class Levels:
    def __init__(self, z0, start_floor=1, floor_h=3.0):
        self.z = {int(start_floor): float(z0)}
        self.h = floor_h

    def floor_of(self, z):
        z = np.asarray(z, float)
        nums = np.array(sorted(self.z))
        zs = np.array([self.z[n] for n in nums])
        i = np.abs(z[..., None] - zs).argmin(-1)
        return nums[i]

    def add(self, z):
        """A surface / standing height z far from the known floors -> new floor number, or None."""
        near = min(self.z, key=lambda n: abs(self.z[n] - z))
        dz = z - self.z[near]
        if abs(dz) < 2.0:
            return None
        n = near + int(np.sign(dz)) * max(1, int(round(abs(dz) / self.h)))
        if n in self.z:
            return None
        self.z[n] = float(z)
        return n

    def update(self, z_surfaces, min_cells=75):
        """Heights of mapped flat cells (0.04 m2 each): a 0.1 m height bin with >= 3 m2, >= 2 m off all floors."""
        new = []
        z = np.asarray(z_surfaces, float)
        while len(z):
            d = np.min([np.abs(z - v) for v in self.z.values()], axis=0)
            far = z[d >= 2.0]
            if len(far) < min_cells:
                break
            b, c = np.unique(np.round(far / 0.1).astype(int), return_counts=True)
            c2 = c + np.array([c[b == v + 1].sum() for v in b])
            if c2.max() < min_cells:
                break
            n = self.add(float(b[c2.argmax()]) * 0.1 + 0.05)
            if n is None:
                break
            new.append(n)
        return new


class Belief3D(Search):
    def __init__(self, center_xy, z0, start_floor=1, size_m=80.0, n_unclued=1, beta=0.75, trust_update="reporter",
                 rho=0.7, w_lo=0.1, use_floor=True, floor_h=3.0):
        self.trust, self.beta, self.trust_update, self.rho, self.w_lo = None, beta, trust_update, rho, w_lo
        self.n = int(round(size_m / CELL))
        self.g0 = (int(math.floor(center_xy[0] / CELL)) - self.n // 2, int(math.floor(center_xy[1] / CELL)) - self.n // 2)
        self.levels = Levels(z0, start_floor, floor_h)
        self.use_floor = use_floor                # False: the 2D belief repeated on every floor (ablation)
        self.floors = [int(start_floor)]
        s = (1, self.n, self.n)
        self.known, self.searched, self.nodet = np.full(s, UNK, np.int8), np.zeros(s, bool), np.ones(s)
        self.clues, self.active, self.fixed, self.L_found, self.zpost, self.post = [], {}, {}, {}, {}, {}
        self.D, self.t, self._wkey = 0.0, 0.0, None
        self.found = [None] * n_unclued

    # -- frames ---------------------------------------------------------------------------------------------------
    def cell(self, x, y):
        return (np.floor(np.asarray(x) / CELL).astype(int) - self.g0[0],
                np.floor(np.asarray(y) / CELL).astype(int) - self.g0[1])

    def fidx(self, z):
        """Index into the arrays of the floor each height belongs to."""
        num = self.levels.floor_of(z)
        lut = {f: i for i, f in enumerate(self.floors)}
        return np.vectorize(lut.get, otypes=[int])(num)

    def sync_floors(self):
        """Arrays for floors Levels has added."""
        for f in sorted(self.levels.z):
            if f not in self.floors:
                self.floors.append(f)
                s = (1, self.n, self.n)
                self.known = np.concatenate([self.known, np.full(s, UNK, np.int8)])
                self.searched = np.concatenate([self.searched, np.zeros(s, bool)])
                self.nodet = np.concatenate([self.nodet, np.ones(s)])
                for k in self.post:
                    self.post[k] = np.concatenate([self.post[k], np.zeros(s)])
                self._wkey = None

    # -- clues ----------------------------------------------------------------------------------------------------
    def add_clue(self, c, x, y, yaw, floor):
        """Parsed clue said with the anchor at (x, y, yaw) on floor (number). -> index"""
        k = len(self.clues)
        c = dict(c, by=c.get("by", "reporter0"), anchor_floor=int(floor))
        c["target_floor"] = None
        if c.get("floor") is not None:
            c["target_floor"] = int(c["floor"])
        elif c.get("floor_rel") is not None:
            c["target_floor"] = int(floor) + int(c["floor_rel"])
        self.clues.append(c)
        self.found += [None] * int(c.get("count") or 1)
        said = any(c.get(q) is not None for q in ("direction_deg", "distance_m", "distance_qual"))
        if not said and not (self.use_floor and c["target_floor"] is not None):
            return k                                                  # place words only: no map for them yet
        i, j = self.cell(x, y)
        if said:
            p = B.clue_prior(np.zeros((self.n, self.n), np.int8), CELL, (self.n - 1 - int(j), int(i)), yaw, c)
            p = p[::-1].T
        else:
            p = np.full((self.n, self.n), 1.0 / self.n ** 2)
        self.fixed[k] = p
        self.active[k] = True
        self._wkey = None
        return k

    def floor_factor(self, k):
        """-> (factor per array floor, share in the pool, target floor or None)."""
        F, c = len(self.floors), self.clues[k]
        if not self.use_floor:
            return np.full(F, 1.0 / F), 0.0, None
        t = c["target_floor"]
        r = B.CERTAINTY_R.get(c.get("certainty") or "high", 0.9) if t is not None else P_SAME
        tt = t if t is not None else c["anchor_floor"]
        if tt not in self.floors:
            return np.full(F, (1 - r) / F), r, tt
        a = np.full(F, (1 - r) / max(F - 1, 1))
        a[self.floors.index(tt)] = r if F > 1 else 1.0
        return a, 0.0, t

    def prior(self, k):
        a, _, _ = self.floor_factor(k)
        return a[:, None, None] * self.fixed[k][None]

    def pools(self):
        """[(trust, pool share, target floor)] of the active clues that name a floor not mapped yet."""
        out = []
        for k, on in self.active.items():
            if on:
                _, p, t = self.floor_factor(k)
                if p > 0:
                    out.append((self.weight(k), p, t))
        return out

    def beliefs(self):
        """[(trust, mass [F, x, y] that sums to 1 - pool share)] of the active clues."""
        out = []
        for k, on in self.active.items():
            if not on:
                continue
            b = self.post[k] if k in self.post else self.prior(k) * (self.known != OCC) * self.nodet
            s = b.sum()
            if s > 1e-12:
                out.append((self.weight(k), b / s * (1 - self.floor_factor(k)[1])))
        return out

    # -- evidence -------------------------------------------------------------------------------------------------
    def look(self, f, seen):
        """Camera saw cells `seen` [x, y] of array floor f: searched, nobody detected there."""
        self.searched[f] |= seen
        self.nodet[f][seen] *= 1 - P_DETECT_MODEL
        for k in self.post:
            m = self.post[k][f]
            m[seen] *= 1 - P_DETECT_MODEL
            self.post[k] /= max(self.post[k].sum(), 1e-12)
        self._wkey = None

    def victim_found(self, x, y, z):
        """A person at (x, y, z): fill a slot, credit the clue that explains the place best (and retire it)."""
        i, j = self.cell(x, y)
        v = (int(self.fidx(z)), int(i), int(j))
        best, best_lr = None, 1.0
        for k, on in self.active.items():
            if on:
                lr = self._density_ratio(k, v)
                if lr > best_lr:
                    best, best_lr = k, lr
        slot = next((q for q, f in enumerate(self.found) if f is None), None)
        if slot is None:
            self.found.append(self.t)
        else:
            self.found[slot] = self.t
        if best is not None:
            self.L_found[best] = best_lr
            self.active[best] = False
        self._wkey = None
        return best

    def spread(self, dt, D, links=()):
        """Moving people: diffusion on each floor for dt s; links [((f, i, j), (f', i', j')), ...] = stair cells that
        connect floors (same exchange rate per link as between neighbour cells). Mass is conserved."""
        for k, on in self.active.items():
            if not on:
                continue
            b = self.post.get(k)
            if b is None:
                b = self.prior(k) * (self.known != OCC) * self.nodet
                b = b / max(b.sum(), 1e-12)
            b = np.stack([B.spread(b[f], self.known[f], CELL, dt, D) for f in range(len(self.floors))])
            g = min(D * dt / CELL ** 2, 0.2)
            for p, q in links:
                m = g * (b[p] - b[q])
                b[p] -= m
                b[q] += m
            self.post[k] = b
