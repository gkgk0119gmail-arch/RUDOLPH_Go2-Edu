"""Ground height around the feet for the stair walker v8dp (288 floats, sim/go2_lab/local_map.py).

The XT16 looks down 15 deg only: from 0.45 m it first meets the floor 1.7 m ahead, so everything the walker needs
(-0.5 .. 1.0 m) comes from memory. The D435i (13 deg down, 58 deg high) sees the floor from ~0.8 m ahead of the base.
NearField is a small rolling column grid (5 cm cells, 2.5 cm bins) in the ODOMETRY frame (no loop-closure jumps) fed by both.

Grid out (robot yaw frame, gravity aligned): x -0.5..1.0 (16), y -0.4..0.4 (9), 0.1 m, order [y, x];
height = ground z - base z clipped to +-1, then 144 validity flags (unknown = 0, 0).
numpy only (NX: python 3.8, numpy 1.17).
"""
import math

import numpy as np

GX, GY = np.linspace(-0.5, 1.0, 16), np.linspace(-0.4, 0.4, 9)
_yy, _xx = np.meshgrid(GY, GX, indexing="ij")
GRID = np.stack([_xx.ravel(), _yy.ravel()], 1)                       # [144, 2]
STEP_GAP = 0.23                                                      # a surface further above the one below is overhead


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


class NearField:
    def __init__(self, half=2.4, res=0.05, zres=0.025, nz=96, cap=12, min_hits=3, avg=3, below=1.1, above=0.75):
        self.res, self.zres, self.nz, self.cap, self.min_hits = res, zres, nz, cap, min_hits
        self.n = int(round(2 * half / res))
        self.half, self.below, self.above, self.avg = half, below, above, avg
        self.c = np.zeros((self.n, self.n, nz), np.uint8)            # hits per column bin, toroidal in x, y and z
        self.o = None                                                # integer origin (ix, iy, iz) of the window

    def _roll(self, base):
        """Keep the window centred: cells entering it are cleared."""
        o = np.array([math.floor(base[0] / self.res) - self.n // 2, math.floor(base[1] / self.res) - self.n // 2,
                      math.floor((base[2] - 0.2) / self.zres) - self.nz // 2], np.int64)
        if self.o is None or (np.abs(o - self.o) >= np.array([self.n, self.n, self.nz])).any():
            self.c[:] = 0
        else:
            for ax, m in enumerate((self.n, self.n, self.nz)):
                d = int(o[ax] - self.o[ax])
                if d:
                    new = np.arange(self.o[ax] + m, o[ax] + m) if d > 0 else np.arange(o[ax], self.o[ax])
                    s = [slice(None)] * 3
                    s[ax] = new % m
                    self.c[tuple(s)] = 0
        self.o = o

    def add(self, pts, base):
        """pts [N, 3] in the odometry frame (robot body removed), base = (x, y, z) of the base link."""
        self._roll(base)
        z = pts[:, 2] - base[2]
        p = pts[(z > -self.below) & (z < self.above)]
        q = np.stack([np.floor(p[:, 0] / self.res), np.floor(p[:, 1] / self.res), np.floor(p[:, 2] / self.zres)], 1).astype(np.int64)
        r = q - self.o[None]
        q = q[((r >= 0) & (r < np.array([self.n, self.n, self.nz]))).all(1)]
        if not len(q):
            return
        n, nz = self.n, self.nz
        f = np.unique(((q[:, 0] % n) * n + q[:, 1] % n) * nz + q[:, 2] % nz)      # one count per scan and bin
        flat = self.c.reshape(-1)
        flat[f] = np.minimum(flat[f] + 1, self.cap)

    def carve(self, pts, origin, base, keep=0.06, step=0.04):
        """Rays through filled bins take hits away (people, misplaced points). Short rays only."""
        v = pts - origin[None]
        L = np.linalg.norm(v, axis=1)
        s = np.flatnonzero((L > 0.2) & (L < 3.0))
        if len(s) > 1500:
            s = s[:: len(s) // 1500 + 1]
        if not len(s):
            return
        v, L = v[s], L[s]
        t = np.arange(1, int(3.0 / step))[None] * step
        P = origin[None, None] + (t / L[:, None])[..., None] * v[:, None]
        # stay clear of the surface: grazing rays must not eat the tread they end on
        zmin = 0.05
        ok = (t < L[:, None] - keep) & (P[..., 2] > pts[s, 2][:, None] + zmin)
        q = P[ok]
        q = np.stack([np.floor(q[:, 0] / self.res), np.floor(q[:, 1] / self.res), np.floor(q[:, 2] / self.zres)], 1).astype(np.int64)
        r = q - self.o[None]
        q = q[((r >= 0) & (r < np.array([self.n, self.n, self.nz]))).all(1)]
        n, nz = self.n, self.nz
        f = np.unique(((q[:, 0] % n) * n + q[:, 1] % n) * nz + q[:, 2] % nz)
        flat = self.c.reshape(-1)
        flat[f] = np.where(flat[f] > 0, flat[f] - 1, 0)

    def columns(self, x, y):
        """Occupied bins of the columns under (x, y) [K] -> bool [K, nz] from the lowest bin of the window up, z of bin 0, hits."""
        ix, iy = np.floor(x / self.res).astype(np.int64), np.floor(y / self.res).astype(np.int64)
        ok = (ix >= self.o[0]) & (ix < self.o[0] + self.n) & (iy >= self.o[1]) & (iy < self.o[1] + self.n)
        zi = (self.o[2] + np.arange(self.nz)) % self.nz
        N = self.c[ix % self.n, iy % self.n][:, zi]
        N[~ok] = 0
        return N >= self.min_hits, self.o[2] * self.zres, N

    def grid(self, base, yaw, fill=True):
        """-> [288] float32. base = (x, y, z) base link in the odometry frame."""
        c, s = math.cos(yaw), math.sin(yaw)
        h = np.full((4, len(GRID)), np.nan)
        # 0.1 m cell = 2 x 2 columns around its centre
        for k, (dx, dy) in enumerate(((-.025, -.025), (-.025, .025), (.025, -.025), (.025, .025))):
            gx, gy = GRID[:, 0] + dx, GRID[:, 1] + dy
            h[k] = self._top(base[0] + c * gx - s * gy, base[1] + s * gx + c * gy, base[2])
        good = np.isfinite(h)
        n = good.sum(0)
        hs = np.sort(np.where(good, h, np.inf), 0)
        z = np.where(n > 0, hs[np.maximum((n - 1) // 2, 0), np.arange(len(GRID))], np.nan) - base[2]
        Z = z.reshape(9, 16)
        if fill:
            Z = fill_shadow(fill_small(Z))
        ok = np.isfinite(Z)
        return np.concatenate([np.where(ok, np.clip(Z, -1, 1), 0.0).ravel(), ok.ravel()]).astype(np.float32)

    def _top(self, x, y, zb):
        """Top of the surface the feet can use: climb from the lowest bin, gaps up to STEP_GAP, the rest is overhead.
        Height = hit-weighted mean of the top bins (the top bin alone is the noise maximum, ~2.5 cm too high)."""
        C, z0, N = self.columns(x, y)
        K, nz = C.shape
        zc = z0 + (np.arange(nz) + 0.5) * self.zres
        top, gap = np.full(K, -1), int(round(STEP_GAP / self.zres))
        for b in range(nz):
            up = C[:, b] & ((top < 0) | (b - top <= gap))
            top = np.where(up, b, top)
        k, s, w = np.arange(K), np.zeros(K), np.zeros(K)
        for d in range(self.avg):
            b = np.maximum(top - d, 0)
            n = np.where(top - d >= 0, N[k, b], 0).astype(float)
            s, w = s + n * zc[b], w + n
        return np.where(top >= 0, s / np.maximum(w, 1e-9), np.nan)

    def seed(self, base, z_ground, r=0.45):
        """Start only: the robot stands on ground no sensor has seen. A disc at foot height under the body."""
        self._roll(base)
        g = np.arange(-r, r + 1e-6, self.res)
        X, Y = np.meshgrid(g, g)
        m = np.hypot(X, Y) <= r
        p = np.stack([base[0] + X[m], base[1] + Y[m], np.full(m.sum(), z_ground)], 1)
        for _ in range(self.min_hits):
            self.add(p, base)


def fill_small(Z, tol=0.06):
    """Unknown cells between two known neighbours at the same height (across y, or along x) take that height."""
    for _ in range(2):
        for ax in (0, 1):
            a = np.full_like(Z, np.nan)
            b = np.full_like(Z, np.nan)
            if ax == 0:
                a[1:], b[:-1] = Z[:-1], Z[1:]
            else:
                a[:, 1:], b[:, :-1] = Z[:, :-1], Z[:, 1:]
            with np.errstate(invalid="ignore"):
                m = ~np.isfinite(Z) & (np.abs(a - b) < tol)
            Z = np.where(m, (a + b) / 2, Z)
    return Z


def fill_shadow(Z, gap=3):
    """Unknown runs of up to ``gap`` cells between two known cells along x take the LOWER height: what a step edge hides from
    the camera is the inner part of the tread below (descending) or the tread behind the riser just seen (climbing)."""
    Z = Z.copy()
    known = np.isfinite(Z)
    for j in range(Z.shape[0]):
        k = np.flatnonzero(known[j])
        for a, b in zip(k[:-1], k[1:]):
            if 1 < b - a <= gap + 1:
                Z[j, a + 1:b] = min(Z[j, a], Z[j, b])
    return Z
