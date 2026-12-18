"""Ground truth: which people can be seen at all from somewhere the robot can walk (closed glass, sealed rooms)."""
import math
from collections import deque

import numpy as np

from . import lidar, world as W


def reachable(w, res=0.2, r=0.12):
    """Cells (i, j, z) the simulated body reaches from the start: the same step, drop and clearance rules as run.py."""
    x, y, z, _ = w.start
    s = (int(x // res), int(y // res), round(z, 2))
    seen, q = {s}, deque([s])
    x0, y0, x1, y1 = w.bounds
    while q:
        i, j, z = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            zz, ok = z, True
            for f in (0.25, 0.5, 0.75, 1.0):
                px, py = (i + 0.5 + di * f) * res, (j + 0.5 + dj * f) * res
                if not (x0 <= px <= x1 and y0 <= py <= y1):
                    ok = False
                    break
                nz = w.support(px, py, zz)
                if nz is None or nz < zz - W.FALL_DZ or w.body_clear(px, py, nz, r=r)[0] < W.GAP_CROUCH:
                    ok = False
                    break
                zz = nz
            n = (i + di, j + dj, round(zz, 2))
            if ok and n not in seen:
                seen.add(n)
                q.append(n)
    a = np.array(sorted(seen), float)
    return np.c_[(a[:, :2] + 0.5) * res, a[:, 2]]


def findable(w, victims=None, P=None, cam_r=4.0):
    """[bool per victim]: visible (through glass too) within cam_r of some reachable cell."""
    P = reachable(w) if P is None else P
    out = []
    for v in (w.victims if victims is None else victims):
        v = np.asarray(v) + [0, 0, 0.25]
        o = P + [0, 0, 0.35]
        d = v - o
        L = np.linalg.norm(d, axis=1)
        k = (np.hypot(d[:, 0], d[:, 1]) < cam_r - 0.1) & (np.abs(P[:, 2] - v[2] + 0.25) < 1.2) & (L > 0.05)
        if not k.any():
            out.append(bool((L <= 0.05).any()))
            continue
        t, _, _ = lidar._first_hit(lidar.scenes(w)[1], o[k], d[k] / L[k, None], 10.0)
        out.append(bool((t > L[k] - 0.1).any()))
    return out
