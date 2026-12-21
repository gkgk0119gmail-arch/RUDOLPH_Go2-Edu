"""A harness World (world.py) built from a real saved map (.pcd + _poses.txt from the NX map saver).

The map is in the LIO frame (body/IMU at the start), so it carries the drift / tilt of that run: the floor is levelled
with a 1 m floor-height field (the densest low band of points per cell, filled and smoothed), then
  floor     0.1 m cells with floor points (and the cells the robot walked), closed  -> 0.2 m slabs with top z = 0
  obstacles 0.1 m voxels 0.12-2.2 m above the floor with >= 4 points (people walking by leave fewer) (no lone voxels; nothing low on the walked path,
            which drops people who walked by)                                    -> z runs merged along x
walk_cells (coverage metric) = 0.2 m cells reachable from the start (flood fill over floor cells with body room).

    w = pcd_world("/path/map_1221_2149")      # the .pcd and _poses.txt share this stem
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from . import world as W

C = 0.1          # grid [m]


def _load(stem):
    raw = open(stem + ".pcd", "rb").read()
    head = raw[:raw.index(b"DATA binary\n")].decode()
    nf = len(head.split("FIELDS")[1].split("\n")[0].split())
    i = raw.index(b"DATA binary\n") + 12
    p = np.frombuffer(raw[i:], np.float32)[: (len(raw) - i) // 4 // nf * nf].reshape(-1, nf)[:, :3].astype(float)
    q = np.loadtxt(stem + "_poses.txt")
    return p[np.isfinite(p).all(1)], q[:, 1:8]


def _floor_field(p, q, cell=1.0):
    """-> f(x, y): floor height. Start from the plane through the trajectory, then per cell the densest 4 cm band of
    the points 0.9-0.0 m below it."""
    A = np.c_[np.ones(len(q)), q[:, :2]]
    c = np.linalg.lstsq(A, q[:, 2], rcond=None)[0]
    r = p[:, 2] - np.c_[np.ones(len(p)), p[:, :2]] @ c
    m = (r > -0.9) & (r < 0.0)
    x0, y0 = p[:, 0].min() - 1, p[:, 1].min() - 1
    nx, ny = int((p[:, 0].max() - x0) / cell) + 2, int((p[:, 1].max() - y0) / cell) + 2
    ix, iy = ((p[m, 0] - x0) / cell).astype(int), ((p[m, 1] - y0) / cell).astype(int)
    zb = np.clip(((p[m, 2] - (np.c_[np.ones(m.sum()), p[m, :2]] @ c) + 0.9) / 0.04).astype(int), 0, 22)
    H = np.zeros((nx, ny, 23), np.int32)
    np.add.at(H, (ix, iy, zb), 1)
    Hs = H[:, :, :-1] + H[:, :, 1:]                          # 8 cm windows
    k = Hs.argmax(2)
    ok = Hs.max(2) >= 30
    F = -0.9 + (k + 1) * 0.04                               # offset from the plane
    if not ok.any():
        raise ValueError("no floor found")
    idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    F = F[idx[0], idx[1]]
    F = ndimage.median_filter(F, 3)
    gx = x0 + (np.arange(nx) + 0.5) * cell
    gy = y0 + (np.arange(ny) + 0.5) * cell

    def f(x, y):
        fx = np.clip((np.asarray(x) - gx[0]) / cell, 0, nx - 1)
        fy = np.clip((np.asarray(y) - gy[0]) / cell, 0, ny - 1)
        o = ndimage.map_coordinates(F, [fx, fy], order=1, mode="nearest")
        return c[0] + c[1] * np.asarray(x) + c[2] * np.asarray(y) + o
    return f


def pcd_world(stem, ceil=2.2, min_pts=4, clear_r=0.5):
    p, q = _load(stem)
    f = _floor_field(p, q)
    z = p[:, 2] - f(p[:, 0], p[:, 1])
    qz = q[:, 2] - f(q[:, 0], q[:, 1])
    x0, y0 = p[:, 0].min() - 0.5, p[:, 1].min() - 0.5
    nx, ny = int((p[:, 0].max() - x0) / C) + 2, int((p[:, 1].max() - y0) / C) + 2
    ix, iy = ((p[:, 0] - x0) / C).astype(int), ((p[:, 1] - y0) / C).astype(int)
    # floor
    fl = np.zeros((nx, ny), bool)
    m = np.abs(z) < 0.08
    fl[ix[m], iy[m]] = True
    walked = np.zeros((nx, ny), bool)
    walked[((q[:, 0] - x0) / C).astype(int), ((q[:, 1] - y0) / C).astype(int)] = True
    walked = ndimage.binary_dilation(walked, iterations=3)          # 0.3 m around the path
    fl = ndimage.binary_closing(fl | walked, iterations=2) | walked
    # holes in the floor smaller than 4 m2 are glossy-floor dropouts (no return), not drops: fill them
    lab, n = ndimage.label(~fl)
    if n:
        sz = np.bincount(lab.ravel())
        small = sz < int(4.0 / C ** 2)
        small[0] = False
        fl |= small[lab]
    # obstacles
    nz = int(ceil / C)
    m = (z > 0.12) & (z < ceil)
    iz = (z[m] / C).astype(int)
    O = np.zeros((nx, ny, nz), np.int16)
    np.add.at(O, (ix[m], iy[m], iz), 1)
    O = O >= min_pts
    nb = ndimage.convolve(O.astype(np.int8), np.ones((3, 3, 3), np.int8), mode="constant") - O
    O &= nb > 0
    # the robot walked through there, and people walked right beside it (the map keeps them: 12-21 basement, the person
    # following the robot left 'clutter' that closed the corridor in the sim)
    clear = ndimage.binary_dilation(walked, iterations=max(int(round(clear_r / C)) - 3, 0)) if clear_r > 0.3 else walked
    O[clear] = False
    # boxes: floor slabs (runs along x per y row), obstacle z runs merged along x
    box = []
    for j in range(ny):
        col = fl[:, j]
        if not col.any():
            continue
        d = np.diff(np.r_[0, col.astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            box.append((x0 + a * C, y0 + j * C, -0.2, x0 + b * C, y0 + (j + 1) * C, 0.0))
    runs = {}
    for i, j in zip(*np.nonzero(O.any(2))):
        d = np.diff(np.r_[0, O[i, j].astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            runs.setdefault((j, a, b), []).append(i)
    for (j, a, b), xs in runs.items():
        xs = np.sort(np.array(xs))
        br = np.flatnonzero(np.diff(xs) > 1)
        for s, e in zip(np.r_[0, br + 1], np.r_[br, len(xs) - 1]):
            box.append((x0 + xs[s] * C, y0 + j * C, max(a * C, 0.12), x0 + (xs[e] + 1) * C, y0 + (j + 1) * C, b * C))
    box = np.array(box, float)
    mat = np.zeros(len(box), int)
    rng = np.random.default_rng(0)
    alb = rng.uniform(0.25, 0.8, len(box))
    qx, qy, qzz, qw = q[0, 3:7]
    yaw = math.atan2(2 * (qw * qzz + qx * qy), 1 - 2 * (qy * qy + qzz * qzz))
    start = (float(q[0, 0]), float(q[0, 1]), 0.0, yaw)
    w = W.World(box, mat, alb, start, 1, [], [], [], kind="pcd", bounds=(x0, y0, x0 + nx * C, y0 + ny * C),
                floors={1: 0.0})
    # walkable 0.2 m cells reachable from the start: floor, no obstacle below 0.5 m within 0.2 m
    low = ndimage.binary_dilation(O[:, :, : int(0.5 / C)].any(2), iterations=2)
    free = fl & ~low
    lab, _ = ndimage.label(free)
    si, sj = int((start[0] - x0) / C), int((start[1] - y0) / C)
    ls = lab[max(si - 3, 0): si + 4, max(sj - 3, 0): sj + 4]
    ls = ls[ls > 0]
    reach = lab == (np.bincount(ls).argmax() if len(ls) else -1)
    ci, cj = np.nonzero(reach[::2, ::2])
    w.walk_cells[1] = np.c_[x0 + (ci * 2 + 1) * C, y0 + (cj * 2 + 1) * C]
    w.levelled_pose_z = qz
    return w


if __name__ == "__main__":
    import sys
    import time

    t = time.time()
    w = pcd_world(sys.argv[1])
    print("boxes %d  walk cells %d (%.0f m2)  start %s  %.1f s  pose z above floor: median %.2f p5 %.2f p95 %.2f" % (
        len(w.boxes), len(w.walk_cells[1]), len(w.walk_cells[1]) * 0.04, np.round(w.start, 2), time.time() - t,
        np.median(w.levelled_pose_z), *np.percentile(w.levelled_pose_z, [5, 95])))
