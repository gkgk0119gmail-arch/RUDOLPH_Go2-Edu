"""Can the real sensors fill the height grid v8dp needs? Kinematic walk over a stair, XT16 + D435i ray casting.

    python3 -m voxel3d.near_stairs [--jobs 8]        (in sim/, CPU)
Sources: voxel = exploration map (voxel_map.py) read column by column; near_l = NearField, LiDAR only; near_ld = + D435i.
Pose error: 1 %/m drift, 0.6 cm / 0.3 deg jitter per frame (assumed, not measured on the robot). Scans 10 Hz, depth 10 Hz.
"""
import argparse, itertools, json, math, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "deploy"), str(R / "sim")]
import local_height as LH                                             # noqa: E402
import voxel_map as V                                                 # noqa: E402
from voxel3d import lidar                                             # noqa: E402
from voxel3d import world as W                                        # noqa: E402

CAM_P, CAM_PITCH, LID_P = np.array([0.32, 0, 0.055]), 0.227, np.array([0.1454, 0, 0.1331])
_u, _v = np.meshgrid(np.linspace(-1, 1, 56) * math.tan(math.radians(43.5)), np.linspace(-1, 1, 40) * math.tan(math.radians(29)))
CAM_D = np.stack([np.ones(_u.size), -_u.ravel(), -_v.ravel()], 1)
N_STEP, TREAD = 10, 0.30


def make(up, riser, width=1.6, walls=True):
    B = W._B(np.random.default_rng(0))
    H, L = riser * N_STEP, TREAD * N_STEP
    B.add(-4, -3, -0.2, 0, 3, 0.0)
    B.stairs(0, -width / 2, width, 0.0, H, riser, TREAD)
    B.add(L, -3, H - 0.2, L + 4, 3, H)
    if walls:
        for y in (-width / 2 - 0.1, width / 2):
            B.add(0, y, -0.2, L, y + 0.1, H + 2.5)
    b = np.array(B.box)
    w = W.World(b, np.array(B.mat), np.array(B.alb), (0, 0, 0, 0), 1, [], [], [])
    return w, H, L


def ground(w, x, y, z):
    s = w.support(x, y, z, up=0.6)
    return z if s is None else s


def run(a):
    up, riser, hz_v, seed, bh = a
    w, H, L = make(up, riser)
    rng = np.random.default_rng(seed)
    op, sc, _, _ = lidar.scenes(w)
    xs = np.arange(-2.5, L + 1.2, hz_v * 0.1)
    yaw = 0.0 if up else math.pi
    xs = xs if up else xs[::-1] + 1.3
    vm, nl, nd = V.VoxelMap(min_scans=3), LH.NearField(), LH.NearField()
    drift, out, px = np.zeros(3), [], None
    z = 0.0 if up else H
    for k, x in enumerate(xs):
        y = 0.1 * math.sin(k * 0.05)
        c = math.cos(yaw)
        zf, zr = ground(w, x + c * 0.19, y, z), ground(w, x - c * 0.19, y, z)
        z = 0.5 * (zf + zr)
        pitch = -math.atan2(zf - zr, 0.38)                            # rpy convention: nose up = negative pitch
        base = np.array([x, y, z + bh])
        Rt = LH.rot_rpy(rng.normal(0, 0.02), pitch, yaw)
        # estimated pose
        if px is not None:
            drift += rng.normal(0, 0.01, 3) * math.sqrt(abs(x - px))
        px = x
        be = base + drift + rng.normal(0, 0.006, 3)
        Re = LH.rot_rpy(*(rng.normal(0, 0.005, 3))) @ Rt
        # LiDAR
        o = base + Rt @ LID_P
        d, _, _ = lidar._rays(0.72, 0.0)
        t, _, _ = lidar._first_hit(sc, o, d @ Rt.T, 12.0)
        ok = np.isfinite(t) & (t > 0.3)
        pl = LID_P + (t[ok] + rng.normal(0, 0.015, ok.sum()))[:, None] * d[ok]
        pl = pl[~((np.abs(pl[:, 0]) < 0.5) & (np.abs(pl[:, 1]) < 0.3) & (np.abs(pl[:, 2]) < 0.45))] @ Re.T + be
        ol = be + Re @ LID_P
        # D435i, depth noise ~ 0.2 % * z^2 * 2 + 3 mm
        Rc = LH.rot_rpy(0, CAM_PITCH, 0)
        dc = CAM_D @ Rc.T
        nrm = np.linalg.norm(dc, axis=1, keepdims=True)
        t, _, _ = lidar._first_hit(sc, base + Rt @ CAM_P, (dc / nrm) @ Rt.T, 4.0)
        zd = t / nrm[:, 0]
        ok = np.isfinite(t) & (zd > 0.28) & (zd < 3.0) & (rng.random(len(t)) > 0.05)
        zd = zd[ok]
        pd = (CAM_P + (zd + rng.normal(0, 0.003 + 0.004 * zd ** 2))[:, None] * dc[ok]) @ Re.T + be
        oc = be + Re @ CAM_P
        if k % 2 == 0:
            vm.add_scan(pl, ol)
        for m, src in ((nl, ((pl, ol),)), (nd, ((pl, ol), (pd, oc)))):
            for p, q in src:
                m.add(p, be)
                m.carve(p, q, be)
        # truth on the same grid (true pose)
        g = LH.GRID
        tx, ty = x + c * g[:, 0], y + c * g[:, 1]
        near = -0.6 < x < L + 0.6 if up else -0.6 < x < L + 0.6
        if k % 3 or not near:
            continue
        tr = np.array([_gt(w, a_, b_, base[2]) for a_, b_ in zip(tx, ty)]) - base[2]
        # voxel-map readout: highest occupied fine voxel connected from below
        zi = np.arange(math.floor((be[2] - 1.0) / vm.zres), math.floor((be[2] + 0.7) / vm.zres))
        q = np.stack([np.repeat(np.floor((be[0] + c * g[:, 0]) / vm.res), len(zi)), np.repeat(np.floor((be[1] + c * g[:, 1]) / vm.res), len(zi)),
                      np.tile(zi, len(g))], 1).astype(np.int64)
        C = vm.fine_state(q).reshape(len(g), -1) == 2
        top = np.full(len(g), -1)
        for b in range(C.shape[1]):
            top = np.where(C[:, b] & ((top < 0) | (b - top <= 4)), b, top)
        hv = np.where(top >= 0, (zi[np.maximum(top, 0)] + 0.5) * vm.zres - be[2], np.nan)
        res = {"voxel": hv}
        for nme, m in (("near_l", nl), ("near_ld", nd)):
            G = m.grid(be, yaw)
            res[nme] = np.where(G[144:] > 0, G[:144], np.nan)
        out.append((tr, res))
    ban = {"under": (-0.55, 0.25), "0.3-0.6": (0.25, 0.65), "0.7-1.0": (0.65, 1.05)}
    r = {}
    for nme in ("voxel", "near_l", "near_ld"):
        for bn, (lo, hi) in ban.items():
            s = (LH.GRID[:, 0] > lo) & (LH.GRID[:, 0] < hi)
            T = np.stack([o[0][s] for o in out])
            E = np.stack([o[1][nme][s] for o in out]) - T
            # error that remains if the edge is allowed to sit one cell (0.1 m) off, as a 4 cm shift does in training
            f = np.isfinite(E)
            r[nme, bn] = (f.mean(), np.abs(E[f]), E[f])
    return a, r


def _gt(w, x, y, zb):
    b = w.boxes
    m = (b[:, 0] <= x) & (x <= b[:, 3]) & (b[:, 1] <= y) & (y <= b[:, 4]) & (b[:, 5] < zb + 0.75)
    return float(b[m, 5].max()) if m.any() else zb - 1.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    J = list(itertools.product((True, False), (0.14, 0.18), (0.3,), range(a.seeds), (0.34,)))
    with Pool(a.jobs) as p:
        Rr = p.map(run, J, chunksize=1)
    S = []
    for up in (True, False):
        for nme in ("voxel", "near_l", "near_ld"):
            line = "%-5s %-8s" % ("up" if up else "down", nme)
            for bn in ("under", "0.3-0.6", "0.7-1.0"):
                Q = [r[nme, bn] for j, r in Rr if j[0] == up]
                e, cov = np.concatenate([q[1] for q in Q]), np.mean([q[0] for q in Q])
                line += " | %s cov %3.0f%% med %4.1f p90 %4.1f cm >5cm %2.0f%%" % (bn, 100 * cov, 100 * np.median(e), 100 * np.percentile(e, 90), 100 * (e > 0.05).mean())
                S.append(dict(up=up, src=nme, band=bn, cov=float(cov), med=float(np.median(e)), p90=float(np.percentile(e, 90)), gt5=float((e > .05).mean())))
            print(line)
    if a.out:
        json.dump(S, open(a.out, "w"), indent=0)
