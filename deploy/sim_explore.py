"""Closed-loop exploration check of the search goal policy on a real building map (offline, no ROS).

    python3 sim_explore.py ../maps/pgo_map_20261125_220954.pcd [--secs 360]

Truth = the 11-25 PGO map rebuilt into the search grid (LiveGrid.rebuild; never-seen cells count as walls). Every
0.4 s: the LiDAR reveals the truth within 8 m (360 deg ray cast), LiveSearch looks (camera 4 m / 90 deg), and every 2 s
the goal policy decides; the robot walks 0.5 m/s down the travel-time field to its goal (like the nav with the planner).
Policies:
    old          what ran on 11-29: argmax E / (C + t0), new goal on reached / 10 s / goal cell looked at / map event
    k2           kappa 2 (far frontiers cost more), otherwise old triggers
    k2+dir       + keep the travel direction (w_dir 0.6)
    k2+dir+keep  + commit (switch only when reached / frontier gone / timeout / 1.5x better)
Prints per policy: goals sent / min, direction reversals (> 120 deg between successive 2 m moves), path length,
searched area at 60 / 120 / 240 / end s, and saves explore_sim.png (paths).
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
from clue.live import CELL, GoalPolicy, LiveGrid, LiveSearch  # noqa: E402
from clue.search2d import FREE, OCC, UNK  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("pcd")
ap.add_argument("--secs", type=float, default=360.0)
ap.add_argument("--plot", default="explore_sim.png")
a = ap.parse_args()

raw = open(a.pcd, "rb").read()
i = raw.index(b"DATA binary\n") + 12
nf = len(raw[:i].decode(errors="replace").split("FIELDS")[1].split("\n")[0].split())
pts = np.frombuffer(raw[i:], "<f4").reshape(-1, nf)[:, :3]
v = np.floor(pts / 0.1).astype(np.int64)
pts = pts[np.unique(v, axis=0, return_index=True)[1]]
P = np.loadtxt(a.pcd.replace(".pcd", "_poses.txt"))
kf = P[:, 1:4]
grid = LiveGrid(size_m=80, center_xy=kf[:, :2].mean(0))
grid.rebuild(pts, kf)
# truth: walls = occupied cells of the rebuilt grid; free = everything else within 6 m of where the robot walked
# (the map's own FREE only has the 16-beam floor rings and would be far too sparse)
from scipy import ndimage  # noqa: E402
occ = grid.known() == OCC
path = np.zeros(occ.shape, bool)
for x, y in kf[:, :2]:
    r, c = grid.cell(x, y)
    path[r, c] = True
near = ndimage.distance_transform_edt(~path) * CELL < 6.0
truth = np.where(occ | ~near, OCC, FREE).astype(np.int8)
H, W = truth.shape
START = tuple(int(v) for v in grid.cell(*kf[0, :2]))
ANG = np.linspace(0, 2 * np.pi, 360, endpoint=False)
STEPS = np.arange(1, int(8.0 / CELL) * 2 + 1) * 0.5


def reveal(known, rc):
    for t in ANG:
        ys = np.rint(rc[0] - np.sin(t) * STEPS).astype(int)
        xs = np.rint(rc[1] + np.cos(t) * STEPS).astype(int)
        ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        ys, xs = ys[ok], xs[ok]
        hit = np.flatnonzero(truth[ys, xs] != FREE)
        n = hit[0] if len(hit) else len(ys)
        known[ys[:n], xs[:n]] = FREE
        if len(hit):
            known[ys[n], xs[n]] = OCC


def descend(dd, goal, pos):
    """Path pos -> goal down the travel-time field (dd from next_goal, seeded at pos)."""
    path, cur = [goal], goal
    for _ in range(4000):
        if cur == pos:
            break
        best, bv = None, dd[cur]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, x = cur[0] + dy, cur[1] + dx
                if (dy or dx) and 0 <= y < H and 0 <= x < W and dd[y, x] < bv:
                    best, bv = (y, x), dd[y, x]
        if best is None:
            break
        cur = best
        path.append(cur)
    return path[::-1]


def run(name):
    known = np.full((H, W), UNK, np.int8)
    s = LiveSearch((H, W), n_unclued=1)
    pol = GoalPolicy(**{"old": dict(kappa=1.0, w_dir=0.0, commit=False), "k2": dict(kappa=2.0, w_dir=0.0, commit=False),
                        "k2+dir": dict(kappa=2.0, w_dir=0.6, commit=False),
                        "k2+dir+keep": dict(kappa=2.0, w_dir=0.6, commit=True)}[name])
    pos, head, t, dt = START, 0.0, 0.0, 0.4
    goal, goal_t, path_, sent, trail, cov = None, 0.0, [], 0, [START], {}
    travel = None
    while t < a.secs:
        reveal(known, pos)
        s.set_map(known)
        s.set_pose(pos, head)
        s.look()
        if int(round(t / dt)) % 5 == 0:                       # decide every 2 s
            reached = goal is not None and math.hypot(goal[0] - pos[0], goal[1] - pos[1]) * CELL < 0.5
            old_trig = goal is None or reached or t - goal_t > 10.0 or s.searched[goal] or True  # map event every 2 s
            tgt, dd = s.next_goal()
            if dd is None or not s.ranked:
                break
            if name == "old" or not pol.commit:
                if old_trig:
                    g, _ = pol.pick(s.ranked, pos, travel, t, reached=reached)
                else:
                    g = goal
            else:
                g, _ = pol.pick(s.ranked, pos, travel, t, reached=reached)
            if g is not None and (goal is None or g != goal):
                if goal is None or math.hypot(g[0] - goal[0], g[1] - goal[1]) * CELL >= 1.5:
                    sent += 1
                goal, goal_t = g, t
                path_ = descend(dd, goal, pos)[1:]
        if path_:                                              # 0.5 m/s = one 0.2 m cell per 0.4 s
            nxt = path_.pop(0)
            head = math.atan2(-(nxt[0] - pos[0]), nxt[1] - pos[1])
            pos = nxt
            trail.append(pos)
            if len(trail) > 10:
                d = np.subtract(trail[-1], trail[-11])
                if np.hypot(*d) > 3:
                    travel = math.atan2(-d[0], d[1])
        for k in (60, 120, 240):
            if k not in cov and t >= k:
                cov[k] = s.searched.sum() * CELL * CELL
        t += dt
    cov["end"] = s.searched.sum() * CELL * CELL
    tr = np.array(trail, float)
    seg = tr[::10]
    mv = np.diff(seg, axis=0)
    ang = np.arctan2(-mv[:, 0], mv[:, 1])
    ok = np.hypot(*mv.T) > 1.5
    rev = sum(1 for i in range(1, len(ang)) if ok[i] and ok[i - 1] and
              abs(math.remainder(ang[i] - ang[i - 1], 2 * math.pi)) > math.radians(120))
    plen = np.sum(np.hypot(*np.diff(tr, axis=0).T)) * CELL
    print("%-12s goals/min %5.1f  reversals %3d  path %5.1f m  searched m2: 60s %5.0f 120s %5.0f 240s %5.0f end %5.0f" % (
        name, sent / (t / 60), rev, plen, cov.get(60, 0), cov.get(120, 0), cov.get(240, 0), cov["end"]))
    return tr


res = {n: run(n) for n in ("old", "k2", "k2+dir", "k2+dir+keep")}
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(20, 6))
    rr, cc = np.nonzero(truth == FREE)
    for axi, (n, tr) in zip(ax, res.items()):
        axi.imshow(np.where(truth == FREE, 1.0, 0.3), cmap="gray", vmin=0, vmax=1)
        axi.plot(tr[:, 1], tr[:, 0], "r-", lw=0.8)
        axi.set_xlim(cc.min() - 5, cc.max() + 5)
        axi.set_ylim(rr.max() + 5, rr.min() - 5)
        axi.set_title(n)
    plt.tight_layout()
    plt.savefig(a.plot, dpi=70)
    print("->", a.plot)
except Exception as e:  # noqa: BLE001
    print("(no plot: %s)" % e)
