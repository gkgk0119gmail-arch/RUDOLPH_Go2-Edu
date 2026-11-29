"""Offline checks for terrain.TerrainMap with a simulated 16-beam LiDAR (no ROS).

    python3 test_terrain.py            # prints a check per scene, exits 1 on failure; --plot saves terrain_test.png

Scene: a 10 x 6 m room, a table (top 0.40-0.45 m: crouch-passable), a person standing at (3, 2.5) for the first
scans only (must fade: free-space carving), the robot walking along y = 1. Loop closure: the second half of the run has
0.4 m of odometry drift in y (walls doubled), then the keyframes get their true poses (must be single again).
"""
import math
import sys

import numpy as np

from clearance_map import BLOCK, CREEP, FREE, UNKNOWN
from terrain import TerrainMap

WALL = 2.0
BOXES = [(-0.1, 10.1, -0.1, 0.0, 0, WALL), (-0.1, 10.1, 6.0, 6.1, 0, WALL),      # walls
         (-0.1, 0.0, -0.1, 6.1, 0, WALL), (10.0, 10.1, -0.1, 6.1, 0, WALL),
         (4.0, 5.5, 4.0, 5.0, 0.35, 0.45),                                        # table top: 0.35 m gap below
         (4.0, 4.05, 4.0, 4.05, 0, 0.35), (5.45, 5.5, 4.0, 4.05, 0, 0.35),        # legs
         (4.0, 4.05, 4.95, 5.0, 0, 0.35), (5.45, 5.5, 4.95, 5.0, 0, 0.35)]
PERSON = (2.8, 3.2, 2.3, 2.7, 0.0, 1.7)
SENSOR_H, BODY_H = 0.45, 0.30


def lidar(o, boxes, max_r=20.0):
    el = np.radians(np.arange(-15, 16, 2.0))
    az = np.radians(np.arange(0, 360, 0.5))
    E, A = np.meshgrid(el, az)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    t = np.full(len(d), max_r)
    fl = d[:, 2] < -1e-6
    t[fl] = np.minimum(t[fl], -o[2] / d[fl, 2])                                  # floor z = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        for b in boxes:
            lo, hi = np.array(b[0::2]), np.array(b[1::2])
            t1, t2 = (lo - o) * inv, (hi - o) * inv
            tn = np.nanmax(np.minimum(t1, t2), 1)
            tf = np.nanmin(np.maximum(t1, t2), 1)
            hit = (tf >= tn) & (tf > 0) & (tn > 0.05)
            t[hit] = np.minimum(t[hit], tn[hit])
    keep = t < max_r - 1e-6
    return o + d[keep] * t[keep, None]


def run(drift=0.0, carve=True, person_scans=40):
    tm = TerrainMap(size_m=30, center_xy=(5, 3), carve_ratio=0.5 if carve else 0.0)
    xs = np.arange(1.0, 9.01, 0.05)                         # 161 scans, 5 cm apart
    true_kf, kf_id, kf_last = {}, -1, None
    for i, x in enumerate(xs):
        true = np.array([x, 1.0, BODY_H])
        dy = drift if i >= len(xs) // 2 else 0.0             # odometry drift in the second half
        est = true + [0, dy, 0]
        if kf_last is None or abs(x - kf_last) >= 0.5 - 1e-9:
            kf_id, kf_last = kf_id + 1, x
            true_kf[kf_id] = (true[0], true[1], true[2], 0.0)
            est_kf = (est[0], est[1], est[2], 0.0)
        o = true + [0, 0, SENSOR_H - BODY_H]
        pts = lidar(o, BOXES + ([PERSON] if i < person_scans else []))
        pts_est = pts + [0, dy, 0]                           # placed with the drifted pose
        tm.add_robot(est[0], est[1], est[2], 0.0)
        tm.add_scan_kf(kf_id, est_kf, pts_est, o + [0, dy, 0])
    return tm, true_kf


def cls_at(tm, x, y):
    """Worst class in the 3 x 3 cells around (x, y) (BLOCK > CREEP > FREE > UNKNOWN), the grid, the window."""
    w = tm.window()
    cls, _ = tm.classes(w)
    r, c = int((y - tm.y0) / tm.res) - w[0], int((x - tm.x0) / tm.res) - w[2]
    nb = cls[r - 1:r + 2, c - 1:c + 2].ravel()
    for k in (BLOCK, CREEP, FREE, UNKNOWN):
        if (nb == k).any():
            return k, cls, w


def wall_rows(tm, x=7.0, y_lo=5.0, y_hi=7.0):
    w = tm.window()
    cls, _ = tm.classes(w)
    c = int((x - tm.x0) / tm.res) - w[2]
    rows = [r for r in range(cls.shape[0]) if y_lo <= tm.y0 + (r + w[0] + 0.5) * tm.res <= y_hi and cls[r, c] == BLOCK]
    return rows


def main():
    name = {BLOCK: "BLOCK", CREEP: "CREEP", FREE: "FREE", UNKNOWN: "UNKNOWN"}
    ok = True

    def check(what, got, want):
        nonlocal ok
        good = got in want if isinstance(want, (tuple, list)) else got == want
        ok &= good
        print("%-4s %-55s %s" % ("ok" if good else "FAIL", what, name.get(got, got)))

    tm, _ = run()
    check("wall (7.0, 6.05) is blocked", cls_at(tm, 7.0, 6.05)[0], BLOCK)
    check("table front edge (4.75, 4.0) is crouch-passable", cls_at(tm, 4.75, 4.0)[0], CREEP)
    check("open floor (7.0, 3.0) is free", cls_at(tm, 7.0, 3.0)[0], FREE)
    check("floor near the wall (7.0, 5.5) is free (floor not carved)", cls_at(tm, 7.0, 5.5)[0], FREE)
    check("person front face (3.0, 2.3), gone later: carved", cls_at(tm, 3.0, 2.3)[0], (FREE, UNKNOWN))
    tm0, _ = run(carve=False)
    check("same spot without carving stays blocked (phantom)", cls_at(tm0, 3.0, 2.3)[0], BLOCK)

    tmd, true_kf = run(drift=0.4)
    yc = lambda rows: tmd.y0 + (np.mean(rows) + tmd.window()[0] + 0.5) * tmd.res if rows else float("nan")
    before = wall_rows(tmd)
    tmd.maybe_rebuild(true_kf, trail_poses=[true_kf[k] for k in sorted(true_kf)])
    after = wall_rows(tmd)
    span = (max(after) - min(after) + 1) * tmd.res if after else 0.0
    print("     wall at x=7 (true y 6.0-6.1): y %.2f before the loop closure (drift +0.4), y %.2f / %.1f m thick after"
          % (yc(before), yc(after), span))
    good = abs(yc(before) - 6.45) < 0.15 and abs(yc(after) - 6.05) < 0.1 and span <= 0.3
    ok &= good
    print("%-4s %s" % ("ok" if good else "FAIL", "loop closure puts the wall back where it is, single"))
    check("after rebuild the person spot is still carved", cls_at(tmd, 3.0, 2.3)[0], (FREE, UNKNOWN))

    # planner on the published terrain, nav in a different odometry frame (map <- odom = 0.3, -0.2, 5 deg)
    import time
    from terrain import OCC_VALUES, TerrainPlanner, decode
    w = tm.window()
    cls, _ = tm.classes(w)
    msg_cls = decode(OCC_VALUES[cls].reshape(-1)).reshape(cls.shape)          # through the topic encoding
    T = (0.3, -0.2, 0.0, math.radians(5))
    to_odom = lambda x, y: (math.cos(T[3]) * (x - T[0]) + math.sin(T[3]) * (y - T[1]),
                            -math.sin(T[3]) * (x - T[0]) + math.cos(T[3]) * (y - T[1]))
    to_map = lambda x, y: (T[0] + math.cos(T[3]) * x - math.sin(T[3]) * y, T[1] + math.sin(T[3]) * x + math.cos(T[3]) * y)
    pl = TerrainPlanner(carrot_m=2.0, period=0.1)
    pl.set_T(T)
    pl.set_terrain(msg_cls, tm.x0 + w[2] * tm.res, tm.y0 + w[0] * tm.res, tm.res)
    sx, sy = to_odom(2.0, 1.0)
    pl.set_pose(sx, sy, 0.3, -T[3])
    pl.set_goal(to_odom(8.0, 5.0))
    t0 = time.time()
    while pl.get()[0] is None and time.time() - t0 < 5:
        time.sleep(0.05)
    c, path, _ = pl.get()
    pl.alive = False
    if path:
        a0, a1 = to_map(*path[0]), to_map(*path[-1])
        print("     planner: %d cells, start (%.2f, %.2f) end (%.2f, %.2f) in map, %.0f ms" % (len(path), *a0, *a1, pl.plan_ms))
    good = bool(path) and math.hypot(a0[0] - 2.0, a0[1] - 1.0) < 0.15 and math.hypot(a1[0] - 8.0, a1[1] - 5.0) < 0.15
    ok &= good
    print("%-4s %s" % ("ok" if good else "FAIL", "TerrainPlanner path from the terrain topic, odom <-> map right"))

    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(18, 6))
        for a, (t, title) in zip(ax, ((tm0, "no carving: person = phantom"), (tm, "with carving"),
                                      (tmd, "drift 0.4 m, after loop-closure rebuild"))):
            _, cls, w = cls_at(t, 5, 3)
            img = np.array([[0.1, 0.1, 0.1], [0.55, 0.55, 0.8], [1, 1, 1], [0.75, 0.75, 0.75]])[cls]
            a.imshow(img, origin="lower", extent=(t.x0 + w[2] * t.res, t.x0 + w[3] * t.res,
                                                  t.y0 + w[0] * t.res, t.y0 + w[1] * t.res))
            a.set_title(title + "\n(black block, blue creep, white free, grey unknown)")
        plt.tight_layout()
        plt.savefig("terrain_test.png", dpi=80)
        print("-> terrain_test.png")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
