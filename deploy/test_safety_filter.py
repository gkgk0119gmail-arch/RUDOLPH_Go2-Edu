"""Synthetic live-scan test of safety_filter.sector_limits: robot walks +x at 0.4 m/s through a corridor (walls y=+-0.8)
with a 0.10 m step at x=2.5 (walkable), a beam with its bottom at 0.40 m at x=4.0-4.3 (creep), a person crossing at
x=3.0 during t=2-4 s then gone, and a 0.25 m box at x=6.0 (blocked). XT16 ground blind zone: points within 1.6 m of
the sensor below 0.3 m are not seen. 10 Hz scans, 2 s memory (+ blind-zone retention), 3-scan confirmation, 1 cm noise."""
import sys, math
from collections import deque
import numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else __import__('os').path.dirname(__file__))
import safety_filter as sf
from clearance_map import ClearanceGrid
rng = np.random.RandomState(0)

def scene(t):
    P = []
    X, Y = np.mgrid[-2:9:0.05, -0.8:0.8:0.05]; P.append(np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)])  # floor
    for yw in (-0.8, 0.8):
        X, Z = np.mgrid[-2:9:0.05, 0:1.0:0.05]; P.append(np.c_[X.ravel(), np.full(X.size, yw), Z.ravel()])
    X, Y = np.mgrid[2.5:2.8:0.03, -0.8:0.8:0.05]; P.append(np.c_[X.ravel(), Y.ravel(), np.full(X.size, 0.10)])  # step top
    X, Y = np.mgrid[4.0:4.3:0.03, -0.8:0.8:0.05]
    for z in (0.40, 0.55): P.append(np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)])                    # beam
    Y, Z = np.mgrid[-0.8:0.8:0.04, 0:0.25:0.04]; P.append(np.c_[np.full(Y.size, 6.0), Y.ravel(), Z.ravel()])  # box face
    if 2.0 <= t <= 4.0:                                                                                   # person
        py = -0.8 + (t - 2.0) * 0.8
        Y, Z = np.mgrid[py - 0.2:py + 0.2:0.04, 0:1.0:0.05]; P.append(np.c_[np.full(Y.size, 3.0), Y.ravel(), Z.ravel()])
    return np.vstack(P)

g = ClearanceGrid(size_m=30, res=0.1, center_xy=(3, 0), min_scans=3, use_trail=False)
mem = sf.ShortMemory(g, 2.0); t = 0.0; x = 0.0; rows = []
while x < 6.2:
    sx = x + 0.17
    pts = scene(t)
    d = np.hypot(pts[:, 0] - sx, pts[:, 1])
    vis = ~((d < 1.6) & (pts[:, 2] < 0.3)) & (d < 10) & (pts[:, 0] > x - 0.3)   # blind zone, no view through the body
    pts = pts[vis]
    pts = pts[rng.rand(len(pts)) < 0.3]
    pts = pts + rng.normal(0, 0.01, pts.shape)
    g.add_pose(x, 0, 0.342, 0.0, 0.0)
    mem.add(g.add_scan(pts, sensor_xy=(sx, 0)), t, (sx, 0))
    sc, hc, here = sf.sector_limits(g, x, 0.0, 0.0)
    v = 0.4 * sc[0]
    rows.append((t, x, sc[0], hc[0], sc[8], sc[4]))
    x += v * 0.1; t += 0.1
    if t > 40: break
for r in rows[::5]:
    print("t %5.1f x %.2f  fwd scale %.2f hcap %.2f | back %.2f left %.2f" % r)
a = np.array(rows)
print("stopped at x = %.2f (box face 6.0: body front 0.40 + stop 0.10 -> ~5.5)" % a[-1, 1], "final t %.1f" % a[-1, 0])
print("min hcap near beam (x 3.3-4.3): %.2f (want 0.20: gap 0.40 - 0.20)" % a[(a[:, 1] > 3.3) & (a[:, 1] < 4.3), 3].min())
print("min fwd scale x<5.0 (step, person gone, beam): %.2f" % a[a[:, 1] < 5.0, 2].min())
