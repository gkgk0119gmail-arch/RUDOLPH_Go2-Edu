"""Reference for near_stairs.py: the errors LocalMap (go2_lab/local_map.py) showed v8dp in training, on the same stairs."""
import math, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "deploy"), str(R / "sim")]
import local_height as LH
rng = np.random.default_rng(0)
g, tread = LH.GRID, 0.30
for riser in (0.14, 0.18):
    E = []
    for _ in range(4000):
        x0 = rng.uniform(0, 3)
        f = lambda x: np.floor(x / tread) * riser                      # endless stair
        off, yaw, bias = rng.uniform(-.04, .04, 2), rng.uniform(-.052, .052), rng.uniform(-.03, .03)
        px = math.cos(yaw) * g[:, 0] - math.sin(yaw) * g[:, 1] + off[0]
        h = f(x0 + px) + bias + rng.uniform(-.02, .02, len(g))
        if rng.random() < .5:
            h = np.round(h / .05) * .05
        E.append(h - f(x0 + g[:, 0]))
    e = np.array(E)
    print("training riser %.2f: med %.1f p90 %.1f cm  >5cm %.0f%%  bias %.1f cm | known cells: under 92%%, ahead 92%% x range" %
          (riser, 100 * np.median(abs(e)), 100 * np.percentile(abs(e), 90), 100 * (abs(e) > .05).mean(), 100 * e.mean()))
