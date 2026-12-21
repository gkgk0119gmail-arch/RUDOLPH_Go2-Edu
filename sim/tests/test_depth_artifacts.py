"""go2_lab/depth_artifacts.py deploy_fill == deploy/hipan_nav_policy.py DepthConverter hole handling (bit for bit up to
float rounding), and the artifact model runs. Needs only torch + numpy (no simulator):

    python tests/test_depth_artifacts.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("da", ROOT / "go2_lab/depth_artifacts.py")
da = importlib.util.module_from_spec(spec); spec.loader.exec_module(da)
sys.path.insert(0, str(ROOT.parent / "deploy"))
from hipan_nav_policy import fill_holes  # noqa: E402


def deploy_np(m, fill_left=12, dmax=4.0):
    """The tail of DepthConverter.__call__ after the block median."""
    m = m.copy()
    for c in range(fill_left - 1, -1, -1):
        hole = np.isnan(m[:, c])
        m[hole, c] = m[hole, c + 1]
    m = fill_holes(m, 6, 2.5, 0.4)
    m = np.nan_to_num(m, nan=dmax)
    return (np.clip(m, 0, dmax) / dmax).astype(np.float32)


rng = np.random.default_rng(0)
N, H, W = 64, 64, 112
# piecewise smooth scenes: near walls, a far background, thin legs, plus holes of all sizes
z = np.full((N, H, W), 3.5, np.float32)
for i in range(N):
    for _ in range(4):
        r0, c0 = rng.integers(0, H - 5), rng.integers(0, W - 5)
        z[i, r0:r0 + rng.integers(3, 40), c0:c0 + rng.integers(1, 60)] = rng.uniform(0.4, 4.5)
    z[i] += rng.normal(0, 0.02, (H, W)).astype(np.float32)
art = da.D435iArtifacts(N, "cpu")
zt = art(torch.tensor(z).clamp(max=4.0))
zn = zt.numpy()
ref = np.stack([deploy_np(zn[i]) for i in range(N)])
out = da.deploy_fill(zt).numpy()
err = np.abs(ref - out).max()
print(f"holes per image {np.isnan(zn).mean() * H * W:.0f} px; deploy_fill vs numpy max err {err:.2e}")
assert err < 1e-5, err
# extra: random NaN masks on smooth surfaces (the fill path itself)
m = np.where(rng.random((N, H, W)) < 0.3, np.nan, rng.uniform(0.5, 3.0, (N, 1, 1)) + 0.01 * rng.random((N, H, W)))
err2 = np.abs(np.stack([deploy_np(x) for x in m]) - da.deploy_fill(torch.tensor(m, dtype=torch.float32)).numpy()).max()
print(f"random masks: max err {err2:.2e}")
assert err2 < 1e-5, err2
print("ok")
