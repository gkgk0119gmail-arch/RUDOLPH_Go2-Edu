"""Real D435i depth artifacts on the simulated student depth image, then the SAME hole handling as the robot.

The robot (deploy/hipan_nav_policy.py, DepthConverter) turns the real depth into the 64 x 112 student image as:
block median of the valid pixels (none valid -> NaN) -> ``fill_left`` (left-edge no-depth band, 12 columns, copied
from the right) -> ``fill_holes`` (short gaps inside one near surface: linear fill, rows then columns) -> NaN = 4 m ->
clip / 4. The ray-cast sim image has none of the holes, so the old students never saw a hole (a hole reads as open
space, 4 m). Here: ``D435iArtifacts`` punches real-like holes into the metric image (NaN), ``deploy_fill`` is a batched
torch copy of the deploy code (checked against it in tests/test_depth_artifacts.py).

Artifacts (per robot and episode: rates; per frame: where), from the NX logs of 12-21 (~25 empty blocks per frame in
walls < 1.5 m, up to 129) and the usual D435i failure modes:
  * dead pixels: independent per-pixel dropout, rate U(0, 2 %)
  * stereo shadow: background pixels just left of a nearer edge (left imager is the reference), 1-3 px, prob U(0.3, 1)
  * edge dropout: pixels on a depth jump lose depth with prob U(0, 0.5) (thin chair / table legs can vanish)
  * holes: 0-8 rectangles of 2-8 px per frame, mostly inside surfaces nearer than 2.5 m
  * too near: below the D435i minimum range (~0.28 m at 848 x 480), U(0.25, 0.32) m, 95 % of the pixels are lost
    (a wall or chair leg right in front of the camera reads as 4 m after the deploy conversion)
  * dark / shiny surface: with prob 0.1 per frame a large patch (10-30 x 10-40 px) loses 50-100 % of its pixels
  * far: beyond U(3, 4) m half the pixels are lost (-> 4 m either way)
  * left band: 0-12 columns with no depth (stereo overlap), as on the robot
  * noise: sigma = 1 mm + 2.5 mm * z^2, and a per-frame scale error of +-1 %
"""
from __future__ import annotations

import torch

DEPTH_MAX = 4.0


# ------------------------------------------------------------------------------------- deploy hole handling (torch)
def _run_bounds(valid: torch.Tensor, dim: int):
    n = valid.shape[dim]
    shape = [1] * valid.dim()
    shape[dim] = n
    idx = torch.arange(n, device=valid.device).view(shape).expand_as(valid)
    before = torch.cummax(torch.where(valid, idx, torch.full_like(idx, -1)), dim).values
    after = torch.flip(torch.cummin(torch.flip(torch.where(valid, idx, torch.full_like(idx, n)), [dim]), dim).values, [dim])
    return before, after, idx


def fill_holes(m: torch.Tensor, max_run: int = 6, near: float = 2.5, same: float = 0.4) -> torch.Tensor:
    """deploy/hipan_nav_policy.py fill_holes on [N, H, W] (axis 1 of one image = dim 2, axis 0 = dim 1)."""
    out = m.clone()
    for dim in (2, 1):
        valid = torch.isfinite(out)
        b, a, pos = _run_bounds(valid, dim)
        n = m.shape[dim]
        ok = ~valid & (b >= 0) & (a < n) & (a - b - 1 <= max_run)
        if not bool(ok.any()):
            continue
        vb = torch.gather(out, dim, b.clamp(0, n - 1))
        va = torch.gather(out, dim, a.clamp(0, n - 1))
        ok &= (torch.maximum(vb, va) < near) & ((vb - va).abs() < same)
        w = (pos - b).float() / (a - b).clamp(min=1).float()
        out = torch.where(ok, vb + (va - vb) * w, out)
    return out


def deploy_fill(m: torch.Tensor, fill_left: int = 12, max_run: int = 6, near: float = 2.5, same: float = 0.4,
                depth_max: float = DEPTH_MAX) -> torch.Tensor:
    """[N, H, W] metres with NaN = no depth -> the student image [N, H, W] in [0, 1], exactly as DepthConverter."""
    m = m.clone()
    for c in range(fill_left - 1, -1, -1):
        hole = torch.isnan(m[:, :, c])
        m[:, :, c] = torch.where(hole, m[:, :, c + 1], m[:, :, c])
    if max_run:
        m = fill_holes(m, max_run, near, same)
    m = torch.nan_to_num(m, nan=depth_max, posinf=depth_max)
    return m.clamp(0, depth_max) / depth_max


# ------------------------------------------------------------------------------------- artifacts
class D435iArtifacts:
    def __init__(self, n: int, device, hw=(64, 112), strength: float = 1.0):
        self.n, self.dev, (self.H, self.W) = n, device, hw
        self.s = strength
        self.p_dead = torch.zeros(n, device=device)
        self.p_shadow = torch.zeros(n, device=device)
        self.shadow_px = torch.ones(n, dtype=torch.long, device=device)
        self.p_edge = torch.zeros(n, device=device)
        self.n_holes = torch.zeros(n, device=device)
        self.far = torch.full((n,), DEPTH_MAX, device=device)
        self.near = torch.zeros(n, device=device)
        self.reset(torch.arange(n, device=device))
        ys = torch.arange(self.H, device=device).view(1, 1, -1, 1)
        xs = torch.arange(self.W, device=device).view(1, 1, 1, -1)
        self.ys, self.xs = ys, xs

    def reset(self, ids):
        if ids.dtype == torch.bool:
            ids = ids.nonzero().flatten()
        k = len(ids)
        if k == 0:
            return
        u = lambda a, b: torch.empty(k, device=self.dev).uniform_(a, b)  # noqa: E731
        s = self.s
        self.p_dead[ids] = u(0.0, 0.02) * s
        self.p_shadow[ids] = u(0.3, 1.0) * s
        self.shadow_px[ids] = torch.randint(1, 4, (k,), device=self.dev)
        self.p_edge[ids] = u(0.0, 0.5) * s
        self.n_holes[ids] = u(0.0, 8.0) * s
        self.far[ids] = u(3.0, 4.0)
        self.near[ids] = u(0.25, 0.32)

    def _rects(self, cnt_max, h, w, active):
        """[N, H, W] union of up to cnt_max rectangles per image (active [N, K], sizes h, w [N, K])."""
        N, K = active.shape
        y0 = (torch.rand(N, K, device=self.dev) * (self.H - h + 1).float()).floor()
        x0 = (torch.rand(N, K, device=self.dev) * (self.W - w + 1).float()).floor()
        y0, x0, h, w = (t[..., None, None] for t in (y0, x0, h.float(), w.float()))
        inside = (self.ys >= y0) & (self.ys < y0 + h) & (self.xs >= x0) & (self.xs < x0 + w)
        return (inside & active[..., None, None]).any(1)

    @torch.no_grad()
    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        """z [N, H, W] metres (no hit = DEPTH_MAX) -> metres with NaN where the camera would have no depth."""
        N, H, W = z.shape
        dev = z.device
        rnd = lambda: torch.rand(N, H, W, device=dev)  # noqa: E731
        z = z * (1.0 + 0.01 * (2 * torch.rand(N, 1, 1, device=dev) - 1))
        z = z + torch.randn_like(z) * (0.001 + 0.0025 * z.square())
        z = z.clamp(0.05, DEPTH_MAX)
        lost = rnd() < self.p_dead[:, None, None]
        # stereo shadow: a nearer surface within shadow_px columns to the right hides this pixel from the right imager
        sh = torch.zeros_like(lost)
        for k in (1, 2, 3):
            nb = torch.full_like(z, DEPTH_MAX)
            nb[:, :, :-k] = z[:, :, k:]
            jump = (z - nb) > torch.clamp(0.06 * z, min=0.08)
            sh |= jump & (k <= self.shadow_px)[:, None, None]
        lost |= sh & (rnd() < self.p_shadow[:, None, None])
        # depth jumps (both sides): edge pixels lose depth
        gx = torch.zeros_like(z)
        gx[:, :, 1:] = (z[:, :, 1:] - z[:, :, :-1]).abs()
        gx[:, :, :-1] = torch.maximum(gx[:, :, :-1], (z[:, :, 1:] - z[:, :, :-1]).abs())
        gy = torch.zeros_like(z)
        gy[:, 1:] = (z[:, 1:] - z[:, :-1]).abs()
        gy[:, :-1] = torch.maximum(gy[:, :-1], (z[:, 1:] - z[:, :-1]).abs())
        edge = torch.maximum(gx, gy) > torch.clamp(0.06 * z, min=0.08)
        lost |= edge & (rnd() < self.p_edge[:, None, None])
        # small holes, mostly inside near surfaces (the 12-21 NX statistic)
        K = 8
        act = torch.arange(K, device=dev)[None] < (self.n_holes[:, None] + torch.rand(N, 1, device=dev)).floor()
        holes = self._rects(K, torch.randint(2, 9, (N, K), device=dev), torch.randint(2, 9, (N, K), device=dev), act)
        near_only = (torch.rand(N, 1, 1, device=dev) < 0.8)
        lost |= holes & (~near_only | (z < 2.5))
        # dark / shiny surface patch
        big = self._rects(1, torch.randint(10, 31, (N, 1), device=dev), torch.randint(10, 41, (N, 1), device=dev),
                          torch.rand(N, 1, device=dev) < 0.1 * self.s)
        lost |= big & (rnd() < torch.empty(N, 1, 1, device=dev).uniform_(0.5, 1.0))
        # minimum range
        lost |= (z < self.near[:, None, None]) & (rnd() < 0.95 * min(self.s, 1.0))
        # far range
        lost |= (z > self.far[:, None, None]) & (rnd() < 0.5)
        # left no-depth band
        band = torch.randint(0, 13, (N, 1, 1), device=dev) * (torch.rand(N, 1, 1, device=dev) < 0.8 * self.s)
        lost |= self.xs[0] < band
        return torch.where(lost, torch.full_like(z, float("nan")), z)
