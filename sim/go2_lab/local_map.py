"""Simulated local height map for the perceptive low-level student: what the lidar voxel map can supply on the robot.

Grid (robot yaw frame, gravity aligned): x -0.5 .. 1.0 m, y -0.4 .. 0.4 m at 0.1 m = 9 x 16 cells, order [y, x] flattened,
value = ground height - base height [m] clipped to [-1, 1]; then 144 validity flags (0 = cell never seen, height 0).
Errors (per robot and episode unless noted):
  xy registration +-4 cm, yaw +-3 deg, height bias +-3 cm; per cell and frame +-2 cm; half of the robots see heights
  quantised to 5 cm (voxel bins); 8 % of the cells unknown (fixed pattern), cells ahead of the robot are unknown beyond a
  range 0.5-1.0 m (occluded / not mapped yet); new map every 100 ms, used 40-160 ms late (not re-registered);
  5 % of the robots get no map at all (all invalid).
"""
import torch
import torch.nn.functional as F

X0, X1, Y0, Y1, RES = -0.5, 1.0, -0.4, 0.4, 0.1
NX, NY = 16, 9
MAP_DIM = 2 * NX * NY


class LocalMap:
    PERIOD, RING = 5, 16

    def __init__(self, env, clean=False, seed=0):
        self.env, self.clean, self.dev, self.n = env, clean, env.device, env.num_envs
        x = torch.linspace(X0, X1, NX, device=self.dev)
        y = torch.linspace(Y0, Y1, NY, device=self.dev)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        self.xy = torch.stack([xx, yy], -1).reshape(1, -1, 2)
        z = lambda *s: torch.zeros(self.n, *s, device=self.dev)  # noqa: E731
        self.off, self.yaw, self.bias, self.lat = z(2), z(), z(), z().long()
        self.quant, self.none, self.rng = z().bool(), z().bool(), z()
        self.hole = z(NX * NY).bool()
        self.ring = z(self.RING, MAP_DIM)
        self.t = 0
        self.new = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.out = z(MAP_DIM)

    def _u(self, k, lo, hi, *s):
        return torch.empty(k, *s, device=self.dev).uniform_(lo, hi)

    def reset(self, done):
        self.new |= done.bool()

    def _draw(self, ids):
        k = len(ids)
        self.off[ids], self.yaw[ids] = self._u(k, -0.04, 0.04, 2), self._u(k, -0.052, 0.052)
        self.bias[ids] = self._u(k, -0.03, 0.03)
        self.lat[ids] = torch.randint(2, 9, (k,), device=self.dev)
        self.quant[ids], self.none[ids] = self._u(k, 0, 1) < 0.5, self._u(k, 0, 1) < 0.05
        self.rng[ids] = self._u(k, 0.5, 1.05)
        self.hole[ids] = self._u(k, 0, 1, NX * NY) < 0.08

    def _measure(self):
        from .hipan_low import HMAP, N_HMAP, heightmap
        from isaaclab.managers import SceneEntityCfg

        full = heightmap(self.env, SceneEntityCfg("height_scanner"))  # [N, 1, y, x], +-2 m
        assert full.shape[-1] == N_HMAP
        c, s = torch.cos(self.yaw)[:, None], torch.sin(self.yaw)[:, None]
        px, py = self.xy[..., 0], self.xy[..., 1]
        p = torch.stack([c * px - s * py + self.off[:, :1], s * px + c * py + self.off[:, 1:]], -1)
        h = F.grid_sample(full, (p / (HMAP["size"] / 2))[:, None], mode="nearest", align_corners=True)[:, 0, 0]
        if self.clean:
            return torch.cat([h, torch.ones_like(h)], 1)
        h = h + self.bias[:, None] + torch.empty_like(h).uniform_(-0.02, 0.02)
        h = torch.where(self.quant[:, None], (h / 0.05).round() * 0.05, h)
        ok = ~(self.hole | (px > self.rng[:, None]) | self.none[:, None])
        return torch.cat([h * ok, ok.float()], 1)

    def __call__(self):
        """Call once per control step; returns [N, MAP_DIM]."""
        fresh = self.new.nonzero().flatten()
        if len(fresh) and not self.clean:
            self._draw(fresh)
        m = self._measure()
        i = self.t % self.RING
        self.ring[:, i] = m
        if len(fresh):
            self.ring[fresh] = m[fresh][:, None]
            self.out[fresh] = m[fresh]
        self.new[:] = False
        if self.clean:
            self.out = m
        elif self.t % self.PERIOD == 0:
            self.out = self.ring[torch.arange(self.n, device=self.dev), (self.t - self.lat) % self.RING]
        self.t += 1
        return self.out
