"""Height grid for v8dp from SIMULATED SENSORS through the deployed map code (deploy/local_height.py), not from the simulator's
height scanner with noise (local_map.py). XT16 (16 rings, +-15 deg) and D435i depth are ray-cast against the terrain from the
robot's true pose; the map sees a pose with drift 1 %/m and 0.6 cm / 0.3 deg jitter (assumed, not measured). 10 Hz, used
60 ms late. Not modelled: the robot's own legs, other people, reflections, depth holes beyond 5 % random.
"""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy"))
LID_P, CAM_P, CAM_PITCH = (0.1454, 0.0, 0.1331), (0.32, 0.0, 0.055), 0.227


def _worker(pipe, n):
    import local_height as LH

    M = [LH.NearField() for _ in range(n)]
    while True:
        try:
            job = pipe.recv()
        except EOFError:                                            # the simulation ended
            return
        if job is None:
            return
        base, yaw, zg, reset, clouds = job
        out = np.zeros((n, 288), np.float32)
        for i in range(n):
            if reset[i]:
                M[i] = LH.NearField()
                M[i].seed(base[i], zg[i])
            for pts, org in clouds[i]:
                M[i].add(pts, base[i])
                M[i].carve(pts, org, base[i])
            out[i] = M[i].grid(base[i], yaw[i])
        pipe.send(out)


class NearMap:
    PERIOD, LATE = 5, 3

    def __init__(self, env, lidar=True, depth=True, workers=12, seed=0):
        self.env, self.n, self.dev, self.use = env, env.num_envs, env.device, (lidar, depth)
        el, az = torch.meshgrid(torch.deg2rad(torch.arange(-15.0, 16, 2)), torch.deg2rad(torch.arange(0, 360, 0.9)), indexing="ij")
        self.dl = torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], -1).reshape(-1, 3).to(self.dev)
        v, u = torch.meshgrid(torch.linspace(-1, 1, 40) * math.tan(math.radians(29)), torch.linspace(-1, 1, 56) * math.tan(math.radians(43.5)), indexing="ij")
        d = torch.stack([torch.ones_like(u), -u, -v], -1).reshape(-1, 3)
        c, s = math.cos(CAM_PITCH), math.sin(CAM_PITCH)
        self.dc = (d @ torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T).to(self.dev)       # x component of d = depth
        self.drift, self.last = torch.zeros(self.n, 3, device=self.dev), None
        self.new = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self.out = torch.zeros(self.n, 288, device=self.dev)
        self.age = torch.zeros(self.n, dtype=torch.long, device=self.dev)          # map frames since the reset
        self.pend, self.t, self.mesh = None, 0, None
        self.split = np.array_split(np.arange(self.n), min(workers, self.n))
        ctx = mp.get_context("spawn")
        self.P = []
        main = sys.modules["__main__"]                              # spawn re-runs the main script (= a second Isaac): hide it
        hid = {k: main.__dict__.pop(k) for k in ("__file__", "__spec__") if k in main.__dict__}
        main.__spec__ = None
        for s_ in self.split:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, len(s_)), daemon=True)
            p.start()
            self.P.append((p, a))
        main.__dict__.update(hid)
        self.err, self.raw = [], []                                 # raw: signed error [envs, 144], nan = unknown

    def reset(self, done):
        self.new |= done.bool()

    def _cast(self, o, d, far):
        from isaaclab.utils.warp import raycast_mesh

        if self.mesh is None:                                      # the terrain mesh the height scanner already loaded
            from isaaclab.sensors.ray_caster.base_ray_caster import BaseRayCaster

            (self.mesh,) = [m for (path, _), m in BaseRayCaster.meshes.items() if "ground" in path]
        _, t, _, _ = raycast_mesh(o, d, self.mesh, max_dist=far, return_distance=True)
        return t

    def _sense(self):
        from isaaclab.utils.math import euler_xyz_from_quat, matrix_from_quat

        D = self.env.scene["robot"].data
        p, q = D.root_pos_w.torch.clone(), D.root_quat_w.torch.clone()
        Rb, yaw = matrix_from_quat(q), euler_xyz_from_quat(q)[2]
        if self.last is None:
            self.last = p.clone()
        step = (p - self.last).norm(dim=1)
        self.drift = torch.where(self.new[:, None], 0 * self.drift, self.drift + 0.01 * step.clamp(max=0.3).sqrt()[:, None] * torch.randn_like(self.drift))
        self.last = p.clone()
        pe = p + self.drift + 0.006 * torch.randn_like(p)
        w = 0.005 * torch.randn_like(p)
        K = torch.zeros(self.n, 3, 3, device=self.dev)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -w[:, 2], w[:, 1], w[:, 2], -w[:, 0], -w[:, 1], w[:, 0]
        Re = (torch.eye(3, device=self.dev) + K) @ Rb
        clouds = [[] for _ in range(self.n)]
        for on, dirs, pos, far, cam in ((self.use[0], self.dl, LID_P, 4.0, False), (self.use[1], self.dc, CAM_P, 3.5, True)):
            if not on:
                continue
            pos = torch.tensor(pos, device=self.dev)
            L = dirs.norm(dim=1)
            m = len(dirs)
            o = (p + (Rb @ pos))[:, None].expand(-1, m, -1)
            dw = torch.einsum("nij,kj->nki", Rb, dirs / L[:, None])
            t = self._cast(o.contiguous(), dw.contiguous(), far).reshape(self.n, m)
            ok = torch.isfinite(t) & (t < far)
            if cam:
                z = t / L
                ok &= (z > 0.28) & (z < 3.0) & (torch.rand_like(t) > 0.05)
                r = (z + (0.003 + 0.004 * z ** 2) * torch.randn_like(z)) * L
            else:
                r = t + 0.015 * torch.randn_like(t)
                ok &= t > 0.3
            r = torch.where(ok, r, torch.zeros_like(r))
            pts = (pos + r[..., None] * (dirs / L[:, None])) @ Re.transpose(1, 2) + pe[:, None]
            org = pe + (Re @ pos)
            pts, ok, org = pts.cpu().numpy().astype(np.float64), ok.cpu().numpy(), org.cpu().numpy().astype(np.float64)
            for i in range(self.n):
                clouds[i].append((pts[i][ok[i]], org[i]))
        feet = [k for k, b in enumerate(self.env.scene["robot"].body_names) if b.endswith("_foot")]
        zg = D.body_pos_w.torch[:, feet, 2].mean(1) - 0.022 - p[:, 2] + pe[:, 2]
        a = [x.cpu().numpy().astype(np.float64) for x in (pe, yaw, zg)]
        self.age = torch.where(self.new, torch.zeros_like(self.age), self.age + 1)
        rs = (self.age < 6).cpu().numpy()                           # robots spawn in the air: restart the map until they stand
        self.new[:] = False
        for s, (_, pipe) in zip(self.split, self.P):
            pipe.send((a[0][s], a[1][s], a[2][s], rs[s], [clouds[i] for i in s]))
        return np.concatenate([pipe.recv() for _, pipe in self.P])

    def __call__(self):
        if self.t % self.PERIOD == 0:
            first = self.new.clone()
            self.pend = torch.from_numpy(self._sense()).to(self.dev)
            self.out = torch.where(first[:, None], self.pend, self.out)
        if self.t % self.PERIOD == self.LATE:
            self.out = self.pend
            self._score()
        self.t += 1
        return self.out

    def _score(self):
        """Coverage and error against the simulator's height scanner (diagnosis only)."""
        from .local_map import LocalMap

        if not hasattr(self, "gt"):
            self.gt = LocalMap(self.env, clean=True)
        g = self.gt._measure()[:, :144]
        ok = self.out[:, 144:] > 0
        e = (self.out[:, :144] - g).abs()
        self.raw.append((self.out[:, :144] - g).where(ok, torch.full_like(g, float("nan"))).cpu())
        self.err.append((ok.float().mean(1), ((e > 0.05) & ok).float().sum(1) / ok.float().sum(1).clamp(min=1)))

    def stats(self):
        return [torch.stack([e[k] for e in self.err]) for k in (0, 1)]                     # [frames, envs]
