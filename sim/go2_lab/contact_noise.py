"""Real-like foot contact signal for the HiPAN low student (Go2 EDU foot_force).

Real test 2026-11-26 (deploy/logs/live/*.bin, walking): the binary contact the policy saw was far from the truth and
changed from session to session. RL carried the most load (calf torque 8-9 Nm, the largest) but read "in the air"
71-77 % of the time (raw median 14 vs threshold ~20); in another session FL and RR read low instead. The sim signal
was a perfect |F| > 1 N, so the student had learnt to trust it.

Model, per foot and per episode:
  * threshold on |F| log-uniform in [thr_lo, thr_hi] N  (static load per foot ~ 35-45 N: a high threshold = a "weak"
    sensor that only fires at peak load, the RL case; a low one = a sensor that reads contact at a touch)
  * with p_stuck: stuck at 0 or stuck at 1 for the episode
  * per-step flips with p_flip, and a 0-2 step delay shared by the feet.
"""
import torch

from isaaclab.managers import SceneEntityCfg

FEET = [".*_foot"]


class ContactNoise:
    def __init__(self, env, thr=(2.0, 80.0), p_stuck=0.1, p_flip=0.03, delay_max=2, mode="noisy"):
        self.env, self.n, self.dev = env, env.num_envs, env.device
        c = SceneEntityCfg("contact_forces", body_names=FEET)
        c.resolve(env.scene)
        self.ids = c.body_ids
        self.lo, self.hi = torch.log(torch.tensor(thr[0])), torch.log(torch.tensor(thr[1]))
        self.p_stuck, self.p_flip, self.delay_max, self.mode = p_stuck, p_flip, delay_max, mode
        self.thr = torch.ones(self.n, 4, device=self.dev)
        self.stuck = torch.full((self.n, 4), -1.0, device=self.dev)  # -1 = not stuck, else the stuck value
        self.delay = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.buf = torch.zeros(delay_max + 1, self.n, 4, device=self.dev)
        self.reset(torch.arange(self.n, device=self.dev))

    def reset(self, ids):
        if ids.dtype == torch.bool:
            ids = ids.nonzero().flatten()
        if len(ids) == 0:
            return
        k = len(ids)
        if self.mode == "rl_weak":  # the real 2026-11-26 fault: RL fires only at peak load, the others fine
            self.thr[ids] = torch.tensor([3.0, 3.0, 60.0, 3.0], device=self.dev)
            self.stuck[ids] = -1.0
            self.delay[ids] = 1
            return
        u = torch.rand(k, 4, device=self.dev)
        self.thr[ids] = torch.exp(self.lo + u * (self.hi - self.lo)).to(self.dev)
        s = torch.rand(k, 4, device=self.dev) < self.p_stuck
        self.stuck[ids] = torch.where(s, (torch.rand(k, 4, device=self.dev) < 0.5).float(), torch.full_like(u, -1.0))
        self.delay[ids] = torch.randint(0, self.delay_max + 1, (k,), device=self.dev)

    def __call__(self):
        """Corrupted contact [n, 4] for the current step (same foot order as the student's 36:40)."""
        f = self.env.scene["contact_forces"].data.net_forces_w.torch[:, self.ids].norm(dim=-1)
        c = (f > self.thr).float()
        if self.mode != "rl_weak":
            flip = torch.rand_like(c) < self.p_flip
            c = torch.where(flip, 1 - c, c)
        c = torch.where(self.stuck >= 0, self.stuck, c)
        self.buf = torch.roll(self.buf, 1, 0)
        self.buf[0] = c
        return self.buf[self.delay, torch.arange(self.n, device=self.dev)]
