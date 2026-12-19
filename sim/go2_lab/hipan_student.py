"""Deployable HiPAN low-level student: proprioceptive history -> action + motion-state estimate.

Input per step (62, the ``student`` observation group of ``hipan_low.py``, in this order):
  joint_pos_rel (12), joint_vel_rel * 0.05 (12), feet positions in the body frame (12), foot contacts (4),
  roll/pitch (2), base angular velocity * 0.25 (3), last action (12), velocity command [vx, vy, wz] (3),
  height command (1), roll command (1).
Estimate (5): motion state x_m = [v_B (3), base height, world roll], the privileged part the teacher sees.
"""
import torch
from torch import nn

H, D, EST = 50, 62, 5  # history steps (1 s at 50 Hz), entries per step, estimated motion state


class HipanStudent(nn.Module):
    def __init__(self, h=H, d=D, est=EST):
        super().__init__()
        self.h, self.d, self.est = h, d, est
        self.enc = nn.Sequential(nn.Linear(h * d, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 64))
        self.motion = nn.Linear(64, est)
        self.pi = nn.Sequential(nn.Linear(64 + est + d, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                                nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))

    def forward(self, hist):  # [N, H, D], newest last
        z = self.enc(hist.flatten(1))
        m = self.motion(z)
        return self.pi(torch.cat([z, m, hist[:, -1]], 1)), m


class HipanMapStudent(nn.Module):
    """HipanStudent + a local height map (go2_lab/local_map.py, 144 heights + 144 validity flags) of the current step.
    NOT the interface of the C++ node: needs the voxel map's local height grid at 10 Hz."""

    def __init__(self, h=H, d=D, est=EST, m=288):
        super().__init__()
        self.h, self.d, self.est = h, d, est
        self.enc = nn.Sequential(nn.Linear(h * d, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 64))
        self.menc = nn.Sequential(nn.Linear(m, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 64))
        self.motion = nn.Linear(64, est)
        self.pi = nn.Sequential(nn.Linear(64 + 64 + est + d, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                                nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))

    def forward(self, hist, lmap):
        z = self.enc(hist.flatten(1))
        m = self.motion(z)
        return self.pi(torch.cat([z, self.menc(lmap), m, hist[:, -1]], 1)), m


class History:
    def __init__(self, n, device, h=H, d=D):
        self.buf = torch.zeros(n, h, d, device=device)
        self.new = torch.ones(n, dtype=torch.bool, device=device)

    def push(self, x):
        """x: [N, D] student observation. After a reset the history is filled with the first observation."""
        self.buf = torch.cat([self.buf[:, 1:], x[:, None]], 1)
        if self.new.any():
            self.buf[self.new] = x[self.new][:, None]
        self.new[:] = False
        return self.buf

    def reset(self, done):
        self.new |= done.bool()


class _Resets:
    """History + optional LocalMap behind one ``reset(done)``."""

    def __init__(self, *parts):
        self.parts = [p for p in parts if p is not None]

    def reset(self, done):
        for p in self.parts:
            p.reset(done)


def load_student(path, u, contact="clean", clean_map=False, near_map=""):
    """Policy closure for a saved student on env ``u`` (obs dict -> action) and an object with ``reset(done)``.
    contact: clean | noisy | rl_weak foot-contact faults on the student input (ignored for --no_contact students).
    Students saved with ``local_map`` also read the simulated voxel-map height grid (go2_lab/local_map.py)."""
    dev, n = u.device, u.num_envs
    ck = torch.load(path, map_location=dev, weights_only=True)
    lm = None
    if ck.get("local_map", False):
        from go2_lab.local_map import LocalMap

        lm = LocalMap(u, clean=clean_map)
        if near_map:  # simulated sensors through the deployed map code
            from go2_lab.near_map import NearMap

            lm = NearMap(u, depth=near_map == "both")
    net = (HipanMapStudent if lm is not None else HipanStudent)(d=ck["obs_dim"]).to(dev).eval()
    net.load_state_dict(ck["student"])
    hist = History(n, dev, d=ck["obs_dim"])
    cn = None
    if contact != "clean" and not ck.get("no_contact", False):
        from go2_lab.contact_noise import ContactNoise

        cn = ContactNoise(u, mode=contact)

    def policy(o):
        so = o["student"].clone()
        if ck.get("no_contact", False):
            so[:, 36:40] = 0.0
        elif cn is not None:
            so[:, 36:40] = cn()
        h = hist.push(so)
        return (net(h, lm()) if lm is not None else net(h))[0]

    return policy, _Resets(hist, lm)
