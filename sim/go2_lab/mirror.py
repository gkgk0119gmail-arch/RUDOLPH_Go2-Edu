"""Left-right mirror of the HiPAN low-level observations and actions (y -> -y in the body frame).

Walkers kept turning better to one side (v8dc left 86 / right 81 %, v11c 91 / 76 %; the robot 86 / 74 %). Used as a mirror
loss in PPO (``Go2-HiPAN-Low-V12``) and as data augmentation in the distillation (``distill_hipan_low.py --mirror``).
Layouts: ``StudentObsCfg`` (62) = first part of ``TeacherObsCfg`` (62 + motion 5 + domain 17), heightmap [N, 1, y, x].
Checked by scripts/check_mirror.py.
"""
import torch

_CACHE = {}


def _swap(names):
    """Index of the opposite-side partner of every name (FL <-> FR, RL <-> RR)."""
    t = str.maketrans("LR", "RL")
    return [names.index(n[0] + n[1].translate(t) + n[2:]) for n in names]


def tables(u):
    """(action perm, action sign, obs perm [84], obs sign [84]) for env ``u``; joint / foot order is read from the env."""
    key = id(u)
    if key not in _CACHE:
        r, cs = u.scene["robot"], u.scene["contact_forces"]
        J = list(r.joint_names)
        assert len(J) == 12
        Fb = [n for n in r.body_names if n.endswith("_foot")]
        Fc = [n for n in cs.body_names if n.endswith("_foot")]
        jp = _swap(J)
        js = [-1.0 if "hip" in n else 1.0 for n in J]
        fb, fc = _swap(Fb), _swap(Fc)
        perm, sign = [], []

        def add(p, s):
            o = len(perm)
            perm.extend(o + i for i in p)
            sign.extend(s)

        add(jp, js)                                                              # joint pos
        add(jp, js)                                                              # joint vel
        add([3 * i + k for i in fb for k in range(3)], [1.0, -1.0, 1.0] * 4)     # feet positions
        add(fc, [1.0] * 4)                                                       # contacts
        add([0, 1], [-1.0, 1.0])                                                 # roll, pitch
        add([0, 1, 2], [-1.0, 1.0, -1.0])                                        # angular velocity
        add(jp, js)                                                              # last action
        add([0, 1, 2], [1.0, -1.0, -1.0])                                        # vx, vy, wz command
        add([0], [1.0])                                                          # height command
        add([0], [-1.0])                                                         # roll command
        assert len(perm) == 62
        add([0, 1, 2, 3, 4], [1.0, -1.0, 1.0, 1.0, -1.0])                        # motion: v_B, height, roll
        add([0, 1, 2, 3, 4], [1.0, 1.0, -1.0, 1.0, 1.0])                         # mass, CoM, friction
        add(jp, [1.0] * 12)                                                      # motor gains
        dev = u.device
        _CACHE[key] = (torch.tensor(jp, device=dev), torch.tensor(js, device=dev), torch.tensor(perm, device=dev), torch.tensor(sign, device=dev))
    return _CACHE[key]


def mirror_action(u, a):
    p, s, _, _ = tables(u)
    return a[..., p] * s


def mirror_obs(u, x):
    """x: [..., 62] student or [..., 84] teacher observation."""
    _, _, p, s = tables(u)
    d = x.shape[-1]
    assert d in (62, 84), d
    return x[..., p[:d]] * s[:d]


def mirror_motion(m):
    return m * torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0], device=m.device)


def augment(env, obs=None, actions=None):
    """rsl_rl symmetry function: originals first, mirrored samples after them."""
    u = env.unwrapped
    if obs is not None:
        m = obs.clone()
        for k in obs.keys():
            m[k] = obs[k].flip(-2) if k == "heightmap" else mirror_obs(u, obs[k])
        obs = torch.cat([obs, m], 0)
    if actions is not None:
        actions = torch.cat([actions, mirror_action(u, actions)], 0)
    return obs, actions
