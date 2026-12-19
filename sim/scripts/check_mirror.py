"""Check go2_lab/mirror.py: geometry of the orders, and whether a trained teacher T obeys T(M o) ~ M T(o).
Each part of the mirror is also left out once: a correct part must make the disagreement larger when it is missing.

    python scripts/check_mirror.py --ckpt <teacher.pt>
"""
import argparse
import sys
from pathlib import Path

import warp as wp

wp.config.enable_backward = False
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_lab  # noqa: E402,F401
from isaaclab.app.sim_launcher import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--envs", type=int, default=512)
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]
cfg, agent = resolve_task_config("Go2-HiPAN-Low-V10", "rsl_rl_cfg_entry_point")
cfg.scene.num_envs, cfg.seed = args.envs, 5
cfg.curriculum.penalty_scale = None
with launch_simulation(cfg, args):
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from go2_lab import mirror
    from go2_lab.rl_compat import make_runner

    env = gym.make("Go2-HiPAN-Low-V10", cfg=cfg)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = make_runner(venv, agent)
    runner.load(args.ckpt)
    pi = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    r, cs = u.scene["robot"], u.scene["contact_forces"]
    print("joints", r.joint_names, "\nfeet", [n for n in r.body_names if n.endswith("_foot")], "| sensor", [n for n in cs.body_names if n.endswith("_foot")])
    print("actuator groups", {k: str(getattr(a, "joint_indices", "?")) for k, a in r.actuators.items()})
    hs = u.scene.sensors["height_scanner"]
    st = hs.ray_starts[0] if torch.is_tensor(hs.ray_starts) else mirror.torch.as_tensor(wp.to_torch(hs.ray_starts))[0]
    st = st.reshape(41, 41, 3)
    f = st.flip(0)
    print("heightmap flip is y -> -y:", float((f[..., 1] + st[..., 1]).abs().max()), float((f[..., 0] - st[..., 0]).abs().max()))
    q0 = r.data.default_joint_pos.torch[0]
    p, s, P, S = mirror.tables(u)
    print("default pose symmetric:", float((q0[p] * s - q0).abs().max()), "| involution:", bool((P[P] == torch.arange(84, device=P.device)).all() and (S * S[P] == 1).all()))
    parts = dict(joint_pos=(0, 12), joint_vel=(12, 24), feet=(24, 36), contact=(36, 40), roll_pitch=(40, 42), ang_vel=(42, 45), last_action=(45, 57),
                 vel_cmd=(57, 60), roll_cmd=(61, 62), motion=(62, 67), com=(67, 72), gains=(72, 84), heightmap=None)
    obs = venv.get_observations()
    acc, cnt = {}, 0
    with torch.inference_mode():
        for t in range(250):
            a = pi(obs).clone()
            if t > 50 and t % 5 == 0:
                o2, at = mirror.augment(venv, obs, a)
                n = a.shape[0]
                mo, ma = o2[n:], at[n:]
                e = lambda o: float((pi(o) - ma).square().mean())  # noqa: E731
                acc["mirrored"] = acc.get("mirrored", 0) + e(mo)
                acc["not mirrored at all"] = acc.get("not mirrored at all", 0) + e(obs)
                for k, ab in parts.items():
                    w = mo.clone()
                    if ab is None:
                        w["heightmap"] = obs["heightmap"]
                    else:
                        x = w["policy"].clone(); x[:, ab[0]:ab[1]] = obs["policy"][:, ab[0]:ab[1]]; w["policy"] = x
                    acc["without " + k] = acc.get("without " + k, 0) + e(w)
                cnt += 1
            obs, _, _, _ = venv.step(a)
    print("action spread", float(a.var(0).mean()))
    for k, v in acc.items():
        print(f"RESULT {k:28} action mse {v / cnt:.4f}")
    env.close()
