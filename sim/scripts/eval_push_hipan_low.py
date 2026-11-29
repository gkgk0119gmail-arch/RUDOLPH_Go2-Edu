"""Stance balance + lateral push / lean test (real falls 2026-11-29: both tipped LEFT with RR lifted; one while
standing still in POLICY).

    python scripts/eval_push_hipan_low.py --ckpt <teacher> [--student <student.pt>] --out results/hipan_low/push_<name>.json

Cells: height {0.28, 0.20} x command {stand, side vy -0.3, walk_turn, turn_side (the 20:20 / 20:28 falls)} x push {none, 0.3, 0.5, 0.8 m/s lateral impulse to the LEFT,
lean: +0.08 m/s to the left every 0.1 s for 2 s}, 64 robots each, 20 ms delay, flat. Push at t = 4 s; falls counted
from 4 s to 8 s. Load share per foot (FL FR RL RR, normal force) averaged over 2-4 s (before the push) and the
minimum 0.5 s mean of each rear foot after the push.
"""
import argparse
import json
import sys
from pathlib import Path

import warp as wp

wp.config.enable_backward = False
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import go2_lab  # noqa: E402,F401
from isaaclab.app.sim_launcher import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--student")
ap.add_argument("--per", type=int, default=48)
ap.add_argument("--out")
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]
HEIGHTS = (0.28, 0.20)
CMDS = {"stand": (0.0, 0.0, 0.0), "side": (0.0, -0.3, 0.0),
        "walk_turn": (0.3, 0.0, 0.26),          # real fall 11-29 20:20 (tipped left, RR unloaded)
        "turn_side": (0.05, -0.19, -0.77)}      # real fall 11-29 20:28 (turning in place, tipped right, RL weak)
PUSHES = ["none", "0.3", "0.5", "0.8", "lean"]
cfg, agent = resolve_task_config("Go2-HiPAN-Low", "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = args.per * len(HEIGHTS) * len(CMDS) * len(PUSHES)
cfg.scene.env_spacing = 3.0
cfg.curriculum.terrain_levels = cfg.curriculum.command_levels = cfg.curriculum.penalty_scale = None
cfg.scene.terrain.terrain_type, cfg.scene.terrain.terrain_generator = "plane", None
cfg.events.push_robot = None
for k in ("base_velocity", "base_height", "base_roll"):
    getattr(cfg.commands, k).resampling_time_range = (1e6, 1e6)
cfg.episode_length_s = 10.0
cfg.seed = 7
from go2_lab.crouch import delayed_action  # noqa: E402

delayed_action(cfg, 4, 4)

with launch_simulation(cfg, args):
    import gymnasium as gym
    import torch
    from isaaclab.managers import SceneEntityCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from go2_lab.hipan_low import FEET, _t

    env = gym.make("Go2-HiPAN-Low", cfg=cfg)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    runner = create_rsl_rl_runner(venv, agent)
    runner.load(args.ckpt)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    hist = None
    if args.student:
        from go2_lab.hipan_student import HipanStudent, History

        ck = torch.load(args.student, map_location=dev, weights_only=True)
        net = HipanStudent(d=ck["obs_dim"]).to(dev).eval()
        net.load_state_dict(ck["student"])
        hist = History(n, dev, d=ck["obs_dim"])

        def policy(o):  # noqa: F811
            return net(hist.push(o["student"]))[0]

    fc = SceneEntityCfg("contact_forces", body_names=FEET)
    fc.resolve(u.scene)
    cs, robot = u.scene.sensors["contact_forces"], u.scene["robot"]
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev)
    P, C = len(PUSHES), len(CMDS)
    pi = (idx // args.per) % P
    ci = (idx // (args.per * P)) % C
    hi = idx // (args.per * P * C)
    hc = torch.tensor(HEIGHTS, device=dev)[hi]
    cv = torch.tensor([CMDS[k] for k in CMDS], device=dev)[ci]
    vt, ht, rt = (u.command_manager.get_term(k) for k in ("base_velocity", "base_height", "base_roll"))
    obs = venv.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    dt = u.step_dt
    T_push, T_end = int(4.0 / dt), int(8.0 / dt)
    pre = torch.zeros(n, 4, device=dev)
    npre = 0
    win = []
    post_min = torch.full((n, 2), 9.0, device=dev)
    fell_pre = None
    for t in range(T_end):
        vt.vel_command_b[:] = cv
        ht.target[:, 0] = hc
        rt.target[:, 0] = 0.0
        push = torch.zeros(n, device=dev)
        if t == T_push:
            for j, p in enumerate(PUSHES):
                if p not in ("none", "lean"):
                    push[pi == j] = float(p)
        if T_push <= t < T_push + int(2.0 / dt) and (t - T_push) % 5 == 0:
            push[pi == PUSHES.index("lean")] = 0.08
        if push.abs().max() > 0:
            ids = torch.nonzero(push > 0).flatten()
            vel = robot.data.root_vel_w.torch[ids].clone()
            yaw = robot.data.heading_w.torch[ids]
            vel[:, 0] += -torch.sin(yaw) * push[ids]       # body-left in the world frame
            vel[:, 1] += torch.cos(yaw) * push[ids]
            robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        with torch.inference_mode():
            obs, _, done, _ = venv.step(policy(obs))
            if hist is not None:
                hist.reset(done)
        alive &= ~u.termination_manager.terminated
        F = _t(cs.data.net_forces_w)[:, fc.body_ids, 2].abs()
        share = F / F.sum(1, keepdim=True).clamp(min=1e-3)
        if int(2.0 / dt) <= t < T_push:
            pre += share
            npre += 1
        if t == T_push - 1:
            fell_pre = (~alive).clone()
        if t >= T_push:
            win.append(share[:, 2:4])
            if len(win) > int(0.5 / dt):
                win.pop(0)
                post_min = torch.minimum(post_min, torch.stack(win).mean(0))
    pre /= max(npre, 1)
    rows = []
    for k, h in enumerate(HEIGHTS):
        for j, cname in enumerate(CMDS):
            for q_, p in enumerate(PUSHES):
                q = (hi == k) & (ci == j) & (pi == q_)
                ok = q & ~fell_pre
                r = dict(height=h, cmd=cname, push=p, n=int(q.sum()),
                         fell_before_push=round(float(fell_pre[q].float().mean()), 3),
                         fell_after_push=round(float((~alive[ok]).float().mean()), 3) if ok.any() else None,
                         load_pre=[round(float(x), 3) for x in pre[ok].mean(0)] if ok.any() else None,
                         rear_min_after=[round(float(x), 3) for x in post_min[ok & alive].mean(0)] if (ok & alive).any() else None)
                rows.append(r)
                print(r, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(ckpt=args.ckpt, student=args.student, rows=rows), indent=1))
    env.close()
