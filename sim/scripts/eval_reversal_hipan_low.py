"""Command-reversal test (real fall 2026-11-29 19:35: nav drove ~0.9 m/s with +-1.2 rad/s turns, the operator pulled the
stick full back, vx jumped to -0.5 at once, the robot fell 1 s later).

    python scripts/eval_reversal_hipan_low.py --ckpt <teacher> --student weights/go2_hipan_low_student_v6c.pt \
        [--accel 0] --out results/hipan_low/reversal_<name>.json

Every robot walks a "before" command for 4 s, then the command steps to "after" (vx -0.5, wz 0) instantly
(--accel 0) or slew-limited at --accel m/s^2 (and 4x that in rad/s^2 for wz). Falls are counted from the switch to
3 s later. Cells: before vx {0.5, 0.9, 1.0} x wz {0, +1.2} x height {0.30, 0.20}, delay 20 ms, flat ground.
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
ap.add_argument("--accel", type=float, default=0.0)
ap.add_argument("--per", type=int, default=64)
ap.add_argument("--out")
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]
BEFORE = [(vx, 0.0, wz) for vx in (0.5, 0.9, 1.0) for wz in (0.0, 1.2)] + [(0.2, -0.34, -0.9)]  # last = real fall 1
HEIGHTS = (0.30, 0.20)
AFTER = (-0.5, 0.0, 0.0)
cfg, agent = resolve_task_config("Go2-HiPAN-Low", "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = args.per * len(BEFORE) * len(HEIGHTS)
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
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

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

    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev)
    bi = (idx // args.per) % len(BEFORE)
    hi = idx // (args.per * len(BEFORE))
    hc = torch.tensor(HEIGHTS, device=dev)[hi]
    before = torch.tensor(BEFORE, device=dev)[bi]
    after = torch.tensor(AFTER, device=dev).expand(n, 3)
    vt, ht, rt = (u.command_manager.get_term(k) for k in ("base_velocity", "base_height", "base_roll"))
    cur = before.clone()
    obs = venv.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    dt = u.step_dt
    t_sw, t_end = int(4.0 / dt), int(7.0 / dt)
    fell_before = None
    lim = torch.tensor([args.accel, args.accel, 4 * args.accel], device=dev) * dt
    for t in range(t_end):
        if t >= t_sw:
            if args.accel > 0:
                cur = cur + (after - cur).clamp(-lim, lim)
            else:
                cur = after.clone()
        vt.vel_command_b[:] = cur
        ht.target[:, 0] = hc
        rt.target[:, 0] = 0.0
        with torch.inference_mode():
            obs, _, done, _ = venv.step(policy(obs))
            if hist is not None:
                hist.reset(done)
        alive &= ~u.termination_manager.terminated
        if t == t_sw - 1:
            fell_before = (~alive).clone()
    rows = []
    for j, (vx, vy, wz) in enumerate(BEFORE):
        for k, h in enumerate(HEIGHTS):
            q = (bi == j) & (hi == k)
            ok = q & ~fell_before
            r = dict(before_vx=vx, before_vy=vy, before_wz=wz, height=h, n=int(q.sum()),
                     fell_before_switch=round(float(fell_before[q].float().mean()), 3),
                     fell_after_switch=round(float((~alive[ok]).float().mean()), 3) if ok.any() else None)
            rows.append(r)
            print(r, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(ckpt=args.ckpt, student=args.student, accel=args.accel, rows=rows), indent=1))
    env.close()
