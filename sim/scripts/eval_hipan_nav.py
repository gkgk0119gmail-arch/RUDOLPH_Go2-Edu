"""Evaluate the HiPAN high-level teacher or depth student on unseen worlds: final goal only, first episode of every
robot. Success / fall (trunk or head contact) / time-out, time to goal, by tile difficulty.

    python scripts/eval_hipan_nav.py --teacher logs/rsl_rl/hipan_nav/<run>/model_3999.pt --out results/hipan_nav/eval_teacher.json
    python scripts/eval_hipan_nav.py --teacher <same> --student weights/go2_hipan_nav_student.pt --out ...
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
ap.add_argument("--teacher", required=True)
ap.add_argument("--student")
ap.add_argument("--low", default=str(ROOT / "weights/go2_hipan_low_student.pt"))
ap.add_argument("--out")
ap.add_argument("--envs", type=int, default=480)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--cols", type=int, default=6)
ap.add_argument("--seed", type=int, default=11, help="world seed (teacher trained on 1, student on 3)")
ap.add_argument("--pgcl", action="store_true", help="keep the sub-goals (teacher only; default: final goal)")
ap.add_argument("--carrot", type=float, default=0.0, help="observed goal = reference path point this far ahead (m)")
ap.add_argument("--filter", action="store_true", help="SafetyFilter between the pilot and the low level")
ap.add_argument("--pilot", default="policy", choices=["policy", "path", "straight"],
                help="path = joystick stand-in: 0.5 m/s towards the reference path 1 m ahead, height 0.30, no obstacle sense; "
                     "straight = same towards the final goal (drives into walls)")
ap.add_argument("--switch", type=float, default=0.0, help="per-step probability of a goal change")
ap.add_argument("--world", default="base", help="nav_world variant: base | v3 | chairs")
ap.add_argument("--artifacts", type=float, default=0.0, help="D435i holes + deploy hole fill on the student depth")
ap.add_argument("--carrot_period", type=int, default=1, help="carrot refresh every k low steps (10 = explorer 5 Hz)")
ap.add_argument("--contact", default="auto", help="foot contacts on the low obs: auto | clean | noisy | rl_weak | zero")
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]
TASK = "Go2-HiPAN-Nav-Depth" if args.student else "Go2-HiPAN-Nav"
cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs, cfg.seed = args.envs, args.seed
g = cfg.scene.terrain.terrain_generator
g.num_rows, g.num_cols, g.seed = args.rows, args.cols, args.seed
g.variant = args.world

with launch_simulation(cfg, args):
    import gymnasium as gym
    import torch
    from go2_lab.rl_compat import make_runner

    from go2_lab.hipan_nav import NavVecEnv

    env = gym.make(TASK, cfg=cfg)
    venv = NavVecEnv(env, args.low, depth=bool(args.student), depth_artifacts=args.artifacts, contact=args.contact)
    ns, dev, n = venv.ns, venv.device, venv.num_envs
    runner = make_runner(venv, agent)
    runner.load(args.teacher)
    actor = runner.alg.actor.eval()
    ns.final_only = not args.pgcl
    ns.carrot_m = args.carrot
    ns.carrot_period = args.carrot_period
    filt = None
    if args.filter:
        from go2_lab.hipan_nav import SafetyFilter

        filt = venv.cmd_filter = SafetyFilter(ns)
    if args.pilot == "path":
        ns.carrot_m = 1.0
    env.reset()
    obs = venv._observe()
    if args.student:
        from go2_lab.hipan_nav_student import NavStudent

        ck = torch.load(args.student, map_location=dev, weights_only=True)
        net = NavStudent(z_dim=ck["z_dim"]).to(dev).eval()
        net.load_state_dict(ck["student"])
        h = net.init_hidden(n, dev)

    task0 = ns.task.clone()
    L = ns.len[task0].clone()
    rows = (ns.tile // args.cols).float() / max(args.rows - 1, 1)
    out = torch.full((n,), -1, dtype=torch.long, device=dev)  # 0 success, 1 fall, 2 time-out
    tipped = torch.zeros(n, dtype=torch.bool, device=dev)    # fall with the trunk tilted > 0.6 rad (else: trunk / head
                                                              # ran into something while upright)
    t_end = torch.zeros(n, device=dev)
    crouch = torch.zeros(n, device=dev)
    coll_steps = torch.zeros(n, device=dev)   # high-level steps with a leg / hip / trunk contact (> 1 N) on an obstacle
    stall = torch.zeros(n, device=dev)        # high-level steps slower than 0.05 m/s (stuck / hesitating)
    steps = 0
    while (out < 0).any() and steps < 700:
        with torch.no_grad():
            if args.pilot in ("path", "straight"):
                gf = ns.goal_feat()                                       # carrot in the yaw frame
                ang = torch.atan2(gf[:, 1], gf[:, 0])
                c = venv.c_nom.repeat(n, 1)
                c[:, 0] = 0.5 * ang.cos().clamp(min=0.0)
                c[:, 2] = (1.5 * ang).clamp(-1.0, 1.0)
                a = (c - (venv.c_lo + venv.c_hi) / 2) / ((venv.c_hi - venv.c_lo) / 2)
            elif args.student:
                a, _, h = net.step(obs["depth"], torch.cat([obs["nav"], obs["est"]], 1), h)
            else:
                a = actor(obs)
        obs, _, done, ex = venv.step(a)
        steps += 1
        live = out < 0
        crouch += (live & (obs["priv"][:, 3] < 0.25)).float()  # body height below 0.25 m
        coll_steps += (live & ex["collision"]).float()
        stall += (live & ~done.bool() & (obs["priv"][:, :2].norm(dim=1) < 0.05)).float()
        d = done.bool() & live
        res = torch.where(ex["success"], 0, torch.where(ex["timeout"], 2, 1))
        out = torch.where(d, res, out)
        tipped |= d & (res == 1) & (ex["tilt_end"] > 0.6)
        t_end = torch.where(d, torch.full_like(t_end, steps * 0.1), t_end)
        if args.student:
            h = h * (~done.bool()).float()[:, None]
        if args.switch:
            sw = (torch.rand(n, device=dev) < args.switch) & ~done.bool() & (out < 0)
            if sw.any():
                ns.switch_goal(sw.nonzero().flatten())
                obs = venv._observe()

    def summ(m):
        k = max(int(m.sum()), 1)
        s = (out == 0) & m
        return dict(n=int(m.sum()), success=round(float(s.sum()) / k, 3), fall=round(float(((out == 1) & m).sum()) / k, 3),
                    fall_tipped=round(float((tipped & m).sum()) / k, 3),
                    fall_upright_hit=round(float(((out == 1) & ~tipped & m).sum()) / k, 3),
                    timeout=round(float(((out == 2) & m).sum()) / k, 3), unfinished=round(float(((out < 0) & m).sum()) / k, 3),
                    time_s=round(float(t_end[s].mean()), 1) if s.any() else None,
                    speed=round(float((L[s] / t_end[s].clamp(min=0.1)).mean()), 2) if s.any() else None,
                    crouch_share=round(float((crouch[m] / (t_end[m] * 10).clamp(min=1)).mean()), 3),
                    collision_ep=round(float(((coll_steps > 0) & m).sum()) / k, 3),
                    collision_steps=round(float((coll_steps[m] / (t_end[m] * 10).clamp(min=1)).mean()), 4),
                    stall_share=round(float((stall[m] / (t_end[m] * 10).clamp(min=1)).mean()), 3))

    res = dict(all=summ(torch.ones(n, dtype=torch.bool, device=dev)))
    for name, lo, hi in (("easy", -0.1, 0.34), ("mid", 0.34, 0.67), ("hard", 0.67, 1.1)):
        res[name] = summ((rows > lo) & (rows <= hi))
    for name, lo, hi in (("path<6m", 0, 6), ("path6-10m", 6, 10), ("path>10m", 10, 99)):
        res[name] = summ((L >= lo) & (L < hi))
    if filt is not None:
        res["filter"] = {k: (v / max(filt.stats['steps'], 1) if k != 'steps' else v) for k, v in filt.stats.items()}
    for k, v in res.items():
        print(k, v, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(teacher=args.teacher, student=args.student, seed=args.seed, low=args.low,
                                                  world=args.world, artifacts=args.artifacts, contact=venv.contact,
                                                  carrot_period=args.carrot_period,
                                                  switch=args.switch, pgcl=args.pgcl, carrot=args.carrot, filter=args.filter, pilot=args.pilot, results=res), indent=1))
    env.close()
