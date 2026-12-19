"""DAgger: distil the HiPAN low-level teacher into a proprioceptive student (no motion state, domain or heightmap).

    python scripts/distill_hipan_low.py --teacher logs/rsl_rl/hipan_low/<run>/model_9998.pt \
        --out weights/go2_hipan_low_student.pt

The student sees the noisy ``student`` group (50-step history) and learns the teacher's action plus the motion state
x_m = [v_B, h, roll]. Training uses the teacher's final command ranges (curriculum level 1) and a 0-40 ms control delay
per robot and episode (our crouch student collapsed at >= 30 ms without it).
"""
import argparse
import sys
import time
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
ap.add_argument("--out", required=True)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--steps", type=int, default=24)
ap.add_argument("--beta_iters", type=int, default=100, help="teacher share of the actions goes 1 -> 0 over these")
ap.add_argument("--delay_max", type=int, default=8, help="max control delay in 5 ms physics steps")
ap.add_argument("--save_every", type=int, default=250)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--task", default="Go2-HiPAN-Low", help="env of the teacher (e.g. Go2-HiPAN-Low-V3 for its randomization)")
ap.add_argument("--no_contact", action="store_true",
                help="zero the 4 foot-contact entries (36:40) of the student input: the real foot_force zero drifts")
ap.add_argument("--low_weight", type=float, default=0.0,
                help="extra loss weight on robots commanded below 0.18 m (students fell 17-24 %% at 0.12 m rough vs teacher 5 %%)")
ap.add_argument("--contact_noise", action="store_true",
                help="real-like foot-contact faults (go2_lab/contact_noise.py) on the student input instead of zeroing it")
ap.add_argument("--local_map", action="store_true",
                help="perceptive student: also sees a noisy, late local height grid (go2_lab/local_map.py)")
ap.add_argument("--init", help="start from this student (DAgger with the student acting from the first step)")
ap.add_argument("--uniform_levels", action="store_true", help="random terrain level at every reset instead of the curriculum")
ap.add_argument("--stop_weight", type=float, default=0.0,
                help="extra loss weight while the velocity command is 0 (teachers roll over in 0-0.6 %% of the stops on stairs, students in up to 3 %%)")
ap.add_argument("--mirror", action="store_true", help="half of every batch left-right mirrored (blind students only)")
add_launcher_args(ap)
args = ap.parse_args()
assert not (args.mirror and args.local_map), "the local height map is not mirrored"
sys.argv = sys.argv[:1]

cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs, cfg.seed = args.envs, args.seed
# the teacher finished its command curriculum (level 1.0): train on the full ranges, penalties do not matter here
v = cfg.commands.base_velocity.ranges
v.lin_vel_x, v.lin_vel_y, v.ang_vel_z = (-1.5, 1.5), (-1.0, 1.0), (-1.5, 1.5)
cfg.commands.base_roll.start = cfg.commands.base_roll.full
if getattr(cfg.curriculum, "command_levels", None) is not None:
    cfg.curriculum.command_levels = None
cfg.curriculum.penalty_scale = None
if args.uniform_levels:
    from go2_lab.hipan_low import uniform_levels

    cfg.curriculum.terrain_levels.func = uniform_levels
    cfg.curriculum.terrain_levels.params = {}
    cfg.scene.terrain.max_init_terrain_level = None
if args.delay_max > 0:
    from go2_lab.crouch import delayed_action

    delayed_action(cfg, 0, args.delay_max)

with launch_simulation(cfg, args):
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from go2_lab import mirror
    from go2_lab.rl_compat import make_runner

    from go2_lab.hipan_low import _still as still, motion_state
    from go2_lab.hipan_student import EST, H, HipanMapStudent, HipanStudent, History

    torch.manual_seed(args.seed)
    env = gym.make(args.task, cfg=cfg)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = make_runner(venv, agent)
    runner.load(args.teacher)
    teach = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    dev, n = u.device, u.num_envs

    obs = venv.get_observations()
    D = obs["student"].shape[1]
    lmap = None
    if args.local_map:
        from go2_lab.local_map import LocalMap

        lmap = LocalMap(u)
    net = (HipanMapStudent if lmap else HipanStudent)(d=D).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev, weights_only=True)["student"])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, 1e-4)
    hist = History(n, dev, d=D)
    cn = None
    if args.contact_noise:
        from go2_lab.contact_noise import ContactNoise

        cn = ContactNoise(u)
    print(f"student obs {D}, history {H}, estimate {EST}, envs {n}, delay 0-{args.delay_max * 5} ms", flush=True)

    def save(path, it):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"student": net.state_dict(), "teacher": args.teacher, "iters": it, "obs_dim": D, "history": H, "no_contact": bool(args.no_contact), "contact_noise": bool(args.contact_noise), "low_weight": args.low_weight,
                    "est": EST, "local_map": bool(args.local_map), "delay_max_ms": args.delay_max * 5}, path)

    t0 = time.time()
    for it in range(args.iters):
        beta = 0.0 if args.init else max(0.0, 1 - it / args.beta_iters)
        X, A, M, W, fell = [], [], [], [], 0  # X: network inputs (history[, local map])
        with torch.no_grad():
            for _ in range(args.steps):
                so = obs["student"].clone()
                if args.no_contact:
                    so[:, 36:40] = 0.0
                elif cn is not None:
                    so[:, 36:40] = cn()
                h = (hist.push(so),) if lmap is None else (hist.push(so), lmap().clone())
                a_t = teach(obs).clone()
                m_t = motion_state(u).clone()
                a_s, _ = net(*h)
                X.append(h); A.append(a_t); M.append(m_t)
                W.append(1.0 + args.low_weight * (u.command_manager.get_command("base_height")[:, 0] < 0.18).float()
                         + args.stop_weight * still(u, "base_velocity").float())
                use_t = torch.rand(n, 1, device=dev) < beta
                obs, _, done, _ = venv.step(torch.where(use_t, a_t, a_s))
                hist.reset(done)
                if lmap is not None:
                    lmap.reset(done)
                if cn is not None:
                    cn.reset(done.bool())
                fell += int(u.termination_manager.terminated.sum())
        la = lm = 0.0
        for t in torch.randperm(args.steps).tolist():
            x, at, mt = X[t], A[t], M[t]
            if args.mirror:
                k = torch.rand(n, device=dev) < 0.5
                x = (torch.where(k[:, None, None], mirror.mirror_obs(u, x[0]), x[0]),)
                at = torch.where(k[:, None], mirror.mirror_action(u, at), at)
                mt = torch.where(k[:, None], mirror.mirror_motion(mt), mt)
            a, m = net(*x)
            w = W[t] / W[t].mean()
            l1, l2 = ((a - at).pow(2).mean(1) * w).mean(), ((m - mt).pow(2).mean(1) * w).mean()
            opt.zero_grad(); (l1 + l2).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            la += l1.item() / args.steps; lm += l2.item() / args.steps
        sched.step()
        if it % 25 == 0 or it == args.iters - 1:
            el = time.time() - t0
            print(f"it {it}/{args.iters} beta {beta:.2f} action_mse {la:.4f} motion_rmse {lm ** .5:.3f} "
                  f"falls/env/10s {fell / n / (args.steps * u.step_dt) * 10:.3f} "
                  f"level {float(u.scene.terrain.terrain_levels.float().mean()):.2f} {el:.0f}s "
                  f"ETA {el / (it + 1) * (args.iters - it - 1) / 60:.0f}min", flush=True)
        if args.save_every and it and it % args.save_every == 0:
            save(args.out.replace(".pt", f"_it{it}.pt"), it)
    save(args.out, args.iters)
    env.close()
