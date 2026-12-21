"""DAgger: distil the HiPAN high-level teacher (privileged map, PGCL) into a depth + GRU student (final goal only).

    python scripts/distill_hipan_nav.py --teacher logs/rsl_rl/hipan_nav/<run>/model_3999.pt \
        --out weights/go2_hipan_nav_student.pt

Loss = |c - c_hat|^2 + w_z |z_s - z_hat|^2 (z_s: the teacher's map latent). Truncated BPTT over chunks of --steps.
Our extension: the goal may change mid-episode (--switch per-step probability), as the goal selector will do.
nav v3 (12-21): --low v13c, --world v3 (chairs, poles, narrow doors), --artifacts 1 (D435i holes + the deploy hole fill),
--carrot_share 0.7 (explorer-like 0.8-1.5 m carrot refreshed at 5 Hz), --init from the v2 student.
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
ap.add_argument("--low", default=str(ROOT / "weights/go2_hipan_low_student.pt"))
ap.add_argument("--envs", type=int, default=256)
ap.add_argument("--iters", type=int, default=3000)
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--beta_iters", type=int, default=300)
ap.add_argument("--wz", type=float, default=0.1)
ap.add_argument("--switch", type=float, default=0.003)
ap.add_argument("--save_every", type=int, default=500)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--rows", type=int, default=6)
ap.add_argument("--cols", type=int, default=8)
ap.add_argument("--world", default="base", help="nav_world variant: base | v3 | chairs")
ap.add_argument("--artifacts", type=float, default=0.0, help="D435i artifact strength (0 = clean ray-cast depth)")
ap.add_argument("--carrot_share", type=float, default=0.0)
ap.add_argument("--carrot_range", type=float, nargs=2, default=[0.45, 1.2],
                help="carrot distance per episode [m]: the explorer sends 0.45 (--carrot_min) .. 1 m (--ahead, pulled back for line of sight)")
ap.add_argument("--carrot_period", type=int, default=10)
ap.add_argument("--init", help="student checkpoint to start from")
ap.add_argument("--it0", type=int, default=0, help="iterations already done (resume): checkpoint names count on from here")
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--dump", help="save the first 16 student depth images (+ the clean ones) to this .pt and go on")
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]

TASK = "Go2-HiPAN-Nav-Depth"
cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs, cfg.seed = args.envs, args.seed
g = cfg.scene.terrain.terrain_generator
g.seed = args.seed  # other layouts than the teacher's training world
g.num_rows, g.num_cols, g.variant = args.rows, args.cols, args.world

with launch_simulation(cfg, args):
    import gymnasium as gym
    import torch
    from go2_lab.rl_compat import make_runner

    from go2_lab.hipan_nav import NavVecEnv
    from go2_lab.hipan_nav_student import NavStudent

    torch.manual_seed(args.seed)
    env = gym.make(TASK, cfg=cfg)
    venv = NavVecEnv(env, args.low, depth=True, depth_artifacts=args.artifacts)
    ns, dev, n = venv.ns, venv.device, venv.num_envs
    print("low", args.low, "contact", venv.contact, "world", args.world, "artifacts", args.artifacts,
          "carrot share", args.carrot_share, flush=True)
    ns.carrot_share, ns.carrot_range, ns.carrot_period = args.carrot_share, tuple(args.carrot_range), args.carrot_period
    runner = make_runner(venv, agent)
    runner.load(args.teacher)
    actor = runner.alg.actor.eval()
    ns.final_only = True
    env.reset()  # restart every robot with the final goal only
    obs = venv._observe()

    if args.dump:
        art, venv.depth_art = venv.depth_art, None
        clean = venv._observe()["depth"][:16].cpu()
        venv.depth_art = art
        torch.save({"depth": obs["depth"][:16].cpu(), "clean": clean}, args.dump)

    def teacher(o):
        with torch.no_grad():
            return actor(o), actor.cnns["map"](o["map"])

    def x_of(o):
        return torch.cat([o["nav"], o["est"]], 1)

    net = NavStudent(z_dim=actor.cnns["map"](obs["map"]).shape[1]).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev, weights_only=True)["student"])
        print("init from", args.init, flush=True)
    opt = torch.optim.Adam(net.parameters(), args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, 5e-5)
    h = net.init_hidden(n, dev)
    reset = torch.ones(n, dtype=torch.bool, device=dev)

    def save(path, it):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"student": net.state_dict(), "teacher": args.teacher, "iters": it, "z_dim": net.z.out_features,
                    "depth_hw": list(obs["depth"].shape[-2:]), "low": args.low, "world": args.world,
                    "artifacts": args.artifacts, "carrot_share": args.carrot_share, "init": args.init}, path)

    t0 = time.time()
    stat = dict(succ=0, done=0, fall=0)
    for it in range(args.iters):
        beta = max(0.0, 1 - it / args.beta_iters)
        h0, r0 = h.detach(), reset.clone()
        Dp, X, A, Z, R = [], [], [], [], []
        with torch.no_grad():
            for _ in range(args.steps):
                x = x_of(obs)
                net.norm.update(x)
                a_t, z_t = teacher(obs)
                h = h * (~reset).float()[:, None]
                a_s, _, h = net.step(obs["depth"], x, h)
                Dp.append(obs["depth"]); X.append(x); A.append(a_t); Z.append(z_t); R.append(reset)
                use_t = torch.rand(n, 1, device=dev) < beta
                obs, _, done, ex = venv.step(torch.where(use_t, a_t, a_s))
                reset = done.bool()
                stat["succ"] += int(ex["success"].sum()); stat["done"] += int(reset.sum())
                stat["fall"] += int((reset & ~ex["success"] & ~ex["timeout"]).sum())
                sw = (torch.rand(n, device=dev) < args.switch) & ~reset
                if sw.any():
                    ns.switch_goal(sw.nonzero().flatten())
                    obs = venv._observe()
        R[0] = r0
        a_hat, z_hat, _ = net.unroll(torch.stack(Dp), torch.stack(X), h0, torch.stack(R))
        la = (a_hat - torch.stack(A)).square().mean()
        lz = (z_hat - torch.stack(Z)).square().mean()
        opt.zero_grad(); (la + args.wz * lz).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if it % 25 == 0 or it == args.iters - 1:
            el = time.time() - t0
            dn = max(stat["done"], 1)
            print(f"it {it}/{args.iters} beta {beta:.2f} action_mse {la.item():.4f} z_mse {lz.item():.4f} "
                  f"episodes {stat['done']} success {stat['succ'] / dn:.2f} fall {stat['fall'] / dn:.2f} "
                  f"{el:.0f}s ETA {el / (it + 1) * (args.iters - it - 1) / 60:.0f}min", flush=True)
            stat = dict(succ=0, done=0, fall=0)
        if args.save_every and it and it % args.save_every == 0:
            save(args.out.replace(".pt", f"_it{it + args.it0}.pt"), it + args.it0)
    save(args.out, args.iters + args.it0)
    env.close()
