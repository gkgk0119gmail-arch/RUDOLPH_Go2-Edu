"""Gait-quality eval of a HiPAN low-level teacher or student: one table for every candidate.

    python scripts/eval_gait_hipan_low.py --ckpt <teacher.pt> [--student <student.pt>] [--rough] [--motor 0.75]
        [--contact clean|noisy|rl_weak] [--delay_ms 20] --out results/hipan_low/gait_<name>.json

Grid: body height 0.12 / 0.20 / 0.28 / 0.36 m x command {forward 0.5 m/s, side 0.3 m/s, turn +-1.0 rad/s, stand},
--per robots each, 10 s (first 3 s ignored). Per cell:
  fell, height error, tracking ratio (achieved / commanded on the commanded axis; stand: base speed = sway),
  air time at touchdown (s) and touchdowns / s / foot, slip (mean horizontal speed of feet in contact, m/s),
  planted_long: share of time each foot has been in contact > 0.4 s, stance_max_s: longest stance per foot,
  leg load share FL FR RL RR (mean normal force / sum; 0.25 each = even), contact ratio per foot.
--motor s: every robot's PD gains scaled by s (default: the base task's 0.9-1.1 randomization).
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
ap.add_argument("--out")
ap.add_argument("--per", type=int, default=16)
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--rough", action="store_true")
ap.add_argument("--motor", type=float, help="fixed PD gain scale for all robots (e.g. 0.75 = 25 %% weak)")
ap.add_argument("--contact", default="clean", choices=["clean", "noisy", "rl_weak"])
ap.add_argument("--delay_ms", type=int, default=0)
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]
HEIGHTS = (0.12, 0.20, 0.28, 0.36)
CMDS = {"forward": (0.5, 0.0, 0.0), "side": (0.0, 0.3, 0.0), "turn": (0.0, 0.0, 1.0), "turn_r": (0.0, 0.0, -1.0), "stand": (0.0, 0.0, 0.0)}
cfg, agent = resolve_task_config("Go2-HiPAN-Low", "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = args.per * len(HEIGHTS) * len(CMDS)
cfg.scene.env_spacing = 3.0
cfg.curriculum.terrain_levels = cfg.curriculum.command_levels = cfg.curriculum.penalty_scale = None
if not args.rough:
    cfg.scene.terrain.terrain_type, cfg.scene.terrain.terrain_generator = "plane", None
cfg.events.push_robot = None
if args.motor:
    cfg.events.motor.params["stiffness_distribution_params"] = (args.motor, args.motor)
    cfg.events.motor.params["damping_distribution_params"] = (args.motor, args.motor)
for k in ("base_velocity", "base_height", "base_roll"):
    getattr(cfg.commands, k).resampling_time_range = (1e6, 1e6)
cfg.episode_length_s = args.seconds + 2
cfg.seed = 7
if args.delay_ms:
    from go2_lab.crouch import delayed_action

    delayed_action(cfg, args.delay_ms // 5, args.delay_ms // 5)

with launch_simulation(cfg, args):
    import gymnasium as gym
    import torch
    from isaaclab.managers import SceneEntityCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from go2_lab.crouch import body_height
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
        cn = None
        if args.contact != "clean" and not ck.get("no_contact", False):
            from go2_lab.contact_noise import ContactNoise

            cn = ContactNoise(u, mode=args.contact)

        def policy(o):  # noqa: F811
            so = o["student"].clone()
            if ck.get("no_contact", False):
                so[:, 36:40] = 0.0
            elif cn is not None:
                so[:, 36:40] = cn()
            return net(hist.push(so))[0]

    fc = SceneEntityCfg("contact_forces", body_names=FEET)
    fc.resolve(u.scene)
    fr = SceneEntityCfg("robot", body_names=FEET)
    fr.resolve(u.scene)
    cs, robot = u.scene.sensors["contact_forces"], u.scene["robot"]
    # cells get a random set of robots: Isaac places robots on terrain types in contiguous index blocks, so an
    # ordered assignment put each height on a few terrain types (the first rough eval's 0.12 m cells)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev)
    names = list(CMDS)
    ci = (idx // args.per) % len(CMDS)
    hc = torch.tensor(HEIGHTS, device=dev)[idx // (args.per * len(CMDS))]
    cv = torch.tensor([CMDS[k] for k in names], device=dev)[ci]
    vt, ht, rt = (u.command_manager.get_term(k) for k in ("base_velocity", "base_height", "base_roll"))

    def fix():
        vt.vel_command_b[:] = cv
        ht.target[:, 0] = hc
        rt.target[:, 0] = 0.0

    fix()
    obs = venv.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    z = lambda *s: torch.zeros(n, *s, device=dev)  # noqa: E731
    A = dict(long=z(4), cmax=z(4), cnt=z(), herr=z(), track=z(), sway=z(), air=z(), td=z(), slip=z(), slip_n=z(), load=z(4), contact=z(4))
    steps, warm = int(args.seconds / u.step_dt), int(3.0 / u.step_dt)
    for t in range(steps):
        fix()
        with torch.inference_mode():
            obs, _, done, _ = venv.step(policy(obs))
            if hist is not None:
                hist.reset(done)
        alive &= ~u.termination_manager.terminated
        if t < warm:
            continue
        m = alive.float()
        F = _t(cs.data.net_forces_w)[:, fc.body_ids]
        inc = (F.norm(dim=-1) > 1.0).float()
        first = _t(cs.compute_first_contact(u.step_dt))[:, fc.body_ids].float()
        air = _t(cs.data.last_air_time)[:, fc.body_ids]
        vfoot = robot.data.body_lin_vel_w.torch[:, fr.body_ids, :2].norm(dim=-1)
        vb, wb = robot.data.root_lin_vel_b.torch, robot.data.root_ang_vel_b.torch
        ach = torch.stack([vb[:, 0], vb[:, 1], wb[:, 2]], 1)
        axis = cv.abs().argmax(1)
        mag = cv.abs().amax(1)
        sgn = cv.gather(1, axis[:, None])[:, 0].sign()
        tr = torch.where(mag > 0, ach.gather(1, axis[:, None])[:, 0] * sgn / mag.clamp(min=1e-6), torch.zeros_like(mag))
        A["cnt"] += m
        A["herr"] += (body_height(u) - hc).abs() * m
        A["track"] += tr * m
        A["sway"] += vb[:, :2].norm(dim=1) * m
        A["air"] += (air * first).sum(1) * m
        A["td"] += first.sum(1) * m
        A["slip"] += (vfoot * inc).sum(1) * m
        A["slip_n"] += inc.sum(1) * m
        fz = F[..., 2].abs()
        A["load"] += fz / fz.sum(1, keepdim=True).clamp(min=1e-3) * m[:, None]
        A["contact"] += inc * m[:, None]
        ct = _t(cs.data.current_contact_time)[:, fc.body_ids].clamp(max=(t - warm) * u.step_dt)  # not the warm-up
        A["long"] += (ct > 0.4).float() * m[:, None]  # foot planted for > 0.4 s (the late-lifting inner front leg)
        A["cmax"] = torch.maximum(A["cmax"], ct * m[:, None])
    rows = []
    for h in HEIGHTS:
        for j, k in enumerate(names):
            q = ((hc - h).abs() < 1e-6) & (ci == j)
            c = A["cnt"][q].sum().clamp(min=1)
            secs = c * u.step_dt
            r = dict(height_cmd=h, cmd=k, n=int(q.sum()), fell=round(float((~alive[q]).float().mean()), 3),
                     height_err=round(float(A["herr"][q].sum() / c), 4),
                     track=round(float(A["track"][q].sum() / c), 3) if k != "stand" else None,
                     sway=round(float(A["sway"][q].sum() / c), 3),
                     air_s=round(float(A["air"][q].sum() / A["td"][q].sum().clamp(min=1)), 3),
                     steps_per_s_foot=round(float(A["td"][q].sum() / secs / 4), 2),
                     slip=round(float(A["slip"][q].sum() / A["slip_n"][q].sum().clamp(min=1)), 3),
                     load=[round(float(x), 3) for x in A["load"][q].sum(0) / c],
                     contact=[round(float(x), 3) for x in A["contact"][q].sum(0) / c],
                     planted_long=[round(float(x), 3) for x in A["long"][q].sum(0) / c],
                     stance_max_s=[round(float(x), 2) for x in A["cmax"][q].mean(0)])
            rows.append(r)
            print(r, flush=True)
    by_terrain = {}
    if args.rough:
        tg = cfg.scene.terrain.terrain_generator
        names_t = list(tg.sub_terrains)
        prop = torch.tensor([c.proportion for c in tg.sub_terrains.values()]).cumsum(0)
        prop = prop / prop[-1]
        col = u.scene.terrain.terrain_types.cpu()
        tid = torch.searchsorted(prop, col.float() / tg.num_cols + 0.001, right=True).clamp(max=len(names_t) - 1)
        lvl = u.scene.terrain.terrain_levels.cpu()
        fell = (~alive).cpu().float()
        for h in HEIGHTS:
            qh = (hc.cpu() - h).abs() < 1e-6
            by_terrain[str(h)] = {names_t[i]: [int((qh & (tid == i)).sum()), round(float(fell[qh & (tid == i)].mean()), 3)
                                               if (qh & (tid == i)).any() else None] for i in range(len(names_t))}
            print("h", h, "falls by terrain [n, fell]:", by_terrain[str(h)], flush=True)
        print("terrain levels in eval:", lvl.min().item(), "-", lvl.max().item(), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(ckpt=args.ckpt, student=args.student, rough=args.rough, motor=args.motor,
                                                  contact=args.contact, delay_ms=args.delay_ms, rows=rows,
                                                  by_terrain=by_terrain), indent=1))
    env.close()
