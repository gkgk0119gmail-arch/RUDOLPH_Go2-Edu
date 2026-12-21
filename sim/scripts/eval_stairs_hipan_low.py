"""Stairs / ramp eval of a HiPAN low-level teacher or student: success by riser height and ramp angle, up vs down.

    python scripts/eval_stairs_hipan_low.py --ckpt <teacher.pt> [--student <student.pt>] [--contact rl_weak]
        [--delay_ms 20] [--per 32] --out results/hipan_low/stairs/<name>.json

Course: one terrain column per case, every robot starts at the tile centre facing +x, walks straight out at
--vx m/s for --seconds with a fixed body height (0.25 / 0.30 / 0.34 m) and zero roll.
  stairs_<down|up>_<riser>_<tread>: 9-step flight (pyramid: centre = top landing -> descend; inverted -> climb),
      risers 0.10-0.20 m, treads 0.30 m (+ 0.26 m at 0.16 / 0.18 m)
  ramp_<down|up>_<deg>: 10-30 deg ramp
2026-12-18: the first runs used a 14 s limit (files *_14s.json); teacher v8 descends without falling but at ~0.2 m/s,
so 14 s counted slow descents as failures. Now 30 s, and ``success_fast`` keeps the 14 s criterion.
Per case: success (walked >= 3.7 m out, i.e. past the last step / ramp end, without falling), fell (trunk / head
contact before the goal), progress (m, mean), stumbles per robot (onsets of a foot whose
horizontal contact force > 4x its vertical force: toe against a riser / nosing), shank / thigh hits per robot, time to
3.7 m (s, successes only), height error on the course.
2026-12-21 (v14, stairs head-on): heading error to the flight's axis on every case (mean |yaw| in deg while walking,
share of robots that turned > 20 / 30 deg off the axis, |yaw| at the goal / end); ``--yaw0 D`` starts every robot at a
random yaw in +-D deg (does it turn onto the axis?); ``--corridor``: narrow walled straight flights instead
(go2_lab/stair_corridor.py, corr_<up|down>_<riser>_<width>, tread 0.28 m) with ``wall`` = share of robots whose trunk
came within 0.25 m of a side wall.
"""
import argparse
import json
import math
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
ap.add_argument("--task", default="Go2-HiPAN-Low-V8")
ap.add_argument("--per", type=int, default=32, help="robots per (case, height)")
ap.add_argument("--seconds", type=float, default=30.0)
ap.add_argument("--fast_s", type=float, default=14.0, help="also report the share that reached the goal within this time")
ap.add_argument("--vx", type=float, default=0.5)
ap.add_argument("--heights", default="0.25,0.30,0.34")
ap.add_argument("--contact", default="clean", choices=["clean", "noisy", "rl_weak"])
ap.add_argument("--delay_ms", type=int, default=0)
ap.add_argument("--clean_map", action="store_true", help="perceptive student: perfect height map (diagnosis)")
ap.add_argument("--near_map", default="", choices=["", "lidar", "both"],
                help="perceptive student: height grid from simulated XT16 (+ D435i) through deploy/local_height.py")
ap.add_argument("--approach", action="store_true", help="3.1 m landing (walk 1.55 m to the first step) instead of 1.5 m; "
                "goal 4.5 m: a map built by the robot's own sensors needs to see the stair first")
ap.add_argument("--cases", default="", help="regex: only these cases")
ap.add_argument("--goal", type=float, default=3.7)
ap.add_argument("--corridor", action="store_true", help="narrow walled straight flights instead of pyramids / ramps")
ap.add_argument("--widths", default="0.9,1.2", help="--corridor: corridor widths (m)")
ap.add_argument("--risers", default="0.14,0.16,0.18", help="--corridor: riser heights (m)")
ap.add_argument("--yaw0", type=float, default=0.0, help="random start yaw in +- this many degrees")
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]
HEIGHTS = tuple(float(x) for x in args.heights.split(","))

cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
import isaaclab.terrains as terrain_gen  # noqa: E402

CASES = {}
PW = 3.1 if args.approach else 1.5
if args.approach:
    args.goal += 0.8
st = dict(platform_width=PW, border_width=0.5)
for r in (0.10, 0.12, 0.14, 0.16, 0.18, 0.20):
    for tread in ((0.30, 0.26) if r in (0.16, 0.18) else (0.30,)):
        CASES[f"stairs_down_{r:.2f}_{tread:.2f}"] = terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=1.0, step_height_range=(r, r), step_width=tread, **st)
        CASES[f"stairs_up_{r:.2f}_{tread:.2f}"] = terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=1.0, step_height_range=(r, r), step_width=tread, **st)
for deg in (10, 15, 20, 25, 30):
    s = math.tan(math.radians(deg))
    CASES[f"ramp_down_{deg}"] = terrain_gen.HfPyramidSlopedTerrainCfg(proportion=1.0, slope_range=(s, s),
                                                                      platform_width=PW, border_width=0.25)
    CASES[f"ramp_up_{deg}"] = terrain_gen.HfInvertedPyramidSlopedTerrainCfg(proportion=1.0, slope_range=(s, s),
                                                                            platform_width=PW, border_width=0.25)
WIDTH = {}
if args.corridor:
    from go2_lab.stair_corridor import StairCorridorTerrainCfg

    CASES = {}
    for r in (float(x) for x in args.risers.split(",")):
        for w in (float(x) for x in args.widths.split(",")):
            for d, inv in (("down", False), ("up", True)):
                k = f"corr_{d}_{r:.2f}_{w:.2f}"
                CASES[k] = StairCorridorTerrainCfg(proportion=1.0, step_height_range=(r, r), tread_range=(0.28, 0.28),
                                                   width_range=(w, w), platform_width=PW, inverted=inv)
                WIDTH[k] = w
if args.cases:
    import re

    CASES = {k: v for k, v in CASES.items() if re.search(args.cases, k)}
NAMES = list(CASES)
tg = cfg.scene.terrain.terrain_generator
tg.sub_terrains = CASES
if args.approach:
    tg.size = (tg.size[0] + 2.0, tg.size[1] + 2.0)
tg.num_rows, tg.num_cols, tg.curriculum = 1, len(NAMES), True
tg.difficulty_range = (0.0, 0.0)
cfg.scene.terrain.max_init_terrain_level = 0
cfg.scene.num_envs = args.per * len(NAMES) * len(HEIGHTS)
cfg.curriculum.terrain_levels = None
for k in ("command_levels", "penalty_scale"):
    if getattr(cfg.curriculum, k, None) is not None:
        setattr(cfg.curriculum, k, None)
cfg.events.push_robot = None
Y0 = math.radians(args.yaw0)
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (-0.1, 0.1) if args.corridor else (-0.2, 0.2),
                                              "yaw": (-Y0, Y0)}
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
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from go2_lab.rl_compat import make_runner

    from go2_lab.crouch import body_height
    from go2_lab.hipan_low import FEET, _t
    from isaaclab.utils.math import euler_xyz_from_quat

    env = gym.make(args.task, cfg=cfg)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = make_runner(venv, agent)
    runner.load(args.ckpt)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    hist = None
    if args.student:
        from go2_lab.hipan_student import load_student

        policy, hist = load_student(args.student, u, args.contact, args.clean_map, args.near_map)  # noqa: F811

    fc = SceneEntityCfg("contact_forces", body_names=FEET)
    fc.resolve(u.scene)
    legs = SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"])
    legs.resolve(u.scene)
    cs, robot = u.scene.sensors["contact_forces"], u.scene["robot"]
    case = u.scene.terrain.terrain_types.clone()  # one column per case
    # heights: a random set of robots in every column
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(dev)
    hi = torch.empty(n, dtype=torch.long, device=dev)
    hi[perm] = torch.arange(n, device=dev) % len(HEIGHTS)
    hc = torch.tensor(HEIGHTS, device=dev)[hi]
    vt, ht, rt = (u.command_manager.get_term(k) for k in ("base_velocity", "base_height", "base_roll"))

    def fix():
        vt.vel_command_b[:] = 0.0
        vt.vel_command_b[:, 0] = args.vx
        if hasattr(vt, "is_standing_env"):
            vt.is_standing_env[:] = False
        ht.target[:, 0] = hc
        rt.target[:, 0] = 0.0

    fix()
    obs = venv.get_observations()
    origin = u.scene.env_origins.clone()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    done_ok = torch.zeros(n, dtype=torch.bool, device=dev)
    t_goal = torch.zeros(n, device=dev)
    prog = torch.zeros(n, device=dev)
    stumble = torch.zeros(n, device=dev)
    hits = torch.zeros(n, device=dev)
    herr, hcnt = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    prev_st = torch.zeros(n, 4, dtype=torch.bool, device=dev)
    prev_hit = None
    yerr, ymax, yend = torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    wlim = torch.tensor([WIDTH.get(k, 99.0) / 2 - 0.25 for k in NAMES], device=dev)[case]
    wall = torch.zeros(n, dtype=torch.bool, device=dev)
    steps = int(args.seconds / u.step_dt)
    for t in range(steps):
        fix()
        with torch.inference_mode():
            obs, _, done, _ = venv.step(policy(obs))
            if hist is not None:
                hist.reset(done)
        alive &= ~u.termination_manager.terminated
        live = alive & ~done_ok
        x = (robot.data.root_pos_w.torch[:, :2] - origin[:, :2]).norm(dim=1)
        prog = torch.where(live, torch.maximum(prog, x), prog)
        reach = live & (x >= args.goal)
        t_goal = torch.where(reach, torch.full_like(t_goal, (t + 1) * u.step_dt), t_goal)
        done_ok |= reach
        F = _t(cs.data.net_forces_w)[:, fc.body_ids]
        stn = F[..., :2].norm(dim=-1) > 4.0 * F[..., 2].abs().clamp(min=1.0)
        stumble += ((stn & ~prev_st).sum(1).float()) * live.float()
        prev_st = stn
        L = _t(cs.data.net_forces_w)[:, legs.body_ids].norm(dim=-1) > 1.0
        if prev_hit is not None:
            hits += ((L & ~prev_hit).sum(1).float()) * live.float()
        prev_hit = L
        herr += (body_height(u) - hc).abs() * live.float()
        _, _, yaw = euler_xyz_from_quat(robot.data.root_quat_w.torch)
        ye = torch.atan2(torch.sin(yaw), torch.cos(yaw)).abs()  # the flight's axis is the start heading (+x)
        yerr += ye * live.float()
        ymax = torch.where(live, torch.maximum(ymax, ye), ymax)
        yend = torch.where(live | reach, ye, yend)
        wall |= live & ((robot.data.root_pos_w.torch[:, 1] - origin[:, 1]).abs() > wlim)
        hcnt += live.float()
    rows = []
    for ci, name in enumerate(NAMES):
        for h in HEIGHTS:
            q = (case == ci) & ((hc - h).abs() < 1e-6)
            if not q.any():
                continue
            ok = done_ok[q]
            r = dict(case=name, height_cmd=h, n=int(q.sum()), success=round(float(ok.float().mean()), 3),
                     success_fast=round(float((ok & (t_goal[q] <= args.fast_s)).float().mean()), 3),
                     fell=round(float((~alive & ~done_ok)[q].float().mean()), 3), progress_m=round(float(prog[q].mean()), 2),
                     stumbles=round(float(stumble[q].mean()), 2), leg_hits=round(float(hits[q].mean()), 2),
                     t_goal_s=round(float(t_goal[q][ok].mean()), 2) if ok.any() else None,
                     height_err=round(float(herr[q].sum() / hcnt[q].sum().clamp(min=1)), 4),
                     yaw_err_deg=round(math.degrees(float(yerr[q].sum() / hcnt[q].sum().clamp(min=1))), 1),
                     yaw_end_deg=round(math.degrees(float(yend[q].mean())), 1),
                     turned20=round(float((ymax[q] > math.radians(20)).float().mean()), 3),
                     turned30=round(float((ymax[q] > math.radians(30)).float().mean()), 3),
                     wall=round(float(wall[q].float().mean()), 3) if args.corridor else None)
            rows.append(r)
            print(r, flush=True)
    # compact summary: success by case over all heights
    summ = {}
    for ci, name in enumerate(NAMES):
        q = case == ci
        fast = done_ok[q] & (t_goal[q] <= args.fast_s)
        # a fall after the goal was reached (flat ground beyond the course) is not a fall on the course
        summ[name] = [round(float(x.float().mean()), 3) for x in (done_ok[q], (~alive & ~done_ok)[q], fast)]
        summ[name] += [round(math.degrees(float(yerr[q].sum() / hcnt[q].sum().clamp(min=1))), 1),
                       round(float((ymax[q] > math.radians(20)).float().mean()), 3)]
        if args.corridor:
            summ[name].append(round(float(wall[q].float().mean()), 3))
    print("summary [success, fell, success within fast_s, mean |yaw err| deg, share turned > 20 deg(, wall)] by case:",
          json.dumps(summ), flush=True)
    near = None
    if args.near_map:
        nm = next(p for p in hist.parts if hasattr(p, "stats"))
        cov, bad = nm.stats()
        if args.out:
            torch.save(dict(err=torch.stack(nm.raw).half(), case=case.cpu(), names=NAMES), "logs/near/%s_err.pt" % Path(args.out).stem)
        near = {name: [round(float(x[:, case == ci].mean()), 3) for x in (cov[:50], bad[:50])] for ci, name in enumerate(NAMES)}
        print("near map, first 5 s [share of cells known, share of those > 5 cm off]:", json.dumps(near), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(ckpt=args.ckpt, student=args.student, contact=args.contact,
                                                  delay_ms=args.delay_ms, vx=args.vx, clean_map=args.clean_map, approach=args.approach, near_map=args.near_map, near_stats=near, corridor=args.corridor, yaw0=args.yaw0, seconds=args.seconds, fast_s=args.fast_s, rows=rows, summary=summ), indent=1))
    env.close()
