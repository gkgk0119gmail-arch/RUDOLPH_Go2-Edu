"""Stop test on stairs (real Go2 2026-12-19: v8dc put FL on a ~16 cm step, the stick was released, the foot lifted off
again and the walker stood still on three feet for 0.7 s until it rolled over).

    python scripts/eval_stop_stairs_hipan_low.py --ckpt <teacher.pt> [--student <student.pt>] --contact rl_weak --delay_ms 20 --out x.json

Straight flight, robots start on the 1.5 m landing with a random yaw, walk at --vx. Two modes, half of the robots each:
  touch   the command drops to 0 at 0-0.2 s after a front foot first bears load on the first step, then stays 0
  random  the stick goes on (0.4-1.5 s) and off (0.5-2.5 s) all the time
Trunk / head contacts do not end a run (on the robot they do not either) and are counted apart.
Per case and mode: fell (|roll| or |pitch| > 0.8 rad, the limit of the robot's node), fell while the command was 0, bumped, frozen (a foot >= 0.5 s in the air during a 0 command), largest tilt, drift while stopped.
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
ap.add_argument("--per", type=int, default=128, help="robots per case (both modes together)")
ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--vx", type=float, default=0.5)
ap.add_argument("--body_h", type=float, default=0.30, help="the robot walked at 0.30 m")
ap.add_argument("--contact", default="clean", choices=["clean", "noisy", "rl_weak"])
ap.add_argument("--delay_ms", type=int, default=0)
ap.add_argument("--yaw", type=float, default=0.35)
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]

cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
import isaaclab.terrains as terrain_gen  # noqa: E402

st = dict(platform_width=1.5, border_width=0.5, step_width=0.30)
CASES, RISER = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)}, [0.0]
for r in (0.10, 0.14, 0.16, 0.18):
    CASES[f"up_{r:.2f}"] = terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=1.0, step_height_range=(r, r), **st)
    CASES[f"down_{r:.2f}"] = terrain_gen.MeshPyramidStairsTerrainCfg(proportion=1.0, step_height_range=(r, r), **st)
    RISER += [r, -r]
NAMES = list(CASES)
tg = cfg.scene.terrain.terrain_generator
tg.sub_terrains = CASES
tg.num_rows, tg.num_cols, tg.curriculum = 1, len(NAMES), True
tg.difficulty_range = (0.0, 0.0)
cfg.scene.terrain.max_init_terrain_level = 0
cfg.scene.num_envs = args.per * len(NAMES)
cfg.curriculum.terrain_levels = None
for k in ("command_levels", "penalty_scale"):
    if getattr(cfg.curriculum, k, None) is not None:
        setattr(cfg.curriculum, k, None)
cfg.events.push_robot = None
cfg.terminations.base_contact = None
cfg.events.reset_base.params["pose_range"] = {"x": (-0.1, 0.1), "y": (-0.2, 0.2), "yaw": (-args.yaw, args.yaw)}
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

    from go2_lab.hipan_low import FEET, _t, roll_pitch
    from go2_lab.rl_compat import make_runner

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

        policy, hist = load_student(args.student, u, args.contact)  # noqa: F811
    torch.manual_seed(3)
    fc = SceneEntityCfg("contact_forces", body_names=FEET)
    fc.resolve(u.scene)
    tc = SceneEntityCfg("contact_forces", body_names=["base", "Head_.*"])
    tc.resolve(u.scene)
    cs, robot = u.scene.sensors["contact_forces"], u.scene["robot"]
    fb = [robot.body_names.index(cs.body_names[i]) for i in fc.body_ids]
    front = torch.tensor([cs.body_names[i].startswith("F") for i in fc.body_ids], device=dev)
    case = u.scene.terrain.terrain_types.clone()
    riser = torch.tensor(RISER, device=dev)[case]
    touch = torch.arange(n, device=dev) // len(NAMES) % 2 == 0
    rnd = lambda a, b: torch.empty(n, device=dev).uniform_(a, b)  # noqa: E731
    vt, ht, rt = (u.command_manager.get_term(k) for k in ("base_velocity", "base_height", "base_roll"))
    go = torch.ones(n, dtype=torch.bool, device=dev)
    timer = torch.where(touch, torch.full((n,), 1e9, device=dev), rnd(0.8, 2.0))  # s to the next switch
    armed = touch.clone()

    def fix():
        vt.vel_command_b[:] = 0.0
        vt.vel_command_b[:, 0] = args.vx * go.float()
        if hasattr(vt, "is_standing_env"):
            vt.is_standing_env[:] = False
        ht.target[:, 0] = args.body_h
        rt.target[:, 0] = 0.0

    fix()
    obs = venv.get_observations()
    origin = u.scene.env_origins.clone()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    fell_stop, frozen, stopped, bump = (torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(4))
    tilt, air, t_stop, drift = (torch.zeros(n, device=dev) for _ in range(4))
    p0 = robot.data.root_pos_w.torch[:, :2].clone()
    dt = u.step_dt
    for t in range(int(args.seconds / dt)):
        fix()
        with torch.inference_mode():
            obs, _, done, _ = venv.step(policy(obs))
            if hist is not None:
                hist.reset(done)
        rp = roll_pitch(u).abs().amax(1)
        x = (robot.data.root_pos_w.torch[:, :2] - origin[:, :2]).norm(dim=1)
        on = x < 3.4  # still on the course: past it the next tile's edge is not part of the test
        new = alive & on & (rp > 0.8)
        bump |= alive & on & (_t(cs.data.net_forces_w)[:, tc.body_ids].norm(dim=-1) > 1.0).any(1)
        fell_stop |= new & ~go
        tilt = torch.where(alive & on, torch.maximum(tilt, rp), tilt)
        alive &= ~new
        live = alive & on
        F = _t(cs.data.net_forces_w)[:, fc.body_ids]
        fz = robot.data.body_pos_w.torch[:, fb, 2] - origin[:, None, 2]
        # foot frame sits ~2 cm above the sole; first step = |z| >= 0.6 riser away from the landing, loaded
        step = ((F[..., 2] > 15.0) & ((fz - 0.02) * riser.sign()[:, None] > 0.6 * riser.abs()[:, None]) & front).any(1)
        hit = armed & live & (step | ((riser == 0) & (t * dt > 1.5)))
        timer = torch.where(hit, rnd(0.0, 0.2), timer)
        armed &= ~hit
        stopped |= hit
        timer -= dt
        sw = timer <= 0
        was = go.clone()
        go = torch.where(sw, ~go & ~touch, go)
        timer = torch.where(sw, torch.where(touch, torch.full_like(timer, 1e9), torch.where(go, rnd(0.4, 1.5), rnd(0.5, 2.5))), timer)
        p0 = torch.where((was & ~go)[:, None], robot.data.root_pos_w.torch[:, :2], p0)
        t_stop = torch.where(go, torch.zeros_like(t_stop), t_stop + dt)
        ca = _t(cs.data.current_air_time)[:, fc.body_ids].amax(1)
        frozen |= live & ~go & (torch.minimum(ca, t_stop) >= 0.5)
        drift = torch.where(live & ~go, torch.maximum(drift, (robot.data.root_pos_w.torch[:, :2] - p0).norm(dim=1)), drift)
    stopped |= ~touch
    rows = []
    for ci, name in enumerate(NAMES):
        for mode, mm in (("touch", touch), ("random", ~touch)):
            q = (case == ci) & mm
            f = lambda b: round(float(b[q].float().mean()), 3)  # noqa: E731
            r = dict(case=name, mode=mode, n=int(q.sum()), stopped=f(stopped), fell=f(~alive), fell_in_stop=f(fell_stop), bumped=f(bump), frozen=f(frozen),
                     tilt_p50_deg=round(math.degrees(float(tilt[q].median())), 1), tilt_p95_deg=round(math.degrees(float(tilt[q].quantile(0.95))), 1),
                     drift_m=round(float(drift[q].mean()), 2))
            rows.append(r)
            print(r, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(args={k: v for k, v in vars(args).items() if isinstance(v, (str, int, float))}, rows=rows), indent=1))
    env.close()
