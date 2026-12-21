"""Sanity check of the V14 task (stairs head-on): corridor columns found by terrain_kind_mask really are walled corridors,
robots start on the corridor's axis, stair commands are mostly straight.
    python scripts/check_v14_task.py
Per sub-terrain: robots, start |dy| from the tile centre (max), start heading error to the flight's axis (deg, max), share of
heightmap cells more than 0.2 m above the trunk (walls / rising stairs), share of exactly straight walking commands."""
import argparse
import math
import sys
from pathlib import Path

import warp as wp

wp.config.enable_backward = False
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_lab  # noqa: E402,F401
from isaaclab.app.sim_launcher import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--envs", type=int, default=600)
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]
cfg, _ = resolve_task_config("Go2-HiPAN-Low-V14", "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = args.envs
cfg.scene.terrain.max_init_terrain_level = 9
with launch_simulation(cfg, args):
    import gymnasium as gym
    import torch

    from go2_lab.hipan_low import stair_axis_error, terrain_kind_mask, v14_sub_terrains

    env = gym.make("Go2-HiPAN-Low-V14", cfg=cfg)
    env.reset()
    u = env.unwrapped
    for _ in range(2):
        env.step(torch.zeros(u.num_envs, 12, device=u.device))
    rel = u.scene["robot"].data.root_pos_w.torch[:, :2] - u.scene.env_origins[:, :2]
    e, on = stair_axis_error(u)
    hm = u.observation_manager.compute_group("heightmap").reshape(u.num_envs, -1)
    v = u.command_manager.get_command("base_velocity")
    straight = (v[:, 1] == 0) & (v[:, 2] == 0) & (v[:, 0].abs() > 0.1)
    for k in v14_sub_terrains():
        q = terrain_kind_mask(u, (k,))
        if not q.any():
            print(f"{k:14s} none", flush=True)
            continue
        print(f"{k:14s} n {int(q.sum()):4d} |dy|max {float(rel[q, 1].abs().max()):.2f} "
              f"axis err max {math.degrees(float(e[q].abs().max())):5.1f} on-flight {float(on[q].float().mean()):.2f} "
              f"cells > +0.2 m {float((hm[q] > 0.2).float().mean()):.2f} straight cmd {float(straight[q].float().mean()):.2f}",
              flush=True)
    env.close()
