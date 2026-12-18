"""Sanity check of the V8 task: command limits per terrain kind, and orientation of the simulated local map.
    python scripts/check_v8_task.py"""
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
add_launcher_args(ap)
args = ap.parse_args()
sys.argv = sys.argv[:1]
cfg, _ = resolve_task_config("Go2-HiPAN-Low-V8", "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = 400
cfg.scene.terrain.max_init_terrain_level = 9
cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
with launch_simulation(cfg, args):
    import gymnasium as gym
    import torch

    from go2_lab.hipan_low import SLOPE_TERRAINS, STAIR_TERRAINS, terrain_kind_mask, v8_sub_terrains
    from go2_lab.local_map import NX, NY, LocalMap

    env = gym.make("Go2-HiPAN-Low-V8", cfg=cfg)
    env.reset()
    u = env.unwrapped
    lm = LocalMap(u, clean=True)
    for _ in range(3):
        env.step(torch.zeros(u.num_envs, 12, device=u.device))
    m = lm()[:, :NX * NY].reshape(-1, NY, NX)
    c = u.command_manager
    for k in v8_sub_terrains():
        q = terrain_kind_mask(u, (k,)) & (u.scene.terrain.terrain_levels >= 5)
        h, r, v = (c.get_command(x)[q] for x in ("base_height", "base_roll", "base_velocity"))
        prof = m[q].mean((0, 1))  # over y: height along x from -0.5 to 1.0
        print(f"{k:14s} n {int(q.sum()):3d} h_min {h.min():.2f} |roll|max {r.abs().max():.2f} |wz|mean {v[:, 2].abs().mean():.2f} "
              f"height at x -0.5 / 0 / 0.5 / 0.8 / 1.0: " + " ".join(f"{float(prof[i]):+.2f}" for i in (0, 5, 10, 13, 15)), flush=True)
    noisy = LocalMap(u)
    o = noisy()
    print("noisy valid share", float(o[:, NX * NY:].mean()), flush=True)
    env.close()
