#!/usr/bin/env bash
# Report item 4: Isaac Sim training scenes, rendered on the lab RTX 5090 (the 3090 trains v7). Run from a fresh shallow
# clone of main on the 5090 (~/3DDOG/rudolph_jobs/render_1129/RUDOLPH/sim), with copied from this desktop:
#   sim/assets/go2_stock/ (stock Go2 USD referenced by go2_xt16.usda, not in git), the two checkpoints below.
# 5090 IsaacLab 3.0.0 is a different commit: no --headless flag (headless by default), and isaaclab_rl.rsl_rl has no
# check_rsl_rl_version / create_rsl_rl_runner -> record_hipan_nav.py needs a local shim (render copy only, not committed).
set -e
PY="env -u PYTHONPATH /home/dlab27/miniconda3/envs/isaac/bin/python"
# 1) low-level teacher v6, 2000 robots on the rough training terrain (stairs, inverted stairs, holes, slopes, bumps)
$PY scripts/rl.py play --task Go2-HiPAN-Low-Play --num_envs 2000 \
  --checkpoint logs/rsl_rl/hipan_low/2026-11-29_00-04-39_teacher_v6/model_14494.pt --video --video_length 400 \
  env.viewer.eye=[16,-14,9] env.viewer.lookat=[2,2,0] env.viewer.origin_type=world env.commands.base_velocity.debug_vis=false
# 2) high-level nav student v2 (depth + GRU) under beams / tilted plates, camera follows robot 0, depth inset
$PY scripts/record_hipan_nav.py --teacher logs/rsl_rl/hipan_nav/2026-11-26_13-27-15_teacher_v2_upright/model_4998.pt \
  --student weights/go2_hipan_nav_student_v2.pt --out results/hipan_nav/demo.mp4 --envs 1 --episodes 3
# 3) on the desktop: still + GIF/mp4 (r4_isaac_2000_go2.{png,gif,mp4}: 2-7 s of clip 1; r4_isaac_creep_nav: 10.5-16.5 s of clip 2)
#    ffmpeg palettegen/paletteuse, fps 10, width 720
