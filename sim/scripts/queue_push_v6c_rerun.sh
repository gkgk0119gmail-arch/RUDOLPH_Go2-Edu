#!/bin/bash
# after the v7 queue: v6c push baseline again with the two new command cells (walk_turn, turn_side)
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python
while [ -e /proc/${WAIT_PID:-0} ]; do sleep 30; done
$PY scripts/eval_push_hipan_low.py --ckpt logs/rsl_rl/hipan_low/2026-11-29_00-04-39_teacher_v6/model_14494.pt \
  --student weights/go2_hipan_low_student_v6c.pt --out results/hipan_low/push/v6c.json > logs/push_v6c.log 2>&1
echo "push v6c rerun done"
