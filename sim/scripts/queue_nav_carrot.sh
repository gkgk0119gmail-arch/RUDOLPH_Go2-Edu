#!/bin/bash
# sim check of the real planner's carrot hand-off: nav student v2 with the final goal vs a reference-path carrot
# (no goal-switch runs: a switched task reference path starts at that task start, not at the robot)
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; O=results/hipan_nav/carrot; mkdir -p logs $O
T=logs/rsl_rl/hipan_nav/2026-11-26_13-27-15_teacher_v2_upright/model_4998.pt; S=weights/go2_hipan_nav_student_v2.pt
for C in 0 1.0 2.0 3.0; do
  $PY scripts/eval_hipan_nav.py --teacher $T --student $S --carrot $C --out $O/student_v2_c$C.json > logs/nav_carrot_c$C.log 2>&1
done
echo "carrot done"
