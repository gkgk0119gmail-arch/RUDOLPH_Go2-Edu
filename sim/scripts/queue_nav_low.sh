#!/bin/bash
# nav student v2 (trained on the old low student) on top of the low students the real robot runs now / next
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; O=results/hipan_nav/carrot; mkdir -p logs $O
T=logs/rsl_rl/hipan_nav/2026-11-26_13-27-15_teacher_v2_upright/model_4998.pt; S=weights/go2_hipan_nav_student_v2.pt
for LOW in v3c v6c; do for C in 0 2.0; do
  $PY scripts/eval_hipan_nav.py --teacher $T --student $S --low weights/go2_hipan_low_student_$LOW.pt --carrot $C \
    --out $O/student_v2_low$LOW\_c$C.json > logs/nav_low${LOW}_c$C.log 2>&1
done; done
echo "nav low done"
