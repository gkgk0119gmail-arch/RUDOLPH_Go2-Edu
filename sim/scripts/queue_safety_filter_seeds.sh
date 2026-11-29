#!/bin/bash
# nav student +- SafetyFilter on two more world seeds (seed 11 gave c0 83.1 -> 80.0 %, c2 85.0 -> 86.5 %)
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; O=results/hipan_nav/filter; mkdir -p logs $O
T=logs/rsl_rl/hipan_nav/2026-11-26_13-27-15_teacher_v2_upright/model_4998.pt; S=weights/go2_hipan_nav_student_v2.pt
L="--low weights/go2_hipan_low_student_v6c.pt"
ev() { local NM=$1; shift; $PY scripts/eval_hipan_nav.py --teacher $T $L --student $S "$@" --out $O/$NM.json > logs/filter_$NM.log 2>&1; }
for SD in 12 13; do for C in 0 2.0; do
  ev nav_c${C}_s$SD --carrot $C --seed $SD
  ev nav_c${C}_filter_s$SD --carrot $C --seed $SD --filter
done; done
echo "seeds done"
