#!/bin/bash
# SafetyFilter check: must not lower nav success (not over-conservative) and should rescue blind pilots
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; O=results/hipan_nav/filter; mkdir -p logs $O
T=logs/rsl_rl/hipan_nav/2026-11-26_13-27-15_teacher_v2_upright/model_4998.pt; S=weights/go2_hipan_nav_student_v2.pt
L="--low weights/go2_hipan_low_student_v6c.pt"
ev() { local NM=$1; shift; $PY scripts/eval_hipan_nav.py --teacher $T $L "$@" --out $O/$NM.json > logs/filter_$NM.log 2>&1; }
ev nav_c2_filter --student $S --carrot 2.0 --filter
ev nav_c0_filter --student $S --filter
ev path_nofilter --pilot path
ev path_filter --pilot path --filter
ev straight_nofilter --pilot straight
ev straight_filter --pilot straight --filter
echo "filter done"
