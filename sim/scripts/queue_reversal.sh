#!/bin/bash
# v6c (+ v3c) under an instant stick reversal vs a slew-limited one
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; O=results/hipan_low/reversal; mkdir -p logs $O
T6=$(ls -v $(ls -dt logs/rsl_rl/hipan_low/*_teacher_v6 | head -1)/model_*.pt | tail -1)
T3=logs/rsl_rl/hipan_low/2026-11-27_00-22-38_teacher_v3/model_11497.pt
for A in 0 1.0 2.0; do
  $PY scripts/eval_reversal_hipan_low.py --ckpt $T6 --student weights/go2_hipan_low_student_v6c.pt --accel $A --out $O/v6c_a$A.json > logs/reversal_v6c_a$A.log 2>&1
done
$PY scripts/eval_reversal_hipan_low.py --ckpt $T3 --student weights/go2_hipan_low_student_v3c.pt --accel 0 --out $O/v3c_a0.json > logs/reversal_v3c_a0.log 2>&1
echo "reversal done"
