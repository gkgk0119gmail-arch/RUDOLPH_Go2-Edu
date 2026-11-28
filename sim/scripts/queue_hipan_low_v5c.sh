#!/bin/bash
# v5c student: distill teacher_v5 with contact faults (same recipe as v4c), then gait evals
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; G=results/hipan_low/gait
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v5 | head -1); T=$(ls -v $RUN/model_*.pt | tail -1); echo "teacher v5: $T"
$PY scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V5 --teacher $T --contact_noise --out weights/go2_hipan_low_student_v5c.pt \
  > logs/distill_hipan_low_v5c.log 2>&1 || { echo distill v5c failed; exit 1; }
for RG in "" "--rough"; do for C in clean rl_weak; do
  $PY scripts/eval_gait_hipan_low.py --ckpt $T --student weights/go2_hipan_low_student_v5c.pt $RG --delay_ms 20 --contact $C --per 64 \
    --out $G/big_v5c${RG:+_rough}_$C.json > logs/gait_big_v5c${RG:+_rough}_$C.log 2>&1
done; done
echo "v5c done"
