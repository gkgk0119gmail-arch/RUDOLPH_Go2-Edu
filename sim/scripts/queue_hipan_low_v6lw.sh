#!/bin/bash
# after the v6 queue: v6c_lw = v6c recipe + 3x loss weight on robots below 0.18 m, then rough/flat evals
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; G=results/hipan_low/gait
while [ -e /proc/${WAIT_PID:-0} ]; do sleep 30; done
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v6 | head -1); T=$(ls -v $RUN/model_*.pt | tail -1)
$PY scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V6 --teacher $T --contact_noise --low_weight 2 \
  --out weights/go2_hipan_low_student_v6c_lw.pt > logs/distill_hipan_low_v6c_lw.log 2>&1 || { echo distill failed; exit 1; }
for RG in "" "--rough"; do
  $PY scripts/eval_gait_hipan_low.py --ckpt $T --student weights/go2_hipan_low_student_v6c_lw.pt $RG --delay_ms 20 --per 64 \
    --out $G/big_v6c_lw${RG:+_rough}_clean.json > logs/gait_big_v6c_lw${RG:+_rough}.log 2>&1
done
echo "v6c_lw done"
