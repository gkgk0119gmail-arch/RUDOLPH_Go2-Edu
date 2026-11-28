#!/bin/bash
# HiPAN low v4: teacher v3 -> v4 (air time fades out below 0.20 m) -> gait evals -> v4c student (contact faults) -> evals
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; mkdir -p logs results/hipan_low/gait; G=results/hipan_low/gait
T3=logs/rsl_rl/hipan_low/2026-11-27_00-22-38_teacher_v3/model_11497.pt
$PY scripts/rl.py train --task Go2-HiPAN-Low-V4 --num_envs 4096 --max_iterations ${N:-1000} --seed 5 --run_name teacher_v4 \
  --checkpoint "$(realpath $T3)" > logs/train_hipan_low_v4.log 2>&1 || { echo train v4 failed; exit 1; }
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v4 | head -1); T=$(ls -v $RUN/model_*.pt | tail -1); echo "teacher v4: $T"
$PY scripts/eval_gait_hipan_low.py --ckpt $T --per 64 --out $G/big_v4.json > logs/gait_big_v4.log 2>&1
$PY scripts/eval_gait_hipan_low.py --ckpt $T --rough --per 64 --out $G/big_v4_rough.json > logs/gait_big_v4_rough.log 2>&1
$PY scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V4 --teacher $T --contact_noise --out weights/go2_hipan_low_student_v4c.pt \
  > logs/distill_hipan_low_v4c.log 2>&1 || { echo distill v4c failed; exit 1; }
for RG in "" "--rough"; do for C in clean rl_weak; do
  $PY scripts/eval_gait_hipan_low.py --ckpt $T --student weights/go2_hipan_low_student_v4c.pt $RG --delay_ms 20 --contact $C --per 64 \
    --out $G/big_v4c${RG:+_rough}_$C.json > logs/gait_big_v4c${RG:+_rough}_$C.log 2>&1
done; done
echo "v4 done"
