#!/bin/bash
# HiPAN low v7: teacher v6 -> v7 (rear-foot load balance) -> evals -> v7c student (contact faults) -> evals, v6c baselines
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; G=results/hipan_low/gait; G2=results/hipan_low/gait2; R=results/hipan_low/reversal; PU=results/hipan_low/push
mkdir -p logs $G $G2 $R $PU
T6=logs/rsl_rl/hipan_low/2026-11-29_00-04-39_teacher_v6/model_14494.pt
S6=weights/go2_hipan_low_student_v6c.pt
# v6c baselines for the new tests first (cheap)
$PY scripts/eval_push_hipan_low.py --ckpt $T6 --student $S6 --out $PU/v6c.json > logs/push_v6c.log 2>&1
$PY scripts/eval_reversal_hipan_low.py --ckpt $T6 --student $S6 --out $R/v6c_side_a0.json > logs/reversal_v6c_side.log 2>&1
$PY scripts/rl.py train --task Go2-HiPAN-Low-V7 --num_envs 4096 --max_iterations ${ITERS:-1000} --seed 9 --run_name teacher_v7 \
  --checkpoint "$(realpath $T6)" > logs/train_hipan_low_v7.log 2>&1 || { echo train v7 failed; exit 1; }
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v7 | head -1); T=$(ls -v $RUN/model_*.pt | tail -1); echo "teacher v7: $T"
$PY scripts/eval_gait_hipan_low.py --ckpt $T --per 64 --out $G2/v7_teacher.json > logs/gait2_v7_teacher.log 2>&1
$PY scripts/eval_gait_hipan_low.py --ckpt $T --rough --per 64 --out $G2/v7_teacher_rough.json > logs/gait2_v7_teacher_rough.log 2>&1
$PY scripts/eval_push_hipan_low.py --ckpt $T --out $PU/v7_teacher.json > logs/push_v7_teacher.log 2>&1
$PY scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V7 --teacher $T --contact_noise --out weights/go2_hipan_low_student_v7c.pt \
  > logs/distill_hipan_low_v7c.log 2>&1 || { echo distill v7c failed; exit 1; }
S=weights/go2_hipan_low_student_v7c.pt
for RG in "" "--rough"; do for C in clean rl_weak; do
  $PY scripts/eval_gait_hipan_low.py --ckpt $T --student $S $RG --delay_ms 20 --contact $C --per 64 \
    --out $G/big_v7c${RG:+_rough}_$C.json > logs/gait_big_v7c${RG:+_rough}_$C.log 2>&1
done; done
$PY scripts/eval_push_hipan_low.py --ckpt $T --student $S --out $PU/v7c.json > logs/push_v7c.log 2>&1
$PY scripts/eval_reversal_hipan_low.py --ckpt $T --student $S --out $R/v7c_side_a0.json > logs/reversal_v7c_side.log 2>&1
$PY scripts/export_hipan_low.py --student $S --out ../deploy/weights/hipan_low_student_v7c.npz > logs/export_v7c.log 2>&1 && \
  (cd ../deploy && python3 export_cpp_weights.py weights/hipan_low_student_v7c.npz)
echo "v7 done"
