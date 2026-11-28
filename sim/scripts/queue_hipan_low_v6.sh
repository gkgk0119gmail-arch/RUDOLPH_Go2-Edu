#!/bin/bash
# after v5c: teacher v6 (stance_long -1.5, from v5) -> gait evals -> v6c student (contact faults) -> evals
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; G2=results/hipan_low/gait2; G=results/hipan_low/gait; mkdir -p logs $G $G2
while [ -e /proc/${WAIT_PID:-0} ]; do sleep 30; done
RUN5=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v5 | head -1); T5=$(ls -v $RUN5/model_*.pt | tail -1)
ge() { local NM=$1; shift; $PY scripts/eval_gait_hipan_low.py "$@" --per 64 --out $G2/$NM.json > logs/gait2_$NM.log 2>&1; }
$PY scripts/rl.py train --task Go2-HiPAN-Low-V6 --num_envs 4096 --max_iterations ${ITERS:-1000} --seed 7 --run_name teacher_v6 \
  --checkpoint "$(realpath $T5)" > logs/train_hipan_low_v6.log 2>&1 || { echo train v6 failed; exit 1; }
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v6 | head -1); T=$(ls -v $RUN/model_*.pt | tail -1); echo "teacher v6: $T"
ge v6_teacher --ckpt $T; ge v6_teacher_rough --ckpt $T --rough
$PY scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V6 --teacher $T --contact_noise --out weights/go2_hipan_low_student_v6c.pt \
  > logs/distill_hipan_low_v6c.log 2>&1 || { echo distill v6c failed; exit 1; }
for RG in "" "--rough"; do for C in clean rl_weak; do
  $PY scripts/eval_gait_hipan_low.py --ckpt $T --student weights/go2_hipan_low_student_v6c.pt $RG --delay_ms 20 --contact $C --per 64 \
    --out $G/big_v6c${RG:+_rough}_$C.json > logs/gait_big_v6c${RG:+_rough}_$C.log 2>&1
done; done
echo "v6 done"
