#!/bin/bash
# V5 train + evals only (the gait2 evals of v3/v4/v3c/v4c already ran 11-27 22:47)
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; G=results/hipan_low/gait2; mkdir -p logs $G
RUN4=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v4 | head -1); T4=$(ls -v $RUN4/model_*.pt | tail -1)
ge() { local NM=$1; shift; $PY scripts/eval_gait_hipan_low.py "$@" --per 64 --out $G/$NM.json > logs/gait2_$NM.log 2>&1; }
$PY scripts/rl.py train --task Go2-HiPAN-Low-V5 --num_envs 4096 --max_iterations ${ITERS:-1000} --seed 6 --run_name teacher_v5 \
  --checkpoint "$(realpath $T4)" > logs/train_hipan_low_v5.log 2>&1 || { echo train v5 failed; exit 1; }
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v5 | head -1); T5=$(ls -v $RUN/model_*.pt | tail -1); echo "teacher v5: $T5"
ge v5_teacher --ckpt $T5; ge v5_teacher_rough --ckpt $T5 --rough; ge v4_teacher_rough --ckpt $T4 --rough
echo "v5 done"
