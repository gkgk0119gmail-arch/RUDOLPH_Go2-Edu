#!/bin/bash
# after the v4 queue: re-run gait evals with the new metrics (turn both ways, long stances), then v5 (stance penalty)
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; G=results/hipan_low/gait2; mkdir -p logs $G
while [ -e /proc/${WAIT_PID:-0} ]; do sleep 30; done
T3=logs/rsl_rl/hipan_low/2026-11-27_00-22-38_teacher_v3/model_11497.pt
RUN4=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v4 | head -1); T4=$(ls -v $RUN4/model_*.pt | tail -1)
ge() { local NM=$1; shift; $PY scripts/eval_gait_hipan_low.py "$@" --per 64 --out $G/$NM.json > logs/gait2_$NM.log 2>&1; }
ge v3_teacher --ckpt $T3; ge v4_teacher --ckpt $T4
ge v3c --ckpt $T3 --student weights/go2_hipan_low_student_v3c.pt --delay_ms 20
[ -f weights/go2_hipan_low_student_v4c.pt ] && ge v4c --ckpt $T4 --student weights/go2_hipan_low_student_v4c.pt --delay_ms 20
$PY scripts/rl.py train --task Go2-HiPAN-Low-V5 --num_envs 4096 --max_iterations ${N:-1000} --seed 6 --run_name teacher_v5 \
  --checkpoint "$(realpath $T4)" > logs/train_hipan_low_v5.log 2>&1 || { echo train v5 failed; exit 1; }
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v5 | head -1); T5=$(ls -v $RUN/model_*.pt | tail -1); echo "teacher v5: $T5"
ge v5_teacher --ckpt $T5; ge v5_teacher_rough --ckpt $T5 --rough; ge v4_teacher_rough --ckpt $T4 --rough
echo "v5 done"
