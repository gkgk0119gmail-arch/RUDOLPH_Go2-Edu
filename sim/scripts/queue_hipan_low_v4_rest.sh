#!/bin/bash
# HiPAN low v4: (1) v3 teacher -> student WITH real-like foot-contact faults (v3c); fault evals of old / v3 / v3c
#               (2) teacher fine-tune v3 -> v4 (more low-height practice) -> evals -> v4c student -> evals
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; mkdir -p logs results/hipan_low; R=results/hipan_low
T3=logs/rsl_rl/hipan_low/2026-11-27_00-22-38_teacher_v3/model_11497.pt
# GPU is shared with the clue jobs: wait for free memory and retry a step that dies of CUDA OOM (up to 30 times)
gpu() { for i in $(seq 30); do
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt ${NEED:-12000} ]; do sleep 60; done
  "$@" && return 0; grep -q "OutOfMemoryError" "$LOG" || return 1; echo "$(date +%H:%M) OOM, retry $i: $LOG"; sleep 120; done; return 1; }
ev() { LOG=logs/$(basename ${@: -1} .json).log; gpu bash -c "$PY scripts/eval_hipan_low.py $* > $LOG 2>&1"; }
# v3c distill already running (started by the first queue): wait for it to finish
while [ -e /proc/${WAIT_PID:-0} ]; do sleep 30; done
[ -f weights/go2_hipan_low_student_v3c.pt ] || { echo "v3c weights missing"; exit 1; }
for C in clean noisy rl_weak; do for RG in "" "--rough"; do
  ev --ckpt $T3 --student weights/go2_hipan_low_student_v3c.pt $RG --delay_ms 20 --contact $C --out $R/eval_v3c${RG:+_rough}_d20_$C.json
done; done
for RG in "" "--rough"; do
  ev --ckpt $T3 --student weights/go2_hipan_low_student.pt $RG --delay_ms 20 --contact rl_weak --out $R/eval_old${RG:+_rough}_d20_rl_weak.json
  ev --ckpt $T3 --student weights/go2_hipan_low_student.pt $RG --delay_ms 20 --contact noisy --out $R/eval_old${RG:+_rough}_d20_noisy.json
done
echo "v3c done"
LOG=logs/train_hipan_low_v4.log; gpu bash -c "$PY scripts/rl.py train --task Go2-HiPAN-Low-V4 --num_envs 4096 --max_iterations ${N:-1000} --seed 5 --run_name teacher_v4 \
  --checkpoint $(realpath $T3) > $LOG 2>&1" || { echo train v4 failed; exit 1; }
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v4 | head -1); T=$(ls -v $RUN/model_*.pt | tail -1); echo "teacher v4: $T"
ev --ckpt $T --out $R/eval_v4_teacher_flat.json
ev --ckpt $T --rough --out $R/eval_v4_teacher_rough.json
LOG=logs/distill_hipan_low_v4c.log; gpu bash -c "$PY scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V4 --teacher $T --contact_noise --out weights/go2_hipan_low_student_v4c.pt > $LOG 2>&1" || { echo distill v4c failed; exit 1; }
for C in clean noisy rl_weak; do for RG in "" "--rough"; do
  ev --ckpt $T --student weights/go2_hipan_low_student_v4c.pt $RG --delay_ms 20 --contact $C --out $R/eval_v4c${RG:+_rough}_d20_$C.json
done; done
echo "v4 done"
