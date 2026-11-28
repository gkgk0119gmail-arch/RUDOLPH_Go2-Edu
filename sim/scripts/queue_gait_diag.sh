#!/bin/bash
# Gait-quality diagnosis (no training): one table for ft2 / v3 teachers and old / v3 / v3c students.
#  - v3 low-height falls: motor +-25 % (0.75 fixed) vs default, ft2 vs v3 teacher
#  - RL load: sim leg-load share per policy, and with the 2026-11-26 weak-RL contact fault
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${ISAACLAB:-../../IsaacLab}/.venv/bin/python; R=results/hipan_low/gait; mkdir -p logs $R
while [ -e /proc/${WAIT_PID:-0} ]; do sleep 30; done
T2=logs/rsl_rl/hipan_low/2026-11-25_10-44-34_teacher_ft2/model_9998.pt
T3=logs/rsl_rl/hipan_low/2026-11-27_00-22-38_teacher_v3/model_11497.pt
gpu() { for i in $(seq 30); do
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt ${NEED:-8000} ]; do sleep 60; done
  "$PY" scripts/eval_gait_hipan_low.py "$@" > "$LOG" 2>&1 && return 0
  grep -q OutOfMemoryError "$LOG" || return 1; sleep 120; done; }
g() { NAME=$1; shift; LOG=logs/gait_$NAME.log; echo "$(date +%H:%M) $NAME"; gpu "$@" --out $R/$NAME.json || echo "  failed: $LOG"; }
S0=weights/go2_hipan_low_student.pt; S3=weights/go2_hipan_low_student_v3.pt; S3C=weights/go2_hipan_low_student_v3c.pt
for RG in "" "--rough"; do X=${RG:+_rough}
  g ft2_teacher$X  --ckpt $T2 $RG
  g v3_teacher$X   --ckpt $T3 $RG
  g old_student$X  --ckpt $T2 --student $S0 $RG --delay_ms 20
  g v3_student$X   --ckpt $T3 --student $S3 $RG --delay_ms 20
  g v3c_student$X  --ckpt $T3 --student $S3C $RG --delay_ms 20
done
g ft2_teacher_rough_m075 --ckpt $T2 --rough --motor 0.75
g v3_teacher_rough_m075  --ckpt $T3 --rough --motor 0.75
for C in rl_weak noisy; do
  g old_student_$C  --ckpt $T2 --student $S0 --delay_ms 20 --contact $C
  g v3c_student_$C  --ckpt $T3 --student $S3C --delay_ms 20 --contact $C
  g old_student_rough_$C --ckpt $T2 --student $S0 --rough --delay_ms 20 --contact $C
  g v3c_student_rough_$C --ckpt $T3 --student $S3C --rough --delay_ms 20 --contact $C
done
echo "gait diag done"
