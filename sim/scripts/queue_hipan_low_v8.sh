#!/bin/bash
# HiPAN low v8 (building stairs + ramps), run on the lab 5090 after the teacher training:
#   (v8 teacher exists) -> teacher v8b (descent speed) -> teacher evals -> blind student v8c -> evals -> v7c baselines on the same simulator version
# usage: queue_hipan_low_v8.sh [pid to wait for]      every step is skipped if its output exists
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${PY:-$HOME/miniconda3/envs/isaac/bin/python}; D=results/hipan_low; E=$D/v8; ST=$D/stairs
mkdir -p logs $E $ST
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 30; done
run() { local out=$1 log=$2; shift 2; [ -s "$out" ] && return 0; echo "$(date +%T) $out"; $PY "$@" > logs/$log.log 2>&1 || echo "FAILED $log"; }
T7=$(ls logs/rsl_rl/hipan_low/*_teacher_v7/model_15493.pt); S7=weights/go2_hipan_low_student_v7c.pt
T8=$(ls -v logs/rsl_rl/hipan_low/*_teacher_v8/model_*.pt | tail -1)
if ! ls -d logs/rsl_rl/hipan_low/*_teacher_v8b >/dev/null 2>&1; then
  echo "$(date +%T) train v8b"
  $PY scripts/rl.py train --task Go2-HiPAN-Low-V8b --num_envs 4096 --max_iterations ${ITERS:-1200} --seed 12 --run_name teacher_v8b \
    --checkpoint "$(realpath $T8)" > logs/train_hipan_low_v8b.log 2>&1 || { echo "FAILED train v8b"; exit 1; }
fi
RUN=$(ls -dt logs/rsl_rl/hipan_low/*_teacher_v8b | head -1); T=$(ls -v $RUN/model_*.pt | tail -1); echo "teacher v8b: $T"
run $ST/v8b_teacher.json stairs_v8b_teacher scripts/eval_stairs_hipan_low.py --ckpt $T --out $ST/v8b_teacher.json
S=weights/go2_hipan_low_student_v8c.pt
run $S distill_v8c scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V8b --teacher $T --contact_noise --save_every 0 --out $S
evals() { # name student
  local n=$1 s=$2
  run $ST/$n.json stairs_$n scripts/eval_stairs_hipan_low.py --ckpt $T --student $s --contact rl_weak --delay_ms 20 --out $ST/$n.json
  for C in clean rl_weak; do
    run $E/gait_${n}_$C.json gait_${n}_$C scripts/eval_gait_hipan_low.py --ckpt $T --student $s --delay_ms 20 --contact $C --per 64 --out $E/gait_${n}_$C.json
    run $E/gait_${n}_rough_$C.json gait_${n}_rough_$C scripts/eval_gait_hipan_low.py --ckpt $T --student $s --rough --delay_ms 20 --contact $C --per 64 --out $E/gait_${n}_rough_$C.json
  done
  run $E/push_$n.json push_$n scripts/eval_push_hipan_low.py --ckpt $T --student $s --out $E/push_$n.json
  run $E/reversal_$n.json reversal_$n scripts/eval_reversal_hipan_low.py --ckpt $T --student $s --out $E/reversal_$n.json
}
run $E/gait_v8b_teacher_rough.json gait_v8b_teacher_rough scripts/eval_gait_hipan_low.py --ckpt $T --rough --per 64 --out $E/gait_v8b_teacher_rough.json
evals v8c $S
evals v7c $S7
run $ST/v7c_clean.json stairs_v7c_clean scripts/eval_stairs_hipan_low.py --ckpt $T7 --student $S7 --delay_ms 20 --out $ST/v7c_clean.json
echo "$(date +%T) v8 queue done"
