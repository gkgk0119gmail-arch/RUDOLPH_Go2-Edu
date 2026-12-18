#!/bin/bash
# after queue_hipan_low_v8.sh: perceptive student v8p (blind v8c falls on every climb >= 0.14 m) + evals; both students at the
# descent setting (0.34 m, 0.8 m/s).   usage: queue_hipan_low_v8p.sh [pid to wait for]
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${PY:-$HOME/miniconda3/envs/isaac/bin/python}; D=results/hipan_low; E=$D/v8; ST=$D/stairs; mkdir -p logs $E $ST
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 20; done
run() { local out=$1 log=$2; shift 2; [ -s "$out" ] && return 0; echo "$(date +%T) $out"; $PY "$@" > logs/$log.log 2>&1 || echo "FAILED $log"; }
T=$(ls -v logs/rsl_rl/hipan_low/*_teacher_v8b/model_*.pt | tail -1); S=weights/go2_hipan_low_student_v8p.pt
run $S distill_v8p scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V8b --teacher $T --contact_noise --local_map --save_every 0 --out $S
[ -s $S ] || exit 1
run $ST/v8p.json stairs_v8p scripts/eval_stairs_hipan_low.py --ckpt $T --student $S --contact rl_weak --delay_ms 20 --out $ST/v8p.json
for n in v8p v8c v7c; do
  run $ST/${n}_vx08_h034.json stairs_${n}_vx08 scripts/eval_stairs_hipan_low.py --ckpt $T --student weights/go2_hipan_low_student_$n.pt \
    --contact rl_weak --delay_ms 20 --vx 0.8 --heights 0.34 --per 64 --out $ST/${n}_vx08_h034.json
done
for C in clean rl_weak; do
  run $E/gait_v8p_$C.json gait_v8p_$C scripts/eval_gait_hipan_low.py --ckpt $T --student $S --delay_ms 20 --contact $C --per 64 --out $E/gait_v8p_$C.json
  run $E/gait_v8p_rough_$C.json gait_v8p_rough_$C scripts/eval_gait_hipan_low.py --ckpt $T --student $S --rough --delay_ms 20 --contact $C --per 64 --out $E/gait_v8p_rough_$C.json
done
run $E/push_v8p.json push_v8p scripts/eval_push_hipan_low.py --ckpt $T --student $S --out $E/push_v8p.json
run $E/reversal_v8p.json reversal_v8p scripts/eval_reversal_hipan_low.py --ckpt $T --student $S --out $E/reversal_v8p.json
echo "$(date +%T) v8p queue done"
