#!/bin/bash
# v8d: teacher v8b -> + 0-40 ms control delay -> students v8dp (height map, from v8p) and v8dc (blind, from v8c) -> evals
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${PY:-$HOME/miniconda3/envs/isaac/bin/python}; D=results/hipan_low; E=$D/v8; ST=$D/stairs; W=weights/go2_hipan_low_student; mkdir -p logs $E $ST
run() { local out=$1 log=$2; shift 2; [ -s "$out" ] && return 0; echo "$(date +%T) $out"; $PY "$@" > logs/$log.log 2>&1 || echo "FAILED $log"; }
T0=$(ls -v logs/rsl_rl/hipan_low/*_teacher_v8b/model_*.pt | tail -1)
if ! ls -d logs/rsl_rl/hipan_low/*_teacher_v8d >/dev/null 2>&1; then
  echo "$(date +%T) train v8d"
  $PY scripts/rl.py train --task Go2-HiPAN-Low-V8d --num_envs 4096 --max_iterations ${ITERS:-1500} --seed 13 --run_name teacher_v8d \
    --checkpoint "$(realpath $T0)" > logs/train_hipan_low_v8d.log 2>&1 || { echo "FAILED train v8d"; exit 1; }
fi
T=$(ls -v logs/rsl_rl/hipan_low/*_teacher_v8d/model_*.pt | tail -1); echo "teacher v8d: $T"
find "$(dirname $T)" -name 'model_*.pt' ! -name "$(basename $T)" -delete   # disk: keep the last checkpoint only
run $ST/v8d_teacher_d20.json stairs_v8d_teacher_d20 scripts/eval_stairs_hipan_low.py --ckpt $T --delay_ms 20 --out $ST/v8d_teacher_d20.json
for n in v8dp v8dc; do
  X=""; I=${W}_v8c.pt; [ $n = v8dp ] && X="--local_map" && I=${W}_v8p.pt
  run ${W}_$n.pt distill_$n scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V8d --teacher $T --contact_noise $X --init $I --save_every 0 --out ${W}_$n.pt
  [ -s ${W}_$n.pt ] || continue
  A="--ckpt $T --student ${W}_$n.pt"
  run $ST/$n.json stairs_$n scripts/eval_stairs_hipan_low.py $A --contact rl_weak --delay_ms 20 --out $ST/$n.json
  run $ST/${n}_vx08_h034.json stairs_${n}_vx08 scripts/eval_stairs_hipan_low.py $A --contact rl_weak --delay_ms 20 --vx 0.8 --heights 0.34 --per 64 --out $ST/${n}_vx08_h034.json
  for C in clean rl_weak; do
    run $E/gait_${n}_$C.json gait_${n}_$C scripts/eval_gait_hipan_low.py $A --delay_ms 20 --contact $C --per 64 --out $E/gait_${n}_$C.json
    run $E/gait_${n}_rough_$C.json gait_${n}_rough_$C scripts/eval_gait_hipan_low.py $A --rough --delay_ms 20 --contact $C --per 64 --out $E/gait_${n}_rough_$C.json
  done
  run $E/push_$n.json push_$n scripts/eval_push_hipan_low.py $A --out $E/push_$n.json
  run $E/reversal_$n.json reversal_$n scripts/eval_reversal_hipan_low.py $A --out $E/reversal_$n.json
done
echo "$(date +%T) v8d queue done"
