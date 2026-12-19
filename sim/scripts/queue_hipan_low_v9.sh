#!/bin/bash
# v9: teacher v8d -> stop-and-go on stairs + stronger yaw tracking -> blind student v9c (same C++ interface as v7c / v8dc) -> evals
# Shared GPU: ENVS sized to fit beside another job; a guard stops THIS queue's python if the card gets nearly full.
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${PY:-$HOME/miniconda3/envs/isaac/bin/python}; R=results/hipan_low; E=$R/v9; ST=$R/stairs; W=weights/go2_hipan_low_student; mkdir -p logs $E $ST $R/stop
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # shared card: do not hold fragmented memory
ENVS=${ENVS:-2560}; MAXMIB=${MAXMIB:-31200}
room() { # wait until the card has NEED MiB below MAXMIB, three readings 10 s apart
  local ok=0 said=
  while [ $ok -lt 3 ]; do
    if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le $((MAXMIB - ${NEED:-5500})) ]; then ok=$((ok+1)); else ok=0; [ -z "$said" ] && echo "$(date +%T) waiting for GPU room"; said=1; fi
    [ $ok -lt 3 ] && sleep 10
  done; }
guarded() { # log, args; returns 75 if the guard stopped it
  local log=$1 hit=0; shift; room; $PY "$@" > logs/$log.log 2>&1 & local p=$!
  while kill -0 $p 2>/dev/null; do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt $MAXMIB ] && { echo "$(date +%T) GPU nearly full: stopping my $log"; hit=1; kill $p; sleep 5; }
    sleep 3
  done; wait $p; local rc=$?; [ $hit = 1 ] && return 75; return $rc; }
run() { local out=$1 log=$2 k; shift 2; [ -s "$out" ] && return 0
  for k in 1 2 3 4 5 6; do echo "$(date +%T) $out"; guarded $log "$@"; [ $? = 75 ] || break; done
  [ -s "$out" ] || echo "FAILED $log"; }
T0=$(ls -v logs/rsl_rl/hipan_low/*_teacher_v8d/model_*.pt | tail -1)
if ! ls -d logs/rsl_rl/hipan_low/*_teacher_v9 >/dev/null 2>&1; then
  echo "$(date +%T) train v9 from $T0, $ENVS envs"
  guarded train_hipan_low_v9 scripts/rl.py train --task Go2-HiPAN-Low-V9 --num_envs $ENVS --max_iterations ${ITERS:-1500} --seed 17 --run_name teacher_v9 \
    --checkpoint "$(realpath $T0)" ${XTRA:-} || { echo "FAILED train v9"; exit 1; }
fi
T=$(ls -v logs/rsl_rl/hipan_low/*_teacher_v9/model_*.pt | tail -1); echo "teacher v9: $T"
find "$(dirname $T)" -name 'model_*.pt' ! -name "$(basename $T)" -delete   # disk: keep the last checkpoint only
run $R/stop/v9_teacher.json stop_v9_teacher scripts/eval_stop_stairs_hipan_low.py --ckpt $T --delay_ms 20 --out $R/stop/v9_teacher.json
n=v9c
for k in 1 2 3 4 5 6; do   # a distillation stopped by the guard goes on from its last save
  [ -s ${W}_$n.pt ] && break
  I=$(ls -t ${W}_${n}_it*.pt 2>/dev/null | head -1); I=${I:-${W}_v8dc.pt}; echo "$(date +%T) distill $n from $I"
  guarded distill_$n scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V9 --teacher $T --contact_noise --uniform_levels --init $I --envs ${DENVS:-$ENVS} --iters ${DITERS:-1500} --save_every 100 --out ${W}_$n.pt
  [ $? = 75 ] || break
done
[ -s ${W}_$n.pt ] || { echo "no student"; exit 1; }
A="--ckpt $T --student ${W}_$n.pt"
run $R/stop/$n.json stop_$n scripts/eval_stop_stairs_hipan_low.py $A --contact rl_weak --delay_ms 20 --out $R/stop/$n.json
run $ST/$n.json stairs_$n scripts/eval_stairs_hipan_low.py $A --contact rl_weak --delay_ms 20 --out $ST/$n.json
for C in clean rl_weak; do
  run $E/gait_${n}_$C.json gait_${n}_$C scripts/eval_gait_hipan_low.py $A --delay_ms 20 --contact $C --per 64 --out $E/gait_${n}_$C.json
  run $E/gait_${n}_rough_$C.json gait_${n}_rough_$C scripts/eval_gait_hipan_low.py $A --rough --delay_ms 20 --contact $C --per 64 --out $E/gait_${n}_rough_$C.json
done
run $E/push_$n.json push_$n scripts/eval_push_hipan_low.py $A --out $E/push_$n.json
run $E/reversal_$n.json reversal_$n scripts/eval_reversal_hipan_low.py $A --out $E/reversal_$n.json
echo "$(date +%T) v9 queue done"
