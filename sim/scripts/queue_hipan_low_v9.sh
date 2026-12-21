#!/bin/bash
# V=9 | 10 | 11 (FROM=v10 SFROM=v10c) | 12 (FROM=v11 SFROM=v11c DXTRA=--mirror). v9: teacher v8d -> stop-and-go on stairs + stronger yaw tracking -> blind student v9c (same C++ interface as v7c / v8dc) -> evals
# V=13 KIND=p FROM=v12 SFROM=v8dp DXTRA="--local_map --stop_weight 3" DITERS=2500: map student of teacher v13
# V=14 FROM=v13 SFROM=v13c ITERS=1500 DXTRA="--mirror --stop_weight 3" DITERS=2500: stairs head-on (walled flights + heading reward), then KIND=p SFROM=v13p
# Shared GPU: ENVS sized to fit beside another job; a guard stops THIS queue's python if the card gets nearly full.
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${PY:-$HOME/miniconda3/envs/isaac/bin/python}; V=${V:-9}; R=results/hipan_low; E=$R/v$V; ST=$R/stairs; W=weights/go2_hipan_low_student; mkdir -p logs $E $ST $R/stop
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
T0=$(ls -v logs/rsl_rl/hipan_low/*_teacher_${FROM:-v8d}/model_*.pt | tail -1)   # FROM / SFROM: teacher / student to start from
it_of() { basename "$1" .pt | tr -dc 0-9; }
END=$(( $(it_of $T0) + ${ITERS:-1500} - 1 ))
last() { ls -t logs/rsl_rl/hipan_low/*_teacher_v$V/model_*.pt 2>/dev/null | head -1; }
for k in 1 2 3 4 5 6; do   # a training stopped by the guard goes on from its last checkpoint
  C=$(last); C=${C:-$T0}; LEFT=$(( END - $(it_of $C) )); [ $C = $T0 ] && LEFT=$((LEFT+1)); [ $LEFT -le 0 ] && break
  [ $C != $T0 ] && [ $LEFT -le 1 ] && break   # a resumed run ends one short of END: done (no 1-iteration reruns)
  echo "$(date +%T) train v$V from $C, $LEFT iterations, $ENVS envs"
  NEED=${TNEED:-11000} guarded train_hipan_low_v$V scripts/rl.py train --task Go2-HiPAN-Low-V$V --num_envs $ENVS --max_iterations $LEFT --seed 17 --run_name teacher_v$V --checkpoint "$(realpath $C)" ${XTRA:-}
  rc=$?; [ $rc = 0 ] || [ $rc = 75 ] || { echo "FAILED train v$V"; exit 1; }
done
T=$(last); [ -n "$T" ] && [ $(it_of $T) -ge $((END-1)) ] || { echo "FAILED train v$V: stopped at $T"; exit 1; }; echo "teacher v$V: $T"
find "$(dirname $T)" -name 'model_*.pt' ! -name "$(basename $T)" -delete   # disk: keep the last checkpoint only
run $R/stop/v${V}_teacher.json stop_v${V}_teacher scripts/eval_stop_stairs_hipan_low.py --ckpt $T --delay_ms 20 --out $R/stop/v${V}_teacher.json
[ $V -ge 14 ] && run $ST/v${V}_teacher_corr.json stairs_corr_v${V}_teacher scripts/eval_stairs_hipan_low.py --ckpt $T --delay_ms 20 --corridor --yaw0 15 --out $ST/v${V}_teacher_corr.json
n=v${V}${KIND:-c}   # KIND=p with DXTRA="--local_map ..": height-map student instead of the blind one
for k in 1 2 3 4 5 6; do   # a distillation stopped by the guard goes on from its last save
  [ -s ${W}_$n.pt ] && break
  I=$(ls -t ${W}_${n}_it*.pt 2>/dev/null | head -1); I=${I:-${W}_${SFROM:-v8dc}.pt}; echo "$(date +%T) distill $n from $I"
  guarded distill_$n scripts/distill_hipan_low.py --task Go2-HiPAN-Low-V$V --teacher $T --contact_noise --uniform_levels ${DXTRA:-} --init $I --envs ${DENVS:-$ENVS} --iters ${DITERS:-1500} --save_every 100 --out ${W}_$n.pt
  [ $? = 75 ] || break
done
[ -s ${W}_$n.pt ] || { echo "no student"; exit 1; }
A="--ckpt $T --student ${W}_$n.pt"
run $R/stop/$n.json stop_$n scripts/eval_stop_stairs_hipan_low.py $A --contact rl_weak --delay_ms 20 --out $R/stop/$n.json
run $ST/$n.json stairs_$n scripts/eval_stairs_hipan_low.py $A --contact rl_weak --delay_ms 20 --out $ST/$n.json
run $ST/${n}_corr.json stairs_corr_$n scripts/eval_stairs_hipan_low.py $A --contact rl_weak --delay_ms 20 --corridor --yaw0 15 --out $ST/${n}_corr.json
for C in clean rl_weak; do
  run $E/gait_${n}_$C.json gait_${n}_$C scripts/eval_gait_hipan_low.py $A --delay_ms 20 --contact $C --per 64 --out $E/gait_${n}_$C.json
  run $E/gait_${n}_rough_$C.json gait_${n}_rough_$C scripts/eval_gait_hipan_low.py $A --rough --delay_ms 20 --contact $C --per 64 --out $E/gait_${n}_rough_$C.json
done
run $E/push_$n.json push_$n scripts/eval_push_hipan_low.py $A --out $E/push_$n.json
run $E/reversal_$n.json reversal_$n scripts/eval_reversal_hipan_low.py $A --out $E/reversal_$n.json
echo "$(date +%T) v$V queue done"
