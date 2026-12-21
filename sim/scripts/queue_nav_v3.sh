#!/bin/bash
# nav v3 (12-21): nav teacher v2 fine-tuned on the v14c walker (v3 worlds: chairs, poles, narrow doors; half the episodes
# with an explorer-like 0.8-1.5 m carrot at 5 Hz) -> depth student v3 by DAgger from student v2 (D435i holes + the deploy
# hole fill, 70 % carrot episodes) -> evals of student v2 vs v3 on the SAME low v14c.
# Shared GPU: a guard stops THIS queue's python when the card passes MAXMIB (below the walker queues' 31200, so ours goes
# first); a stopped stage restarts from its last checkpoint with fewer envs.
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-$HOME/miniconda3/envs/isaac/bin/python}; MAXMIB=${MAXMIB:-30000}; R=results/hipan_nav/v3; mkdir -p logs $R
LOW=${LOW:-weights/go2_hipan_low_student_v14c.pt}   # 12-21 evening: v14c became the robot's main walker (was v13c)
T0=logs/rsl_rl/hipan_nav/2026-11-26_13-27-15_teacher_v2_upright/model_4998.pt
S2=weights/go2_hipan_nav_student_v2.pt; S3=weights/go2_hipan_nav_student_v3.pt
TITERS=${TITERS:-1000}; TENVS=${TENVS:-1024}; DITERS=${DITERS:-2000}; DENVS=${DENVS:-256}
room() { local ok=0 said=
  while [ $ok -lt 3 ]; do
    if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le $((MAXMIB - ${NEED:-5000})) ]; then ok=$((ok+1)); else ok=0; [ -z "$said" ] && echo "$(date +%T) waiting for GPU room"; said=1; fi
    [ $ok -lt 3 ] && sleep 10
  done; }
guarded() { local log=$1 hit=0; shift; room; $PY "$@" > logs/$log.log 2>&1 & local p=$!
  while kill -0 $p 2>/dev/null; do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt $MAXMIB ] && { echo "$(date +%T) GPU nearly full: stopping my $log (pid $p)"; hit=1; kill $p; sleep 5; }
    sleep 2
  done; wait $p; local rc=$?; [ $hit = 1 ] && return 75; return $rc; }
run() { local out=$1 log=$2 k; shift 2; [ -s "$out" ] && return 0
  for k in 1 2 3 4; do echo "$(date +%T) $out"; guarded $log "$@" --envs $EV; [ $? = 75 ] || break; EV=$((EV / 2)); done
  [ -s "$out" ] || echo "FAILED $log"; }
it_of() { basename "$1" .pt | tr -dc 0-9; }
last() { ls -v logs/rsl_rl/hipan_nav/*_teacher_v3/model_*.pt 2>/dev/null | tail -1; }
END=$(( $(it_of $T0) + TITERS ))
# 1) teacher
for k in 1 2 3 4 5; do
  C=$(last); C=${C:-$T0}; LEFT=$(( END - $(it_of $C) )); [ $LEFT -le 1 ] && break
  echo "$(date +%T) teacher v3 from $C, $LEFT iterations, $TENVS envs"
  NEED=6000 guarded train_nav_v3 scripts/train_hipan_nav.py --low $LOW --world v3 --carrot_share 0.5 --carrot_period 10 \
    --resume $C --iters $LEFT --envs $TENVS --run teacher_v3
  rc=$?; [ $rc = 75 ] && TENVS=$((TENVS * 3 / 4)) && continue; [ $rc = 0 ] || { echo "FAILED teacher"; exit 1; }
done
T=$(last); [ -n "$T" ] && [ $(it_of $T) -ge $((END - 1)) ] || { echo "FAILED teacher: stopped at $T"; exit 1; }; echo "teacher v3: $T"
find "$(dirname $T)" -name 'model_*.pt' ! -name "$(basename $T)" -delete   # disk: last checkpoint only
# 2) teacher evals (privileged map, same low)
for TT in v2:$T0 v3:$T; do n=${TT%%:*}; ck=${TT#*:}
  for W in base chairs; do EV=480; run $R/teacher_${n}_${W}_c1.json eval_nav_teacher_${n}_$W scripts/eval_hipan_nav.py --teacher $ck --low $LOW \
    --world $W --carrot 1.0 --carrot_period 10 --out $R/teacher_${n}_${W}_c1.json; done
done
# 3) student
for k in 1 2 3 4 5; do
  [ -s $S3 ] && break
  I=$(ls -v ${S3%.pt}_it*.pt 2>/dev/null | tail -1)
  if [ -n "$I" ]; then DONE=$(it_of $I); INIT=$I; BETA=0; else DONE=0; INIT=$S2; BETA=300; fi
  echo "$(date +%T) student v3 from $INIT ($DONE done), $DENVS envs"
  NEED=5000 guarded distill_nav_v3 scripts/distill_hipan_nav.py --teacher $T --low $LOW --world v3 --artifacts 1 \
    --carrot_share 0.7 --carrot_period 10 --init $INIT --beta_iters $BETA --iters $((DITERS - DONE)) --it0 $DONE --envs $DENVS \
    --save_every 250 --out $S3
  rc=$?; [ $rc = 75 ] && DENVS=$((DENVS * 3 / 4)) && continue; [ $rc = 0 ] || { echo "FAILED student"; exit 1; }
done
[ -s $S3 ] || { echo "no student"; exit 1; }; rm -f ${S3%.pt}_it*.pt
# 4) student evals: v2 vs v3, same low v14c, D435i holes + deploy fill; explorer carrot (1 m, 5 Hz) and final goal
for SS in v2:$S2 v3:$S3; do n=${SS%%:*}; ck=${SS#*:}
  for W in base chairs; do for C in 1.0 0; do EV=480
    run $R/student_${n}_${W}_c${C}_art.json eval_nav_${n}_${W}_c$C scripts/eval_hipan_nav.py --teacher $T --student $ck \
      --low $LOW --world $W --artifacts 1 --carrot $C --carrot_period 10 --out $R/student_${n}_${W}_c${C}_art.json
  done; done
  EV=480; run $R/student_${n}_base_c1.0_clean.json eval_nav_${n}_clean scripts/eval_hipan_nav.py --teacher $T --student $ck \
    --low $LOW --world base --carrot 1.0 --carrot_period 10 --out $R/student_${n}_base_c1.0_clean.json
  EV=480; run $R/student_${n}_chairs_c1.0_switch_art.json eval_nav_${n}_switch scripts/eval_hipan_nav.py --teacher $T --student $ck \
    --low $LOW --world chairs --artifacts 1 --carrot 1.0 --carrot_period 10 --switch 0.01 --out $R/student_${n}_chairs_c1.0_switch_art.json
  EV=256; run $R/posture_${n}.json posture_nav_$n scripts/posture_hipan_nav.py --teacher $T --student $ck --low $LOW --out $R/posture_${n}.json
done
echo "$(date +%T) nav v3 queue done"
