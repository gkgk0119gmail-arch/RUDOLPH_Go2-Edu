#!/bin/bash
# nav v3 eval matrix for one depth student on the v13c walker: N=v2|v3 S=<student.pt> [T=<teacher.pt> for the runner]
# worlds base / chairs, D435i holes + deploy fill, explorer carrot (1 m, 5 Hz) or final goal; clean depth; goal switches.
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES
PY=${PY:-${ISAACLAB:-../../IsaacLab}/.venv/bin/python}; R=results/hipan_nav/v3; mkdir -p logs $R
LOW=${LOW:-weights/go2_hipan_low_student_v13c.pt}; T=${T:-logs/rsl_rl/hipan_nav/2026-11-26_13-27-15_teacher_v2_upright/model_4998.pt}
E="$PY scripts/eval_hipan_nav.py --teacher $T --student $S --low $LOW --carrot_period 10"
ev() { local o=$R/$1; shift; [ -s $o ] && return; echo "$(date +%T) $o"; $E "$@" --out $o > logs/eval_nav_$(basename $o .json).log 2>&1 || echo "FAILED $o"; }
for W in base chairs; do for C in 1.0 0; do ev student_${N}_${W}_c${C}_art.json --world $W --artifacts 1 --carrot $C; done; done
ev student_${N}_base_c1.0_clean.json --world base --carrot 1.0
ev student_${N}_chairs_c1.0_switch_art.json --world chairs --artifacts 1 --carrot 1.0 --switch 0.01
[ -s $R/posture_$N.json ] || $PY scripts/posture_hipan_nav.py --teacher $T --student $S --low $LOW --out $R/posture_$N.json > logs/posture_nav_$N.log 2>&1
echo "$(date +%T) eval $N done"
