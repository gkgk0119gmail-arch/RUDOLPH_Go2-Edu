#!/bin/bash
# stop_stairs.sh <name> <student.pt | teacher> <ckpt> [args]: one stair-stop test -> results/hipan_low/stop/<name>.json
cd "$(dirname "$0")/.."; unset PYTHONPATH; export OMNI_KIT_ACCEPT_EULA=YES; mkdir -p results/hipan_low/stop logs/stop
PY=${PY:-$HOME/miniconda3/envs/isaac/bin/python}; n=$1; s=$2; t=$3; shift 3
S="--student $s --contact rl_weak"; [ "$s" = teacher ] && S=""
exec $PY scripts/eval_stop_stairs_hipan_low.py --ckpt "$t" $S --delay_ms 20 --out results/hipan_low/stop/$n.json "$@" > logs/stop/$n.log 2>&1
