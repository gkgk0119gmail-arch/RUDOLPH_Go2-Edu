#!/bin/bash
# wait until the GPU has >= $NEED MiB free (other jobs share it), then run the given command
NEED=${NEED:-14000}
while :; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$NEED" ] && break; sleep 60; done
echo "$(date) GPU free $f MiB -> $*"; exec "$@"
