#!/usr/bin/env bash
# Start a lab_worker on GPU 1 once the card is in Default compute mode and the old keepalive
# (PID given as $1, optional) is gone. Does not change any compute mode itself (needs sudo).
cd "$(dirname "$0")/.."
OLD=${1:-0}
until [ "$(nvidia-smi -i 1 --query-gpu=compute_mode --format=csv,noheader)" = "Default" ] \
  && { [ "$OLD" = 0 ] || ! kill -0 "$OLD" 2> /dev/null; }; do sleep 60; done
echo "$(date) GPU 1 is Default, starting the worker"
exec scripts/lab_worker.sh 1 9000
