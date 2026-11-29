#!/usr/bin/env bash
# Lab queue for the Task 3 improvement study (2x RTX 4090, one job per GPU).
# Seed 2 of I2-I5 is retrained from scratch (Codex decision 2026-11-29), then I6 seeds 0-2.
# Usage: [DEV=<cuda index>] scripts/lab_queue_improve.sh <queue 0|1>
# The queue index picks the job list. DEV picks the GPU (default = the queue index). On the lab GPU 1
# is in Exclusive_Process mode and held by another user session, so both queues run with DEV=0.
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=${1:?queue index}
DEV=${DEV:-$GPU}
SV=data/processed/svhn
need() { # wait until a cached file has its final size (the copy from the pod streams in)
  local f=$SV/$1 size=$2
  until [ "$(stat -c %s "$f" 2>/dev/null || echo 0)" = "$size" ]; do sleep 30; done
}
run() { # config model seed
  [ -f results/improve/runs/task3/$2/seed$3/metrics.json ] && { echo "skip $2 $3"; return; }
  mkdir -p results/improve/logs
  echo "$(date) start $2 seed$3 queue$GPU dev$DEV"
  CUDA_VISIBLE_DEVICES=$DEV .venv/bin/python scripts/run_ocr.py --config "$1" --model "$2" --seed "$3" \
    > results/improve/logs/task3_$2_seed$3.log 2>&1 || echo "FAILED $2 $3"
  echo "$(date) end $2 seed$3"
}
need train_images.npy 2607267968; need train_full_images.npy 2607267968
if [ "$GPU" = 0 ]; then
  run configs/improve_task3.yaml i2_rrc 2
  run configs/improve_task3_whole.yaml i2_rrc_whole 2
  run configs/improve_task3_whole.yaml i4_stn_whole 2
  need train_full96_images.npy 5866352768; need val_full96_images.npy 651774080; need test_full96_images.npy 361304192
  run configs/improve_task3_whole96.yaml i5_res96_whole 2
  run configs/improve_task3_whole96.yaml i6_combo_whole 0
else
  run configs/improve_task3.yaml i3_ls 2
  run configs/improve_task3_whole.yaml i3_ls_whole 2
  need train_full96_images.npy 5866352768; need val_full96_images.npy 651774080; need test_full96_images.npy 361304192
  run configs/improve_task3_whole96.yaml i6_combo_whole 1
  run configs/improve_task3_whole96.yaml i6_combo_whole 2
fi
echo "QUEUE_DONE gpu$GPU $(date)"
