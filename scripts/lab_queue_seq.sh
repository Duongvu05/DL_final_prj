#!/usr/bin/env bash
# Sequential lab queue on GPU 0 (one job at a time, the GPU is shared with other sessions).
# Part 1 finishes the Task 3 improvement study that lab_queue_improve.sh queue 0 does not cover.
# Part 2 is Phase B (Codex ideas 3 to 6). A CUDA out-of-memory start is retried after 2 minutes
# because other sessions use up to 14 GB of the same card.
# Usage: scripts/lab_queue_seq.sh      (waits for "QUEUE_DONE gpu0" in queue_gpu0.log first)
set -uo pipefail
cd "$(dirname "$0")/.."
SV=data/processed/svhn
until grep -q QUEUE_DONE queue_gpu0.log 2>/dev/null; do sleep 60; done
need() {
  until [ "$(stat -c %s "$SV/$1" 2>/dev/null || echo 0)" = "$2" ]; do sleep 30; done
}
retry() { # log-file, command...  (retries only after an out-of-memory failure)
  local log=$1
  shift
  for try in $(seq 1 40); do
    "$@" > "$log" 2>&1 && return 0
    grep -q "out of memory" "$log" || return 1
    echo "$(date) OOM retry $try $*"
    sleep 120
  done
  return 1
}
ocr() { # config model seed
  [ -f results/improve/runs/task3/$2/seed$3/metrics.json ] && { echo "skip $2 $3"; return; }
  echo "$(date) start $2 seed$3"
  CUDA_VISIBLE_DEVICES=0 retry results/improve/logs/task3_$2_seed$3.log \
    .venv/bin/python scripts/run_ocr.py --config "$1" --model "$2" --seed "$3" || echo "FAILED $2 $3"
  echo "$(date) end $2 seed$3"
}
ts() { # model seed
  [ -f results/improve/runs/task2/$1/seed$2/metrics.json ] && { echo "skip $1 $2"; return; }
  echo "$(date) start task2 $1 seed$2"
  CUDA_VISIBLE_DEVICES=0 retry results/improve/logs/task2_$1_seed$2.log \
    .venv/bin/python scripts/run_ts.py --task 2 --model "$1" --seed "$2" --config configs/improve_task2.yaml \
    || echo "FAILED task2 $1 $2"
  echo "$(date) end task2 $1 seed$2"
}
mkdir -p results/improve/logs
# Part 1
ocr configs/improve_task3.yaml i3_ls 2
ocr configs/improve_task3_whole.yaml i3_ls_whole 2
need train_full96_images.npy 5866352768
need val_full96_images.npy 651774080
need test_full96_images.npy 361304192
ocr configs/improve_task3_whole96.yaml i6_combo_whole 1
ocr configs/improve_task3_whole96.yaml i6_combo_whole 2
# Part 2, Phase B
for s in 0 1 2; do ts b3_direct_heads $s; done
for s in 0 1 2; do ts b6_sched_sampling $s; done
for s in 0 1 2; do ocr configs/improve_task3_phaseB.yaml b4_resnet_whole $s; done
for s in 0 1 2; do ocr configs/improve_task3_phaseB.yaml b5_ctc_whole $s; done
echo "SEQ_DONE $(date)"
