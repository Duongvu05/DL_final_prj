#!/usr/bin/env bash
# Job-claiming worker for the lab GPUs. Any number of workers can run at once (different GPUs, or
# two on one GPU when memory allows). A job is claimed with an atomic mkdir in
# results/improve/locks, so two workers never run the same job.
# Usage: [ONLY=<job regex>] scripts/lab_worker.sh <cuda device> [min free MiB before a job starts]
# Job order = Task 3 improvement study (I3-I6, seed 2 of I2 and I3 and the rest), then Phase B
# (Codex ideas 1, 3, 4, 5, 6, 2026-11-29). A job whose data or inputs are not ready is retried
# in the next pass. A CUDA out-of-memory start is retried after 2 minutes, because other sessions
# share the cards.
set -uo pipefail
cd "$(dirname "$0")/.."
DEV=${1:?cuda device}
MINFREE=${2:-0}
SV=data/processed/svhn
LOCKS=results/improve/locks
mkdir -p "$LOCKS" results/improve/logs results/improve/multicrop

size_is() { [ "$(stat -c %s "$SV/$1" 2> /dev/null || echo 0)" = "$2" ]; }
have96() {
  size_is train_full96_images.npy 5866352768 && size_is val_full96_images.npy 651774080 \
    && size_is test_full96_images.npy 361304192
}
free_mb() { nvidia-smi -i "$DEV" --query-gpu=memory.free --format=csv,noheader,nounits; }
wait_mem() { while [ "$(free_mb)" -lt "$MINFREE" ]; do sleep 60; done; }
retry() { # log, command...
  local log=$1
  shift
  for try in $(seq 1 40); do
    CUDA_VISIBLE_DEVICES=$DEV "$@" > "$log" 2>&1 && return 0
    grep -q "out of memory" "$log" || return 1
    echo "$(date) OOM retry $try $*"
    sleep 120
  done
  return 1
}
# rc 0 = done or run now, 1 = taken by another worker, 2 = not ready yet, 3 = failed
run_job() { # name donefile ready(0|1) command...
  local name=$1 donefile=$2 ready=$3
  shift 3
  # ONLY (regex) restricts this worker to matching job names, so lab and pod can share the list
  [ -z "${ONLY:-}" ] || [[ $name =~ $ONLY ]] || return 1
  [ -f "$donefile" ] && return 0
  [ "$ready" = 1 ] || return 2
  mkdir "$LOCKS/$name" 2> /dev/null || return 1
  wait_mem
  echo "$(date) dev$DEV start $name"
  if retry "results/improve/logs/$name.log" "$@"; then
    echo "$(date) dev$DEV end $name"
  else
    echo "$(date) dev$DEV FAILED $name"
    return 3
  fi
}
have_mamba_ssm() { .venv/bin/python -c "import mamba_ssm, causal_conv1d, selective_scan_cuda" 2> /dev/null; }
ocr() { # config model seed needs96 [needs mamba-ssm]
  local r=1
  [ "${4:-0}" = 1 ] && ! have96 && r=0
  [ "${5:-0}" = 1 ] && ! have_mamba_ssm && r=0
  run_job "$2_s$3" "results/improve/runs/task3/$2/seed$3/metrics.json" $r \
    .venv/bin/python scripts/run_ocr.py --config "$1" --model "$2" --seed "$3"
}
ts() { # model seed
  run_job "task2_$1_s$2" "results/improve/runs/task2/$1/seed$2/metrics.json" 1 \
    .venv/bin/python scripts/run_ts.py --task 2 --model "$1" --seed "$2" --config configs/improve_task2.yaml
}
i6_ready() {
  for s in 0 1 2; do [ -f "results/improve/runs/task3/i6_combo_whole/seed$s/metrics.json" ] || return 1; done
}
multicrop() {
  local r=0
  i6_ready && r=1
  run_job multicrop_i6 results/improve/multicrop/i6_combo_whole.json $r \
    .venv/bin/python scripts/multicrop_task3.py --model i6_combo_whole
}

while true; do
  pending=0
  step() { "$@"; [ $? = 2 ] && pending=1; return 0; }
  step ocr configs/improve_task3.yaml i3_ls 2
  step ocr configs/improve_task3_whole.yaml i3_ls_whole 2
  step ocr configs/improve_task3_whole.yaml i4_stn_whole 2
  step ocr configs/improve_task3_whole96.yaml i5_res96_whole 2 1
  for s in 0 1 2; do step ocr configs/improve_task3_whole96.yaml i6_combo_whole $s 1; done
  # Phase B round 3 (ResNet B4 three seeds done, CTC B5 seed 0 only, by the user's decision)
  step ocr configs/improve_task3_phaseB.yaml b5_ctc_whole 0 1
  # Phase B round 4, one seed each (configs/improve_task3_phaseB2.yaml)
  for m in c1_r18l_whole c2_vgg_h_whole c3g_gru_ctrl_ss2d_whole c4g_gru_ctrl_zigzag_whole \
    c3_ss2d_whole c4_zigzag_whole; do
    case $m in c3* | c4*) mam=1 ;; *) mam=0 ;; esac
    step ocr configs/improve_task3_phaseB2.yaml "$m" 0 1 $mam
  done
  [ "$pending" = 1 ] || break
  sleep 120
done
echo "WORKER_DONE dev$DEV $(date)"
