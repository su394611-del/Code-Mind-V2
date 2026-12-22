#!/usr/bin/env bash
# Generate DPO pairs on all 8 TPU v6e chips: one process per chip, each on
# 1/8 of the prompts, then merge. Usage:
#   bash pairs_8chip.sh config-python-tpu.json runs/dpo_pairs-python.jsonl
set -uo pipefail
CFG=${1:-config-python-tpu.json}
OUT=${2:-runs/dpo_pairs-python.jsonl}
N=${N:-8}
BASE=${OUT%.jsonl}
mkdir -p "$(dirname "$OUT")" runs/logs
rm -f "$BASE".shard*.jsonl
pids=()
for i in $(seq 0 $((N-1))); do
  # Pin each process to exactly one chip.
  TPU_VISIBLE_CHIPS=$i TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
  TPU_PROCESS_PORT=$((8476 + i)) TPU_PROCESS_ADDRESSES=localhost:$((8476 + i)) PJRT_DEVICE=TPU \
    python3 -m codemind_rlhf pairs --config "$CFG" --pairs-out "$BASE.shard$i.jsonl" \
      --shard "$i" --num-shards "$N" > "runs/logs/pairs-shard$i.log" 2>&1 &
  pids+=($!)
  echo "[pairs_8chip] shard $i -> chip $i (pid $!)"
done
fail=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then echo "[pairs_8chip] shard $i FAILED, see runs/logs/pairs-shard$i.log"; fail=1; fi
done
cat "$BASE".shard*.jsonl > "$OUT" 2>/dev/null
echo "[pairs_8chip] merged $(wc -l < "$OUT") pairs into $OUT"
exit $fail
