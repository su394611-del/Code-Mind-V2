#!/usr/bin/env bash
# CodeMind V2 benchmarks. Started inside the container by run_bench_v2_docker.sh.
set -o pipefail
cd /root/codemind-rlhf || exit 1
LOG=$PWD/bench_v2.log; CK=/root/codemind/checkpoints; OUT=/root/codemind/bench_v2; QWEN=/root/codemind/models/Qwen2.5-Coder-1.5B
say() { echo "[bench] $(date -u '+%H:%M:%S') UTC $*" | tee -a "$LOG"; }
die() { say "STOPPED: $*"; exit 1; }
export TOKENIZERS_PARALLELISM=false
python3 -m codemind_rlhf.check_env 2>&1 | tee -a "$LOG" || die "test tools are not ready"
if [ ! -s "$CK/codemind-dpo-v2-1pass/base/config.json" ]; then
  say "training the one-pass DPO model (the first one is kept)"
  python3 -m codemind_rlhf.train_dpo --config config-all-v2-1pass.json --pairs runs/dpo_pairs-all-v2.jsonl >>"$LOG" 2>&1 || die "one-pass DPO failed"
fi
[ -s "$QWEN/model.safetensors" ] || { say "downloading Qwen2.5-Coder-1.5B"
  python3 -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-Coder-1.5B', local_dir='$QWEN')" >>"$LOG" 2>&1 || die "Qwen download failed"; }
bench() { say "MODEL $1"; python3 bench_v2.py run --model "$1" --path "$2" ${3:+--quant $3} 2>&1 | tee -a "$LOG" || die "$1 failed"; }
bench qwen2.5-coder-1.5b "$QWEN"
bench codemind-v1 "$CK/codemind-all"
bench v2-sft "$CK/codemind_sft_engram/final"
bench v2-dpo-2pass "$CK/codemind-dpo-v2"
bench v2-dpo-1pass "$CK/codemind-dpo-v2-1pass"
python3 bench_v2.py pick --models v2-sft v2-dpo-2pass v2-dpo-1pass 2>&1 | tee -a "$LOG" || die "pick failed"
BEST=$(cat "$OUT/picked.txt")
case $BEST in v2-sft) P=$CK/codemind_sft_engram/final;; v2-dpo-2pass) P=$CK/codemind-dpo-v2;; *) P=$CK/codemind-dpo-v2-1pass;; esac
bench "$BEST-int8" "$P" int8
python3 bench_v2.py report --main "$BEST" --models qwen2.5-coder-1.5b codemind-v1 v2-sft v2-dpo-2pass v2-dpo-1pass "$BEST-int8" 2>&1 | tee -a "$LOG" || die "report failed"
say "DONE: results in $OUT/RESULTS.md"
