#!/usr/bin/env bash
# DPO round after the Engram SFT, on one AMD MI300X (ROCm PyTorch) or NVIDIA GPU.
# Run from codemind-rlhf/, with codemind/ next to it:
#     ../codemind/checkpoints/codemind_sft_engram/final   (input: base/ + moe + engram)
#     ../codemind/checkpoints/codemind-dpo-engram         (output, same layout)
# Needs: pip install -r requirements.txt ; java (JDK), node and npx ts-node for the exec reward.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs/logs
if [ ! -f ../codemind/checkpoints/codemind_sft_engram/final/base/config.json ]; then
  echo "SFT export not found: train it first with codemind/offline/sft_deepspeed.py --engram" >&2; exit 1
fi
for lang in python java javascript typescript; do
  echo "[run_dpo] sampling + testing $lang"
  python3 -m codemind_rlhf pairs --config "config-$lang-engram-gpu.json" \
    --pairs-out "runs/dpo_pairs-$lang-engram.jsonl" 2>&1 | tee "runs/logs/pairs-$lang-engram.log"
done
cat runs/dpo_pairs-{python,java,javascript,typescript}-engram.jsonl > runs/dpo_pairs-all-engram.jsonl
echo "[run_dpo] $(wc -l < runs/dpo_pairs-all-engram.jsonl) pairs; training DPO"
python3 -m codemind_rlhf.train_dpo --config config-all-engram-gpu.json \
  --pairs runs/dpo_pairs-all-engram.jsonl 2>&1 | tee runs/logs/dpo-all-engram.log
