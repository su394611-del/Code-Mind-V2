#!/usr/bin/env bash
# CodeMind V2 SFT: install, fetch the DPO model (if missing), build the mixed corpus (once), train.
# PyTorch droplet image:  ssh root@IP "tmux new -d -s train bash /root/codemind/offline/run_sft_v2.sh"
# (Also used inside the rocm/pytorch container by run_sft_v2_docker.sh.)
set -o pipefail
cd /root/codemind
LOG=/root/codemind/sft_engram.log
say() { echo "[run] $(date -u) $*" | tee -a "$LOG"; }

# The Python that has AMD's ROCm PyTorch (system, venv or conda, depending on the image).
PY=""
for candidate in "${PY_BIN:-}" python3 /opt/venv/bin/python3 /opt/conda/bin/python3 /usr/local/bin/python3 /root/venv/bin/python3; do
  [ -n "$candidate" ] && command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import torch" >/dev/null 2>&1 && { PY="$candidate"; break; }
done
[ -z "$PY" ] && { say "no Python with PyTorch found"; exit 1; }
say "python $PY: $($PY -c 'import torch; print("torch", torch.__version__, "hip", torch.version.hip, "gpu", torch.cuda.is_available())' 2>&1)"

say "installing packages (keeping the image's ROCm PyTorch)"
$PY -c "import torch; print('torch==' + torch.__version__)" > /tmp/keep-torch.txt
PIP="$PY -m pip install -q -c /tmp/keep-torch.txt"
$PIP deepspeed transformers safetensors datasets huggingface_hub 2>&1 | tail -3 | tee -a "$LOG" \
  || $PIP --break-system-packages deepspeed transformers safetensors datasets huggingface_hub 2>&1 | tail -3 | tee -a "$LOG"
say "after install: $($PY -c 'import torch, deepspeed, transformers; print("torch", torch.__version__, "gpu", torch.cuda.is_available(), "deepspeed", deepspeed.__version__, "transformers", transformers.__version__)' 2>&1 | tail -1)"
$PY -c "import torch, deepspeed, transformers, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { say "package check FAILED (no GPU visible or import error)"; exit 1; }

# The RLHF/DPO model codemind-all = Hugging Face sudhanshu42844/codemind-1.5b-fp32 (same SHA-256).
if [ "$(stat -c %s checkpoints/codemind-all/model.safetensors 2>/dev/null)" != "7108390424" ]; then
  say "downloading codemind-all from Hugging Face"
  $PY -c "from huggingface_hub import snapshot_download as d; d('sudhanshu42844/codemind-1.5b-fp32', local_dir='checkpoints/codemind-all')" 2>&1 | tail -2 | tee -a "$LOG"
  [ "$(stat -c %s checkpoints/codemind-all/model.safetensors 2>/dev/null)" = "7108390424" ] || { say "model download FAILED"; exit 1; }
fi

if ! ls data/v2/sft-mix/train/part-*.jsonl >/dev/null 2>&1; then
  say "building data/v2/sft-mix"
  $PY offline/build_v2_sft_corpus.py 2>&1 | tee -a "$LOG" || { say "corpus build FAILED"; exit 1; }
fi
RESUME=""
[ -f checkpoints/codemind_sft_engram/ckpt/latest ] && RESUME="--resume"
say "starting training $RESUME"
$PY -m torch.distributed.run --nproc_per_node 1 offline/sft_deepspeed.py --engram --train moe-ffn --moe-layers all \
  --checkpoint checkpoints/codemind-all --max-length 12000 \
  --data data/v2/sft-mix/train --eval-data data/v2/sft-mix/validation \
  --output-dir checkpoints/codemind_sft_engram --steps "${STEPS:-15000}" $RESUME 2>&1 | tee -a "$LOG"
say "training finished (exit ${PIPESTATUS[0]})"
