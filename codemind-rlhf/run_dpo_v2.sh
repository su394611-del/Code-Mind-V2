#!/usr/bin/env bash
# CodeMind V2 DPO on the AMD MI300X droplet. Safe to start while SFT is still running:
# it sets up and checks the test tools first, waits for SFT to finish, then samples, tests and trains.
#   start:  ssh root@IP "bash /root/codemind-rlhf/run_dpo_v2_docker.sh"   (runs this in the PyTorch container)
#   watch:  ssh root@IP "tail -n 5 /root/codemind-rlhf/dpo_v2.log"
#   in:     /root/codemind/checkpoints/codemind_sft_engram/final
#   out:    /root/codemind/checkpoints/codemind-dpo-v2
set -o pipefail
cd "$(dirname "$0")" || exit 1
LOG="$PWD/dpo_v2.log"
SFT=../codemind/checkpoints/codemind_sft_engram/final
OUT=../codemind/checkpoints/codemind-dpo-v2
say() { echo "[dpo] $(date -u '+%F %T') UTC $*" | tee -a "$LOG"; }
die() { say "STOPPED: $*"; exit 1; }
mkdir -p runs/logs third_party

# The Python that has AMD's ROCm PyTorch: first the one SFT used (from its log), then the usual
# places, then any installed copy of torch on this machine.
has_torch() { [ -n "$1" ] && command -v "$1" >/dev/null 2>&1 && "$1" -c "import torch; assert torch.version.hip" >/dev/null 2>&1; }
SFT_LOG=${SFT_LOG:-/root/codemind/sft_engram.log}
SFT_PY=$(sed -n 's/^\[run\] .* python \([^ :]*\): torch.*/\1/p' "$SFT_LOG" 2>/dev/null | tail -1)
PY=""
for c in "${PY_BIN:-}" "$SFT_PY" python3 /opt/venv/bin/python3 /opt/conda/bin/python3 /usr/local/bin/python3 /root/venv/bin/python3; do
  has_torch "$c" && { PY="$c"; break; }
done
if [ -z "$PY" ]; then
  say "searching the disk for PyTorch"
  while read -r f; do
    root=${f%/lib/python3*}; ver=${f#"$root"/lib/}; ver=${ver%%/*}
    for c in "$root/bin/python3" "$root/bin/$ver" "/usr/bin/$ver"; do has_torch "$c" && { PY="$c"; break 2; }; done
  done < <(find ${SEARCH_ROOTS:-/opt /root /home /usr /var/lib /mnt} -path '*/lib/python3*/*-packages/torch/__init__.py' -not -path '*/docker/*' 2>/dev/null)
fi
if [ -z "$PY" ]; then
  { echo "--- details ---"; echo "python in SFT log: ${SFT_PY:-none}"; grep -m3 '^\[run\].*python' "$SFT_LOG"
    for c in "$SFT_PY" python3; do [ -n "$c" ] && { echo "$c:"; "$c" -c "import torch; print(torch.__version__, torch.version.hip)" 2>&1 | tail -2; }; done
    docker ps -a 2>/dev/null | head -5; } 2>&1 | tee -a "$LOG"
  die "no Python with ROCm PyTorch found (details above)"
fi
say "python $PY"

# Same versions as the SFT run; the image's ROCm PyTorch is pinned so pip cannot replace it.
if ! "$PY" -c "import trl, accelerate, pytest, datasets, safetensors, transformers" >/dev/null 2>&1; then
  say "installing packages (keeping the image's ROCm PyTorch)"
  "$PY" -c "import torch; print('torch==' + torch.__version__)" > /tmp/keep-torch.txt
  REQ="transformers==5.27.1 trl==1.20.0 accelerate==1.16.0 datasets safetensors huggingface_hub pytest"
  "$PY" -m pip install -q -c /tmp/keep-torch.txt $REQ >>"$LOG" 2>&1 \
    || "$PY" -m pip install -q --break-system-packages -c /tmp/keep-torch.txt $REQ >>"$LOG" 2>&1 || die "pip install failed"
fi
"$PY" -c "from trl import DPOConfig, DPOTrainer; import torch, trl, transformers; print('[dpo] trl', trl.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__, 'gpu', torch.cuda.is_available()); assert torch.cuda.is_available() or '${ALLOW_CPU:-}'" >/tmp/imp.txt 2>&1 \
  || { tail -5 /tmp/imp.txt | tee -a "$LOG"; die "trl does not import or the GPU is not visible"; }
tail -1 /tmp/imp.txt | tee -a "$LOG"

if ! command -v javac >/dev/null || ! command -v node >/dev/null || ! command -v npm >/dev/null; then
  say "installing Java and Node"
  export DEBIAN_FRONTEND=noninteractive
  { apt-get -o DPkg::Lock::Timeout=300 update -q && apt-get -o DPkg::Lock::Timeout=300 install -y -q default-jdk-headless nodejs npm curl ca-certificates; } >>"$LOG" 2>&1 || die "apt install failed"
fi
command -v tsc >/dev/null || npm install -g typescript@5 >>"$LOG" 2>&1 || die "TypeScript install failed"
JAR=third_party/javatuples-1.2.jar      # every MultiPL-E Java test imports it
[ -s "$JAR" ] || curl -fsSL -o "$JAR" https://repo1.maven.org/maven2/org/javatuples/javatuples/1.2/javatuples-1.2.jar || die "javatuples download failed"

"$PY" -m codemind_rlhf.check_env 2>&1 | tee -a "$LOG" || die "test tools are not ready (see the [check] lines above)"
[ "${1:-}" = "--check" ] && { say "check passed; nothing was trained"; exit 0; }

if pgrep -f sft_deepspeed.py >/dev/null; then
  say "ready; waiting for SFT to finish"
  while pgrep -f sft_deepspeed.py >/dev/null; do sleep 60; done
  say "SFT process has ended"
fi
for f in base/config.json moe.safetensors engram.safetensors; do
  [ -s "$SFT/$f" ] || die "$SFT/$f is missing, so SFT did not finish; check /root/codemind/sft_engram.log"
done

export CODEMIND_REWARD_WORKERS="${CODEMIND_REWARD_WORKERS:-$(( $(nproc) > 4 ? $(nproc) - 4 : 1 ))}"
export TOKENIZERS_PARALLELISM=false
for lang in python java javascript typescript; do
  P="runs/dpo_pairs-$lang-v2.jsonl"
  if [ -s "$P" ]; then say "$lang: keeping $(wc -l < "$P") existing pairs"; continue; fi
  say "$lang: sampling and testing"
  "$PY" -m codemind_rlhf pairs --config "config-$lang-v2.json" --pairs-out "$P" 2>&1 | tee -a "$LOG" || die "$lang pairs failed"
  say "$lang: $(wc -l < "$P") pairs"
  [ -s "$P" ] || die "$lang produced no pairs"
done
cat runs/dpo_pairs-{python,java,javascript,typescript}-v2.jsonl > runs/dpo_pairs-all-v2.jsonl
say "training DPO on $(wc -l < runs/dpo_pairs-all-v2.jsonl) pairs"
"$PY" -m codemind_rlhf.train_dpo --config config-all-v2.json --pairs runs/dpo_pairs-all-v2.jsonl 2>&1 | tee -a "$LOG" || die "DPO training failed"
[ -s "$OUT/base/config.json" ] || die "DPO ended without saving $OUT"
say "DONE: model in $OUT. Download it, then destroy the droplet (it bills until destroyed)."
