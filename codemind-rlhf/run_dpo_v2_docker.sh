#!/usr/bin/env bash
# Start CodeMind V2 DPO in the droplet's PyTorch container (the droplet itself has no PyTorch).
#   start:  ssh root@IP "bash /root/codemind-rlhf/run_dpo_v2_docker.sh"
#   watch:  ssh root@IP "tail -n 5 /root/codemind-rlhf/dpo_v2.log"
LOG=/root/codemind-rlhf/dpo_v2.log
FINAL=/root/codemind/checkpoints/codemind_sft_engram/final
say() { echo "[dpo] $(date -u '+%F %T') UTC $*" | tee -a "$LOG"; }
if [ -n "$(docker ps -q -f name='^codemind-dpo$')" ]; then echo "DPO is ALREADY RUNNING:"; tail -n 3 "$LOG"; exit 0; fi
if pgrep -f sft_deepspeed.py >/dev/null; then say "STOPPED: SFT is still running; start DPO when it has finished"; exit 1; fi
for f in base/config.json moe.safetensors engram.safetensors; do
  [ -s "$FINAL/$f" ] || { say "STOPPED: $FINAL/$f is missing, so SFT did not finish"; tail -n 3 /root/codemind/sft_engram.log; exit 1; }
done
IMAGE=${IMAGE:-rocm}
docker image inspect "$IMAGE" >/dev/null 2>&1 || IMAGE=rocm/pytorch:latest
docker rm -f codemind-dpo >/dev/null 2>&1
docker run -d --init --name codemind-dpo \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 64G \
  --security-opt seccomp=unconfined -v /root:/root -w /root/codemind-rlhf \
  -e HF_HOME=/root/.cache/huggingface --memory 200g --restart no \
  "$IMAGE" bash /root/codemind-rlhf/run_dpo_v2.sh >/dev/null \
  && say "container codemind-dpo started from image $IMAGE" || { say "STOPPED: docker could not start the container"; exit 1; }
