#!/usr/bin/env bash
# Start CodeMind V2 SFT in AMD's PyTorch container (the droplet's ROCm image has no PyTorch).
# From PowerShell:  ssh root@IP "bash /root/codemind/offline/run_sft_v2_docker.sh"
# (Docker runs the training in the background; check it with offline/training_eta.py.)
LOG=/root/codemind/sft_engram.log
# The droplet's own PyTorch image ("rocm" on AMD's PyTorch droplets) if present, else AMD's public one.
if [ -z "$IMAGE" ]; then
  if docker image inspect rocm >/dev/null 2>&1; then IMAGE=rocm; else IMAGE=rocm/pytorch:latest; fi
fi
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "[run] $(date -u) using local image $IMAGE" | tee -a "$LOG"
else
  echo "[run] $(date -u) pulling $IMAGE (first time: several minutes)" | tee -a "$LOG"
  docker pull -q "$IMAGE" 2>&1 | tail -1 | tee -a "$LOG" || { echo "[run] docker pull FAILED" | tee -a "$LOG"; exit 1; }
fi
docker rm -f codemind-train >/dev/null 2>&1
docker run -d --name codemind-train \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 64G \
  --security-opt seccomp=unconfined -v /root:/root -w /root/codemind \
  -e STEPS="${STEPS:-15000}" -e HF_HOME=/root/.cache/huggingface \
  --memory 200g --restart no \
  "$IMAGE" bash /root/codemind/offline/run_sft_v2.sh >/dev/null \
  && echo "[run] $(date -u) container codemind-train started" | tee -a "$LOG"
