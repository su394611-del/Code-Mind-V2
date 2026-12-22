#!/usr/bin/env bash
# start:  ssh root@IP "bash /root/codemind-rlhf/run_bench_v2_docker.sh"
# watch:  ssh root@IP "grep '^\[bench\]' /root/codemind-rlhf/bench_v2.log | tail -n 5"
LOG=/root/codemind-rlhf/bench_v2.log
if [ -n "$(docker ps -q -f name='^codemind-bench$')" ]; then echo "ALREADY RUNNING:"; grep '^\[bench\]' "$LOG" | tail -n 3; exit 0; fi
if [ -n "$(docker ps -q -f name='^codemind-dpo$')" ]; then echo "STOPPED: the DPO container is still running"; exit 1; fi
# Reuse the DPO container's installed packages (Java, Node, TypeScript, transformers, trl).
docker image inspect codemind-env >/dev/null 2>&1 || docker commit codemind-dpo codemind-env >/dev/null || { echo "STOPPED: no codemind-dpo container to reuse"; exit 1; }
docker rm -f codemind-bench >/dev/null 2>&1
docker run -d --init --name codemind-bench --entrypoint "" \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 64G \
  --security-opt seccomp=unconfined -v /root:/root -w /root/codemind-rlhf \
  -e HF_HOME=/root/.cache/huggingface --memory 200g --restart no \
  codemind-env bash /root/codemind-rlhf/run_bench_v2.sh >/dev/null \
  && echo "benchmarks started (container codemind-bench)" || { echo "STOPPED: docker could not start the container"; exit 1; }
