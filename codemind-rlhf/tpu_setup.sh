#!/usr/bin/env bash
# One-shot setup on the TPU VM: copy code + SFT model from GCS, install the stack, smoke-test.
set -euo pipefail
BUCKET=${BUCKET:?Set BUCKET to your Cloud Storage bucket, for example gs://my-bucket}
cd ~
gcloud storage cp -r "$BUCKET/codemind-rlhf" ~/
mkdir -p ~/codemind-rlhf/models
mkdir -p ~/codemind-rlhf/models/final && gcloud storage cp -r "$BUCKET/base" ~/codemind-rlhf/models/final/
# Apply the TPU fixes (patched files) over the uploaded code.
mkdir -p ~/patch && gcloud storage cp "$BUCKET/patch/*" ~/patch/
cd ~/codemind-rlhf
cp ~/patch/{config,data,generate,pipeline,eval,train_dpo}.py codemind_rlhf/
cp ~/patch/test_pipeline.py tests/
cp ~/patch/*-tpu.json ~/patch/requirements-tpu.txt ~/patch/tpu_setup.sh .
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements-tpu.txt -f https://storage.googleapis.com/libtpu-releases/index.html
python -c "import torch, torch_xla, transformers, trl; import torch_xla.runtime as xr; print('torch', torch.__version__, 'xla', torch_xla.__version__, 'tf', transformers.__version__, 'trl', trl.__version__, 'devices', xr.global_runtime_device_count())"
python -m pytest tests/test_pipeline.py -q
ls -la models/final/base
