# CodeMind training: SFT and RLHF with DPO

CodeMind is a 1.5B-parameter fill-in-the-middle (FIM) code-completion model for
Python, Java, JavaScript and TypeScript. It is trained in two stages:

| Stage | What it does | Code | Output |
|---|---|---|---|
| 1. Supervised fine-tuning (SFT) | Full fine-tuning of Qwen2.5-Coder-1.5B Base on 2M FIM examples, plus hybrid attention and a sparse adapter MoE | `codemind` project: `offline/sft_tpu.py` and friends ([below](#stage-1-supervised-fine-tuning)) | `final/base/` (bf16) + `final/moe.safetensors` |
| 2. RLHF with DPO | Sample completions, run real unit tests, train DPO on pass-vs-fail pairs | **this repo**, `codemind_rlhf/` | `checkpoints/codemind-all/` (fp32) |

Both stages ran on a Cloud TPU v6e-8. The DPO model is published as
[`sudhanshu42844/codemind-1.5b-fp32`](https://huggingface.co/sudhanshu42844/codemind-1.5b-fp32);
results and design documents are on the [CodeMind page](https://su394611-del.github.io/codemind/).

```
2M FIM examples ──► SFT (8 chips, FSDP) ──► SFT model ──► sample 8 fills/problem (8 chips)
                                                              │
                         DPO model ◄── DPO (1 chip) ◄── pass/fail pairs ◄── run unit tests
```

---

## Stage 1: supervised fine-tuning

The SFT code lives in the separate `codemind` project
(`C:\HF_Projects\1\2\7\codemind` on the development laptop), not in this repo.

| File | Purpose |
|---|---|
| `offline/prepare_fim_corpus.py` | Builds balanced, resumable FIM shards from The Stack Dedup |
| `offline/sft_tpu.py` | Full-parameter FIM SFT with PyTorch/XLA FSDP across all TPU chips |
| `offline/qwen_sparse_mlp.py` | Sparse MoE: token-routed low-rank adapters on the decoder MLPs |
| `offline/run_moe_fim.py` | Local FIM runner; loads `base/` plus `moe.safetensors`; hybrid attention config |
| `offline/export_tpu_checkpoint.py` | Merges per-chip FSDP checkpoint shards into a plain model (`base/`, `moe.safetensors`, `progress.json`) |
| `offline/fim_training_state.py` | Resumable shard reader and run identity for checkpoints |
| `offline/vscode-fim/` | VS Code extension prototype that calls a local FIM worker |
| `tpu/launch_tpu.ps1`, `tpu/setup_tpu.sh` | Create the TPU VM, upload code and data, install, start, fetch, delete |

### Data

- Source: [`bigcode/the-stack-dedup`](https://huggingface.co/datasets/bigcode/the-stack-dedup), files
  in the four languages (`.py`, `.java`, `.js`/`.mjs`/`.cjs`, `.ts`/`.tsx`).
- Licence filter: only MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause and ISC repositories.
- Secret filter: files with private keys or GitHub/AWS-style tokens are skipped.
- FIM windows: the middle is 1–4 real code lines (not comments or blank lines),
  with non-empty prefix and suffix context around it.
- Split: by repository (about 2% validation), so validation code never shares a repository with training code.
- Format: JSON Lines shards with `prefix`, `middle`, `suffix` (40 training shards).

### Model

- Base: Qwen2.5-Coder-1.5B Base, **all weights trained**.
- Hybrid attention (`--attention-window 96`): a 96-token sliding window in three of
  every four layers; every fourth layer, including the last, attends to the full prefix.
  Stored in the Qwen2 config as `layer_types` + `sliding_window`.
- Sparse MoE (`qwen_sparse_mlp.py`): in the final two decoder layers, a router sends each
  token to the top 2 of 4 rank-8 low-rank adapters that correct the MLP output; a load-balancing
  loss (weight 0.01) keeps the experts in use.

### Training (`sft_tpu.py`)

- PyTorch/XLA FSDP: each `Qwen2DecoderLayer` is its own FSDP unit; float32 master weights,
  gradients and AdamW state are sharded across the chips; forward/backward run in bfloat16.
- Prompt: `<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}<|endoftext|>`;
  the loss covers the middle and EOS only.
- Every batch is right-padded to `--max-length` (512) so XLA compiles the step once.
- Optimiser defaults: AdamW (β 0.9/0.95), learning rate 2e-5 for the Base weights and 1e-4
  for routers/adapters, weight decay 0.1, 500 warm-up steps then cosine decay to 10%, gradient
  clipping at 1.0.
- Each chip writes its own checkpoint shard every 2,000 steps; `--resume` continues on the
  same chip count, and `export_tpu_checkpoint.py` + `--continue-data` moves a run to a different one.

The published run used 8 chips × 8 examples (64 per step) at 512 tokens with adapter rank 8
and window 96, for 31,250 steps (2,000,000 examples, about 4.6 hours). Held-out FIM loss went
from 2.571 to 2.370 (perplexity 10.7).

```bash
# on the TPU VM, from the codemind project root (launch_tpu.ps1 does this for you)
python3 offline/sft_tpu.py --data data/fim-stack/train --eval-data data/fim-stack/validation \
    --output-dir checkpoints/codemind_sft --steps 31250 --batch-size 8 --max-length 512 \
    --attention-window 96
```

Output: `checkpoints/codemind_sft/final/base/` (bf16 Qwen2 checkpoint + tokenizer) and
`final/moe.safetensors` (routers and adapters). The `base/` folder is the input to stage 2.

---

## Stage 2: RLHF with DPO (this repo)

### Why DPO with execution feedback

- **Objective reward.** "The completion passes the unit tests" is free to compute and needs
  no reward model or human labels. Strictly, this is reinforcement learning from execution feedback.
- **Stable and cheap.** DPO is a supervised loss on (prompt, chosen, rejected) pairs, with no
  PPO rollouts, so a 1.5B policy trains on a single TPU chip.
- **Auditable.** Every pair is a JSON Lines row; a run can be reproduced from its data.

### Layout

```
codemind_rlhf/
  __main__.py     CLI: python -m codemind_rlhf <data|pairs|train|eval|all|train-all> --config ...
  config.py       typed config tree (data, gen, reward, dpo, device)
  data.py         FIM record schema, JSONL loader, prompt format and stop tokens
  multipl_e.py    builds Java / JavaScript / TypeScript records from MultiPL-E
  generate.py     candidate sampling (CPU / CUDA / XLA); hard error if the checkpoint fails to load
  xla_gen.py      fixed-shape sampling on TPU (one compile per prompt bucket)
  pipeline.py     phases A (sample) -> B (score) -> C (pairs), sharded with --shard/--num-shards
  reward.py       execution reward: static check + unit tests per language
  pairs.py        chosen/rejected pair builder
  train_dpo.py    TRL DPOTrainer, TPU-aware
  eval.py         held-out FIM pass rate + perplexity proxy
  hf_datasets.py, download_fim.py, sample_data.py   dataset adapters and placeholders
pairs_8chip.sh          one sampling process per TPU chip, then merge
config-<lang>-mple-tpu.json   pair generation per language (exec reward, 8 samples)
config-all-tpu.json     DPO on the merged pairs of all languages
requirements.txt        CPU / CUDA
requirements-tpu.txt    TPU VM (torch 2.9.0, torch_xla 2.9.0, transformers 5.20.2, trl 1.14.2)
tests/test_pipeline.py  end-to-end smoke test (mock generator)
```

### Data

| Language | File | Source | Records used |
|---|---|---|---|
| Python | `data/fim-python-he.jsonl` | HumanEval+ part of `data/fim-python.jsonl` (EvalPlus) | 164 |
| JavaScript | `data/fim-javascript.jsonl` | MultiPL-E HumanEval + MBPP (558) | 500 |
| TypeScript | `data/fim-typescript.jsonl` | MultiPL-E HumanEval + MBPP (549) | 500 |
| Java | `data/fim-java.jsonl` | MultiPL-E HumanEval + MBPP (544) | 500 |

`max_train_records` caps each language at 500. Build the MultiPL-E files (needs access to
huggingface.co):

```bash
python3 -m codemind_rlhf.multipl_e --out-dir data
```

Each MultiPL-E problem becomes a FIM record: `prefix` = signature and documentation,
`suffix` = the closing brace(s), `tests` = the MultiPL-E test harness, `completion` = empty
(MultiPL-E has no reference solutions). The MBPP part of `fim-python.jsonl` has no function
signature in its prompt, so it cannot be scored by tests and is left out.

Record schema:

```json
{"id": "...", "language": "python", "prefix": "...", "suffix": "...",
 "tests": ["<test code or shell command>"], "completion": "<optional reference fill>"}
```

### Phase A: sampling

- Prompt: `<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>`; generation stops at
  `<|endoftext|>`, `<|fim_pad|>`, `<|file_sep|>`, `<|repo_name|>`, `<|im_end|>` or a FIM marker.
- `samples_per_prompt` = 8, temperature 0.9, top-p 0.95, up to 256 new tokens.
- On TPU, `xla_gen.py` replaces `generate()` (which recompiles every token on XLA):
  prompts are left-padded to 256-token buckets (up to 1,536 tokens), rows run in fixed chunks
  of 32, and each step reruns the model over a fixed-length buffer with future positions masked.
  Sampling is top-k 512 + top-p with Gumbel-max; every 32 tokens it stops early if all rows are done.
- `pairs_8chip.sh` starts one process per chip (`TPU_VISIBLE_CHIPS=i`), each taking
  records `i, i+8, i+16, ...`, then concatenates the shard outputs.

### Phase B: execution reward (`reward.mode = "exec"`)

| Language | Program run | Command |
|---|---|---|
| Python | prompt + completion + tests | `python` |
| JavaScript | prompt + completion + closing brace + tests | `node` |
| TypeScript | prompt + completion + closing brace + tests | `tsc --target esnext`, then `node` |
| Java | prompt + completion + tests (which close the class) | `javac`, then `java -ea` (with `third_party/javatuples-1.2.jar`) |

- One temporary directory per problem; `data.test_timeout_s` (20 s) per run; exit code 0 = pass.
- Scores: 1.0 pass, 0.1 fail, 0.0 if the merged code fails the static check.
- EvalPlus HumanEval test blobs define `check(candidate)` without calling it; the driver
  calls it on the prompt's function so the tests actually run.

`reward.mode = "fast"` (the default in `config.py`) does **not** run each completion: it
runs the reference solution once to validate the environment, then ranks completions by
static parse and similarity to the reference. Use `exec` for real pass/fail preferences.

### Phase C: pairs

One pair per problem: the highest-scoring completion against the lowest, kept only when at
least one completion passes and the two texts differ. Problems where all 8 completions pass,
or all fail, give no pair.

### DPO training (`train_dpo.py`)

| Setting | Value |
|---|---|
| Trainer | TRL `DPOTrainer` (sigmoid loss), PyTorch/XLA, **one** TPU chip |
| Policy | all weights in float32 (`dpo.policy_fp32`) |
| Reference | the SFT model, frozen, bfloat16 |
| β · learning rate · optimiser | 0.1 · 5e-6 · Adafactor |
| Batch | 1 pair per micro-batch × 16 accumulation steps |
| Length | `dpo.max_length` 768; every batch padded to exactly 768 on TPU |
| Split | 5% held out for evaluation; 1 epoch in `config-all-tpu.json` |
| Output | `dpo.output_dir` (`checkpoints/codemind-all`); per-language runs write `checkpoints/codemind-<lang>` |

TPU-specific behaviour in `train_dpo.py`, each the fix for a real failure:

- **Run pinned to one chip** (`TPU_VISIBLE_CHIPS=0`, see below). With all 8 chips visible,
  Accelerate's start-up synchronisation waits for 8 processes and hangs.
- **`bf16=False` on TPU.** The bf16 flag makes Accelerate set `XLA_USE_BF16`, which silently
  casts the float32 policy to bfloat16 and loses DPO-sized updates.
- **No gradient checkpointing on TPU.** `torch.utils.checkpoint` calls `getattr(torch, "xla")` and crashes.
- **Single-chip gather/reduce are identities.** Accelerate's XLA collectives fail with one process.
- **`xm.mark_step()` after every micro-batch.** Transformers prefetches all accumulation
  micro-batches; without a step marker XLA traces them as one graph (16× memory, long compiles).

### Running on a Cloud TPU v6e-8

```bash
# 1. Python packages (TPU image: Ubuntu 22.04, Python 3.10)
pip install --user -r requirements-tpu.txt -f https://storage.googleapis.com/libtpu-releases/index.html
# 2. Test runners for the execution reward
curl -fsSL https://nodejs.org/dist/v22.11.0/node-v22.11.0-linux-x64.tar.xz | tar -xJ -C ~ && mv ~/node-v22.11.0-linux-x64 ~/node
export PATH=~/node/bin:$PATH && npm install -g typescript
sudo apt-get install -y openjdk-17-jdk-headless
mkdir -p third_party && curl -fsSL -o third_party/javatuples-1.2.jar \
  https://repo1.maven.org/maven2/org/javatuples/javatuples/1.2/javatuples-1.2.jar
# 3. The SFT model at models/final/base (gen.model_name_or_path / dpo.sft_checkpoint)
# 4. Pairs, one language at a time, on all 8 chips
for L in python javascript typescript java; do
  bash pairs_8chip.sh config-$L-mple-tpu.json runs/dpo_pairs-$L-mple.jsonl
done
cat runs/dpo_pairs-*-mple.jsonl > runs/dpo_pairs-all.jsonl
# 5. DPO on one chip
TPU_VISIBLE_CHIPS=0 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 \
TPU_PROCESS_PORT=8476 TPU_PROCESS_ADDRESSES=localhost:8476 PJRT_DEVICE=TPU \
  python3 -m codemind_rlhf train --config config-all-tpu.json --pairs-out runs/dpo_pairs-all.jsonl
```

Run long jobs under `nohup` and back up `checkpoints/` and `runs/` to Cloud Storage before
deleting the TPU (deleting it deletes its disk).

### Results (2 December 2026)

| Language | Problems | Pairs |
|---|---|---|
| Python | 164 | 34 |
| JavaScript | 500 | 154 |
| TypeScript | 500 | 146 |
| Java | 500 | 68 |
| **Total** | | **402** |

Pair generation took about 50 minutes on 8 chips; DPO took 27 minutes on one chip
(381 training pairs, 1 epoch). On the 21 held-out pairs: DPO loss 0.693 → 0.456,
preference accuracy **81%** (17 of 21), reward margin 0.82.

Preference accuracy measures ranking, not generation; a before-and-after pass@1 comparison of
the SFT and DPO models is still to do (`python -m codemind_rlhf eval`).

### Local smoke test (CPU, no model needed)

```bash
pip install -r requirements.txt
python -m pytest tests/test_pipeline.py -v
python -m codemind_rlhf pairs --config config-public.json   # synthetic data, mock generator
```

---

## Known limitations

- **MoE adapters are not part of DPO.** `train_dpo.py` loads `final/base` only; the SFT
  `moe.safetensors` routers/adapters are not loaded, so the DPO checkpoint is the dense model.
- **Small held-out set.** 21 pairs; treat the 81% as a signal, not a benchmark.
- **Java yields fewest pairs** (68 of 500 problems); compile errors are the first suspect.
- **Python covers HumanEval only** until the MBPP records carry function signatures.
- `TPU_RUNBOOK.md` and the older non-TPU configs (`config-python.json`, `config-all-languages.json`, ...)
  predate this run; the `*-mple-tpu.json` configs and the commands above are the ones that were used.

## Licences and sources

- Base model: [Qwen/Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) (Apache-2.0).
- SFT data: [The Stack Dedup](https://huggingface.co/datasets/bigcode/the-stack-dedup), permissive-licence files only.
- DPO problems: [MultiPL-E](https://huggingface.co/datasets/nuprl/MultiPL-E) (MIT) and
  [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus) (EvalPlus).
- Methods: Bavarian et al. (2022), *Efficient Training of Language Models to Fill in the Middle*;
  Rafailov et al. (2023), *Direct Preference Optimization*.

---

## DPO after the Engram SFT (AMD MI300X / GPU)

`codemind_rlhf/codemind_model.py` loads a CodeMind training export as a whole model:
`final/base/` + `moe.safetensors` (routed adapters) + `engram.safetensors` (Engram conditional
memory), with full attention. Candidate generation, the DPO policy, the frozen reference and the
eval all use it (plain Qwen2 folders still load as before), and the DPO result is saved in the
same three-part layout, so the VS Code worker, `run_moe_fim.py` and `eval_codegen.py` load it.

Layout on the training machine:

```
codemind/                       SFT code, data, checkpoints (codemind_sft_engram/final)
codemind-rlhf/                  this repo
```

Run (after `sft_deepspeed.py --engram` has finished):

```bash
cd codemind-rlhf
pip install -r requirements.txt
bash run_dpo_mi300x.sh          # pairs for 4 languages (exec reward), then DPO
```

Configs: `config-{python,java,javascript,typescript}-engram-gpu.json` (pairs) and
`config-all-engram-gpu.json` (DPO). Output: `../codemind/checkpoints/codemind-dpo-engram/`.
The MoE/Engram code is read from `../codemind/offline` (or `$CODEMIND_OFFLINE`).

Note: these prompt sets are HumanEval/MBPP-derived (HumanEval, MultiPL-E). HumanEval/MBPP scores
of a model trained on these pairs are contaminated; report them with that caveat or use other
problems for DPO.
