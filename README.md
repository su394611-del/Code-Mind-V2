# Code-Mind-V2

Training, preference-tuning and benchmark code for **CodeMind V2**, an offline fill-in-the-middle code-completion model for Python, Java, JavaScript and TypeScript, built on Qwen2.5-Coder-1.5B.

Results and design documents: [CodeMind V2 page](https://su394611-del.github.io/codemind/v2/)

## Layout

| Folder | Contents |
|---|---|
| [`codemind/offline`](codemind/offline) | Corpus building, SFT, Engram memory, sparse MoE, INT8 and local inference |
| [`codemind-rlhf`](codemind-rlhf) | DPO pair generation, test-based rewards, DPO training and benchmarks |

Keep the two folders side by side: `codemind-rlhf` imports the model code from `../codemind/offline`. To use another location, set `CODEMIND_OFFLINE`.

## Main entry points

| Step | Script |
|---|---|
| Build the V2 SFT corpus | `codemind/offline/build_v2_sft_corpus.py` |
| SFT | `codemind/offline/run_sft_v2.sh` |
| DPO | `codemind-rlhf/run_dpo_v2.sh` |
| Benchmarks | `codemind-rlhf/run_bench_v2.sh` |

The V2 shell scripts expect both folders under `/root` on the training machine.

Datasets, model weights and run logs are not in this repository.

## License

**Non-commercial use only.** The code is available under the [PolyForm Noncommercial License 1.0.0](LICENSE). Research, study, personal projects and use by educational and other non-commercial organisations are allowed; commercial use is not.

CodeMind V2 was trained with data that includes KodCode-V1, which is licensed for non-commercial use. The base model, datasets and other third-party material keep their own licences; see [NOTICE](NOTICE).
