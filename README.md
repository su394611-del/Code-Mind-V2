# Code-Mind-V2

Training, preference-tuning and benchmark code for **CodeMind V2**, an offline fill-in-the-middle code-completion model for Python, Java, JavaScript and TypeScript, built on Qwen2.5-Coder-1.5B.

> **Source-available, for non-commercial use only.** CodeMind V2.1 will be fully open source.

Website: [su394611-del.github.io/Code-Mind-V2](https://su394611-del.github.io/Code-Mind-V2/) · Results and design: [research page](https://su394611-del.github.io/codemind/v2/) · Code description and diagrams: [wiki](https://github.com/su394611-del/Code-Mind-V2/wiki)

## Layout

| Folder | Contents |
|---|---|
| [`codemind/data`](codemind/data) | Download scripts for the training and benchmark datasets |
| [`codemind/offline`](codemind/offline) | Corpus building, SFT, Engram memory, sparse MoE, INT8 and local inference |
| [`codemind-rlhf`](codemind-rlhf) | DPO pair generation, test-based rewards, DPO training and benchmarks |

Keep the two folders side by side: `codemind-rlhf` imports the model code from `../codemind/offline`. To use another location, set `CODEMIND_OFFLINE`.

## Main entry points

| Step | Script |
|---|---|
| Download the source datasets | `codemind/data/download_stack_v2.py`, `codemind/data/download_v2_datasets.py` |
| Build the V2 SFT corpus | `codemind/offline/build_v2_sft_corpus.py` |
| SFT | `codemind/offline/run_sft_v2.sh` |
| DPO | `codemind-rlhf/run_dpo_v2.sh` |
| Benchmarks | `codemind-rlhf/run_bench_v2.sh` |

The V2 shell scripts expect both folders under `/root` on the training machine.

Model weights are on Hugging Face: [codemind-v2-1.5b-dpo](https://huggingface.co/sudhanshu42844/codemind-v2-1.5b-dpo) (two-pass DPO version, CC BY-NC 4.0). Datasets and run logs are not published.

## Technical report

Shukla, S. (2026). *CodeMind V2: Release and Reproducibility Report*. Zenodo. [zenodo.org/records/25591877](https://zenodo.org/records/25591877) · DOI [10.5281/zenodo.25591877](https://doi.org/10.5281/zenodo.25591877) · ORCID [0009-0008-1660-1544](https://orcid.org/0009-0008-1660-1544)

## License

CodeMind V2 is **source-available, for non-commercial use only**. The code is available under the [PolyForm Noncommercial License 1.0.0](LICENSE). Research, study, personal projects and use by educational and other non-commercial organisations are allowed; commercial use is not.

This is because V2's preference training (DPO) used KodCode-V1, a dataset licensed for non-commercial use. The base model, datasets and other third-party material keep their own licences; see [NOTICE](NOTICE).
