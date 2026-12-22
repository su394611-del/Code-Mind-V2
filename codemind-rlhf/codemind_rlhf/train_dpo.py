"""DPO training loop for the CodeMind FIM model.

Runs on CPU / CUDA / TPU. On a TPU VM (torch_xla installed) the HF/TRL
Trainer places the model on the XLA device automatically; this runs on a
single TPU chip (a v6e chip has 32 GB HBM, enough for a 1.5B policy +
frozen 1.5B reference with gradient checkpointing). Candidate generation
(`pairs` phase) is the expensive part and also runs on the TPU.

Reads the DPO JSONL produced by `Pipeline.run()`, holds out 5% for eval,
and saves the final policy to the per-language output dir.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import List, Optional

from .config import PipelineConfig


def _setup_device(cfg: PipelineConfig):
    """Seed torch and, on TPU, confirm an XLA device is available."""
    import torch  # deferred so the module stays importable without torch

    torch.manual_seed(cfg.data.seed)
    if cfg.device.device == "tpu":
        import torch_xla  # type: ignore
        print(f"[train_dpo] XLA device: {torch_xla.device()}")
    return torch


def _load_pairs(pairs_jsonl: str | Path) -> List[dict]:
    rows: List[dict] = []
    with Path(pairs_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows.append({
                "prompt": d["prompt"],
                "chosen": d["preferred"],
                "rejected": d["rejected"],
            })
    return rows


def run_dpo(
    cfg: PipelineConfig,
    pairs_jsonl: str | Path,
    tokenizer_name_or_path: Optional[str] = None,
) -> str:
    """Run the DPO training step. Returns the output dir.

    `tokenizer_name_or_path` is the tokenizer matching your SFT
    checkpoint; if None, it is derived from `cfg.dpo.policy_name_or_path`.
    """
    from datasets import Dataset  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from trl import DPOConfig as TRLDPOConfig, DPOTrainer  # type: ignore

    torch = _setup_device(cfg)
    policy_path = cfg.dpo.resolved_policy()
    ref_path = cfg.dpo.resolved_ref()
    if not policy_path:
        raise SystemExit(
            "No SFT checkpoint configured. Set dpo.sft_checkpoint (or "
            "dpo.policy_name_or_path) to your on-disk checkpoint."
        )
    from .codemind_model import has_codemind_parts, load_model, save_model, tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path(tokenizer_name_or_path or policy_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = _load_pairs(pairs_jsonl)
    print(f"[train_dpo] loaded {len(rows)} preference pairs from {pairs_jsonl}")
    if len(rows) < 8:
        raise SystemExit(
            "Not enough pairs for a DPO run; generate more candidates or "
            "raise max_train_records."
        )

    ds = Dataset.from_list(rows)
    split = ds.train_test_split(test_size=0.05, seed=cfg.data.seed)
    train_ds, eval_ds = split["train"], split["test"]

    on_cpu = cfg.device.device == "cpu"
    half = torch.bfloat16 if cfg.device.mixed_precision == "bf16" else torch.float16
    # Mixed-precision flags only apply on accelerators (HF rejects bf16 on CPU).
    bf16 = cfg.device.mixed_precision == "bf16" and not on_cpu and cfg.device.device != "tpu"  # TPU: bf16=True sets XLA_USE_BF16, which casts the fp32 policy to bf16
    fp16 = cfg.device.mixed_precision == "fp16" and not on_cpu
    # Trainable policy in fp32 + autocast: pure-bf16 Adam drops updates
    # at DPO learning rates (~5e-6). The frozen reference can stay in half.
    policy_dtype = torch.float32 if cfg.dpo.policy_fp32 else half
    # CodeMind exports load with their MoE adapters and Engram (all trained in DPO);
    # plain Qwen2 folders load as before.
    policy = load_model(policy_path, policy_dtype)
    ref = load_model(ref_path, half)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    on_tpu = cfg.device.device == "tpu"
    lang = cfg.language or "all"
    out_dir = cfg.language_output_dir(lang) if lang != "all" else cfg.dpo.output_dir

    args = TRLDPOConfig(
        output_dir=out_dir,
        run_name=f"codemind-dpo-{lang}",
        learning_rate=cfg.dpo.lr,
        num_train_epochs=cfg.dpo.epochs,
        per_device_train_batch_size=cfg.dpo.per_device_batch,
        per_device_eval_batch_size=cfg.dpo.per_device_batch,
        gradient_accumulation_steps=cfg.dpo.gradient_accum,
        max_length=cfg.dpo.max_length,
        beta=cfg.dpo.beta,
        optim=cfg.dpo.optim,
        fp16=fp16,
        bf16=bf16,
        use_cpu=on_cpu,
        gradient_checkpointing=(cfg.device.device != "tpu"),
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="no",           # final save below; avoids 18 GB optimizer checkpoints
        report_to="none",
        # Static-ish shapes for XLA: pad every batch to a multiple of 256
        # tokens and drop the ragged last batch, so the graph compiles a
        # handful of times instead of once per batch.
        pad_to_multiple_of=cfg.dpo.max_length if on_tpu else None,
        dataloader_drop_last=on_tpu,
    )

    trainer_kwargs = dict(
        model=policy,
        ref_model=ref,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )
    # TRL >= 0.12 renamed `tokenizer` -> `processing_class`.
    if "processing_class" in inspect.signature(DPOTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    if cfg.device.device == "tpu" and trainer.accelerator.num_processes == 1:
        # One chip: gather/reduce are identities; accelerate's XLA collectives fail here.
        trainer.accelerator.gather = lambda t, *a, **k: t
        trainer.accelerator.gather_for_metrics = lambda t, *a, **k: t
        trainer.accelerator.reduce = lambda t, *a, **k: t
        # transformers prefetches all grad-accum micro-batches, then runs them with no
        # mark_step in between: one giant XLA graph (16x activations -> OOM, 10-min compile).
        import torch_xla.core.xla_model as xm
        _ts = trainer.training_step
        def _training_step_sync(*a, **k):
            loss = _ts(*a, **k)
            xm.mark_step()
            return loss
        trainer.training_step = _training_step_sync
    trainer.train()
    trained = trainer.accelerator.unwrap_model(trainer.model)
    if has_codemind_parts(trained):
        # Same layout as the SFT export: base/ (fp32) + moe.safetensors + engram.safetensors.
        save_model(trained, tokenizer, out_dir, fp32=True)
    else:
        trainer.save_model(out_dir)
        tokenizer.save_pretrained(out_dir)
    print(f"[train_dpo] saved to {out_dir}")
    return out_dir


# Optional CLI hook: `python -m codemind_rlhf.train_dpo --config X --pairs Y`
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="PipelineConfig JSON path")
    ap.add_argument("--pairs", required=True, help="DPO pairs JSONL from Pipeline.run()")
    ap.add_argument("--tokenizer", default=None, help="Optional tokenizer path")
    ns = ap.parse_args()

    run_dpo(PipelineConfig.load(ns.config), ns.pairs, tokenizer_name_or_path=ns.tokenizer)
