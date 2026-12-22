"""Evaluate a (pre- or post-DPO) FIM model on held-out FIM records.

Metrics reported, matching the CodeMind page style:
  * pass_rate        : fraction of held-out prompts whose *best* candidate
                       is a passing execution-reward candidate
  * avg_reward       : mean reward over all candidates
  * ppl_proxy        : cross-entropy loss (nats/token) of the reference
                       completion under the model — lower is better, and
                       comparable to the perplexity numbers on the site
                       when the same tokenizer + benchmark are used.
  * static_fail_rate : fraction of candidates that fail the parse check
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence

from .data import FimRecord, load_dataset
from .generate import CandidateGenerator
from .reward import ExecutionReward
from .config import PipelineConfig


@dataclass(frozen=True)
class EvalResult:
    pass_rate: float
    avg_reward: float
    static_fail_rate: float
    ppl_proxy: float
    n_records: int
    n_candidates: int
    n_passing: int

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate(
    cfg: PipelineConfig,
    model_name_or_path: str,
    eval_source: str = "synthetic",
    limit: int = 200,
    tokenizer: str | None = None,
) -> EvalResult:
    """Run the standard eval on `limit` records.

    `eval_source` is a `DataConfig.source` value; the caller is expected
    to have a separate held-out JSONL (do NOT reuse the DPO train file).
    """
    import dataclasses
    dcfg = dataclasses.replace(cfg.data, source=eval_source)
    records = load_dataset(dcfg)[:limit]

    gcfg = dataclasses.replace(
        cfg.gen,
        model_name_or_path=model_name_or_path,
        do_sample=False,
    )
    gen = CandidateGenerator(gcfg, samples_per_prompt=1, run_device=cfg.device.device)
    ex = ExecutionReward(cfg.reward, test_timeout_s=cfg.data.test_timeout_s)

    total = 0
    passing = 0
    rewards: List[float] = []
    static_fail = 0

    # ppl proxy: cross-entropy against the reference completion (when present).
    # Runs on CPU so variable-length forwards don't trigger XLA recompiles.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from .codemind_model import load_model, tokenizer_path
    tok = AutoTokenizer.from_pretrained(tokenizer or tokenizer_path(model_name_or_path))
    model = load_model(model_name_or_path, torch.bfloat16)
    model.eval()
    total_ce = 0.0
    total_tokens = 0

    csets = gen.generate_batch(records)
    for rec, cset in zip(records, csets):
        rs = ex.score(cset)
        for r in rs:
            total += 1
            rewards.append(r.reward)
            if r.passing:
                passing += 1
            if not r.static_ok:
                static_fail += 1
        # ppl proxy
        if rec.completion:
            ids = tok(rec.prompt + rec.completion, return_tensors="pt", add_special_tokens=False)
            with torch.inference_mode():
                out = model(**ids, labels=ids["input_ids"])
            ce = out.loss
            n_pred = ids["input_ids"].shape[1] - 1  # loss is a mean over n-1 shifted tokens
            total_ce += float(ce) * n_pred
            total_tokens += n_pred

    ex.cleanup()
    ppl_proxy = math.exp(total_ce / total_tokens) if total_tokens else float("inf")
    return EvalResult(
        pass_rate=passing / total if total else 0.0,
        avg_reward=sum(rewards) / len(rewards) if rewards else 0.0,
        static_fail_rate=static_fail / total if total else 0.0,
        ppl_proxy=ppl_proxy,
        n_records=len(records),
        n_candidates=total,
        n_passing=passing,
    )


def save_report(result: EvalResult, out: str | Path) -> None:
    Path(out).write_text(json.dumps(result.to_dict(), indent=2))


__all__ = ["EvalResult", "evaluate", "save_report"]
