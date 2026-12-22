"""CLI: `python -m codemind_rlhf <phase> --config config.json`

Phases
------
    data      load + validate records, print counts by language
    pairs     run A+B+C, write dpo_pairs.jsonl
    train     run DPO (local GPU or TPU spawn)
    eval      run the eval harness
    all       data -> pairs -> train -> eval in one go
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PipelineConfig
from .data import load_dataset
from .pipeline import Pipeline
from .eval import evaluate, save_report


def _phase_data(cfg: PipelineConfig) -> None:
    records = load_dataset(cfg.data)
    by_lang: dict[str, int] = {}
    for r in records:
        by_lang[r.language] = by_lang.get(r.language, 0) + 1
    print(json.dumps({"n_records": len(records), "by_language": by_lang}, indent=2))


def _filter_by_language(cfg: PipelineConfig) -> PipelineConfig:
    """Restrict data.languages to the single language this run trains."""
    import dataclasses
    if cfg.language in (None, "", "all"):
        return cfg
    cfg.data = dataclasses.replace(cfg.data, languages=(cfg.language,))
    return cfg


def _phase_pairs(cfg: PipelineConfig, out: str = "dpo_pairs.jsonl",
                 shard: int = 0, num_shards: int = 1) -> Path:
    out_path = Path(out)
    pipe = Pipeline(cfg, work_dir=out_path.parent or ".")
    pairs_path = pipe.run(max_pairs=cfg.data.max_train_records, out_name=out_path.name,
                          shard=shard, num_shards=num_shards)
    print(f"[pairs] wrote {pairs_path}")
    return pairs_path


def _phase_train(cfg: PipelineConfig, pairs: Path) -> None:
    from .train_dpo import run_dpo
    run_dpo(cfg, pairs, tokenizer_name_or_path=cfg.dpo.resolved_policy() or None)


def _phase_eval(cfg: PipelineConfig, model: str, out: str = "eval_report.json") -> None:
    res = evaluate(cfg, model, eval_source=cfg.data.source, limit=min(200, cfg.data.max_train_records))
    save_report(res, out)
    print(json.dumps(res.to_dict(), indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="codemind_rlhf")
    ap.add_argument("phase", choices=["data", "pairs", "train", "eval", "all", "train-all"])
    ap.add_argument("--config", required=True, help="PipelineConfig JSON path")
    ap.add_argument("--pairs-out", default="dpo_pairs.jsonl")
    ap.add_argument("--eval-model", default=None, help="model for eval (defaults to DPO policy)")
    ap.add_argument("--eval-out", default="eval_report.json")
    ap.add_argument("--shard", type=int, default=0, help="pairs: this process's shard index")
    ap.add_argument("--num-shards", type=int, default=1, help="pairs: total shards (one per TPU chip)")
    args = ap.parse_args(argv)

    cfg = PipelineConfig.load(args.config)
    print(f"[cfg] source={cfg.data.source} jsonl={cfg.data.jsonl_path} "
          f"device={cfg.device.device} language={cfg.language}")

    if args.phase == "data":
        _phase_data(cfg)
        return 0
    if args.phase == "train-all":
        # Train each language in data.languages sequentially (one DPO model each).
        for lang in list(cfg.data.languages):
            import dataclasses
            one = dataclasses.replace(cfg, language=lang)
            one.data = dataclasses.replace(one.data, languages=(lang,))
            pairs_out = f"dpo_pairs-{lang}.jsonl"
            print(f"\n===== language: {lang} =====")
            p = _phase_pairs(one, pairs_out)
            _phase_train(one, Path(pairs_out))
        print("\nAll languages trained. Checkpoints under checkpoints/.")
        return 0
    # Single-language / default phases: restrict to cfg.language.
    cfg = _filter_by_language(cfg)
    if args.phase == "pairs":
        _phase_pairs(cfg, args.pairs_out, shard=args.shard, num_shards=args.num_shards)
    elif args.phase == "train":
        _phase_train(cfg, Path(args.pairs_out))
    elif args.phase == "eval":
        _phase_eval(cfg, args.eval_model or cfg.dpo.resolved_policy(), args.eval_out)
    elif args.phase == "all":
        p = _phase_pairs(cfg, args.pairs_out)
        _phase_train(cfg, p)
        _phase_eval(cfg, args.eval_model or cfg.language_output_dir(cfg.language), args.eval_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
