"""CLI: download public FIM datasets into the repo as FIM-JSONL.

Usage
-----
    python -m codemind_rlhf.download_fim --id evalplus/humanevalplus \
        --id evalplus/mbppplus --out data/fim-public.jsonl

The resulting JSONL is in FimRecord format and is directly usable by
`Pipeline` via `data.source="local"` + `jsonl_path`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .hf_datasets import load_public_fim


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="codemind_rlhf.download_fim")
    ap.add_argument("--id", action="append", required=True,
                    help="dataset id; may be repeated. e.g. evalplus/humanevalplus")
    ap.add_argument("--out", default="data/fim-public.jsonl",
                    help="combined output JSONL")
    ap.add_argument("--per-language", action="store_true",
                    help="also write data/fim-<lang>.jsonl per language")
    ap.add_argument("--split", default=None, help="HF split (default: per-dataset)")
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_total = 0
    per_lang: dict[str, list] = {}
    for dsid in args.id:
        print(f"[download] {dsid} ...")
        records = load_public_fim(dsid, split=args.split)
        print(f"[download] {dsid}: {len(records)} records")
        with out_path.open("a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r.to_dict()) + "\n")
                per_lang.setdefault(r.language, []).append(r)
        n_total += len(records)
    print(f"[download] wrote {n_total} records total to {out_path}")

    if args.per_language:
        for lang, recs in per_lang.items():
            lp = Path(f"data/fim-{lang}.jsonl")
            with lp.open("w", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r.to_dict()) + "\n")
            print(f"[download] {lang}: {len(recs)} records -> {lp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
