"""Build Java / JavaScript / TypeScript FIM records from MultiPL-E.

MultiPL-E (nuprl/MultiPL-E, MIT licence) translates HumanEval and MBPP into
many languages, each problem with a translated unit-test suite. A problem is
`prompt` (imports + doc comment + function signature ending in "{\\n") and
`tests` (a test harness). MultiPL-E runs  prompt + completion + "\\n" + tests.

We turn each problem into a FIM record:
    prefix = prompt
    suffix = the closing brace(s), so the model fills only the function body
    tests  = [MultiPL-E tests]      (run by reward.py in exec mode)
    completion = ""                 (MultiPL-E has no reference solutions)

Usage (on a machine with internet access to huggingface.co):
    python3 -m codemind_rlhf.multipl_e --out-dir data
writes data/fim-python-mple.jsonl, data/fim-javascript.jsonl,
       data/fim-typescript.jsonl, data/fim-java.jsonl
(Python goes to a new file so the original EvalPlus data is kept.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

REPO = "nuprl/MultiPL-E"
LANGS = {            # our language name -> MultiPL-E suffix
    "python": "py",
    "javascript": "js",
    "typescript": "ts",
    "java": "java",
}
# What the FIM suffix shows after the hole. Java's MultiPL-E tests start with
# "    }" (closing the method) and end by closing the class, so for Java the
# suffix closes both (keeps the static brace check balanced); reward.py
# assembles the runnable program as prefix + fill + "\n" + tests.
SUFFIX = {
    "python": "",
    "javascript": "\n}\n",
    "typescript": "\n}\n",
    "java": "\n    }\n}\n",
}


def _load_split(config: str) -> List[Dict]:
    """Rows of one MultiPL-E config ("humaneval-js", "mbpp-java", ...)."""
    errors = []
    try:
        from datasets import load_dataset
        return [dict(r) for r in load_dataset(REPO, config, split="test")]
    except Exception as e:  # noqa: BLE001
        errors.append(f"load_dataset: {e}")
    # Fallback: the parquet export the Hub keeps for every config.
    try:
        import pandas as pd
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(REPO, f"{config}/test/0000.parquet",
                               repo_type="dataset", revision="refs/convert/parquet")
        return pd.read_parquet(path).to_dict("records")
    except Exception as e:  # noqa: BLE001
        errors.append(f"parquet: {e}")
    raise RuntimeError(f"could not load {REPO}:{config}: " + " | ".join(errors))


def to_records(rows: Iterable[Dict], lang: str, source: str) -> List[Dict]:
    out = []
    for r in rows:
        prompt, tests = r.get("prompt") or "", r.get("tests") or ""
        if not prompt.strip() or not tests.strip():
            continue
        out.append({
            "id": f"mple-{source}-{lang}-{r.get('name', len(out))}",
            "language": lang,
            "prefix": prompt,
            "suffix": SUFFIX[lang],
            "tests": [tests],
            "completion": "",
        })
    return out


def build(out_dir: str | Path = "data", sources=("humaneval", "mbpp")) -> Dict[str, int]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for lang, short in LANGS.items():
        recs: List[Dict] = []
        for src in sources:
            try:
                rows = _load_split(f"{src}-{short}")
            except RuntimeError as e:
                print(f"[multipl_e] SKIP {src}-{short}: {e}")
                continue
            recs.extend(to_records(rows, lang, src))
            print(f"[multipl_e] {src}-{short}: {len(rows)} problems")
        if not recs:
            print(f"[multipl_e] no {lang} records")
            continue
        name = "fim-python-mple.jsonl" if lang == "python" else f"fim-{lang}.jsonl"
        path = out_dir / name
        with path.open("w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[lang] = len(recs)
        print(f"[multipl_e] wrote {len(recs)} {lang} records -> {path}")
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--sources", nargs="+", default=["humaneval", "mbpp"])
    a = ap.parse_args(argv)
    build(a.out_dir, a.sources)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
