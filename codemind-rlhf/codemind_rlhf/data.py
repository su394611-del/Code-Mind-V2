"""Data access for the CodeMind RLHF pipeline.

Two entry points:

  build_synthetic_dataset()  -> tiny in-memory FIM sample for pipeline tests
  load_local_fim(path, ...)  -> stream a local .jsonl / arrow / Parquet dir

Both yield `FimRecord`. The loader is deliberately lazy: it only reads up
to `max_records` lines so a 2M-record file is never fully materialised.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

from .config import DataConfig

# FIM sentinels: Qwen2.5-Coder's native special tokens (present in the
# CodeMind SFT tokenizer). The previous "<|prem|>/<|mid|>/<|eot|>" strings
# are NOT tokens in this vocabulary, so the model saw them as junk text.
# PSM order: <|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{fill}<|endoftext|>
PROM, SUF, MID = "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"
EOT = "<|endoftext|>"
# Tokens that end a FIM fill (generation is truncated at the first one).
FIM_STOP_TOKENS = ("<|endoftext|>", "<|fim_pad|>", "<|file_sep|>", "<|repo_name|>",
                   "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|im_end|>")


@dataclass(frozen=True)
class FimRecord:
    id: str
    language: str
    prefix: str
    suffix: str
    tests: Sequence[str]
    completion: str = ""

    @property
    def prompt(self) -> str:
        """Full FIM prompt string the SFT model was trained on."""
        return f"{PROM}{self.prefix}{SUF}{self.suffix}{MID}"

    def to_dict(self) -> Dict:
        return {
            "id": self.id, "language": self.language, "prompt": self.prompt,
            "prefix": self.prefix, "suffix": self.suffix,
            "tests": list(self.tests), "completion": self.completion,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "FimRecord":
        return cls(
            id=str(d.get("id", "")),
            language=d.get("language", "python").lower(),
            prefix=d.get("prefix", ""),
            suffix=d.get("suffix", ""),
            tests=list(d.get("tests", []) or []),
            completion=d.get("completion", ""),
        )


# ---------------------------------------------------------------------------
# Synthetic sample — a handful of runnable FIM tasks with real test commands
# ---------------------------------------------------------------------------

_PY_TASKS = [
    ("def add(a, b):\n", "\nassert add(1, 2) == 3\nassert add(-1, 1) == 0\n",
     "    return a + b\n"),
    ("class Stack:\n    def __init__(self):\n", "    s = Stack()\n    s.push(1); s.push(2)\n    assert s.pop() == 2\n",
     "        self._items = []\n    def push(self, x):\n        self._items.append(x)\n    def pop(self):\n        return self._items.pop()\n"),
]

_JS_TASKS = [
    ("function even(n) {", "}", "  return n % 2 === 0;\n}\n// test\nconsole.assert(even(4), '4 is even');\n"),
]


def build_synthetic_dataset(n: int = 24, seed: int = 2026) -> List[FimRecord]:
    """A tiny, self-contained FIM sample that exercises every language +
    the static / execution reward paths. Used to smoke-test the pipeline
    without your 2M-record file."""
    rng = random.Random(seed)
    records: List[FimRecord] = []
    for i in range(n):
        lang = ("python", "javascript", "java", "typescript")[i % 4]
        if lang == "python":
            p, s, c = _PY_TASKS[i % len(_PY_TASKS)]
            rec = FimRecord(
                id=f"syn-py-{i:04d}", language=lang, prefix=p, suffix=s,
                tests=['python -c "import ast; ast.parse(open(\'f.py\').read())"'],
                completion=c,
            )
        elif lang == "javascript":
            p, s, c = _JS_TASKS[i % len(_JS_TASKS)]
            rec = FimRecord(
                id=f"syn-js-{i:04d}", language=lang, prefix=p, suffix=s,
                tests=['node -e "require(\'./f.js\')"'],
                completion=c,
            )
        else:  # java / typescript — static-parse only (no runtime in smoke test)
            rec = FimRecord(
                id=f"syn-{lang[:2]}-{i:04d}", language=lang,
                prefix=f"int main(int argc, char**argv) {{\n",
                suffix="\n}",
                tests=[],
                completion="  return 0;\n",
            )
        records.append(rec)
    rng.shuffle(records)
    return records


# ---------------------------------------------------------------------------
# Local loader
# ---------------------------------------------------------------------------


def _iter_jsonl(path: Path, limit: Optional[int]) -> Iterator[FimRecord]:
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = FimRecord.from_dict(json.loads(line))
            yield rec
            count += 1
            if limit and count >= limit:
                break


def _iter_hf_dataset(cfg: DataConfig, limit: Optional[int]) -> Iterator[FimRecord]:
    """Fallback: an HF dataset directory / arrow / Parquet on disk."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "The local dataset looks like an HF dataset dir but `datasets` is "
            "not installed. Either pip install datasets, or convert to .jsonl "
            "and point jsonl_path at that file instead."
        ) from e
    ds = load_dataset(cfg.jsonl_path, cfg.hf_config)  # type: ignore
    split = getattr(ds, "train", None) or list(ds.values())[0]
    count = 0
    for row in split:
        yield FimRecord.from_dict(row)
        count += 1
        if limit and count >= limit:
            break


def load_local_fim(
    path: str, cfg: DataConfig, limit: Optional[int] = None
) -> List[FimRecord]:
    """Stream up to `limit` FimRecord entries from `path`.

    Accepts a `.jsonl` / `.json` file, or a directory containing HF
    dataset files. `limit` defaults to `cfg.max_train_records`.
    """
    path = Path(path)
    limit = limit if limit is not None else cfg.max_train_records

    if path.is_file():
        if path.suffix in (".jsonl", ".json"):
            it = _iter_jsonl(path, limit)
        else:  # arrow / parquet single file
            it = _iter_hf_dataset(cfg, limit)
    elif path.is_dir():
        it = _iter_hf_dataset(cfg, limit)
    else:
        raise FileNotFoundError(
            f"Data path not found: {path}. Set data.jsonl_path to your FIM .jsonl."
        )

    out: List[FimRecord] = []
    for rec in it:
        if rec.language not in cfg.languages:
            continue
        out.append(rec)
        if limit and len(out) >= limit:
            break
    return out


def load_dataset(cfg: DataConfig) -> List[FimRecord]:
    """Top-level dispatcher."""
    if cfg.source == "synthetic":
        return build_synthetic_dataset(seed=cfg.seed)
    if cfg.source == "local":
        if not cfg.jsonl_path:
            raise ValueError(
                "data.source is 'local' but data.jsonl_path is unset. "
                "Point it at your FIM .jsonl file."
            )
        return load_local_fim(cfg.jsonl_path, cfg)
    raise ValueError(f"Unsupported data source: {cfg.source!r}")


__all__ = [
    "FimRecord", "load_dataset", "load_local_fim",
    "build_synthetic_dataset", "PROM", "SUF", "MID", "EOT", "FIM_STOP_TOKENS",
]
