"""Adapters from public Hugging Face datasets to the FimRecord schema.

Public datasets used:
  * evalplus/humanevalplus   — 164 Python rows, problem + canonical + unit tests
  * evalplus/mbppplus       — ~280 Python rows, problem + canonical + unit tests
  * bigcode/bigcodebench    — 1140 Python rows, problem + canonical + test suite

Java / JavaScript / TypeScript with a runnable test oracle:
    No public single dataset covers all four languages with a reliable
    test suite. The pipeline ships adapters for the Python oracle and a
    language-tagged BigCodeBench converter; for the other three, build
    the records from a language-specific test-bench corpus (JUnit for
    Java, Mocha / vitest for JS, ts-node for TS) and drop the JSONL in.
"""

from __future__ import annotations

from typing import List

from .data import FimRecord


# ---------------------------------------------------------------------------
# EvalPlus — Python, problem + canonical + tests
# ---------------------------------------------------------------------------

def _evalplus_to_fim(ds, source_name: str) -> List[FimRecord]:
    out: List[FimRecord] = []
    for i, row in enumerate(ds):
        tid = str(row.get("task_id", f"{source_name}-{i}"))
        prompt_text = row.get("prompt", "") or ""
        canonical = row.get("canonical_solution", "") or ""
        tests_blob = row.get("test", "") or ""
        # Store the record's actual test code (the dataset's `test` field)
        # so the execution reward can run it against a candidate. The
        # driver detects this as "test code" (starts with import/def) and
        # execs it in the merged source's namespace.
        out.append(FimRecord(
            id=f"ev-{tid}",
            language="python",
            prefix=prompt_text,
            suffix="",
            tests=[tests_blob] if tests_blob else [],
            completion=canonical,
        ))
    return out


def from_humanevalplus(ds) -> List[FimRecord]:
    return _evalplus_to_fim(ds, "humanevalplus")


def from_mbppplus(ds) -> List[FimRecord]:
    return _evalplus_to_fim(ds, "mbppplus")


# ---------------------------------------------------------------------------
# BigCodeBench — Python (test-carrying); multi-language needs a separate
# per-language test-bench corpus.
# ---------------------------------------------------------------------------

def from_bigcodebench(ds, version: str = "v0.1.4") -> List[FimRecord]:
    data = ds[version] if isinstance(ds, dict) else ds
    out: List[FimRecord] = []
    for i, row in enumerate(data):
        tid = str(row.get("task_id", f"bcb-{i}"))
        prompt = row.get("instruct_prompt", "") or row.get("code_prompt", "") or ""
        canonical = row.get("canonical_solution", "") or ""
        tests = row.get("test", "") or ""
        out.append(FimRecord(
            id=f"bcb-{tid}",
            language="python",
            prefix=prompt,
            suffix="",
            tests=[tests] if tests else [],
            completion=canonical,
        ))
    return out


def load_public_fim(dataset_id: str, split: str | None = None) -> List[FimRecord]:
    """Download a public dataset and reshape to FimRecord.

    Supported:
        "evalplus/humanevalplus"   -> 164 Python rows
        "evalplus/mbppplus"        -> ~280 Python rows
        "bigcode/bigcodebench"     -> 1140 Python rows (split 'v0.1.4')
    """
    from datasets import load_dataset  # deferred

    if "humanevalplus" in dataset_id:
        return from_humanevalplus(load_dataset(dataset_id, "default", split=split or "test"))
    if "mbppplus" in dataset_id:
        return from_mbppplus(load_dataset(dataset_id, "default", split=split or "test"))
    if "bigcodebench" in dataset_id:
        ds = load_dataset(dataset_id, "default", split=split or "v0.1.4")
        return from_bigcodebench(ds, version=split or "v0.1.4")
    raise ValueError(f"No FIM adapter for dataset_id={dataset_id!r}")


__all__ = [
    "from_humanevalplus", "from_mbppplus", "from_bigcodebench",
    "load_public_fim",
]
