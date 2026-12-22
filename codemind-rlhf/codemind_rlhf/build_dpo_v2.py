"""Build the CodeMind V2 DPO problem sets (problems with runnable tests).

    python     KodCode-V1 (CC BY-NC 4.0), turned into fill-in-the-middle holes. Every
               reference solution is run against its tests; failures are dropped, and so are
               holes that still pass when left as `pass` (tests too weak to rank candidates).
    java/js/ts the MBPP half of the MultiPL-E files already in data/. HumanEval is removed.

No HumanEval problem is written to any output file.

    python3 -m codemind_rlhf.build_dpo_v2 --kodcode ../codemind/data/v2/kodcode-v1/data --python 600
"""
from __future__ import annotations

import argparse, ast, glob, json, random, re, sys, textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import RewardConfig
from .data import FimRecord
from .reward import ExecutionReward

ALLOWED = {"math", "re", "collections", "itertools", "functools", "typing", "heapq", "bisect", "string",
           "operator", "statistics", "copy", "decimal", "fractions", "dataclasses", "enum", "abc",
           "datetime", "json", "pytest", "solution"}
BANNED = {"open", "eval", "exec", "compile", "input", "__import__", "globals", "breakpoint", "exit", "quit"}
SHARE = {"easy": 0.40, "medium": 0.45, "hard": 0.15}

RUNNER = """
for _n, _f in list(globals().items()):
    if _n.startswith("test") and callable(_f):
        _f()
"""


def _safe(tree: ast.AST) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] not in ALLOWED for a in n.names):
            return False
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] not in ALLOWED:
            return False
        if isinstance(n, ast.Name) and n.id in BANNED:
            return False
        if isinstance(n, ast.Attribute) and n.attr.startswith("__") and n.attr != "__init__":
            return False
    return True


def benchmark_names(data_dir: Path) -> set:
    """Function names used by HumanEval/MBPP, so look-alike problems are skipped."""
    names = set()
    for f in ("fim-python-he.jsonl", "fim-python.jsonl", "fim-javascript.jsonl"):
        p = data_dir / f
        if p.exists():
            for line in p.open(encoding="utf-8"):
                names.update(re.findall(r"^(?:def|function)\s+(\w+)\s*\(", json.loads(line)["prefix"], re.M))
    return names - {"main", "solve", "solution"}


def to_fim(row: dict, rng: random.Random, skip: set):
    src, test = row["solution"].replace("\r\n", "\n").rstrip() + "\n", row["test"].replace("\r\n", "\n")
    if len(src) > 2600 or len(test) > 6000 or "\t" in src:
        return None
    try:
        st, tt = ast.parse(src), ast.parse(test)
    except (SyntaxError, ValueError):
        return None
    if not (_safe(st) and _safe(tt)):
        return None
    wanted = {a.name for n in tt.body if isinstance(n, ast.ImportFrom) and n.module == "solution" for a in n.names}
    fn = st.body[-1] if st.body else None
    if len(wanted) != 1 or not isinstance(fn, ast.FunctionDef) or fn.name not in wanted or fn.name in skip:
        return None
    if fn.decorator_list or len(ast.get_docstring(fn) or "") < 60:
        return None
    tests = [n for n in tt.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    if len(tests) < 3 or any(n.args.args or n.decorator_list for n in tests) \
            or any(isinstance(n, ast.ClassDef) for n in tt.body):
        return None
    body = fn.body[1:]                      # without the docstring
    lines = src.splitlines(keepends=True)
    if len(body) < 2 or sum(n.end_lineno - n.lineno + 1 for n in body) < 3:
        return None
    start, end = fn.body[0].end_lineno, len(lines)           # 0-based slice [start, end)
    kind = "body"
    if len(body) >= 4 and rng.random() < 0.5:                # hole in the middle, code on both sides
        i = rng.randrange(0, len(body) - 2)
        j = rng.randrange(i + 1, len(body) - 1)              # keep at least the last statement visible
        start, end, kind = (body[i - 1].end_lineno if i else start), body[j].end_lineno, "middle"
    fill = "".join(lines[start:end])
    if len(fill.strip()) < 40 or len(fill) > 900:
        return None
    blob = "import sys\nsys.modules['solution'] = sys.modules['sol']\n" + test.rstrip() + "\n" + RUNNER
    return FimRecord(id=f"kod-{row['question_id']}-{kind}", language="python", prefix="".join(lines[:start]),
                     suffix="".join(lines[end:]), tests=[blob], completion=fill)


def check(rec: FimRecord, timeout: int) -> bool:
    ex = ExecutionReward(RewardConfig(mode="exec"), test_timeout_s=timeout)
    try:
        if not ex._run_candidate_tests(rec, rec.completion):
            return False
        first = rec.completion.strip("\n").splitlines()[0]
        blank = first[: len(first) - len(first.lstrip())] + "pass\n"
        return not ex._run_candidate_tests(rec, blank)
    finally:
        ex.cleanup()


def build_python(args, data_dir: Path):
    import pyarrow.parquet as pq
    rng, skip = random.Random(args.seed), benchmark_names(data_dir)
    cols = ["question_id", "style", "subset", "solution", "test", "gpt_difficulty", "gpt_pass_percentage",
            "benchmark_similarity", "filter_reason"]
    pool = {d: [] for d in SHARE}
    seen = set()
    for path in sorted(glob.glob(f"{args.kodcode}/*.parquet")):
        pf = pq.ParquetFile(path)
        groups = list(range(pf.num_row_groups)); rng.shuffle(groups)
        for g in groups[: args.groups]:
            for row in pf.read_row_group(g, columns=cols).to_pylist():
                d = row["gpt_difficulty"]
                if d not in pool or row["filter_reason"] or (row["benchmark_similarity"] or 1) > args.max_similarity:
                    continue
                rec = to_fim(row, rng, skip)
                if rec is None:
                    continue
                key = re.sub(r"\s+", "", rec.prefix)[-300:]
                name = re.findall(r"def (\w+)\(", rec.prefix)[-1]
                if key in seen or name in seen:              # one problem per function name
                    continue
                seen.update((key, name)); pool[d].append(rec)
    print("[v2] usable KodCode candidates:", {d: len(v) for d, v in pool.items()}, flush=True)
    out = []
    for d, share in SHARE.items():
        want = round(args.python * share)
        rng.shuffle(pool[d]); kept = []
        for i in range(0, len(pool[d]), 64):
            chunk = pool[d][i:i + 64]
            with ThreadPoolExecutor(args.workers) as tp:
                kept += [r for r, ok in zip(chunk, tp.map(lambda r: check(r, 8), chunk)) if ok]
            if len(kept) >= want:
                break
        print(f"[v2] {d}: {min(len(kept), want)}/{want} verified", flush=True)
        out += kept[:want]
    rng.shuffle(out)
    return [r.to_dict() for r in out]


def build_mbpp(lang: str, data_dir: Path):
    rows = [json.loads(l) for l in (data_dir / f"fim-{lang}.jsonl").open(encoding="utf-8") if l.strip()]
    return [r for r in rows if r["id"].startswith("mple-mbpp-")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kodcode", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--python", type=int, default=600)
    ap.add_argument("--groups", type=int, default=3, help="parquet row groups read per file")
    ap.add_argument("--max-similarity", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    for lang in ("java", "javascript", "typescript", "python"):
        rows = build_python(args, data_dir) if lang == "python" else build_mbpp(lang, data_dir)
        assert not any("humaneval" in r["id"].lower() for r in rows)
        with (data_dir / f"dpo-v2-{lang}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[v2] {lang}: {len(rows)} problems -> {data_dir}/dpo-v2-{lang}.jsonl", flush=True)


if __name__ == "__main__":
    main()
