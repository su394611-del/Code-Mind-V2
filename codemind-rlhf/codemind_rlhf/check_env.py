"""Check that this machine can run the DPO tests in all four languages, before paying for GPU time.

    python3 -m codemind_rlhf.check_env [--data-dir data]

Each language must accept a right answer, reject a wrong one, and stop an endless loop.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

from .config import RewardConfig
from .data import FimRecord
from .reward import ExecutionReward

JS = "const assert = require('node:assert');\nassert.deepEqual(add(1, 2), 3);\n"
PY = "import sys\ndef test_a():\n    assert add(1, 2) == 3\ntest_a()\n"
CASES = {
    "python": ("def add(a, b):\n", "", PY, "    return a + b\n", "    return a - b\n", "    while True: pass\n"),
    "javascript": ("function add(a, b){\n", "\n}\n", JS, "  return a + b;", "  return a - b;", "  while (true) {}"),
    "typescript": ("function add(a: number, b: number): number {\n", "\n}\n", "declare var require: any;\n" + JS,
                   "  return a + b;", "  return a - b;", "  while (true) {}"),
    "java": ("import java.util.*;\nimport org.javatuples.*;\nclass Problem {\n    public static long add(long a, long b) {\n",
             "\n    }\n}\n",
             "    }\n    public static void main(String[] args) {\n    assert(add(1L, 2L) == (3L));\n    }\n\n}\n",
             "        return a + b;", "        return a - b;", "        while (a == a) { b++; }\n        return b;"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    bad = 0
    for lang, (pre, suf, test, right, wrong, loop) in CASES.items():
        ex = ExecutionReward(RewardConfig(mode="exec"), test_timeout_s=10)
        rec = FimRecord(id=f"env-{lang}", language=lang, prefix=pre, suffix=suf, tests=[test])
        t = time.time()
        got = [ex._run_candidate_tests(rec, c) for c in (right, wrong, loop)]
        ex.cleanup()
        ok = got == [True, False, False]
        bad += not ok
        print(f"[check] {lang}: {'OK' if ok else 'FAILED (right/wrong/loop = %s)' % got} ({time.time() - t:.0f}s)", flush=True)
        path = Path(args.data_dir) / f"dpo-v2-{lang}.jsonl"
        rows = [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []
        if not rows or any("humaneval" in r["id"].lower() for r in rows):
            print(f"[check] {path}: FAILED (missing, empty or contains HumanEval)"); bad += 1
        else:
            print(f"[check] {path}: {len(rows)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
