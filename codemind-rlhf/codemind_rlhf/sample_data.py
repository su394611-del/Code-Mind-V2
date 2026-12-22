"""Per-language sample FIM datasets with a static-parse execution oracle.

Use this to bootstrap Java / JavaScript / TypeScript FIM records when a
public test-carrying corpus isn't available (as of 2026-12-01, the only
clean four-language test-carrying source on the Hub is Python via
EvalPlus / BigCodeBench). The records here carry a *static parse* oracle
(the merged source must be syntactically valid), which is enough to
drive the DPO loop's reward path — a syntactically broken fill is
never a winner.

For a stronger execution oracle in these three languages, drop real
test-bench records (JUnit for Java, Mocha/vitest for JS, ts-node for
TS) into `data/fim-<lang>.jsonl` in the same schema; the pipeline
detects the language and routes to the right runner.
"""

from __future__ import annotations

import random
from typing import List

from .data import FimRecord

# Per-language (prefix, suffix, completion, tests) tuples. The `tests`
# field is empty for static-only samples; add real test commands here to
# upgrade to an execution oracle.

_PY = [
    ("def clamp(n, lo, hi):\n", "\nassert clamp(5, 0, 10) == 5\nassert clamp(-1, 0, 10) == 0\n",
     "    if n < lo:\n        return lo\n    if n > hi:\n        return hi\n    return n\n"),
    ("def is_prime(n):\n", "\nassert is_prime(2) == True\nassert is_prime(15) == False\n",
     "    if n < 2:\n        return False\n    for i in range(2, int(n**0.5)+1):\n        if n % i == 0:\n            return False\n    return True\n"),
]

_JS = [
    ("function chunk(arr, size) {\n", "}\nconsole.assert(JSON.stringify(chunk([1,2,3,4],2)) === '[[1,2],[3,4]]');\n",
     "  const out = [];\n  for (let i = 0; i < arr.length; i += size) out.push(arr.slice(i, i + size));\n  return out;\n"),
    ("function groupBy(arr, keyFn) {\n", "}\n",
     "  return arr.reduce((acc, x) => {\n    const k = keyFn(x);\n    (acc[k] = acc[k] || []).push(x);\n    return acc;\n  }, {});\n"),
]

_TS = [
    ("function sum(nums: number[]): number {\n", "}\n",
     "  return nums.reduce((a, b) => a + b, 0);\n"),
    ("interface Point { x: number; y: number; }\nfunction dist(a: Point, b: Point): number {\n", "}\n",
     "  return Math.hypot(b.x - a.x, b.y - a.y);\n"),
]

_JAVA = [
    ("public class Util {\n  public static int add(int a, int b) {\n", "\n  }\n}\n",
     "    return a + b;\n"),
    ("public class Util {\n  public static boolean isEven(int n) {\n", "\n  }\n}\n",
     "    return n % 2 == 0;\n"),
]


_SOURCES = {
    "python": _PY, "javascript": _JS, "typescript": _TS, "java": _JAVA,
}


def build_per_language_sample(n_per_lang: int = 4, seed: int = 2026) -> dict[str, List[FimRecord]]:
    """Return {language: [FimRecord, ...]} with `n_per_lang` records each.

    The records repeat the small per-language pool, so the count can be
    scaled up without changing the pool. Tests are static-only by default;
    add real test commands to the pool to upgrade to an execution oracle.
    """
    rng = random.Random(seed)
    out: dict[str, List[FimRecord]] = {}
    for lang, pool in _SOURCES.items():
        recs: List[FimRecord] = []
        for i in range(n_per_lang):
            pfx, sfx, comp, *_ = pool[i % len(pool)]
            recs.append(FimRecord(
                id=f"sample-{lang}-{i:04d}",
                language=lang,
                prefix=pfx,
                suffix=sfx,
                tests=[],  # static-parse oracle; upgrade with real tests
                completion=comp,
            ))
        rng.shuffle(recs)
        out[lang] = recs
    return out


if __name__ == "__main__":
    import json
    from pathlib import Path
    data = build_per_language_sample(n_per_lang=8)
    base = Path(__file__).parent.parent / "data"
    for lang, recs in data.items():
        p = base / f"fim-{lang}-sample.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r.to_dict()) + "\n")
        print(f"[sample] {lang}: {len(recs)} records -> {p}")
