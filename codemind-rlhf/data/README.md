# CodeMind RLHF data files

Per-language FIM records in `FimRecord` JSONL schema.

| File | Records | Source | Oracle | Notes |
|---|---|---|---|---|
| `fim-python.jsonl` | 542 | `evalplus/humanevalplus` + `mbppplus` | **execution** (unit tests) | Real, Apache-2.0, proven end-to-end |
| `fim-public.jsonl` | 542 | combined EvalPlus | execution | Same as `fim-python.jsonl` |
| `fim-java-sample.jsonl` | 8 | built-in sample pool | static-parse only | Placeholder — add JUnit records |
| `fim-javascript-sample.jsonl` | 8 | built-in sample pool | static-parse only | Placeholder — add Mocha/vitest records |
| `fim-typescript-sample.jsonl` | 8 | built-in sample pool | static-parse only | Placeholder — add ts-node records |
| `synthetic.jsonl` | 8 | hand-written | mixed | Pipeline smoke-test fixture |
| `dpo_pairs.jsonl` | 120 | generated | — | DPO preference pairs (Python) |

## Record schema

```json
{"id":"...","language":"python","prompt":"<|prem|>...","prefix":"...","suffix":"...",
 "tests":["...test code or command..."],"completion":"...reference fill..."}
```

- `tests` is a list of **test code** (EvalPlus-style, exec'd in the
  merged source's namespace) or **test commands** (shell strings, run
  verbatim in a sandboxed tmpdir).
- Empty `tests` → static-parse-only signal → no DPO pair (all candidates
  score 0.5).

## Regenerating the public Python data

```bash
python -m codemind_rlhf.download_fim \
  --id evalplus/humanevalplus --id evalplus/mbppplus \
  --out data/fim-public.jsonl --per-language
```
