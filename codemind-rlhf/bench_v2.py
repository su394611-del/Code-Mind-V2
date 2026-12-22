"""CodeMind V2 benchmark suite (run by run_bench_v2.sh on the MI300X droplet).

Every model gets the same prompts, greedy decoding and full attention.

  real-fim   Real-FIM-Eval "add" (GitHub commits of Jan-Feb 2025; gonglinyuan/real_fim_eval).
             Not used in training; repositories that are in CodeMind V2's training data are dropped.
             Exact match, edit similarity, character-level perplexity (the benchmark's own metric).
  stack-dev  Held-out repositories of the V2 corpus (never trained on). Used to CHOOSE the release
             model, so it is a development set, not a test result.
  kodcode    Python problems from KodCode that were not used in DPO, checked by running their tests.
  humaneval  HumanEval / MultiPL-E as fill-in-the-middle, checked by running the tests.
             CONTAMINATED for CodeMind (V1's DPO used these problems): reference only.

    python3 bench_v2.py run    --model NAME --path DIR [--quant int8]
    python3 bench_v2.py pick   --models a b c      (best on stack-dev)
    python3 bench_v2.py report --main NAME
"""
from __future__ import annotations

import argparse, difflib, gzip, hashlib, json, math, os, random, re, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from codemind_rlhf.config import RewardConfig                       # noqa: E402
from codemind_rlhf.data import FIM_STOP_TOKENS, FimRecord, MID, PROM, SUF   # noqa: E402
from codemind_rlhf.reward import ExecutionReward                    # noqa: E402

LANGS = ("python", "java", "javascript", "typescript")
MATCH, EXEC = ("real-fim", "stack-dev"), ("kodcode", "humaneval")
MAX_PROMPT, MAX_MIDDLE = 4096, 128
ALIAS = {"py": "python", "js": "javascript", "ts": "typescript", "python3": "python"}


def log(*a):
    print("[bench]", time.strftime("%H:%M:%S", time.gmtime()), "UTC", *a, flush=True)


# ---------------------------------------------------------------------------- data

def rank(*key):
    return hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()


def training_repos(codemind: Path):
    cache = codemind / "data/v2/sft-mix/train_repos.txt"
    if not cache.exists():
        repos, pattern = set(), re.compile(r'"source_repo": "([^"]+)"')
        for part in sorted((codemind / "data/v2/sft-mix/train").glob("part-*.jsonl")):
            with part.open(encoding="utf-8") as fh:
                for line in fh:
                    m = pattern.search(line)
                    if m:
                        repos.add(m[1].lower())
        cache.write_text("\n".join(sorted(repos)), encoding="utf-8")
    return set(cache.read_text(encoding="utf-8").split("\n"))


def build_tasks(args, tok):
    """The fixed task list, written once so that all models see identical items."""
    path = args.out / "tasks.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    tasks, info = {}, {}

    def usable(middle):
        return middle.strip() and len(middle) <= 1500 and \
            len(tok(middle, add_special_tokens=False)["input_ids"]) <= MAX_MIDDLE

    def take(pool, per_lang, name):
        out = []
        for lang in LANGS:
            rows, kept = sorted(pool[lang], key=lambda r: rank(name, r["id"])), []
            for r in rows:
                if len(kept) >= per_lang:
                    break
                if usable(r["middle"]):
                    kept.append(r)
            out += kept
        return out

    source = args.realfim
    if source is None:
        from huggingface_hub import hf_hub_download
        source = hf_hub_download("gonglinyuan/real_fim_eval", "add/test.jsonl.gz", repo_type="dataset")
    trained, pool, dropped, total = training_repos(args.codemind), defaultdict(list), 0, 0
    opener = gzip.open if str(source).endswith(".gz") else open
    with opener(source, "rt", encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            r = json.loads(line)
            lang = ALIAS.get(str(r["lang"]).lower(), str(r["lang"]).lower())
            if lang not in LANGS:
                continue
            total += 1
            if str(r["repo"]).lower() in trained:
                dropped += 1
                continue
            pool[lang].append({"id": f"rfe-{n}", "language": lang, "prefix": r["prompt"], "suffix": r["suffix"],
                               "middle": r["canonical_solution"]})
    tasks["real-fim"] = take(pool, args.realfim_n, "rfe")
    info["real-fim"] = {"available": total, "dropped_training_repos": dropped}

    pool, skipped = defaultdict(list), 0
    for part in sorted((args.codemind / "data/v2/sft-mix/validation").glob("part-*.jsonl")):
        with part.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh):
                try:                       # a few rows were split at unusual line separators; SFT skips them too
                    r = json.loads(line)
                    r["prefix"], r["middle"], r["suffix"], r["language"]
                except (ValueError, KeyError, TypeError):
                    skipped += 1
                    continue
                pool[r["language"]].append({"id": f"dev-{part.stem}-{n}", "language": r["language"],
                                            "prefix": r["prefix"], "suffix": r["suffix"], "middle": r["middle"]})
    tasks["stack-dev"] = take(pool, args.stack_n, "dev")
    info["stack-dev"] = {"skipped_broken_lines": skipped}

    read = lambda p: [json.loads(l) for l in (HERE / "data" / p).open(encoding="utf-8") if l.strip()]  # noqa: E731
    tasks["kodcode"] = read("bench-kodcode.jsonl")[: args.exec_n]
    he = read("fim-python-he.jsonl")
    for lang in LANGS[1:]:
        he += [r for r in read(f"fim-{lang}.jsonl") if r["id"].startswith("mple-humaneval")]
    if args.exec_n < 100:                                           # quick test of the suite
        he = [r for lang in LANGS for r in [x for x in he if x["language"] == lang][: args.exec_n]]
    tasks["humaneval"] = [{k: r.get(k) for k in ("id", "language", "prefix", "suffix", "tests", "completion")} for r in he]
    data = {"tasks": tasks, "info": info}
    path.write_text(json.dumps(data), encoding="utf-8")
    log("tasks:", {k: len(v) for k, v in tasks.items()}, info)
    return data


# --------------------------------------------------------------------------- model

def load(path: Path, quant: str, device: str):
    import torch
    from codemind_rlhf.codemind_model import _full_attention_config, is_codemind_export, load_model, offline_dir, resolve
    from transformers import AutoModelForCausalLM, AutoTokenizer
    gpu = device == "cuda"
    dtype = (torch.float16 if quant == "int8" else torch.bfloat16) if gpu else torch.float32
    base, _, _ = resolve(path)
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if is_codemind_export(path):
        model = load_model(path, dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, config=_full_attention_config(Path(path)), dtype=dtype)
    if quant == "int8":
        offline_dir()
        from codemind_int8 import quantize_linears
        log("INT8 projections:", quantize_linears(model, dtype, device))
    model.to(device).eval().requires_grad_(False)
    model.config.use_cache = model.generation_config.use_cache = True      # SFT exports say false
    return model, tok


def encode(tok, row):
    """Prompt ids, keeping the code nearest the gap: up to 2/3 of the room before it, the rest after."""
    pre = tok(row["prefix"], add_special_tokens=False)["input_ids"]
    suf = tok(row["suffix"], add_special_tokens=False)["input_ids"]
    room = MAX_PROMPT - 3
    if len(pre) + len(suf) > room:
        s = min(len(suf), max(room // 3, room - len(pre)))
        suf, pre = suf[:s], pre[-(room - s):]
    v = tok.convert_tokens_to_ids
    return [v(PROM)] + pre + [v(SUF)] + suf + [v(MID)]


def generate(model, tok, prompts, max_new, batch, device, name):
    import torch
    vocab = tok.get_vocab()
    stop = [vocab[t] for t in FIM_STOP_TOKENS if t in vocab]
    order, out, t0 = sorted(range(len(prompts)), key=lambda i: -len(prompts[i])), [None] * len(prompts), time.time()
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for k, i in enumerate(idx):                                  # left padding
            ids[k, width - len(prompts[i]):] = torch.tensor(prompts[i])
            mask[k, width - len(prompts[i]):] = 1
        with torch.no_grad():
            seq = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), do_sample=False, num_beams=1,
                                 max_new_tokens=max_new, eos_token_id=stop, pad_token_id=tok.pad_token_id,
                                 use_cache=True)[:, width:].tolist()
        for i, row in zip(idx, seq):
            cut = next((j for j, t in enumerate(row) if t in set(stop)), len(row))
            out[i] = tok.decode(row[:cut], skip_special_tokens=True)
        if (b // batch) % 4 == 0:
            log(f"  {name}: {min(b + batch, len(order))}/{len(order)} ({time.time() - t0:.0f}s)")
    return out


def middle_logprob(model, tok, prompts, middles, batch, device):
    """Sum of log P(middle | prompt) per item (right padding, no cache)."""
    import torch
    mids = [tok(m, add_special_tokens=False)["input_ids"] for m in middles]
    order, out = sorted(range(len(prompts)), key=lambda i: -len(prompts[i])), [0.0] * len(prompts)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        seqs = [prompts[i] + mids[i] for i in idx]
        width = max(map(len, seqs))
        ids = torch.full((len(idx), width), tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for k, s in enumerate(seqs):
            ids[k, :len(s)], mask[k, :len(s)] = torch.tensor(s), 1
        with torch.no_grad():
            hidden = model.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
            for k, i in enumerate(idx):
                n, m = len(prompts[i]), len(mids[i])
                logp = model.lm_head(hidden[k, n - 1:n + m - 1]).float().log_softmax(-1)
                out[i] = logp.gather(1, torch.tensor(mids[i], device=logp.device)[:, None]).sum().item()
    return out


# -------------------------------------------------------------------------- scoring

def cut_python(text):
    """With nothing after the gap, the function ends at the first line back at column 0."""
    kept = []
    for line in text.split("\n"):
        if kept and line.strip() and not line[0].isspace() and line[0] not in ")]}":
            break
        kept.append(line)
    return "\n".join(kept)


def similarity(a, b):
    return 1.0 if a == b else difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def run(args):
    import torch
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit("[bench] no GPU visible")
    todo = [t for t in (*MATCH, *EXEC) if not (args.out / f"{args.model}.{t}.jsonl").exists()]
    if not todo:
        return log(args.model, "already done")
    t0 = time.time()
    model, tok = load(args.path, args.quant, device)
    tasks = build_tasks(args, tok)["tasks"]
    log(f"{args.model}: loaded on {device} in {time.time() - t0:.0f}s")
    for task in todo:
        rows = tasks[task]
        prompts = [encode(tok, r) for r in rows]
        if task in MATCH:
            logp = middle_logprob(model, tok, prompts, [r["middle"] for r in rows], args.batch // 4 or 1, device)
            texts = generate(model, tok, prompts, MAX_MIDDLE + 32, args.batch, device, f"{args.model} {task}")
            res = [{"id": r["id"], "language": r["language"], "text": t, "exact": t.strip() == r["middle"].strip(),
                    "similarity": round(similarity(t.strip(), r["middle"].strip()), 4), "logp": lp,
                    "chars": len(r["middle"])} for r, t, lp in zip(rows, texts, logp)]
        else:
            texts = generate(model, tok, prompts, args.max_new, args.batch, device, f"{args.model} {task}")
            texts = [cut_python(t) if r["language"] == "python" and not r["suffix"].strip() else t
                     for r, t in zip(rows, texts)]
            ex = ExecutionReward(RewardConfig(mode="exec"), test_timeout_s=20)
            recs = [FimRecord(r["id"], r["language"], r["prefix"], r["suffix"], r["tests"]) for r in rows]
            with ThreadPoolExecutor(args.workers) as pool:
                ok = list(pool.map(lambda x: ex._run_candidate_tests(*x), zip(recs, texts)))
            ex.cleanup()
            res = [{"id": r["id"], "language": r["language"], "text": t, "passed": bool(p)}
                   for r, t, p in zip(rows, texts, ok)]
        tmp = args.out / f"{args.model}.{task}.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res), encoding="utf-8")
        tmp.rename(args.out / f"{args.model}.{task}.jsonl")
        key = "exact" if task in MATCH else "passed"
        log(f"{args.model} {task}: {100 * sum(r[key] for r in res) / len(res):.1f}% ({len(res)} items)")


def results(out, model, task):
    p = out / f"{model}.{task}.jsonl"
    return [json.loads(l) for l in p.open(encoding="utf-8")] if p.exists() else None


def pick(args):
    score = {}
    for m in args.models:
        rows = results(args.out, m, "stack-dev")
        if rows:
            score[m] = (sum(r["exact"] for r in rows) / len(rows), sum(r["similarity"] for r in rows) / len(rows))
    best = max(score, key=score.get)
    (args.out / "picked.txt").write_text(best)
    log("development-set scores (exact, similarity):", {m: tuple(round(x, 4) for x in s) for m, s in score.items()})
    log("release candidate:", best)


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    """Exact two-sided test on paired right/wrong outcomes. Returns (a only, b only, p)."""
    x, y = sum(i and not j for i, j in zip(a, b)), sum(j and not i for i, j in zip(a, b))
    n, k = x + y, min(x, y)
    return x, y, (1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))


TITLES = {"real-fim": "Real-FIM-Eval (add): exact match, real commits from Jan-Feb 2025",
          "kodcode": "KodCode held-out: Python problems solved (tests run)",
          "humaneval": "HumanEval / MultiPL-E as fill-in-the-middle (CONTAMINATED for CodeMind, reference only)",
          "stack-dev": "Held-out repositories (development set, used to choose the release model)"}


def report(args):
    models = [m for m in args.models if results(args.out, m, "real-fim")]
    info = json.loads((args.out / "tasks.json").read_text(encoding="utf-8"))["info"]
    data, md = {"main": args.main, "info": info, "tasks": {}}, ["# CodeMind V2 benchmark results", "",
        f"Release candidate: **{args.main}**. Greedy decoding, full attention, same prompts for every model. "
        "95% confidence intervals in brackets.", ""]
    for task in ("real-fim", "kodcode", "humaneval", "stack-dev"):
        key = "exact" if task in MATCH else "passed"
        got = {m: results(args.out, m, task) for m in models}
        got = {m: r for m, r in got.items() if r}
        if not got:
            continue
        langs = [l for l in LANGS if any(r["language"] == l for r in next(iter(got.values())))]
        head = ["Model", "All [95% CI]"] + ([l.capitalize() for l in langs] if len(langs) > 1 else [])
        head += ["Edit similarity", "Char perplexity"] if task in MATCH else []
        n = len(next(iter(got.values())))
        md += [f"## {TITLES[task]}", "", f"{n} items" + (f"; {info[task]['dropped_training_repos']} of "
               f"{info[task]['available']} four-language examples were removed first because their repository is in "
               "the V2 training data" if task == "real-fim" else "") + ".", "",
               "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        data["tasks"][task] = {}
        for m, rows in got.items():
            k = sum(r[key] for r in rows); lo, hi = wilson(k, len(rows))
            by = {l: [r for r in rows if r["language"] == l] for l in langs}
            entry = {"n": len(rows), "score": 100 * k / len(rows), "ci95": [lo, hi],
                     "by_language": {l: 100 * sum(r[key] for r in v) / len(v) for l, v in by.items() if v}}
            cells = [f"**{m}**" if m == args.main else m, f"{entry['score']:.1f}% [{lo:.1f}-{hi:.1f}]"]
            cells += [f"{entry['by_language'].get(l, 0):.1f}%" for l in langs] if len(langs) > 1 else []
            if task in MATCH:
                entry["similarity"] = 100 * sum(r["similarity"] for r in rows) / len(rows)
                entry["char_perplexity"] = math.exp(-sum(r["logp"] for r in rows) / sum(r["chars"] for r in rows))
                cells += [f"{entry['similarity']:.1f}%", f"{entry['char_perplexity']:.3f}"]
            data["tasks"][task][m] = entry
            md.append("| " + " | ".join(cells) + " |")
        if args.main in got:
            md += ["", f"{args.main} against each other model, same items (exact McNemar test):", ""]
            for m, rows in got.items():
                if m == args.main:
                    continue
                a, b, p = mcnemar([r[key] for r in got[args.main]], [r[key] for r in rows])
                verdict = "no clear difference" if p >= 0.05 else ("better" if a > b else "WORSE")
                data["tasks"][task][m]["vs_main"] = {"main_only": a, "other_only": b, "p": p}
                md.append(f"- vs {m}: {verdict} ({a} only {args.main} got right, {b} only {m}; p = {p:.3g})")
        md.append("")
    (args.out / "results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (args.out / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["run", "pick", "report"])
    ap.add_argument("--model"); ap.add_argument("--path", type=Path)
    ap.add_argument("--quant", choices=["none", "int8"], default="none")
    ap.add_argument("--models", nargs="+", default=[]); ap.add_argument("--main")
    ap.add_argument("--codemind", type=Path, default=HERE.parent / "codemind")
    ap.add_argument("--out", type=Path, default=HERE.parent / "codemind" / "bench_v2")
    ap.add_argument("--realfim", type=Path, help="local add/test.jsonl.gz (default: download)")
    ap.add_argument("--realfim-n", type=int, default=400, help="per language")
    ap.add_argument("--stack-n", type=int, default=250, help="per language")
    ap.add_argument("--exec-n", type=int, default=400)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()
    random.seed(2026)
    {"run": run, "pick": pick, "report": report}[args.phase](args)


if __name__ == "__main__":
    main()
