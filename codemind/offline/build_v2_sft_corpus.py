"""Combine The Stack v2 and CommitPackFT into one shuffled FIM corpus for CodeMind V2 SFT.

Reads (from the codemind folder):
    data/v2/stack-v2/part-*.jsonl              repositories (download_stack_v2.py)
    data/v2/commitpackft/data/<lang>/data.jsonl real commits (download_v2_datasets.py)

Writes data/v2/sft-mix/train/part-*.jsonl, data/v2/sft-mix/validation/part-*.jsonl and
data/v2/sft-mix/manifest.json, in the format sft_deepspeed.py / sft_tpu.py read:
    {"prefix", "middle", "suffix", "language", "fim_mode", "source",
     "source_repo", "source_path", "repo_context": [{"path", "code"}, ...]}

How each source becomes training examples:
  * Stack v2 (default ~85%): one editor-style gap per file (prepare_fim_corpus.py's sampler:
    rest of a line 30%, 1-4 lines 30%, a block body 25%, a mid-line span 15%), with as much of
    the file as fits, plus other files of the same repository (same folder first) as
    repo_context, which the trainer puts in front in Qwen2.5-Coder's repo-level format.
  * CommitPackFT (default ~15%): the code a real commit added or changed becomes the middle,
    in the file as it was after the commit ("what a developer actually typed next").

Balancing: no language may exceed --max-language-share (default 35%) of either source, so
TypeScript (about half of the Stack v2 files) is cut back and Java keeps a fair share.
The 85/15 mix is set by --commit-share. Validation: about 2% of repositories, never in train.
Benchmarks (HumanEval, MBPP, Real-FIM-Eval) are not used.

Run from the codemind folder (any OS; uses all CPU cores):
    python offline/build_v2_sft_corpus.py
    python offline/build_v2_sft_corpus.py --max-fim-tokens 6000 --workers 8
Then train:
    deepspeed --num_gpus 1 offline/sft_deepspeed.py --engram --checkpoint checkpoints/codemind-all \\
        --max-length 12000 --data data/v2/sft-mix/train --eval-data data/v2/sft-mix/validation \\
        --output-dir checkpoints/codemind_sft_engram --steps 20000
"""

import argparse
import difflib
import json
import os
import random
import sys
import time
import types
from collections import Counter
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:                                   # candidate_windows does not need the tokenizer
    import tokenizers  # noqa: F401
except ImportError:
    stub = types.ModuleType("tokenizers")
    stub.Tokenizer = object
    sys.modules["tokenizers"] = stub
from prepare_fim_corpus import FIM_TOKENS, SECRET, candidate_windows  # noqa: E402

ROOT = HERE.parent / "data" / "v2"
LANGS = {"Python": "python", "Java": "java", "JavaScript": "javascript", "TypeScript": "typescript"}
COMMIT_LANGS = ("python", "java", "javascript", "typescript")
EXTENSIONS = {"python": (".py",), "java": (".java",), "javascript": (".js", ".mjs", ".cjs", ".jsx"),
              "typescript": (".ts", ".tsx")}
CHARS_PER_TOKEN = 3.0                  # conservative for code; the trainer trims any overflow
MAX_MIDDLE_LINES, MAX_MIDDLE_CHARS = 40, 2400
BUCKETS = 64
MARKERS = (*FIM_TOKENS, "<|repo_name|>", "<|file_sep|>", "<|endoftext|>")


def digest(text):
    return int(sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def split_of(repo, seed):
    return "validation" if digest(f"{seed}:split:{repo.lower()}") % 100 < 2 else "train"


def keep_path(path, language):
    low = (path or "").lower()
    return low.endswith(EXTENSIONS[language]) and not low.endswith((".min.js", ".d.ts", ".map"))


def clean(text):
    return isinstance(text, str) and text.strip() and not any(m in text for m in MARKERS)


# ------------------------------------------------------------------ stack v2 (repositories)

def repo_files(repo, files_per_repo, seed, max_file_chars):
    """Eligible files of one repository, at most files_per_repo, chosen deterministically."""
    files = []
    for item in repo.get("files") or []:
        language = LANGS.get(item.get("language"))
        content = item.get("content")
        if language and keep_path(item.get("path"), language) and clean(content) \
                and len(content) <= max_file_chars:
            files.append((item["path"], language, content))
    files.sort(key=lambda f: digest(f"{seed}:{repo['repo_name']}:{f[0]}"))
    return files[:files_per_repo]


def repo_context(path, files, budget_chars, per_file_chars=12000):
    """Other files of the repository: same folder first, then same language, then the rest."""
    folder = path.rsplit("/", 1)[0] if "/" in path else ""
    language = next(lang for p, lang, _ in files if p == path)
    others = [f for f in files if f[0] != path]
    others.sort(key=lambda f: (f[0].rsplit("/", 1)[0] != folder, f[1] != language, len(f[2])))
    context, used = [], 0
    for other_path, _, content in others:
        code = content[:per_file_chars]
        if used + len(code) > budget_chars:
            continue
        context.append({"path": other_path, "code": code})
        used += len(code)
    return context


def stack_samples(args):
    line, probability, seed, fim_chars, context_chars, files_per_repo, max_file_chars = args
    try:
        repo = json.loads(line)
    except ValueError:
        return []
    name = repo.get("repo_name")
    if not name:
        return []
    split = split_of(name, seed)
    files = repo_files(repo, files_per_repo, seed, max_file_chars)
    out = []
    for path, language, content in files:
        rng = random.Random(f"{seed}:take:{name}:{path}")
        if rng.random() >= probability.get(language, 0.0):
            continue
        for sample, _prompt in candidate_windows(content, f"{seed}:{name}:{path}"):
            if len(sample["prefix"]) + len(sample["middle"]) + len(sample["suffix"]) > fim_chars:
                continue
            row = {"prefix": sample["prefix"], "middle": sample["middle"], "suffix": sample["suffix"],
                   "language": language, "fim_mode": sample["fim_mode"], "source": "stack-v2",
                   "source_repo": name, "source_path": path,
                   "repo_context": repo_context(path, files, context_chars)}
            out.append((split, language, json.dumps(row, ensure_ascii=False)))
            break
    return out


# ------------------------------------------------------------------ commitpackft (edits)

def commit_sample(line, seed, fim_chars):
    try:
        row = json.loads(line)
    except ValueError:
        return None
    language = (row.get("lang") or "").lower()
    old, new, path = row.get("old_contents") or "", row.get("new_contents"), row.get("new_file") or ""
    if language not in COMMIT_LANGS or not clean(new) or (old and not clean(old)) \
            or not keep_path(path, language) or SECRET.search(new):
        return None
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    hunks = [(j1, j2) for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
             if tag in ("insert", "replace") and 1 <= j2 - j1 <= MAX_MIDDLE_LINES]
    rng = random.Random(f"{seed}:commit:{row.get('commit')}:{path}")
    rng.shuffle(hunks)
    for j1, j2 in hunks:
        middle = "".join(b[j1:j2])
        if len(middle) > MAX_MIDDLE_CHARS or sum(c.isalnum() for c in middle) < 3:
            continue
        before, after = b[:j1], b[j2:]
        room = fim_chars - len(middle)
        keep_before = []                          # closest lines first, about 2/3 of the room before
        while before and sum(map(len, keep_before)) + len(before[-1]) <= room * 2 // 3:
            keep_before.insert(0, before.pop())
        room -= sum(map(len, keep_before))
        keep_after = []
        while after and sum(map(len, keep_after)) + len(after[0]) <= room:
            keep_after.append(after.pop(0))
        prefix, suffix = "".join(keep_before), "".join(keep_after)
        if not prefix.strip() or not suffix.strip():
            continue
        repo = (row.get("repos") or "").split(",")[0] or "unknown/unknown"
        return ("validation" if split_of(repo, seed) == "validation" else "train", language,
                json.dumps({"prefix": prefix, "middle": middle, "suffix": suffix, "language": language,
                            "fim_mode": "commit_edit", "source": "commitpackft", "source_repo": repo,
                            "source_path": path, "repo_context": []}, ensure_ascii=False))
    return None


def commit_samples(args):
    line, probability, seed, fim_chars = args
    sample = commit_sample(line, seed, fim_chars)
    if sample is None:
        return []
    split, language, text = sample
    if random.Random(f"{seed}:ctake:{digest(text)}").random() >= probability.get(language, 0.0):
        return []
    return [sample]


# ------------------------------------------------------------------ balancing

def capped_quotas(available, cap_share):
    """Largest per-language counts with no language above cap_share of the total."""
    available = {k: v for k, v in available.items() if v}
    if not available:
        return {}
    cap_share = max(cap_share, 1.0 / len(available))   # e.g. only 2 languages present
    low, high = 0.0, float(sum(available.values()))
    for _ in range(60):
        total = (low + high) / 2
        got = sum(min(n, cap_share * total) for n in available.values())
        low, high = (total, high) if got >= total else (low, total)
    return {lang: min(n, cap_share * low) for lang, n in available.items()}


def count_stack(lines, files_per_repo, seed, max_file_chars):
    """(eligible files per language, repositories read)."""
    counts, repos = Counter(), 0
    for line in lines:
        repos += 1
        try:
            repo = json.loads(line)
        except ValueError:
            continue
        for _p, language, _c in repo_files(repo, files_per_repo, seed, max_file_chars):
            counts[language] += 1
    return counts, repos


def count_commits(paths):
    counts = Counter()
    for language, path in paths:
        with path.open("rb") as handle:
            counts[language] = sum(1 for line in handle if line.strip())
    return counts


# ------------------------------------------------------------------ output

class Buckets:
    """Random buckets on disk, then each bucket shuffled in memory: a full shuffle without
    holding the corpus in RAM."""

    def __init__(self, folder, seed):
        self.folder, self.rng = folder, random.Random(f"{seed}:buckets")
        folder.mkdir(parents=True, exist_ok=True)
        self.handles = [(folder / f"bucket-{i:03d}.tmp").open("w", encoding="utf-8") for i in range(BUCKETS)]

    def add(self, text):
        self.handles[self.rng.randrange(BUCKETS)].write(text + "\n")

    def finish(self, target, rows_per_part):
        for handle in self.handles:
            handle.close()
        target.mkdir(parents=True, exist_ok=True)
        for old in target.glob("part-*.jsonl"):
            old.unlink()
        part, written, out = 1, 0, None
        for i in range(BUCKETS):
            path = self.folder / f"bucket-{i:03d}.tmp"
            lines = path.read_text(encoding="utf-8").splitlines()
            self.rng.shuffle(lines)
            for text in lines:
                if out is None or written >= rows_per_part:
                    if out:
                        out.close()
                    out = (target / f"part-{part:05d}.jsonl").open("w", encoding="utf-8")
                    part, written = part + 1, 0
                out.write(text + "\n")
                written += 1
            path.unlink()
        if out:
            out.close()
        try:
            self.folder.rmdir()
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stack", type=Path, default=ROOT / "stack-v2")
    parser.add_argument("--commits", type=Path, default=ROOT / "commitpackft" / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "sft-mix")
    parser.add_argument("--commit-share", type=float, default=0.15, help="Share of CommitPackFT examples (0-1).")
    parser.add_argument("--max-language-share", type=float, default=0.35,
                        help="Most any one language may make up of each source.")
    parser.add_argument("--files-per-repo", type=int, default=16, help="Most files used from one repository.")
    parser.add_argument("--max-fim-tokens", type=int, default=7000,
                        help="Approximate tokens for prefix+middle+suffix; the rest of the 12K window is "
                             "left for repo_context.")
    parser.add_argument("--context-tokens", type=int, default=4000, help="Approximate repo_context tokens.")
    parser.add_argument("--max-file-kb", type=int, default=200, help="Skip larger (generated-looking) files.")
    parser.add_argument("--rows-per-part", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--tmp-dir", type=Path, help="Folder for temporary shuffle buckets (default: inside --out).")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit-repos", type=int, help="Testing: read only this many repositories.")
    args = parser.parse_args()

    start = time.time()
    stack_paths = sorted(args.stack.glob("part-*.jsonl"))
    commit_paths = [(lang, args.commits / lang / "data.jsonl") for lang in COMMIT_LANGS
                    if (args.commits / lang / "data.jsonl").is_file()]
    if not stack_paths:
        raise SystemExit(f"No Stack v2 files in {args.stack} (run data/download_stack_v2.py).")
    if not commit_paths:
        print(f"[mix] no CommitPackFT files in {args.commits}; building from Stack v2 only.", flush=True)
    fim_chars = int(args.max_fim_tokens * CHARS_PER_TOKEN)
    context_chars = int(args.context_tokens * CHARS_PER_TOKEN)
    max_file_chars = args.max_file_kb * 1024

    def stack_lines():
        read = 0
        for path in stack_paths:
            with path.open("rb") as handle:
                for line in handle:
                    if args.limit_repos and read >= args.limit_repos:
                        return
                    read += 1
                    yield line

    print("[mix] counting Stack v2 files and CommitPackFT commits...", flush=True)
    stack_available, total_repos = count_stack(stack_lines(), args.files_per_repo, args.seed, max_file_chars)
    commit_available = count_commits(commit_paths)
    stack_quota = capped_quotas(stack_available, args.max_language_share)
    commit_quota = capped_quotas(commit_available, args.max_language_share)
    stack_total = sum(stack_quota.values())
    wanted_commits = stack_total * args.commit_share / max(1e-9, 1 - args.commit_share)
    commit_total = sum(commit_quota.values())
    if commit_total > wanted_commits > 0:              # too many commits: scale them down
        commit_quota = {k: v * wanted_commits / commit_total for k, v in commit_quota.items()}
    elif commit_total and commit_total < wanted_commits:  # too few commits: scale Stack down
        scale = commit_total * (1 - args.commit_share) / args.commit_share / stack_total
        stack_quota = {k: v * scale for k, v in stack_quota.items()}
    # Not every file or commit yields an example (too short, no usable gap or hunk): measure the
    # yield on a pilot sample and raise the sampling probability to hit the targets.
    stack_yield = pilot_stack_yield(stack_lines, args.seed, fim_chars, args.files_per_repo, max_file_chars,
                                    total_repos)
    commit_yield = pilot_commit_yield(commit_paths, commit_available, args.seed, fim_chars)
    stack_p = {k: min(1.0, stack_quota[k] / (stack_available[k] * stack_yield.get(k, 1.0)))
               for k in stack_available if stack_available[k]}
    commit_p = {k: min(1.0, commit_quota[k] / (commit_available[k] * commit_yield.get(k, 1.0)))
                for k in commit_available if commit_available[k]}
    print(f"[mix] pilot yield: Stack v2 {_round(stack_yield)}, CommitPackFT {_round(commit_yield)}", flush=True)
    print(f"[mix] Stack v2 files available {dict(stack_available)} -> target {_ints(stack_quota)}", flush=True)
    print(f"[mix] CommitPackFT commits available {dict(commit_available)} -> target {_ints(commit_quota)}",
          flush=True)

    tmp = args.tmp_dir or args.out
    train = Buckets(tmp / "_tmp_train", args.seed)
    valid = Buckets(tmp / "_tmp_validation", args.seed + 1)
    stats = Counter()
    with Pool(args.workers) as pool:
        jobs = ((line, stack_p, args.seed, fim_chars, context_chars, args.files_per_repo, max_file_chars)
                for line in stack_lines())
        for n, results in enumerate(pool.imap_unordered(stack_samples, jobs, chunksize=8), 1):
            for split, language, text in results:
                (valid if split == "validation" else train).add(text)
                stats[(split, "stack-v2", language)] += 1
            if n % 5000 == 0:
                print(f"[mix] {n:,} repositories, {sum(stats.values()):,} examples, "
                      f"{time.time() - start:.0f}s", flush=True)
        for language, path in commit_paths:
            with path.open("rb") as handle:
                jobs = ((line, commit_p, args.seed, fim_chars) for line in handle if line.strip())
                for results in pool.imap_unordered(commit_samples, jobs, chunksize=64):
                    for split, lang, text in results:
                        (valid if split == "validation" else train).add(text)
                        stats[(split, "commitpackft", lang)] += 1
            print(f"[mix] CommitPackFT {language} done, {sum(stats.values()):,} examples", flush=True)

    print("[mix] shuffling and writing parts...", flush=True)
    train.finish(args.out / "train", args.rows_per_part)
    valid.finish(args.out / "validation", args.rows_per_part)
    summary = {}
    for (split, source, language), count in sorted(stats.items()):
        summary.setdefault(split, {}).setdefault(source, {})[language] = count
    totals = {split: sum(c for (s, _, _), c in stats.items() if s == split) for split in ("train", "validation")}
    commits = sum(c for (s, src, _), c in stats.items() if s == "train" and src == "commitpackft")
    manifest = {"examples": totals, "by_split_source_language": summary,
                "commit_share_train": round(commits / max(1, totals["train"]), 4),
                "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "format": "prefix/middle/suffix + repo_context (sft_tpu.encode / repo_header)"}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"train": totals["train"], "validation": totals["validation"],
                      "commit_share": manifest["commit_share_train"], "by_language": {
                          lang: sum(c for (s, _, l), c in stats.items() if s == "train" and l == lang)
                          for lang in COMMIT_LANGS}}, indent=2))
    print(f"[mix] done in {time.time() - start:.0f}s: {args.out}", flush=True)


def pilot_stack_yield(stack_lines, seed, fim_chars, files_per_repo, max_file_chars, total_repos, repos=400):
    """Yield measured on ~400 repositories spread over the whole download (the start is not typical)."""
    files, made = Counter(), Counter()
    stride = max(1, total_repos // repos)
    for n, line in enumerate(stack_lines()):
        if n % stride:
            continue
        try:
            repo = json.loads(line)
        except ValueError:
            continue
        for _p, lang, _c in repo_files(repo, files_per_repo, seed, max_file_chars):
            files[lang] += 1
        everything = {lang: 1.0 for lang in LANGS.values()}
        for _split, lang, _text in stack_samples((line, everything, seed, fim_chars, 0, files_per_repo,
                                                  max_file_chars)):
            made[lang] += 1
    return {lang: max(0.05, made[lang] / files[lang]) for lang in files if files[lang]}


def pilot_commit_yield(commit_paths, available, seed, fim_chars, lines=1000):
    """Yield measured on ~1000 commits spread over each file (the files are not shuffled)."""
    out = {}
    for language, path in commit_paths:
        tried = made = 0
        stride = max(1, available.get(language, 0) // lines)
        with path.open("rb") as handle:
            for n, line in enumerate(line for line in handle if line.strip()):
                if n % stride:
                    continue
                tried += 1
                made += commit_sample(line, seed, fim_chars) is not None
        if tried:
            out[language] = max(0.05, made / tried)
    return out


def _round(values):
    return {k: round(v, 2) for k, v in values.items()}


def _ints(quota):
    return {k: int(v) for k, v in quota.items()}


if __name__ == "__main__":
    main()
