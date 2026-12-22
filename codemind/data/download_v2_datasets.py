"""Download the CodeMind V2 datasets from Hugging Face (run on the training machine).

    pip install -U huggingface_hub
    hf auth login                      # a "Read" token from huggingface.co -> Settings -> Access Tokens
    python data/download_v2_datasets.py                 # CommitPackFT + Real-FIM-Eval + KodCode-V1
    python data/download_v2_datasets.py --no-kodcode    # without KodCode-V1 (2.6 GB)

Run from the codemind folder; files go to data/v2/:

    commitpackft/       real commits (old code, message, new code) in Python, Java, JavaScript,
                        TypeScript: about 135K samples, ~330 MB. Licence: permissive (per sample).
                        Use: SFT edit examples (the code a commit adds becomes the middle).
    real_fim_eval/      31.8K FIM tasks from real GitHub commits (add + edit), 12 languages, 61 MB.
                        EVALUATION ONLY: never train on it.
    kodcode-v1/         487K Python problems with solutions and unit tests, 2.6 GB.
                        Use: DPO pairs instead of HumanEval/MBPP-derived ones.
                        Licence CC-BY-NC-4.0: non-commercial use only (CodeMind V2 is non-commercial).

Not downloaded here:
    The Stack v1 dedup  prepare_fim_corpus.py streams the 4 languages itself (gated: click
                        "Access repository" on huggingface.co/datasets/bigcode/the-stack-dedup once).
    The Stack v2        separate script, data/download_stack_v2.py (file contents come from
                        Software Heritage's S3 bucket with your AWS keys).
"""

import argparse
import sys
from pathlib import Path

LANGUAGES = ("python", "java", "javascript", "typescript")
ROOT = Path(__file__).resolve().parent / "v2"


def download(repo, target, patterns=None):
    from huggingface_hub import snapshot_download

    print(f"[download] {repo} -> {target}", flush=True)
    path = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(target),
                             allow_patterns=patterns, max_workers=8)
    files = [p for p in Path(path).rglob("*") if p.is_file() and ".cache" not in p.parts]
    size = sum(p.stat().st_size for p in files)
    print(f"[download] {repo}: {len(files)} files, {size / 1e6:,.0f} MB", flush=True)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-kodcode", action="store_true", help="Skip KodCode-V1 (2.6 GB, CC-BY-NC-4.0).")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()

    files = download("bigcode/commitpackft", args.out / "commitpackft",
                     [f"data/{lang}/*" for lang in LANGUAGES] + ["README.md"])
    found = {lang for lang in LANGUAGES for f in files if f"/data/{lang}/" in f.as_posix()}
    if found != set(LANGUAGES):
        missing = sorted(set(LANGUAGES) - found)
        print(f"[download] CommitPackFT folders not found for {missing}. Check "
              "huggingface.co/datasets/bigcode/commitpackft/tree/main/data and adjust the patterns.")
        sys.exit(1)

    download("gonglinyuan/real_fim_eval", args.out / "real_fim_eval")
    (args.out / "real_fim_eval" / "EVAL_ONLY.txt").write_text(
        "Real-FIM-Eval is a benchmark. Do not train on these files.\n", encoding="utf-8")

    if not args.no_kodcode:
        download("KodCode/KodCode-V1", args.out / "kodcode-v1")
        (args.out / "kodcode-v1" / "LICENSE_NOTE.txt").write_text(
            "KodCode-V1 is CC-BY-NC-4.0 (non-commercial). Models trained on it are for non-commercial use.\n",
            encoding="utf-8")
    print(f"[download] done: {args.out}")


if __name__ == "__main__":
    main()
