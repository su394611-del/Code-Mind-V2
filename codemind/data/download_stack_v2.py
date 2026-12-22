"""Download The Stack v2 (Python, Java, JavaScript, TypeScript), grouped by repository.

The Hugging Face dataset (bigcode/the-stack-v2-train-smol-ids, or -train-full-ids) holds only
file IDs and metadata. The file contents are read from Software Heritage's S3 bucket
(s3://softwareheritage/content/<blob_id>, gzip), as the dataset card shows, with your own AWS
credentials.

Terms (from the dataset card): bulk download requires an agreement with Software Heritage and
INRIA (datasets@softwareheritage.org); training must follow Software Heritage's principles for
LLM training; each file keeps its repository's licence. Arrange the agreement before a large run.

Setup on the training machine:

    pip install -U datasets huggingface_hub "smart_open[s3]" boto3
    hf auth login                     # then accept the terms on the dataset page once
    AWS keys: read automatically from Downloads/codemind-stack-v2_accessKeys.csv (the file the
    AWS console downloads), or set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, or pass --aws-csv.

Run from the codemind folder:

    python data/download_stack_v2.py --max-repos 2000          # quick check
    python data/download_stack_v2.py --max-repos 200000        # larger run (resumable)
    python data/download_stack_v2.py --full-ids --max-repos 0  # every repo (needs the agreement)

Output: data/v2/stack-v2/part-00001.jsonl, ... one repository per line:
    {"repo_name": ..., "license": ..., "files": [{"path", "language", "license_type", "content"}, ...]}
Only Python/Java/JavaScript/TypeScript files, permissive licences, no vendored or generated
files. Repository grouping lets the corpus builder add other files of the same project as
context (the 12K window). The run can be stopped and started again: finished repositories
are skipped.
"""

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LANGUAGES = {"Python", "Java", "JavaScript", "TypeScript"}
ROOT = Path(__file__).resolve().parent / "v2" / "stack-v2"
REPOS_PER_SHARD = 5000


def repo_files(row):
    """The row's files (repository-grouped rows carry a `files` list; file rows are their own)."""
    files = row.get("files")
    return files if isinstance(files, list) else [row]


def keep(item, licences):
    return (item.get("language") in LANGUAGES
            and not item.get("is_vendor") and not item.get("is_generated")
            and (not licences or item.get("license_type") in licences)
            and int(item.get("length_bytes") or 0) <= 1_000_000)


def load_aws_csv(path):
    """Read the keys from the .csv that the AWS console downloads (never printed)."""
    import csv

    with open(path, newline="", encoding="utf-8-sig") as handle:
        row = next(csv.DictReader(handle))
    key = row.get("Access key ID") or row.get("Access key id")
    secret = row.get("Secret access key")
    if not key or not secret:
        raise SystemExit(f"{path} has no 'Access key ID' / 'Secret access key' columns.")
    os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"] = key.strip(), secret.strip()


def make_fetch(aws_csv=None):
    import boto3

    if not (os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY")):
        if aws_csv and Path(aws_csv).is_file():
            load_aws_csv(aws_csv)
            print(f"[stack-v2] AWS keys read from {aws_csv}", flush=True)
        else:
            raise SystemExit("Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or pass --aws-csv "
                             "<the accessKeys .csv from the AWS console>.")
    client = boto3.Session(region_name="us-east-1").client("s3")

    def fetch(item):
        for attempt in range(4):
            try:
                body = client.get_object(Bucket="softwareheritage", Key=f"content/{item['blob_id']}")["Body"].read()
                return gzip.decompress(body).decode(item.get("src_encoding") or "utf-8", errors="replace")
            except Exception as error:  # noqa: BLE001 - retried, then the file is skipped
                if attempt == 3:
                    print(f"[stack-v2] skipped {item.get('blob_id')}: {type(error).__name__}: {error}",
                          file=sys.stderr, flush=True)
                    return None
                time.sleep(2 ** attempt)

    return fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full-ids", action="store_true",
                        help="Use bigcode/the-stack-v2-train-full-ids (all filtered repos) instead of -train-smol-ids.")
    parser.add_argument("--max-repos", type=int, default=2000,
                        help="Repositories to keep (with at least one file in the 4 languages); 0 = all.")
    parser.add_argument("--licences", default="permissive",
                        help="Comma-separated license_type values to keep ('' keeps all).")
    parser.add_argument("--workers", type=int, default=32, help="Parallel S3 reads.")
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--aws-csv", type=Path,
                        default=Path.home() / "Downloads" / "codemind-stack-v2_accessKeys.csv",
                        help="AWS console key file, used when the AWS_* variables are not set "
                             "(default: Downloads/codemind-stack-v2_accessKeys.csv).")
    args = parser.parse_args()

    from datasets import load_dataset

    repo = "bigcode/the-stack-v2-train-full-ids" if args.full_ids else "bigcode/the-stack-v2-train-smol-ids"
    licences = {x for x in args.licences.split(",") if x}
    args.out.mkdir(parents=True, exist_ok=True)
    done_file = args.out / "done_repos.txt"
    done = set(done_file.read_text(encoding="utf-8").split("\n")) if done_file.is_file() else set()
    done.discard("")
    shard = len(list(args.out.glob("part-*.jsonl"))) or 1
    print(f"[stack-v2] {repo}: {len(done)} repositories already done; "
          f"bulk download needs a Software Heritage agreement (datasets@softwareheritage.org).", flush=True)

    fetch = make_fetch(args.aws_csv)
    rows = load_dataset(repo, split="train", streaming=True)
    kept_repos, kept_files, in_shard = len(done), 0, 0
    pending = {}                                   # repo_name -> (meta, files) for file-level rows
    out = (args.out / f"part-{shard:05d}.jsonl").open("a", encoding="utf-8")
    with ThreadPoolExecutor(args.workers) as pool, done_file.open("a", encoding="utf-8") as done_log:
        def flush_repo(name, meta, items):
            nonlocal kept_repos, kept_files, in_shard, out, shard
            contents = list(pool.map(fetch, items))
            files = [{"path": it.get("path"), "language": it.get("language"),
                      "license_type": it.get("license_type"), "content": text}
                     for it, text in zip(items, contents) if text]
            if not files:
                return
            out.write(json.dumps({"repo_name": name, "license": meta.get("gha_license_id"), "files": files},
                                 ensure_ascii=False) + "\n")
            done_log.write(name + "\n")
            done.add(name)
            kept_repos += 1
            kept_files += len(files)
            in_shard += 1
            if in_shard >= REPOS_PER_SHARD:
                out.close()
                shard, in_shard = shard + 1, 0
                out = (args.out / f"part-{shard:05d}.jsonl").open("a", encoding="utf-8")
            if kept_repos % 100 == 0:
                out.flush()
                done_log.flush()
                print(f"[stack-v2] {kept_repos:,} repositories, {kept_files:,} files", flush=True)

        for row in rows:
            if args.max_repos and kept_repos >= args.max_repos:
                break
            name = row.get("repo_name")
            if not name or name in done:
                continue
            items = [item for item in repo_files(row) if keep(item, licences)]
            if not items:
                continue
            if isinstance(row.get("files"), list):
                flush_repo(name, row, items)
            else:                                  # file-level rows: collect until the repo changes
                for other in [n for n in pending if n != name]:
                    flush_repo(other, *pending.pop(other))
                pending.setdefault(name, (row, []))[1].extend(items)
        for name, (meta, items) in list(pending.items()):
            if not (args.max_repos and kept_repos >= args.max_repos):
                flush_repo(name, meta, items)
    out.close()
    print(f"[stack-v2] done: {kept_repos:,} repositories, {kept_files:,} new files in {args.out}", flush=True)


if __name__ == "__main__":
    main()
