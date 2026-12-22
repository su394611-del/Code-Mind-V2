"""Show CodeMind SFT progress and estimated time left (run on the droplet).

    python3 offline/training_eta.py                      # default log and 15000 steps
    python3 offline/training_eta.py --steps 20000 --log sft_engram.log
"""

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--log", type=Path, default=ROOT / "sft_engram.log")
parser.add_argument("--steps", type=int, default=15000, help="The --steps given to sft_deepspeed.py.")
parser.add_argument("--per-step", type=int, default=16, help="Examples per step (batch x accumulation x GPUs).")
args = parser.parse_args()

if not args.log.is_file():
    mix = ROOT / "data" / "v2" / "sft-mix" / "train"
    print("Training has not started: no log at", args.log)
    print("Training data built:", "yes" if any(mix.glob("part-*.jsonl")) else "no (run offline/build_v2_sft_corpus.py)")
    raise SystemExit

rows = []
for line in args.log.read_text(encoding="utf-8", errors="replace").splitlines():
    if line.startswith("{"):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
train = [r for r in rows if "fim_loss" in r]
evals = [r for r in rows if "eval_fim_loss" in r]
age = time.time() - os.path.getmtime(args.log)

if not train:
    stage = [l for l in args.log.read_text(encoding="utf-8", errors="replace").splitlines() if l.startswith(("[run]", "[mix]"))]
    print("No training step logged yet. Latest stage:", stage[-1] if stage else "model loading")
    print(f"Log updated {age:.0f}s ago.")
    raise SystemExit
last = train[-1]
speed = sum(r["examples_per_second"] for r in train[-5:]) / len(train[-5:])
left_h = (args.steps - last["step"]) * args.per_step / max(speed, 1e-9) / 3600
print(f"Step {last['step']:,} / {args.steps:,} ({100 * last['step'] / args.steps:.1f}%)")
print(f"Speed {speed:.2f} examples/s  ->  about {left_h:.1f} hours left "
      f"(finishes around {time.strftime('%d %b %H:%M UTC', time.gmtime(time.time() + left_h * 3600))})")
print(f"Training loss {last['fim_loss']}  (first logged: {train[0]['fim_loss']})")
if evals:
    print("Validation loss:", ", ".join(f"step {r['step']}: {r['eval_fim_loss']}" for r in evals[-5:]))
print(f"Log updated {age:.0f}s ago" + ("  <- no new lines for 10+ minutes: check tmux" if age > 600 else ""))
print(f"Cost at $1.99/h for the remaining time: about ${left_h * 1.99:.0f}")
