"""Time left for run_dpo_v2.sh, read from its log.   ssh root@IP "python3 /root/codemind-rlhf/dpo_eta.py" """
import os, re, sys, time
from datetime import datetime, timedelta, timezone

LOG = sys.argv[1] if len(sys.argv) > 1 else "/root/codemind-rlhf/dpo_v2.log"
LANGS = {"python": 600, "java": 386, "javascript": 397, "typescript": 390}
PRICE, TRAIN_GUESS = 1.99, 15 * 60
IST = timezone(timedelta(hours=5, minutes=30))
text = open(LOG, encoding="utf-8", errors="replace").read()
text = text[max(text.rfind("container codemind-dpo started"), 0):].replace("\r", "\n")
now, quiet = time.time(), time.time() - os.path.getmtime(LOG)
STAMP = re.compile(r"^\[dpo\] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) UTC (.*)$")
ts = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
lang, info, train_at, pairs, end, epochs = None, {}, None, None, None, []
for line in text.splitlines():
    m = STAMP.match(line.strip())
    if m:
        t, msg = ts(m[1]), m[2]
        if re.match(r"python /|python python", msg):      # the script was started again
            lang, info, train_at, epochs = None, {}, None, []
        elif msg.endswith(": sampling and testing"):
            lang = msg.split(":")[0]; info[lang] = {"start": t}
        elif re.match(r"\w+: (keeping )?\d+ (existing )?pairs", msg):
            l = msg.split(":")[0]; info.setdefault(l, {}).update(done=t, pairs=int(re.search(r"\d+", msg)[0]))
        elif msg.startswith("training DPO on"):
            train_at, pairs = t, int(re.search(r"\d+", msg)[0])
        elif msg.startswith(("DONE", "STOPPED")):
            end = msg
    elif lang and train_at is None:
        if m := re.search(r"\[pipeline\] A: (\d+)/(\d+) records \((\d+)s\)", line):
            info[lang].update(n=int(m[1]), total=int(m[2]), gen=int(m[3]))
        elif m := re.search(r"\[pipeline\] A: \d+ candidate sets in ([\d.]+)s", line):
            info[lang]["gen_done"] = float(m[1])
        elif m := re.search(r"\[pipeline\] B: scored in ([\d.]+)s", line):
            info[lang]["test"] = float(m[1])
    elif train_at and (m := re.search(r"'loss'.*'epoch': '?([\d.]+)", line)):
        epochs.append(float(m[1]))
for l, d in info.items():
    if "done" in d:
        print(f"{l}: finished, {d['pairs']} pairs")
if end:
    print(end); sys.exit()
gen = [d["gen"] / d["n"] for d in info.values() if d.get("n")]
test = [d["test"] / LANGS[l] for l, d in info.items() if "test" in d and l in LANGS]
g, t = (gen[-1] if gen else None), (max(test) if test else None)
left, rough = 0.0, False
if train_at:
    run = now - train_at
    if epochs and epochs[-1] > 0:
        left = run * (2 - epochs[-1]) / epochs[-1]
        print(f"Now: DPO training on {pairs} pairs, epoch {epochs[-1]:.2f} of 2")
    else:
        left, rough = max(TRAIN_GUESS - run, 60), True
        print(f"Now: loading the model to train on {pairs} pairs")
elif g is None:
    print("Now: setting up or loading the model; no speed yet. Last line:\n ", text.strip().splitlines()[-1][:200]); sys.exit()
else:
    if t is None:
        t, rough = 1.5, True                    # guess until a language has finished its tests
    d, total = info[lang], LANGS.get(lang, 400)
    if "done" not in d:
        if "gen_done" not in d:
            n = d.get("n", 0)
            print(f"Now: {lang}, writing answers, {n}/{total} problems")
            left += (total - n) * g + total * t
        else:
            print(f"Now: {lang}, running the tests (no progress lines during this step, {quiet / 60:.0f} min so far)")
            left += max(total * t - quiet, 60)
    left += sum(n * (g + t) for l, n in LANGS.items() if l not in info) + TRAIN_GUESS
    rough = rough or len(test) < 2
fin = datetime.fromtimestamp(now + left, IST)
print(f"Time left: about {left / 60:.0f} min{' (rough)' if rough else ''}, finishing around {fin:%d %b %I:%M %p} India time")
print(f"Cost for that time: about ${left / 3600 * PRICE:.2f}")
print(f"Log updated {quiet:.0f}s ago")
