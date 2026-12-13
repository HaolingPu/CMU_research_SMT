#!/usr/bin/env bash
#SBATCH --job-name=count_empty_turns
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
#SBATCH -e /home/haolingp/slurm_logs/%j.err
#SBATCH -o /home/haolingp/slurm_logs/%j.out
# Read-only census: how many assistant turns in each Swift training manifest carry an empty
# text delta. Those turns are exactly the ones ms-swift drops from the loss entirely
# (_add_dynamic_eos cannot restore an <|im_end|> that is not preceded by a labeled token).
set -euo pipefail
DIR=/data/group_data/li_lab/siqiouya/datasets/gigaspeech/manifests
python3 - "$DIR" <<'PY'
import glob, json, os, sys
from collections import defaultdict

d = sys.argv[1]
files = sorted(glob.glob(os.path.join(d, "train_s_zh-*.jsonl")))
print(f"# {len(files)} train_s_zh-*.jsonl manifests present")
for f in files:
    print("   ", os.path.basename(f))
print()

PATTERNS = ("fsetv2-prefixnorm-strict-40k-r1-20260831-n12500", "hibiki",
            "east-even", "EAST-even", "simul-mustc", "Simul-MuST-C")
targets = [f for f in files if any(p in os.path.basename(f) for p in PATTERNS)]
print(f"# analysing {len(targets)} manifests\n")

hdr = f"{'manifest':<66} {'rows':>7} {'turns':>9} {'empty':>9} {'empty%':>7} {'rows_w_empty%':>13}"
print(hdr); print("-" * len(hdr))
for f in targets:
    rows = turns = empty = rows_with_empty = 0
    by_mult = defaultdict(lambda: [0, 0])          # multiplier -> [turns, empty]
    run = defaultdict(int)                          # length of consecutive-empty run -> count
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows += 1
            m = obj.get("multiplier")
            cur = 0
            saw_empty = False
            for msg in obj["messages"]:
                if msg.get("role") != "assistant":
                    continue
                turns += 1
                by_mult[m][0] += 1
                if not (msg.get("content") or "").strip():
                    empty += 1; saw_empty = True; cur += 1
                    by_mult[m][1] += 1
                else:
                    if cur: run[cur] += 1
                    cur = 0
            if cur: run[cur] += 1
            rows_with_empty += bool(saw_empty)
    name = os.path.basename(f)[:66]
    pe = 100 * empty / turns if turns else 0
    pr = 100 * rows_with_empty / rows if rows else 0
    print(f"{name:<66} {rows:>7} {turns:>9} {empty:>9} {pe:>6.1f}% {pr:>12.1f}%")
    if by_mult:
        parts = [f"m={k}:{100*v[1]/v[0]:.0f}%" for k, v in sorted(by_mult.items(), key=lambda kv: (kv[0] is None, kv[0])) if v[0]]
        print(f"    empty-rate by multiplier: {' '.join(parts)}")
    if run:
        longest = max(run)
        top = sorted(run.items())[:6]
        print(f"    consecutive-empty runs: {dict(top)} ... longest={longest}")
    print()
PY
