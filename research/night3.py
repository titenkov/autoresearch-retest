"""Night 3: two mechanism tests and more runs for the unclear edits, all at fixed steps.

The plan, hypotheses and analysis are in PLAN.md ("Night 3"), committed before the first run.

  Depth 4 (current train.py), fixed 306 steps (E0's arm C):
    base      unchanged (matrix LR 0.04)
    mlr002    matrix LR 0.02            -> the LR reversal again, without the clock
    nocap     no logit cap              -> is the clock gain only speed?
    mlp3x     3x MLP                    -> same question
    warmdown07, wd01                    -> the two unclear edits, with less noise
  Depth 8 (train.py as it was when the port kept LR 0.04), fixed steps = the steps a
  depth-8 warm-up run gets under the 300 s clock tonight:
    d8        depth 8, matrix LR 0.04
    d8mlr002  depth 8, matrix LR 0.02   -> did 0.04 really beat 0.02 at depth 8?

Each round runs every condition once with the same seed (101, 102, ...), shuffled with a
fixed RNG, so a night cut short still leaves balanced, paired data. Two warm-ups come first
and are excluded: W0 at depth 4, then W1 at depth 8 under the clock, whose step count fixes
the depth-8 budget (saved in d8_steps.txt, so a resumed night reuses it).
Resumable: ids already in runs.jsonl are skipped.

    upstream-mlx/.venv/bin/python night3.py --dry
    caffeinate -ims upstream-mlx/.venv/bin/python night3.py
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from e0_noise import machine
from night2 import EDITS, battery, variant
import night2

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "apple-m3-max-36gb-b16" / "night3"
night2.OUT = OUT  # night2.run() writes logs and runs.jsonl under night2.OUT
FIXED_STEPS = 306
ROUNDS = 10
SEED0 = 101

D8 = [("DEPTH = 4", "DEPTH = 8")]
VARIANTS = {  # name -> edits on top of the E0 patches
    "base": [],
    "mlr002": EDITS["mlr002"][1],
    "nocap": EDITS["nocap"][1],
    "mlp3x": EDITS["mlp3x"][1],
    "warmdown07": EDITS["warmdown07"][1],
    "wd01": EDITS["wd01"][1],
    "d8": D8,
    "d8mlr002": D8 + EDITS["mlr002"][1],
}


def plan():
    todo = []
    for r in range(ROUNDS):
        rnd = [(f"{v}_{r+1}", v, SEED0 + r) for v in VARIANTS]
        random.Random(3000 + r).shuffle(rnd)
        todo += rnd
    return todo


def records():
    f = OUT / "runs.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="build the variants and print the plan, run nothing")
    a = ap.parse_args()
    py = night2.UP / ".venv" / "bin" / "python"
    trains = {v: variant(f"n3_{v}", ed) for v, ed in VARIANTS.items()}
    have = {r["id"] for r in records()}
    todo = [x for x in plan() if x[0] not in have]
    print(f"{len(plan())} runs planned, {len(todo)} to do", flush=True)
    if a.dry:
        for v in VARIANTS:
            print(f"--- {v}")
            print(subprocess.run(["diff", str(trains['base']), str(trains[v])], capture_output=True, text=True).stdout)
        print(" ".join(x[0] for x in todo[:24]), "...")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    meta = machine(py) | {"device_batch": 16}
    nw = sum(k.startswith("W") for k in have)
    night2.run(py, f"W{nw}", "base", trains["base"], 42, 0, meta)
    d8f = OUT / "d8_steps.txt"
    if not d8f.exists():
        night2.run(py, f"W{nw + 1}", "d8", trains["d8"], 42, 0, meta)
        w = records()[-1]
        assert w["returncode"] == 0 and w["num_steps"], "depth-8 warm-up failed"
        d8f.write_text(f"{int(w['num_steps'])}\n")
    d8_steps = int(d8f.read_text())
    print(f"depth-8 budget: {d8_steps} steps; battery {battery()}", flush=True)
    for rid, v, seed in todo:
        night2.run(py, rid, v, trains[v], seed, d8_steps if v.startswith("d8") else FIXED_STEPS, meta)


if __name__ == "__main__":
    sys.exit(main())
