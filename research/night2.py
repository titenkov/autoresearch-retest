"""Night 2: three follow-ups to E0, run in one interleaved night.

  A  unchanged train.py, seed 42, wall clock      -> clean rerun of E0's arm A
  B  unchanged train.py, seeds 61..72, wall clock -> clean rerun of E0's arm B, and the
                                                     baseline for the edits below
  N  nested seeds at E0's fixed step count: seeds 42, 51..55, 6 repeats each
                                                  -> is seed 42's own run-to-run noise unusual?
  E  single edits to train.py, seeds 61..68 (paired with B), wall clock:
       two published keeps undone (port's results.tsv), and five "repeated wins" the port's
       README reports from its long runs, as one concrete edit each.

Runs go in rounds. Every round holds at most one run of each condition, shuffled with a
fixed RNG, so a night cut short still leaves balanced data. A warm-up run W0 comes first and
is excluded: E0 showed the first run after a pause gets extra steps. Every start of the
script runs a fresh warm-up (W0, W1, ...), so a resumed night gets one too.
While the battery charges, the charger leaves the chip short of power and clock runs lose
steps (218-264 instead of about 300 on 12 December). So while it charges, the runner takes
the next fixed-step N run instead, whose result does not depend on speed. Each record
carries the battery state at its start.
Resumable: ids already in runs.jsonl are skipped.

    upstream-mlx/.venv/bin/python night2.py --dry
    caffeinate -ims upstream-mlx/.venv/bin/python night2.py
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

from e0_noise import KEYS, UP, VAR, machine, patches

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "apple-m3-max-36gb-b16" / "night2"
FIXED_STEPS = 306  # E0's arm C: median steps of A1-A3

# name -> (what it tests, [(old, new), ...]) applied on top of the E0 patches
EDITS = {
    "batch2e17": ("undo published keep 'halve total batch size to 2^16'",
                  [("TOTAL_BATCH_SIZE = 2**16", "TOTAL_BATCH_SIZE = 2**17")]),
    "mlr002": ("undo published keep 'increase matrix LR to 0.04' (previous value assumed 0.02)",
               [("MATRIX_LR = 0.04", "MATRIX_LR = 0.02")]),
    "mlp3x": ("README repeated win: 3x MLP",
              [("nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)",
                "nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)"),
               ("nn.Linear(4 * config.n_embd, config.n_embd, bias=False)",
                "nn.Linear(3 * config.n_embd, config.n_embd, bias=False)")]),
    "nocap": ("README repeated win: no logit cap",
              [("        logits = 15.0 * mx.tanh(logits / 15.0)\n", "")]),
    "silu": ("README repeated win: SiLU",
             [("x = mx.maximum(x, 0) ** 2", "x = nn.silu(x)")]),
    "warmdown07": ("README repeated win: long anneal (warmdown 0.5 -> 0.7)",
                   [("WARMDOWN_RATIO = 0.5", "WARMDOWN_RATIO = 0.7")]),
    "wd01": ("README repeated win: lower regularization (weight decay 0.2 -> 0.1)",
             [("WEIGHT_DECAY = 0.2", "WEIGHT_DECAY = 0.1")]),
}
N_SEEDS = [42, 51, 52, 53, 54, 55]
N_REPS = 6
A_RUNS = 12
B_SEEDS = list(range(61, 73))
E_SEEDS = B_SEEDS[:8]


def variant(name, edits):
    src = (UP / "train.py").read_text()
    for a, b in patches(16) + edits:
        assert src.count(a) == 1, f"{name}: patch target not found once: {a!r}"
        src = src.replace(a, b)
    VAR.mkdir(exist_ok=True)
    p = VAR / f"train_n2_{name}.py"
    p.write_text(src)
    return p


def plan():
    rounds = []
    for r in range(max(A_RUNS, len(B_SEEDS), N_REPS, len(E_SEEDS))):
        rnd = []
        if r < A_RUNS:
            rnd.append((f"A{r+1}", "base", 42, 0))
        if r < len(B_SEEDS):
            rnd.append((f"B{r+1}", "base", B_SEEDS[r], 0))
        if r < N_REPS:
            rnd += [(f"N{s}_{r+1}", "base", s, FIXED_STEPS) for s in N_SEEDS]
        if r < len(E_SEEDS):
            rnd += [(f"E{e}_{r+1}", e, E_SEEDS[r], 0) for e in EDITS]
        random.Random(1000 + r).shuffle(rnd)
        rounds.append(rnd)
    return [x for rnd in rounds for x in rnd]


def done():
    f = OUT / "runs.jsonl"
    return {json.loads(l)["id"] for l in f.read_text().splitlines() if l.strip()} if f.exists() else set()


def battery():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%; ([a-zA-Z ]+);", out)
    return (int(m.group(1)), m.group(2).strip()) if m else (None, "unknown")


def run(py, rid, variant_name, train, seed, steps, meta):
    env = dict(os.environ, AR_SEED=str(seed), AR_STEPS=str(steps), PYTHONPATH=str(UP))
    pct, state = battery()
    t0 = time.time()
    p = subprocess.run([str(py), str(train)], cwd=UP, env=env, capture_output=True, text=True)
    log = p.stdout + p.stderr
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / f"{rid}.log").write_text(log)
    rec = {"battery_pct": pct, "battery_state": state, "id": rid, "variant": variant_name, "seed": seed, "fixed_steps": steps, "returncode": p.returncode,
           "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), "wall_s": round(time.time() - t0, 1)}
    for k in KEYS:
        m = re.search(rf"^{k}:\s+([\d.]+)", log, re.M)
        rec[k] = float(m.group(1)) if m else None
    rec.update(meta)
    with (OUT / "runs.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{rid:16s} seed={seed:<3d} steps={rec['num_steps']} val_bpb={rec['val_bpb']} "
          f"train_s={rec['training_seconds']} peak_mb={rec['peak_vram_mb']} rc={p.returncode}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="build the variants and print the plan, run nothing")
    a = ap.parse_args()
    py = UP / ".venv" / "bin" / "python"
    trains = {"base": variant("base", [])} | {e: variant(e, ed) for e, (_, ed) in EDITS.items()}
    have = done()
    todo = [x for x in plan() if x[0] not in have]
    if todo:
        todo.insert(0, (f"W{sum(k.startswith('W') for k in have)}", "base", 42, 0))
    print(f"{len(plan())} runs planned, {len(todo)} to do, about {len(todo) * 5.3 / 60:.1f} h", flush=True)
    if a.dry:
        for e in EDITS:
            print(f"--- {e}: {EDITS[e][0]}")
            print(subprocess.run(["diff", str(trains['base']), str(trains[e])],
                                 capture_output=True, text=True).stdout)
        print(" ".join(x[0] for x in todo[:30]), "...")
        return
    meta = machine(py) | {"device_batch": 16}
    OUT.mkdir(parents=True, exist_ok=True)
    while todo:
        i = 0
        if battery()[1] == "charging" and not todo[0][0].startswith("W"):
            i = next((j for j, x in enumerate(todo) if x[3]), 0)
        rid, v, seed, steps = todo.pop(i)
        run(py, rid, v, trains[v], seed, steps, meta)


if __name__ == "__main__":
    sys.exit(main())
