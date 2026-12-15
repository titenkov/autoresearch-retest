"""E0: break down run-to-run noise in autoresearch-mlx's val_bpb.

  A  unchanged train.py, seed 42            -> nondeterminism + timing
  B  seeds 1..10                            -> + initialisation
  C  seed 42, fixed step count, progress by step instead of wall clock
                                            -> nondeterminism only

The first 3 A runs set the fixed step count for C (their median num_steps).
After that, A, B and C runs are interleaved so thermal drift hits all three alike.
Resumable: run ids already in <out>/e0.jsonl are skipped, so re-run the same
command after an interruption.

Results go to results/<chip>-<RAM>gb-b<device batch>/ so runs from different
machines or batch sizes never mix in one file.

    python e0_noise.py --dry             # print the plan and the patched diff only
    caffeinate -i python e0_noise.py     # all 30 runs, about 3.5 h

Run setup.sh first: it clones the pinned upstream and creates upstream-mlx/.venv.
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UP = ROOT / "upstream-mlx"
VAR = ROOT / "variants"
UPSTREAM_COMMIT = "766a25ff22afa799efd8d0aa450a4348e4749df2"
KEYS = ("val_bpb", "training_seconds", "total_seconds", "peak_vram_mb", "num_steps", "total_tokens_M")

# Below this many optimizer steps in a 5-minute run the machine is swapping or far
# too slow (the 16 GB M1 at batch 16 managed 7). Stop instead of burning hours.
MIN_STEPS = 30


def patches(device_batch):
    return [
        # The optimizer batch stays 2^16 tokens whatever DEVICE_BATCH_SIZE is: train.py
        # derives grad_accum_steps from it. Halving it trades speed for memory.
        ("DEVICE_BATCH_SIZE = 16", f"DEVICE_BATCH_SIZE = {device_batch}"),
        ("mx.random.seed(42)",
         "mx.random.seed(int(os.environ.get('AR_SEED', '42')))\nAR_STEPS = int(os.environ.get('AR_STEPS', '0'))"),
        ("progress = min(total_training_time / TIME_BUDGET, 1.0)",
         "progress = min(step / AR_STEPS, 1.0) if AR_STEPS else min(total_training_time / TIME_BUDGET, 1.0)"),
        ("if step >= STARTUP_EXCLUDE_STEPS and total_training_time >= TIME_BUDGET:",
         "if (step >= AR_STEPS) if AR_STEPS else (step >= STARTUP_EXCLUDE_STEPS and total_training_time >= TIME_BUDGET):"),
    ]


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def machine(py):
    mem = sh("sysctl", "-n", "hw.memsize")
    return {
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "ram_gb": round(int(mem) / 2**30) if mem.isdigit() else None,
        "macos": platform.mac_ver()[0],
        "mlx": sh(str(py), "-c", "import mlx.core as mx; print(mx.__version__)"),
        "upstream": sh("git", "-C", str(UP), "rev-parse", "HEAD"),
    }


def patched_train(device_batch):
    src = (UP / "train.py").read_text()
    for a, b in patches(device_batch):
        assert src.count(a) == 1, f"patch target not found once in train.py: {a}"
        src = src.replace(a, b)
    VAR.mkdir(exist_ok=True)
    p = VAR / f"train_e0_b{device_batch}.py"
    p.write_text(src)
    return p


def done(out):
    f = out / "e0.jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in f.read_text().splitlines() if l.strip()} if f.exists() else {}


def run(out, py, rid, train, seed, steps, meta):
    env = dict(os.environ, AR_SEED=str(seed), AR_STEPS=str(steps), PYTHONPATH=str(UP))
    t0 = time.time()
    p = subprocess.run([str(py), str(train)], cwd=UP, env=env, capture_output=True, text=True)
    log = p.stdout + p.stderr
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{rid}.log").write_text(log)
    rec = {"id": rid, "seed": seed, "fixed_steps": steps, "returncode": p.returncode,
           "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), "wall_s": round(time.time() - t0, 1)}
    for k in KEYS:
        m = re.search(rf"^{k}:\s+([\d.]+)", log, re.M)
        rec[k] = float(m.group(1)) if m else None
    rec.update(meta)
    with (out / "e0.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{rid:5s} seed={seed:<3d} steps={rec['num_steps']} val_bpb={rec['val_bpb']} "
          f"train_s={rec['training_seconds']} peak_mb={rec['peak_vram_mb']} rc={p.returncode}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="print the plan and patched diff, run nothing")
    ap.add_argument("--n", type=int, default=10, help="runs per arm")
    ap.add_argument("--device-batch", type=int, default=16,
                    help="DEVICE_BATCH_SIZE; 16 is upstream. Use 8 only if 16 swaps (16 GB machines)")
    ap.add_argument("--python", default=None, help="interpreter with mlx; default upstream-mlx/.venv/bin/python")
    ap.add_argument("--out", default=None, help="results dir; default results/<chip>-<RAM>gb-b<batch>")
    a = ap.parse_args()

    if not (UP / "train.py").exists():
        sys.exit("upstream-mlx/ is missing: run ./setup.sh first")
    py = Path(a.python).absolute() if a.python else UP / ".venv" / "bin" / "python"
    if not py.exists():
        py = Path(sys.executable)
    meta = machine(py) | {"device_batch": a.device_batch}
    if meta["upstream"] != UPSTREAM_COMMIT:
        print(f"warning: upstream-mlx is at {meta['upstream']}, expected {UPSTREAM_COMMIT}", file=sys.stderr)
    if not meta["mlx"]:
        sys.exit(f"{py} cannot import mlx: run ./setup.sh or pass --python")
    chip = re.sub(r"[^a-z0-9]+", "-", (meta["chip"] or "unknown").lower()).strip("-")
    out = Path(a.out) if a.out else ROOT / "results" / f"{chip}-{meta['ram_gb']}gb-b{a.device_batch}"

    train = patched_train(a.device_batch)
    print(f"machine: {meta}\nresults: {out}\n", flush=True)
    if a.dry:
        print(subprocess.run(["diff", str(UP / "train.py"), str(train)], capture_output=True, text=True).stdout)
        return
    out.mkdir(parents=True, exist_ok=True)
    have = done(out)
    for i in range(1, 4):
        if f"A{i}" not in have:
            r = have[f"A{i}"] = run(out, py, f"A{i}", train, 42, 0, meta)
            if r["returncode"] != 0:
                sys.exit(f"A{i} failed; see {out}/logs/A{i}.log (out of memory? try --device-batch 8)")
            if (r["num_steps"] or 0) < MIN_STEPS:
                sys.exit(f"A{i} reached only {r['num_steps']} steps in 5 min (peak {r['peak_vram_mb']} MB): "
                         f"the machine is swapping or too slow. Try --device-batch 8, quit other apps, "
                         f"or delete {out} and rerun on a bigger machine.")
    steps = int(statistics.median(have[f"A{i}"]["num_steps"] for i in range(1, 4)))
    print(f"C arm fixed step count: {steps}", flush=True)
    plan = []
    for i in range(1, a.n + 1):
        if i >= 4:
            plan.append((f"A{i}", 42, 0))
        plan.append((f"B{i}", i, 0))
        plan.append((f"C{i}", 42, steps))
    for rid, seed, st in plan:
        if rid not in have:
            have[rid] = run(out, py, rid, train, seed, st, meta)
    for g in "ABC":
        v = [r["val_bpb"] for k, r in have.items() if k[0] == g and r["val_bpb"] is not None]
        s = [r["num_steps"] for k, r in have.items() if k[0] == g and r["num_steps"] is not None]
        if len(v) > 1:
            print(f"{g}: n={len(v)} mean={statistics.mean(v):.4f} sd={statistics.stdev(v)*1000:.1f} mbpb "
                  f"steps {min(s):.0f}-{max(s):.0f}")


if __name__ == "__main__":
    main()
