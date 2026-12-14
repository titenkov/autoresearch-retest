#!/usr/bin/env python3
"""Re-run what an autoresearch loop kept, and see what survives.

autoresearch keeps an edit when one 5-minute run beats the best run so far. That single
comparison is noisy: on an Apple M3 Max the same script moves by 25-50 mbpb from run to run.
This tool trains several versions of train.py many times each, interleaved in shuffled
rounds, and reports each version's effect against a baseline with an interval and a verdict.

    python retest.py run --repo ~/autoresearch base=HEAD~5 final=HEAD silu=3f2a1c0 --runs 8
    python retest.py report results/

Versions are git refs of the autoresearch repo (any commit that has a train.py) or paths to
a train.py file. The first one is the baseline unless --baseline says otherwise.

Each copy of train.py is patched so the seed comes from RETEST_SEED and, with --fixed-steps,
training stops after a fixed number of steps with the LR schedule following the step count.
A fixed step budget makes the score independent of how fast the machine happens to be
(recommended); without it, the 5-minute clock is kept and each run's step count is logged.
Round r uses seed (seed0 + r) for every version, so comparisons are paired by seed.

Works with karpathy/autoresearch (PyTorch/CUDA) and trevin-creator/autoresearch-mlx.
Standard library only. MIT licence.
"""
import argparse
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

KEYS = ("val_bpb", "training_seconds", "num_steps")
PROGRESS = "progress = min(total_training_time / TIME_BUDGET, 1.0)"
STOP = re.compile(r"^(\s*)if (.*?)total_training_time >= TIME_BUDGET:", re.M)
SEED = re.compile(r"^(\s*)(torch\.manual_seed|torch\.cuda\.manual_seed|mx\.random\.seed)\(\s*\d+\s*\)", re.M)
ENV = '__import__("os").environ'


# ---------------------------------------------------------------- patching

def patch(src, name):
    """Seed from RETEST_SEED; optional fixed step budget from RETEST_STEPS."""
    first = SEED.search(src)
    if not first:
        sys.exit(f"{name}: no torch.manual_seed(..) or mx.random.seed(..) line to patch")
    indent, seed_line = first.group(1), src.count("\n", 0, first.start())
    src = SEED.sub(lambda m: f'{m.group(1)}{m.group(2)}(int({ENV}.get("RETEST_SEED", "42")))', src)
    if src.count(PROGRESS) != 1 or len(STOP.findall(src)) != 1:
        return src, False  # this train.py cannot be put on a fixed step budget automatically
    lines = src.split("\n")
    lines.insert(seed_line + 1, f'{indent}RETEST_STEPS = int({ENV}.get("RETEST_STEPS", "0"))')
    src = "\n".join(lines)
    src = src.replace(PROGRESS, "progress = min(step / RETEST_STEPS, 1.0) if RETEST_STEPS else " + PROGRESS[11:])
    src = STOP.sub(lambda m: f"{m.group(1)}if (step >= RETEST_STEPS) if RETEST_STEPS else "
                             f"({m.group(2)}total_training_time >= TIME_BUDGET):", src)
    return src, True


def source(repo, spec):
    p = Path(spec).expanduser()
    if p.is_file():
        return p.read_text()
    out = subprocess.run(["git", "-C", str(repo), "show", f"{spec}:train.py"], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"cannot read train.py at {spec!r} in {repo}: {out.stderr.strip()}")
    return out.stdout


# ---------------------------------------------------------------- running

def battery():
    """macOS battery state, if any. A charging laptop can starve the GPU of power."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except OSError:
        return None
    m = re.search(r"(\d+)%; ([a-zA-Z ]+);", out)
    return f"{m.group(1)}% {m.group(2).strip()}" if m else None


def plan(names, runs, seed0):
    rounds = []
    for r in range(1, runs + 1):
        rnd = [(f"{n}_{r}", n, seed0 + r) for n in names]
        random.Random(seed0 * 1000 + r).shuffle(rnd)
        rounds += rnd
    return rounds


def done(out):
    f = out / "runs.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def one_run(args, out, rid, name, train, seed):
    env = {**__import__("os").environ, "RETEST_SEED": str(seed), "RETEST_STEPS": str(args.fixed_steps or 0),
           "PYTHONPATH": str(args.repo)}
    t0, batt = time.time(), battery()
    p = subprocess.run([str(args.python), str(train)], cwd=args.repo, env=env, capture_output=True, text=True)
    log = p.stdout + p.stderr
    (out / "logs").mkdir(exist_ok=True)
    (out / "logs" / f"{rid}.log").write_text(log)
    rec = {"id": rid, "version": name, "seed": seed, "fixed_steps": args.fixed_steps or 0, "returncode": p.returncode,
           "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), "wall_s": round(time.time() - t0, 1),
           "battery": batt}
    for k in KEYS:
        m = re.search(rf"^{k}:\s+([\d.]+)", log, re.M)
        rec[k] = float(m.group(1)) if m else None
    with (out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{rid:24s} seed={seed:<4d} steps={rec['num_steps']} val_bpb={rec['val_bpb']} rc={p.returncode}", flush=True)
    return rec


def cmd_run(args):
    args.repo = Path(args.repo).expanduser().resolve()
    args.python = Path(args.python).expanduser() if args.python else (
        args.repo / ".venv" / "bin" / "python" if (args.repo / ".venv" / "bin" / "python").exists() else Path(sys.executable))
    out = Path(args.out)
    (out / "versions").mkdir(parents=True, exist_ok=True)
    names, trains = [], {}
    for v in args.versions:
        name, _, spec = v.partition("=")
        if not spec or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            sys.exit(f"version must look like name=ref or name=path/to/train.py, got {v!r}")
        src, can_fix = patch(source(args.repo, spec), name)
        if args.fixed_steps and not can_fix:
            sys.exit(f"{name}: train.py has no standard time-budget loop, so --fixed-steps cannot be applied")
        trains[name] = out / "versions" / f"train_{name}.py"
        trains[name].write_text(src)
        names.append(name)
    meta = {"repo": str(args.repo), "versions": dict(v.partition("=")[::2] for v in args.versions),
            "baseline": args.baseline or names[0], "fixed_steps": args.fixed_steps or 0, "seed0": args.seed0}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    have = {r["id"] for r in done(out)}
    todo = [x for x in plan(names, args.runs, args.seed0) if x[0] not in have]
    print(f"{len(todo)} runs to do ({len(names)} versions x {args.runs}), results in {out}", flush=True)
    if args.dry:
        print("\n".join(f"  {rid} seed={s}" for rid, _, s in todo[:20]))
        return
    if todo and args.warmup:
        k = sum(r.startswith("warmup") for r in have)
        one_run(args, out, f"warmup{k}", meta["baseline"], trains[meta["baseline"]], args.seed0)
    for rid, name, seed in todo:
        one_run(args, out, rid, name, trains[name], seed)
    cmd_report(argparse.Namespace(out=args.out, baseline=None, markdown=False))


# ---------------------------------------------------------------- statistics

def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1) < 1e-12:
            break
    return h


def t_sf2(t, df):
    """Two-sided p-value of Student's t."""
    x = df / (df + t * t)
    lb = math.lgamma(df / 2 + 0.5) - math.lgamma(df / 2) - math.lgamma(0.5) + (df / 2) * math.log(x) + 0.5 * math.log(1 - x)
    a, b = df / 2, 0.5
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_q95(df):
    """One-sided 5% critical value (= two-sided 90%), by bisection."""
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_sf2(mid, df) > 0.10 else (lo, mid)
    return (lo + hi) / 2


def welch(x, y):
    vx, vy = statistics.variance(x) / len(x), statistics.variance(y) / len(y)
    d, se = statistics.mean(x) - statistics.mean(y), math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    q = t_q95(df)
    return d, d - q * se, d + q * se, t_sf2(abs(d / se), df)


def cmd_report(args):
    out = Path(args.out)
    meta = json.loads((out / "meta.json").read_text())
    base = args.baseline or meta["baseline"]
    runs = [r for r in done(out) if r["returncode"] == 0 and r["val_bpb"] is not None and not r["id"].startswith("warmup")]
    by = {}
    for r in runs:
        by.setdefault(r["version"], []).append(r)
    if base not in by or len(by[base]) < 2:
        sys.exit(f"need at least 2 finished runs of the baseline {base!r}")
    b = [r["val_bpb"] for r in by[base]]
    others = [n for n in by if n != base and len(by[n]) >= 2]
    alpha = 0.05 / max(1, len(others))
    clock = not meta.get("fixed_steps")
    rows = []
    for n in others:
        e = [r["val_bpb"] for r in by[n]]
        d, lo, hi, p = welch(e, b)
        wins = sum(x < y for x in e for y in b) / (len(e) * len(b))
        verdict = ("better" if d < 0 else "worse") if p < alpha else "unclear"
        rows.append((n, len(e), d * 1000, lo * 1000, hi * 1000, p, wins, statistics.mean(r["num_steps"] for r in by[n]), verdict))
    rows.sort(key=lambda r: r[2])
    sd = statistics.stdev(b) * 1000
    steps = [r["num_steps"] for r in by[base]]
    span = f", steps {min(steps):.0f}-{max(steps):.0f}" if clock else ""
    print(f"\nBaseline {base}: {len(b)} runs, mean {statistics.mean(b):.4f}, SD {sd:.1f} mbpb{span}")
    if clock:
        st = [r["num_steps"] for r in by[base]]
        if statistics.pvariance(st) > 0:
            k = statistics.covariance(st, b) / statistics.variance(st)
            print(f"  clock mode: {k * 1000:+.2f} mbpb per extra step among baseline runs; consider --fixed-steps")
    print(f"\n| version | runs | effect, mbpb | 90% interval | p | one run wins | steps | verdict |")
    print("|---|---:|---:|---|---:|---:|---:|---|")
    for n, k, d, lo, hi, p, w, s, v in rows:
        print(f"| {n} | {k} | {d:+.1f} | {lo:+.1f} to {hi:+.1f} | {p:.2g} | {w:.0%} | {s:.0f} | {v} |")
    print(f"\nEffect: mean val_bpb minus the baseline's, in mbpb (thousandths of a bit per byte); negative is better.\n"
          f"Interval: 90% Welch. Verdict: two-sided Welch p below 0.05/{max(1, len(others))} (Bonferroni over versions).\n"
          f"One run wins: share of pairs in which a single run of the version beats a single baseline run,\n"
          f"which is the comparison autoresearch makes when it keeps or reverts.")
    if rows and min(r[1] for r in rows) < 8:
        print("Fewer than 8 runs per version resolve only large effects; see the README on how many you need.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train every version many times, interleaved; resumable")
    r.add_argument("versions", nargs="+", help="name=git-ref or name=path/to/train.py; the first is the baseline")
    r.add_argument("--repo", default=".", help="the autoresearch checkout (has prepare.py and its data)")
    r.add_argument("--runs", type=int, default=8, help="runs per version (default 8)")
    r.add_argument("--fixed-steps", type=int, default=0, help="stop after N steps instead of the clock (recommended)")
    r.add_argument("--seed0", type=int, default=1000, help="round r uses seed seed0 + r")
    r.add_argument("--baseline", default=None, help="name of the baseline version (default: the first)")
    r.add_argument("--python", default=None, help="interpreter; default <repo>/.venv/bin/python")
    r.add_argument("--out", default="results", help="results folder (default results/)")
    r.add_argument("--no-warmup", dest="warmup", action="store_false", help="skip the uncounted warm-up run")
    r.add_argument("--dry", action="store_true", help="write the patched versions and print the plan only")
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="effects, intervals and verdicts from a results folder")
    p.add_argument("out", nargs="?", default="results")
    p.add_argument("--baseline", default=None)
    p.set_defaults(func=cmd_report)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
