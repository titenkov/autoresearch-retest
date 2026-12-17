"""Numbers from night 3 (night3.py), as pre-registered in PLAN.md ("Night 3"):

    upstream-mlx/.venv/bin/python analyze_night3.py

Uses complete rounds only (every condition ran with that round's seed), so a night cut short
stays balanced. Prints a summary and writes results/apple-m3-max-36gb-b16/night3/analysis.json.

Contrasts, in mbpb, negative = the first condition is better: Welch 90% interval and two-sided
p, established at p < 0.05/7; the paired-by-seed mean difference as a sensitivity check.
"""
import json
from pathlib import Path

import numpy as np

from analyze_e0 import _t_cdf, t_crit
from analyze_night2 import welch

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "results" / "apple-m3-max-36gb-b16" / "night3"
MB = 1000
ALPHA = 0.05 / 7
CONTRASTS = [  # (name, first, second, what it asks)
    ("nocap - base", "nocap", "base", "H1: is the logit-cap gain only speed?"),
    ("mlp3x - base", "mlp3x", "base", "H1: the 3x MLP at equal steps"),
    ("warmdown07 - base", "warmdown07", "base", "H3: longer LR decay"),
    ("wd01 - base", "wd01", "base", "H3: weight decay 0.1"),
    ("LR 0.04 - 0.02, depth 4", "base", "mlr002", "H2: the LR keep in today's script"),
    ("LR 0.04 - 0.02, depth 8", "d8", "d8mlr002", "H2: the LR keep where the port made it"),
]


def load():
    recs = [json.loads(l) for l in (DIR / "runs.jsonl").read_text().splitlines() if l.strip()]
    ok = [r for r in recs if not r["id"].startswith("W") and r["returncode"] == 0 and r["val_bpb"] is not None]
    variants = {r["variant"] for r in ok}
    by_seed = {}
    for r in ok:
        by_seed.setdefault(r["seed"], {})[r["variant"]] = r
    full = sorted(s for s, d in by_seed.items() if set(d) == variants)
    return ok, variants, by_seed, full


def contrast(a, b, seeds, by_seed):
    x = np.array([by_seed[s][a]["val_bpb"] for s in seeds]) * MB
    y = np.array([by_seed[s][b]["val_bpb"] for s in seeds]) * MB
    d, lo, hi, se, df, p = welch(x, y)
    return {"diff": d, "ci90": [lo, hi], "se": se, "df": df, "p": p, "established": p < ALPHA,
            "paired": float((x - y).mean()), "n": len(seeds)}


def interaction(seeds, by_seed):
    """(d8 - d8mlr002) - (base - mlr002), Welch-Satterthwaite over the four arms."""
    arms = {v: np.array([by_seed[s][v]["val_bpb"] for s in seeds]) * MB for v in ("d8", "d8mlr002", "base", "mlr002")}
    d = (arms["d8"].mean() - arms["d8mlr002"].mean()) - (arms["base"].mean() - arms["mlr002"].mean())
    v = {k: a.var(ddof=1) / len(a) for k, a in arms.items()}
    se = np.sqrt(sum(v.values()))
    df = sum(v.values()) ** 2 / sum(vi ** 2 / (len(seeds) - 1) for vi in v.values())
    tc = t_crit(df)
    p = 2 * (1 - _t_cdf(abs(d / se), df))
    paired = np.mean([(by_seed[s]["d8"]["val_bpb"] - by_seed[s]["d8mlr002"]["val_bpb"]
                       - by_seed[s]["base"]["val_bpb"] + by_seed[s]["mlr002"]["val_bpb"]) * MB for s in seeds])
    return {"diff": float(d), "ci90": [float(d - tc * se), float(d + tc * se)], "se": float(se), "df": float(df),
            "p": float(p), "established": bool(p < ALPHA), "paired": float(paired), "n": len(seeds)}


def main():
    ok, variants, by_seed, seeds = load()
    if len(seeds) < 2:
        print(f"{len(ok)} runs, {len(seeds)} complete rounds: need at least 2")
        return
    print(f"{len(ok)} runs, {len(seeds)} complete rounds (seeds {seeds[0]}-{seeds[-1]})")
    out = {"n_runs": len(ok), "complete_seeds": seeds, "arms": {}, "contrasts": {}}
    print("\nArms (complete rounds only):")
    for v in sorted(variants):
        x = np.array([by_seed[s][v]["val_bpb"] for s in seeds])
        st = [by_seed[s][v]["num_steps"] for s in seeds]
        out["arms"][v] = {"n": len(x), "mean": float(x.mean()), "sd": float(x.std(ddof=1) * MB),
                          "steps": [min(st), max(st)], "runs": x.tolist()}
        print(f"  {v:11s} n={len(x):2d} mean={x.mean():.4f} SD={x.std(ddof=1) * MB:6.1f} mbpb  steps {min(st)}-{max(st)}")
    print(f"\nContrasts (mbpb, negative = first is better; * established at p < {ALPHA:.4f}):")
    for name, a, b, q in CONTRASTS:
        c = contrast(a, b, seeds, by_seed) | {"question": q}
        out["contrasts"][name] = c
        print(f"  {name:25s} {c['diff']:+7.1f}  90% [{c['ci90'][0]:+7.1f}, {c['ci90'][1]:+7.1f}]  "
              f"paired {c['paired']:+7.1f}  p={c['p']:.2g}{' *' if c['established'] else ''}   {q}")
    c = interaction(seeds, by_seed)
    out["contrasts"]["interaction (depth 8 - depth 4)"] = c
    print(f"  {'interaction (d8 - d4)':25s} {c['diff']:+7.1f}  90% [{c['ci90'][0]:+7.1f}, {c['ci90'][1]:+7.1f}]  "
          f"paired {c['paired']:+7.1f}  p={c['p']:.2g}{' *' if c['established'] else ''}   H2: does the LR effect flip with depth?")
    b = out["arms"]["base"]
    print(f"\nCheck: base at 306 steps {b['mean']:.4f} (SD {b['sd']:.1f}) vs night 1 arm C 1.7351 (SD 33.3), "
          f"night 2 seed means 1.717-1.780")
    (DIR / "analysis.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {DIR.relative_to(ROOT)}/analysis.json")


if __name__ == "__main__":
    main()
