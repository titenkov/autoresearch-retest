"""Numbers from night 2 (night2.py). Run after it has finished:

    upstream-mlx/.venv/bin/python analyze_night2.py

Prints a summary and writes results/apple-m3-max-36gb-b16/night2/analysis.json.
Warm-up runs (W*) are left out; runs set aside for power problems live in separate files.

1. Clock arms A (seed 42) and B (seeds 61-72): SD, steps, and a permutation test on spread.
2. Nested seeds N at fixed steps: within-seed SD per seed, seed 42 against the other five,
   and the between-seed share of the variance (one-way random effects).
3. Edits E against B: mean difference with a 90% Welch interval, the paired difference on
   seeds 61-68, steps per run, and how often a single edit run beats a single baseline run.
"""
import json
import statistics
from pathlib import Path

import numpy as np

from analyze_e0 import _t_cdf, ols, sd_interval, t_crit

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "results" / "apple-m3-max-36gb-b16" / "night2"
E0 = ROOT / "results" / "apple-m3-max-36gb-b16" / "e0.jsonl"
RNG = np.random.default_rng(20261213)
PERM = 20000
MB = 1000  # mbpb per bpb


def load():
    recs = [json.loads(l) for l in (DIR / "runs.jsonl").read_text().splitlines() if l.strip()]
    return [r for r in recs if r["returncode"] == 0 and r["val_bpb"] is not None and not r["id"].startswith("W")]


def spread_perm(x, y):
    """One-sided permutation p that x is more spread than y (absolute deviations from medians)."""
    dx, dy = np.abs(x - np.median(x)), np.abs(y - np.median(y))
    pool, n = np.concatenate([dx, dy]), len(dx)
    obs = dx.mean() - dy.mean()
    perm = np.array([(lambda p: p[:n].mean() - p[n:].mean())(RNG.permutation(pool)) for _ in range(PERM)])
    return float((perm >= obs).mean())


def welch(x, y):
    """Mean of x minus mean of y: 90% Welch interval and two-sided p."""
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    d, se = x.mean() - y.mean(), np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    tc = t_crit(df)  # one-sided 5% = two-sided 90%
    p = 2 * (1 - _t_cdf(abs(d / se), df))
    return d, d - tc * se, d + tc * se, se, df, float(p)


def main():
    recs = load()
    by = lambda pre: [r for r in recs if r["id"].startswith(pre)]
    out = {}

    # 1. clock arms
    A, B = by("A"), by("B")
    a = np.array([r["val_bpb"] for r in A]); b = np.array([r["val_bpb"] for r in B])
    sa = np.array([r["num_steps"] for r in A]); sb = np.array([r["num_steps"] for r in B])
    p_spread = spread_perm(a, b)
    x = np.concatenate([sa, sb]); y = np.concatenate([a, b])
    slope = np.polyfit(x, y, 1)[0]
    ra, rb = a - slope * (sa - x.mean()), b - slope * (sb - x.mean())
    out["clock"] = {
        "A": {"n": len(a), "mean": a.mean(), "sd": a.std(ddof=1) * MB, "sd_ci90": [v * MB for v in sd_interval(a)[1:]],
              "steps": [int(sa.min()), float(sa.mean()), int(sa.max())], "sd_step_corrected": ra.std(ddof=1) * MB},
        "B": {"n": len(b), "mean": b.mean(), "sd": b.std(ddof=1) * MB, "sd_ci90": [v * MB for v in sd_interval(b)[1:]],
              "steps": [int(sb.min()), float(sb.mean()), int(sb.max())], "sd_step_corrected": rb.std(ddof=1) * MB},
        "p_A_more_spread": p_spread,
        "slope_mbpb_per_step": slope * MB,
        "mean_A_minus_B": (a.mean() - b.mean()) * MB,
    }

    # 2. nested seeds at fixed steps
    N = by("N")
    seeds = sorted({r["seed"] for r in N})
    groups = {s: np.array([r["val_bpb"] for r in N if r["seed"] == s]) for s in seeds}
    per = {s: {"n": len(v), "mean": v.mean(), "sd": v.std(ddof=1) * MB} for s, v in groups.items()}
    others = [s for s in seeds if s != 42]
    resid_o = np.concatenate([groups[s] - groups[s].mean() for s in others])
    pooled_o = np.sqrt((resid_o ** 2).sum() / (len(resid_o) - len(others)))
    sd42 = groups[42].std(ddof=1)
    # permutation: are seed 42's deviations from its own mean larger than the others'?
    resid42 = groups[42] - groups[42].mean()
    allres = np.concatenate([resid42, resid_o])
    obs = np.abs(resid42).mean() - np.abs(resid_o).mean()
    k = len(resid42)
    perm = np.array([(lambda p: np.abs(p[:k]).mean() - np.abs(p[k:]).mean())(RNG.permutation(allres))
                     for _ in range(PERM)])
    n_rep = min(len(v) for v in groups.values())
    msw = np.mean([v.var(ddof=1) for v in groups.values()])
    msb = n_rep * np.var([v.mean() for v in groups.values()], ddof=1)
    var_between = max(0.0, (msb - msw) / n_rep)
    # permutation test for any seed effect: shuffle seed labels, compare MSB/MSW
    vals = np.concatenate([groups[s] for s in seeds])
    f_obs = msb / msw

    def f_stat(v):
        g = v.reshape(len(seeds), n_rep)
        return n_rep * g.mean(axis=1).var(ddof=1) / g.var(axis=1, ddof=1).mean()
    p_seed_effect = float(np.mean([f_stat(RNG.permutation(vals)) >= f_obs for _ in range(PERM)]))
    e0 = [json.loads(l) for l in E0.read_text().splitlines() if l.strip()]
    c = np.array([r["val_bpb"] for r in e0 if r["id"].startswith("C")])
    out["nested"] = {
        "per_seed": per,
        "sd42": sd42 * MB, "pooled_within_others": pooled_o * MB,
        "p_seed42_more_spread": float((perm >= obs).mean()),
        "within_sd_all": np.sqrt(msw) * MB, "between_sd": np.sqrt(var_between) * MB,
        "between_share_of_variance": var_between / (var_between + msw),
        "F": f_obs, "p_seed_effect": p_seed_effect,
        "e0_C": {"n": len(c), "mean": c.mean(), "sd": c.std(ddof=1) * MB},
        "train_s_mean": statistics.mean(r["training_seconds"] for r in N),
    }

    # 3. edits against B
    bseed = {r["seed"]: r["val_bpb"] for r in B}
    edits = {}
    for name in sorted({r["variant"] for r in recs if r["id"].startswith("E")}):
        E = [r for r in recs if r["id"].startswith("E") and r["variant"] == name]
        e = np.array([r["val_bpb"] for r in E])
        d, lo, hi, se, df, p = welch(e, b)
        paired = np.array([r["val_bpb"] - bseed[r["seed"]] for r in E if r["seed"] in bseed])
        wins = np.mean([ei < bi for ei in e for bi in b])
        edits[name] = {
            "n": len(e), "mean": e.mean(), "sd": e.std(ddof=1) * MB,
            "diff": d * MB, "ci90": [lo * MB, hi * MB], "z": d / se, "df": df, "p": p,
            "established": p < 0.05 / 7,  # Bonferroni over the seven edits
            "runs_mbpb": [round((r["val_bpb"] - b.mean()) * MB, 1) for r in E],
            "paired_mean": paired.mean() * MB, "paired_sd": paired.std(ddof=1) * MB,
            "steps_mean": statistics.mean(r["num_steps"] for r in E),
            "p_single_run_beats_baseline": float(wins),
        }
    out["edits"] = edits
    out["baseline_steps_mean"] = float(sb.mean())

    # does night 1's steps-vs-score fit predict night 2's clock runs from their step counts?
    e0c = [r for r in e0 if r["id"][0] in "AB" and r["returncode"] == 0]
    fit = ols([r["num_steps"] for r in e0c], [r["val_bpb"] for r in e0c])
    pred = lambda v: fit["intercept"] + fit["slope"] * v
    out["e0_fit_predicts"] = {g: {"pred": float(np.mean([pred(r["num_steps"]) for r in R])), "obs": float(np.mean([r["val_bpb"] for r in R]))}
                              for g, R in (("A", A), ("B", B))}
    k = len(N) - len(seeds)  # within-seed degrees of freedom
    chi2_q = lambda z: k * (1 - 2 / (9 * k) + z * np.sqrt(2 / (9 * k))) ** 3  # Wilson-Hilferty, as in sd_interval
    w = np.sqrt(msw)
    out["within_sd_ci90"] = [w * np.sqrt(k / chi2_q(1.6449)) * MB, w * np.sqrt(k / chi2_q(-1.6449)) * MB]
    out["runs"] = [[r["id"], r["variant"], r["seed"], round(r["val_bpb"], 6), int(r["num_steps"])] for r in recs]

    (DIR / "analysis.json").write_text(json.dumps(out, indent=1, default=float))

    f = lambda v: f"{v:7.1f}"
    print("1. Clock arms (wall clock, this night)")
    for g in "AB":
        o = out["clock"][g]
        print(f"   {g}: n={o['n']} mean={o['mean']:.4f} SD={f(o['sd'])} mbpb (90% {o['sd_ci90'][0]:.0f}-{o['sd_ci90'][1]:.0f})"
              f"  steps {o['steps'][0]}-{o['steps'][2]} (mean {o['steps'][1]:.1f})  step-corrected SD={f(o['sd_step_corrected'])}")
    print(f"   p(A more spread than B) = {out['clock']['p_A_more_spread']:.3f};  slope {out['clock']['slope_mbpb_per_step']:.2f} mbpb/step;"
          f"  mean A-B = {out['clock']['mean_A_minus_B']:.1f} mbpb")
    print("\n2. Nested seeds, 306 fixed steps")
    for s, o in per.items():
        print(f"   seed {s:3d}: n={o['n']} mean={o['mean']:.4f} SD={f(o['sd'])}")
    n2 = out["nested"]
    print(f"   seed 42 SD {n2['sd42']:.1f} vs pooled within-seed SD of the others {n2['pooled_within_others']:.1f};"
          f" p(seed 42 more spread) = {n2['p_seed42_more_spread']:.3f}")
    print(f"   within-seed SD {n2['within_sd_all']:.1f}, between-seed SD {n2['between_sd']:.1f},"
          f" between share {n2['between_share_of_variance']:.0%}; F={n2['F']:.2f}, permutation p(seed effect)={n2['p_seed_effect']:.3f}")
    print(f"   E0 arm C (seed 42, 306 steps, last night): n={n2['e0_C']['n']} mean={n2['e0_C']['mean']:.4f} SD={n2['e0_C']['sd']:.1f}")
    print(f"\n3. Edits vs B (B mean {b.mean():.4f}, {sb.mean():.0f} steps; negative = better)")
    for name, o in sorted(edits.items(), key=lambda kv: kv[1]["diff"]):
        print(f"   {name:11s} n={o['n']} diff={f(o['diff'])} (90% {o['ci90'][0]:6.1f} to {o['ci90'][1]:6.1f})  z={o['z']:5.2f}"
              f"  paired={f(o['paired_mean'])}  SD={f(o['sd'])}  steps={o['steps_mean']:.0f}"
              f"  P(1 run beats 1 baseline)={o['p_single_run_beats_baseline']:.2f}  p={o['p']:.2g}{' *' if o['established'] else ''}")
    print("\n   * established: two-sided Welch p < 0.05/7")
    print("\n4. Night 1's steps fit (A+B) applied to night 2's step counts:")
    for g, o in out["e0_fit_predicts"].items():
        print(f"   {g}: predicted {o['pred']:.4f}, observed {o['obs']:.4f}")
    print(f"   within-seed SD 90% interval (df {len(N) - len(seeds)}): {out['within_sd_ci90'][0]:.1f}-{out['within_sd_ci90'][1]:.1f}")


if __name__ == "__main__":
    main()
