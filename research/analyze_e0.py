"""Numbers for Note 02 from the E0 runs. Run after e0_noise.py has finished:

    upstream-mlx/.venv/bin/python analyze_e0.py results/apple-m3-max-36gb-b16

Prints a summary and writes <results>/analysis.json, which the note's figures read.

1. Noise per arm: mean, SD with a 90% chi-square interval, step counts.
2. Mechanism: val_bpb against num_steps in the arms that stop on the wall clock (A, B).
3. Drift: val_bpb against run order, since a night of runs can heat the machine.
4. Null loop: the A runs are identical code, so a greedy loop over them in random
   order is a loop of null proposals. Count keeps and logged gain against Note 01's
   theory (H_{T+1} - 1 and sigma * e_{T+1}).
5. Acceptance rules on null proposals, simulated by resampling the A runs and, as a
   check, from a normal with the A arm's SD:
     greedy  - upstream autoresearch: keep if one run beats the best run so far
     rigor   - the MLX port's rigor.py: discard if run 1 >= best mean, else 3 runs and
               keep if bootstrap P(mean cand < mean best) >= 0.95
     welch   - same budget and fail-fast as rigor, but a one-sided Welch t test at 5%
   The bootstrap is computed exactly (all 27 x 27 resample pairs); rigor.py estimates
   the same probability with 20,000 draws.
6. Power: probability that each rule keeps a single real improvement of size d,
   in units of the A arm's SD, against a fresh incumbent.
"""
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(20261210)
T_NULL = 100          # proposals in a simulated null loop (about one night of autoresearch)
LOOPS = 4000          # simulated loops per rule
CONF = 0.95           # rigor.py default


def load(folder):
    recs = [json.loads(l) for l in (folder / "e0.jsonl").read_text().splitlines() if l.strip()]
    recs = [r for r in recs if r["returncode"] == 0 and r["val_bpb"] is not None]
    recs.sort(key=lambda r: r["started"])
    for i, r in enumerate(recs):
        r["order"] = i
    return recs


def curves(folder, rid):
    """Per-step training loss from a run log."""
    txt = (folder / "logs" / f"{rid}.log").read_text().replace("\r", "\n")
    return [float(m) for m in re.findall(r"step \d+ \([\d.]+%\) \| loss: ([\d.]+)", txt)]


def mad_sd(v):
    """SD estimated from the median absolute deviation (robust to a few bad runs)."""
    v = np.asarray(v)
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def boot_sd_ci(v, n=20000, level=0.90):
    v = np.asarray(v)
    sds = RNG.choice(v, size=(n, len(v)), replace=True).std(axis=1, ddof=1)
    return [float(x) for x in np.quantile(sds, [(1 - level) / 2, 1 - (1 - level) / 2])]


def sd_interval(v, level=0.90):
    """Chi-square interval for an SD from n normal draws (scipy-free: Wilson-Hilferty)."""
    n = len(v)
    s = statistics.stdev(v)
    k = n - 1
    z = 1.6448536269514722 if level == 0.90 else 1.959963984540054

    def chi2_q(p_z):
        return k * (1 - 2 / (9 * k) + p_z * math.sqrt(2 / (9 * k))) ** 3

    lo = s * math.sqrt(k / chi2_q(z))
    hi = s * math.sqrt(k / chi2_q(-z))
    return s, lo, hi


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    b = ((x - xm) * (y - ym)).sum() / sxx
    a = ym - b * xm
    res = y - a - b * x
    se = math.sqrt((res ** 2).sum() / (len(x) - 2) / sxx)
    r = np.corrcoef(x, y)[0, 1]
    return {"slope": b, "intercept": a, "se": se, "r": r, "r2": r * r, "n": len(x)}


def expected_max_normal(n):
    """E[max of n iid N(0,1)] by numerical integration (as in Note 01)."""
    x = np.linspace(-9, 9, 20001)
    phi = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    dens = n * phi * Phi ** (n - 1)
    return float(np.trapezoid(x * dens, x))


def harmonic(n):
    return sum(1 / k for k in range(1, n + 1))


# ---------- acceptance rules ----------
IDX27 = np.array(list(itertools.product(range(3), repeat=3)))  # all ordered resamples of 3


def p_better_exact(best, cand):
    """Exact bootstrap P(mean(cand) < mean(best)) for 3 vs 3 samples."""
    mb = np.asarray(best)[IDX27].mean(1)
    mc = np.asarray(cand)[IDX27].mean(1)
    return float((mc[:, None] < mb[None, :]).mean())


def _t_cdf(t, df):
    x = np.linspace(0, t, 4001)
    dens = (1 + x * x / df) ** (-(df + 1) / 2)
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    return 0.5 + c * np.trapezoid(dens, x)


def _t_crit_exact(df, alpha=0.05):
    lo, hi = 0.0, 60.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _t_cdf(mid, df) < 1 - alpha else (lo, mid)
    return (lo + hi) / 2


# one-sided 5% critical values on a df grid, interpolated in log df (Welch df for 3 vs 3 lies in [2, 4])
DF_GRID = np.exp(np.linspace(math.log(1.0), math.log(200.0), 400))
TC_GRID = np.array([_t_crit_exact(d) for d in DF_GRID])


def t_crit(df):
    return float(np.interp(math.log(df), np.log(DF_GRID), TC_GRID))


def welch_better(best, cand):
    b, c = np.asarray(best), np.asarray(cand)
    vb, vc = b.var(ddof=1) / len(b), c.var(ddof=1) / len(c)
    if vb + vc == 0:
        return c.mean() < b.mean()
    t = (b.mean() - c.mean()) / math.sqrt(vb + vc)
    df = (vb + vc) ** 2 / (vb ** 2 / (len(b) - 1) + vc ** 2 / (len(c) - 1))
    return t > t_crit(df)


def run_loop(rule, draw, T, effects=None):
    """One loop of T proposals. draw(k) returns k null measurements (lower is better).
    effects[t] is the true change of proposal t (added to its measurements); a kept
    change carries its effect into the incumbent. Returns keeps, logged gain, true gain, runs."""
    true = 0.0
    keeps, runs = 0, 0
    if rule == "greedy":
        best = draw(1)[0]
        start, runs = best, 1
        for t in range(T):
            e = effects[t] if effects is not None else 0.0
            v = true + e + draw(1)[0]
            runs += 1
            if v < best:
                best, true, keeps = v, true + e, keeps + 1
        return keeps, start - best, -true, runs
    best = draw(3)
    start, runs = best.mean(), 3
    for t in range(T):
        e = effects[t] if effects is not None else 0.0
        v1 = true + e + draw(1)[0]
        runs += 1
        if v1 >= best.mean():
            continue
        cand = np.concatenate([[v1], true + e + draw(2)])
        runs += 2
        ok = p_better_exact(best, cand) >= CONF if rule == "rigor" else welch_better(best, cand)
        if ok:
            # rigor.py's best is the kept entry with the lowest mean; the kept code carries its effect
            keeps, true = keeps + 1, true + e
            if cand.mean() < best.mean():
                best = cand
    return keeps, start - best.mean(), -true, runs


def null_rules(draw, sd, T=T_NULL, loops=LOOPS):
    out = {}
    for rule in ("greedy", "rigor", "welch"):
        k, g, r = [], [], []
        for _ in range(loops):
            keeps, logged, _, runs = run_loop(rule, draw, T)
            k.append(keeps)
            g.append(logged / sd)
            r.append(runs)
        out[rule] = {"keeps": float(np.mean(k)), "keeps_se": float(np.std(k) / math.sqrt(loops)),
                     "share_loops_any_keep": float(np.mean(np.array(k) > 0)),
                     "logged_gain_sd": float(np.mean(g)), "runs_per_proposal": float((np.mean(r)) / T)}
    return out


def first_comparison_false_keep(draw, n=200000):
    """P(keep) for one null candidate against a fresh 3-run incumbent (rigor and welch),
    or a fresh 1-run incumbent (greedy)."""
    res = {"greedy": 0.5}
    kr = kw = 0
    for _ in range(n):
        best, c1 = draw(3), draw(1)[0]
        if c1 >= best.mean():
            continue
        cand = np.concatenate([[c1], draw(2)])
        kr += p_better_exact(best, cand) >= CONF
        kw += welch_better(best, cand)
    res["rigor"], res["welch"] = kr / n, kw / n
    return res


def power(draw_norm, ds, n=20000):
    """P(keep) for one candidate with true improvement d (in SD units), fresh incumbent."""
    out = {r: [] for r in ("greedy", "rigor", "welch")}
    for d in ds:
        g = r_ = w = 0
        for _ in range(n):
            best = draw_norm(3)
            cand = draw_norm(3) - d
            g += cand[0] < best[0]
            if cand[0] < best.mean():
                r_ += p_better_exact(best, cand) >= CONF
                w += welch_better(best, cand)
        out["greedy"].append(g / n)
        out["rigor"].append(r_ / n)
        out["welch"].append(w / n)
    return out


def main():
    folder = Path(sys.argv[1])
    recs = load(folder)
    arms = {g: [r for r in recs if r["id"][0] == g] for g in "ABC"}
    res = {"n_runs": len(recs), "machine": {k: recs[0].get(k) for k in ("chip", "ram_gb", "macos", "mlx", "upstream", "device_batch")},
           "runs": [{k: r[k] for k in ("id", "seed", "fixed_steps", "val_bpb", "num_steps", "training_seconds", "total_seconds", "peak_vram_mb", "order", "started")} for r in recs]}

    print(f"{len(recs)} runs on {res['machine']['chip']} {res['machine']['ram_gb']} GB, batch {res['machine']['device_batch']}")
    res["arms"] = {}
    for g, rs in arms.items():
        v = [r["val_bpb"] for r in rs]
        st = [r["num_steps"] for r in rs]
        if len(v) < 2:
            continue
        s, lo, hi = sd_interval(v)
        res["arms"][g] = {"n": len(v), "mean": statistics.mean(v), "sd": s, "sd_lo90": lo, "sd_hi90": hi,
                          "min": min(v), "max": max(v), "range": max(v) - min(v),
                          "steps_min": min(st), "steps_max": max(st), "steps_median": statistics.median(st),
                          "train_s_mean": statistics.mean(r["training_seconds"] for r in rs),
                          "wall_s_mean": statistics.mean(r["total_seconds"] for r in rs)}
        a = res["arms"][g]
        a["mad_sd"] = mad_sd(v)
        a["boot_sd_lo90"], a["boot_sd_hi90"] = boot_sd_ci(v)
        a["skew"] = float(((np.asarray(v) - np.mean(v)) ** 3).mean() / np.std(v) ** 3)
        print(f"   robust sd {a['mad_sd']*1000:.1f} mbpb, bootstrap 90% {a['boot_sd_lo90']*1000:.1f}-{a['boot_sd_hi90']*1000:.1f}, skew {a['skew']:.2f}")
        print(f"{g}: n={a['n']} mean={a['mean']:.4f} sd={s*1000:.2f} mbpb (90% {lo*1000:.2f}-{hi*1000:.2f}) "
              f"range={a['range']*1000:.1f} steps {a['steps_min']:.0f}-{a['steps_max']:.0f}")

    # sensitivity: drop A2, which ran while the machine was in use (247 steps instead of about 298)
    a_wo = [r["val_bpb"] for r in arms["A"] if r["id"] != "A2"]
    res["A_without_A2"] = {"n": len(a_wo), "sd": statistics.stdev(a_wo), "mean": statistics.mean(a_wo), "mad_sd": mad_sd(a_wo)}
    print(f"A without A2: sd {res['A_without_A2']['sd']*1000:.1f} mbpb, mean {res['A_without_A2']['mean']:.4f}")

    # early divergence: does the loss at step k already predict the final val_bpb?
    cv = {r["id"]: curves(folder, r["id"]) for r in recs}
    res["curves_every5"] = {k: [round(x, 4) for x in c[::5]] + [round(c[-1], 4)] for k, c in cv.items()}
    res["early"] = {}
    for k in (5, 10, 25, 50, 100, 200):
        ids = [r for r in recs if len(cv[r["id"]]) > k]
        x = [cv[r["id"]][k] for r in ids]
        y = [r["val_bpb"] for r in ids]
        res["early"][k] = {"r": float(np.corrcoef(x, y)[0, 1]), "loss_sd": float(np.std(x, ddof=1))}
        print(f"loss at step {k:3d}: sd {res['early'][k]['loss_sd']:.4f}, corr with val_bpb {res['early'][k]['r']:.2f}")

    # mechanism and drift
    timed = arms["A"] + arms["B"]
    if len(timed) > 3:
        res["steps_fit_AB"] = ols([r["num_steps"] for r in timed], [r["val_bpb"] for r in timed])
        res["steps_fit_A"] = ols([r["num_steps"] for r in arms["A"]], [r["val_bpb"] for r in arms["A"]])
        f = res["steps_fit_AB"]
        print(f"A+B val_bpb ~ steps: slope {f['slope']*1000:.2f} ± {f['se']*1000:.2f} mbpb/step, r2 {f['r2']:.2f}")
    for g, rs in arms.items():
        if len(rs) > 3:
            res.setdefault("drift", {})[g] = ols([r["order"] for r in rs], [r["val_bpb"] for r in rs])
            res["drift"].setdefault(g + "_steps", ols([r["order"] for r in rs], [r["num_steps"] for r in rs]))
            d = res["drift"][g]
            print(f"drift {g}: {d['slope']*1000:.3f} ± {d['se']*1000:.3f} mbpb per run")

    A = np.array([r["val_bpb"] for r in arms["A"]])
    sdA = float(A.std(ddof=1))

    # 4. reorder the A runs as a null loop
    T = len(A) - 1
    perm_keeps, perm_gain = [], []
    for _ in range(20000):
        x = RNG.permutation(A)
        best, keeps = x[0], 0
        for v in x[1:]:
            if v < best:
                best, keeps = v, keeps + 1
        perm_keeps.append(keeps)
        perm_gain.append((x[0] - best) / sdA)
    res["reorder"] = {"T": T, "keeps": float(np.mean(perm_keeps)), "theory_keeps": harmonic(T + 1) - 1,
                      "logged_gain_sd": float(np.mean(perm_gain)), "theory_gain_sd": expected_max_normal(T + 1) - 0,
                      "logged_gain_mbpb": float(np.mean(perm_gain)) * sdA * 1000}
    # Note 01's gain formula is relative to the starting score, i.e. E[x0 - min] = e_{T+1} * sigma
    r = res["reorder"]
    print(f"reorder A as a null loop (T={T}): keeps {r['keeps']:.2f} (theory {r['theory_keeps']:.2f}), "
          f"logged gain {r['logged_gain_sd']:.2f} SD (theory {r['theory_gain_sd']:.2f})")

    # theory at T = 100 for the headline
    res["theory_T100"] = {"keeps": harmonic(T_NULL + 1) - 1, "gain_sd": expected_max_normal(T_NULL + 1),
                          "gain_mbpb": expected_max_normal(T_NULL + 1) * sdA * 1000}

    # 5. rules on null proposals
    def draw_emp(k):
        return RNG.choice(A, size=k, replace=True) - A.mean()

    def draw_norm(k):
        return RNG.normal(0, sdA, size=k)

    res["first_comparison"] = {"empirical": first_comparison_false_keep(draw_emp, 100000),
                               "normal": first_comparison_false_keep(draw_norm, 100000)}
    res["null_rules"] = {"empirical": null_rules(draw_emp, sdA), "normal": null_rules(draw_norm, sdA)}
    for src in ("empirical", "normal"):
        fc = res["first_comparison"][src]
        print(f"[{src}] one null candidate vs fresh incumbent: rigor keeps {fc['rigor']:.3f}, welch {fc['welch']:.3f}")
        for rule, x in res["null_rules"][src].items():
            print(f"[{src}] {rule:6s}: {x['keeps']:.2f} keeps / {T_NULL} null proposals, "
                  f"{x['share_loops_any_keep']*100:.0f}% of loops keep >=1, logged gain {x['logged_gain_sd']:.2f} SD, "
                  f"{x['runs_per_proposal']:.2f} runs/proposal")

    # 6. power
    ds = [0.25, 0.5, 1, 1.5, 2, 3, 4]

    def draw_unit(k):
        return RNG.normal(0, 1, size=k)
    res["power"] = {"d_sd": ds, **power(draw_unit, ds)}
    for rule in ("greedy", "rigor", "welch"):
        print(f"power {rule:6s}: " + "  ".join(f"{d}σ:{p:.2f}" for d, p in zip(ds, res["power"][rule])))

    # the port's own logged gains, for scale (M4 Max, from upstream results.tsv)
    res["sd_A_mbpb"] = sdA * 1000
    (folder / "analysis.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {folder / 'analysis.json'}")


if __name__ == "__main__":
    main()
