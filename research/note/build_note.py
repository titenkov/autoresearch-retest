"""Build Note 02 into public/research-notes/run-it-again/index.html.

    python3 experiments/autoresearch-audit/note/build_note.py

Inputs: index.src.html (text and charts), hero.webp and plate.webp (from art_note02.py),
the E0 and night-2 analysis.json files, and Note 01's stylesheet, so both notes share one theme.
"""
import base64
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = HERE.parent / "results" / "apple-m3-max-36gb-b16" / "analysis.json"
NIGHT2 = HERE.parent / "results" / "apple-m3-max-36gb-b16" / "night2" / "analysis.json"
NOTE01 = REPO / "public" / "research-notes" / "improvements-from-nothing" / "index.html"
OUT = REPO / "public" / "research-notes" / "run-it-again" / "index.html"

# Each edit as the claimed improvement: undone keeps are flipped, so negative always means the claim helps.
CLAIMS = [  # (edit, label, claimed by, flip)
    ("batch2e17", "Halve the batch", "log, −78", True),
    ("silu", "SiLU activation", "README", False),
    ("nocap", "No logit cap", "README", False),
    ("mlp3x", "3× MLP", "README", False),
    ("warmdown07", "Longer LR decay", "README", False),
    ("wd01", "Weight decay 0.1", "README", False),
    ("mlr002", "Matrix LR 0.04", "log, −55", True),
]


def night2_data(n):
    edits = []
    for key, label, src, flip in CLAIMS:
        e, sg = n["edits"][key], -1 if flip else 1
        lo, hi = sorted((sg * e["ci90"][0], sg * e["ci90"][1]))
        eff = sg * e["diff"]
        verdict = ("Holds" if eff < 0 else "Reversed") if e["established"] else "Unclear"
        edits.append({"label": label, "src": src, "eff": round(eff, 1), "lo": round(lo, 1), "hi": round(hi, 1),
                      "runs": [sg * v for v in e["runs_mbpb"]], "verdict": verdict,
                      "steps": n["baseline_steps_mean"] if flip else e["steps_mean"],
                      "win": 1 - e["p_single_run_beats_baseline"] if flip else e["p_single_run_beats_baseline"]})
    runs = n["runs"]
    seeds = []
    for sd, o in n["nested"]["per_seed"].items():
        v = [r[3] for r in runs if r[0].startswith("N") and r[2] == int(sd)]
        seeds.append({"seed": int(sd), "mean": o["mean"], "sd": o["sd"], "runs": v})
    clock = [[r[0], r[3], r[4]] for r in runs if r[0][0] in "AB"]
    return {"edits": edits, "seeds": seeds, "n2clock": clock}


def data_uri(name):
    return "data:image/webp;base64," + base64.b64encode((HERE / name).read_bytes()).decode()


def note_data(a):
    runs = sorted(a["runs"], key=lambda r: r["order"])
    arms = {g: {"n": x["n"], "mean": x["mean"], "sd": x["sd"], "lo": x["boot_sd_lo90"], "hi": x["boot_sd_hi90"],
                "smin": int(x["steps_min"]), "smax": int(x["steps_max"])} for g, x in a["arms"].items()}
    # spread of the training loss across runs at every 5th step, up to the shortest run
    cv = a["curves_every5"]
    n = min(len(c) - 1 for c in cv.values())  # last entry of each curve is the final step, not a 5th step
    div = {"steps": [5 * j for j in range(n)]}
    for g in "ABC":
        ids = [k for k in cv if k[0] == g]
        col = []
        for j in range(n):
            xs = [cv[k][j] for k in ids]
            m = sum(xs) / len(xs)
            col.append(round((sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5, 6))
        div[g] = col
    early = a["early"]
    corr = {"k": [int(k) for k in early], "r": [round(early[k]["r"], 3) for k in early]}
    f = a["steps_fit_AB"]
    nr, fc, pw = a["null_rules"]["normal"], a["first_comparison"]["normal"], a["power"]
    rules = {k: {"runs": nr[k]["runs_per_proposal"], "one": fc[k], "keeps": nr[k]["keeps"],
                 "any": nr[k]["share_loops_any_keep"], "gain": nr[k]["logged_gain_sd"]} for k in nr}
    power = {"d": [0] + pw["d_sd"], **{k: [fc[k]] + pw[k] for k in ("greedy", "rigor", "welch")}}
    return {"runs": [[r["id"], round(r["val_bpb"], 6), int(r["num_steps"])] for r in runs], "arms": arms,
            "div": div, "corr": corr, "fit": {"a": f["intercept"], "b": f["slope"]}, "rules": rules,
            "power": power, "sd": a["sd_A_mbpb"]}


def main():
    src = (HERE / "index.src.html").read_text()
    style = re.search(r"<style>\n(.*?)</style>", NOTE01.read_text(), re.S).group(1).rstrip("\n")
    data = note_data(json.loads(RESULTS.read_text())) | night2_data(json.loads(NIGHT2.read_text()))
    data = json.dumps(data, separators=(",", ":"))
    html = (src.replace("{{NOTE01_STYLE}}", style).replace("{{DATA}}", data)
               .replace("{{HERO}}", data_uri("hero.webp")).replace("{{PLATE}}", data_uri("plate.webp")))
    assert "{{" not in html, "unfilled placeholder"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT.relative_to(REPO)} ({len(html) // 1024} KB)")


if __name__ == "__main__":
    main()
