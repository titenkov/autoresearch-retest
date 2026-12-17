# autoresearch-retest

Re-run what your autoresearch loop kept, and see what survives.

[autoresearch](https://github.com/karpathy/autoresearch) keeps an edit to `train.py` when a single 5-minute run beats the best run so far. A single run is a noisy measurement. On an Apple M3 Max, running the same script again moves `val_bpb` by 25 to 50 thousandths of a bit per byte (mbpb), which is as large as many of the changes the loop keeps. So a night's log of kept changes is a mix of real gains, luck and changes that stopped helping once others were stacked on top.

`retest.py` trains several versions of `train.py` many times each, interleaved in shuffled rounds. It reports each version's effect against a baseline with an interval and a verdict. It is one file, standard library only, and works with both [karpathy/autoresearch](https://github.com/karpathy/autoresearch) (PyTorch/CUDA) and [trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx) (Apple Silicon).

The method and the findings below are from Eirnor research note 02, [Run it again](https://eirnor.com/research/run-it-again).

## What we found

We re-ran seven improvements that the MLX port reports: two keeps from its published log and five changes its README lists as repeated wins. Each ran 8 times against 12 baseline runs.

| Change | Source | Effect, mbpb | 90% interval | One run wins | Verdict |
|---|---|---:|---|---:|---|
| Halve the batch | log, −78 | −265 | −314 to −216 | 100% | holds |
| SiLU activation | README | −114 | −142 to −85 | 100% | holds |
| No logit cap | README | −82 | −116 to −48 | 90% | holds, but through speed alone (night 3) |
| 3× MLP | README | −21 | −65 to +24 | 60% | unclear |
| Longer LR decay | README | +27 | −6 to +61 | 30% | unclear |
| Weight decay 0.1 | README | +41 | −1 to +82 | 28% | unclear |
| Matrix LR 0.04 | log, −55 | +113 | +79 to +146 | 2% | **reversed** |

Negative is better. "One run wins" is how often a single run with the change beats a single run without it, which is the comparison autoresearch makes. The learning-rate change was kept when the model was twice as deep. In the current script it hurts. The loop never re-tests old keeps, so its log still shows the old gain.

A third night (80 runs, all at a fixed step count so that speed cannot enter the score, pre-registered in `research/PLAN.md`) settled most of the open questions:

- **No logit cap:** +4 mbpb at equal steps (−31 to +40). Its whole gain under the clock was speed: without the cap, the same number of steps takes 13% less time on this machine.
- **Longer LR decay and weight decay 0.1:** harmful, +77 and +59 mbpb.
- **3× MLP:** no measurable effect.
- **Matrix LR 0.04:** at depth 8, where the port kept it, it is no better than 0.02 (+21, −11 to +53), which rules out the 55 mbpb gain the port logged. The keep was most likely a lucky run, and the later switch to depth 4 made it costly (+87).

Where the noise comes from, from 206 runs over two nights:

- **Rounding in GPU arithmetic:** about 23 mbpb (SD). Runs with the same seed start identical and come apart within 50 steps.
- **The seed:** about 20 to 22 mbpb more. A fixed seed does not make runs repeatable. It only ties every comparison to one draw of the initial weights.
- **The 5-minute clock:** from almost nothing to 38 mbpb, depending on the machine's state that night. Each optimiser step was worth 2 to 3 mbpb, and a slow, hot night varied the step count three times as much as a calm one. At a fixed step count, the same code gave the same average on both nights although the machine ran a quarter slower on the second.

## Use it

Run it inside the autoresearch checkout you already have, with its data prepared (`prepare.py` done):

```bash
# versions are name=git-ref (any commit with a train.py) or name=path/to/train.py; the first is the baseline
python retest.py run --repo ~/autoresearch --runs 8 --fixed-steps 300 \
    start=<first commit> final=HEAD undo_silu=<commit or file>

python retest.py report results/
```

- **`--fixed-steps N`** (recommended) stops training after N optimiser steps, with the learning-rate schedule following the step count instead of the clock. Pick N close to what a normal run reaches. Without it, the 5-minute clock is kept, each run's step count is logged and the report gives the score cost of a lost step. Under the clock, a change that makes training faster scores as a better model. That is what autoresearch is designed to reward, but measure speed separately if you want to know which one you got.
- **`--runs`** is per version. Round *r* uses seed `seed0 + r` for every version, so versions are paired by seed and the seed varies across rounds.
- The run is **resumable**: run the same command again and it skips finished runs. Each start begins with one uncounted warm-up run, because a cool chip gives the first run extra steps.
- Interpreter: `<repo>/.venv/bin/python` if it exists, otherwise pass `--python`.
- Nothing in your repo is changed. Patched copies of `train.py` go to `results/versions/`: the seed comes from `RETEST_SEED`, and with `--fixed-steps` the step count from `RETEST_STEPS`. Use `--dry` to see them and the plan without training.

### What to re-test

- **A night's result:** the starting commit against the final one.
- **Each kept change in the final stack:** for every keep, a version of the final `train.py` with that one change undone. This is how a reversed keep shows up. Comparing a change only with its parent does not catch it.
- **A change you plan to build on:** the change against its parent, before you stack more on top.

### How many runs

To detect an effect of size *d* with a one-sided 5% test and 80% power, each side needs about 12.4 × (σ / *d*)² runs, where σ is the run-to-run SD. Measure σ first: the baseline's SD is the first line of the report.

| σ (run-to-run SD) | to detect 100 mbpb | 50 mbpb | 25 mbpb |
|---:|---:|---:|---:|
| 25 mbpb | 2 | 4 | 13 |
| 50 mbpb | 4 | 13 | 50 |

Never use fewer than 2 runs a side. At 5 to 6 minutes a run, 8 runs of 8 versions fill a night.

### Keep the measurement clean

- Leave the machine alone. Background load costs steps, and lost steps cost score.
- On a laptop, use a charger that can power the GPU and charge the battery at the same time. On a 60 W charger, or while fast-charging, our runs lost 20% of their steps. The battery state is logged with every run.
- Prefer `--fixed-steps`. It makes the score independent of how fast the machine happens to be.

## Reading the report

```
| version | runs | effect, mbpb | 90% interval | p | one run wins | steps | verdict |
```

- **effect:** mean `val_bpb` of the version minus the baseline's, in mbpb. Negative is better.
- **90% interval:** Welch interval for that difference.
- **verdict:** `better` or `worse` when the two-sided Welch p is below 0.05 divided by the number of versions (Bonferroni), otherwise `unclear`. An unclear verdict means the effect is smaller than the test can resolve with these runs, not that it is zero.
- **one run wins:** share of all pairs in which one run of the version beats one baseline run. A change that does nothing wins half the time.

## Data

`data/` holds every run behind the note, on an Apple M3 Max, 36 GB, with autoresearch-mlx at commit 766a25f and mlx 0.32.5:

- `runs_night1.csv`: 90 runs of the unchanged script on 10–11 December 2026. A: seed 42 under the clock. B: seeds 1–30. C: seed 42 at 306 fixed steps.
- `runs_night2.csv`: 116 runs plus warm-ups on 12–13 December. Clean reruns of A and B, six seeds × six repeats at 306 steps, and the re-test. The machine ran about a quarter slower than on night 1.
- `runs_night3.csv`: 80 runs plus 2 warm-ups on 16–17 December. Eight versions × ten seeds (101–110) at fixed steps: 306 at depth 4, 45 at depth 8.
- `note02-retest/`: the re-test in this tool's format. `python retest.py report data/note02-retest` reproduces the table above. The versions are described in its `meta.json`; two are kept changes undone, so their sign is flipped relative to the table above.

## The research behind it

Everything behind the note is in this repository, so the findings can be checked and the experiment continued.

- **`article/run-it-again.html`:** Note 02 as published, as one self-contained page with its charts and figures. Open it in a browser. The live version is at [eirnor.com](https://eirnor.com/research/run-it-again).
- **`article/improvements-from-nothing.html`:** Note 01, the theory the experiment tests. It shows why a greedy keep rule on noisy scores piles up "improvements" even when nothing changes.
- **`research/README.md`:** where the experiment stands, and how to run each night and rebuild the analysis.
- **`research/PLAN.md`:** the full design (experiments E0–E4), the reasoning behind it, prior work and open decisions.
- **Code:**
  - `research/e0_noise.py` (night 1), `research/night2.py` (night 2) and `research/night3.py` (night 3) are the overnight runners.
  - `analyze_e0.py`, `analyze_night2.py` and `analyze_night3.py` hold the statistics.
  - `note/` holds the note's source and build script. `art_note02.py` draws the plates.
- **`research/results/`:**
  - every run as JSON lines, with machine details, plus one training log per run;
  - the analysis output (`analysis.txt`, `analysis.json`);
  - the runs set aside before analysis, with their logs;
  - an abandoned attempt on a 16 GB M1 that ran out of memory.

  The console and power logs of each night are in `research/` itself. The CSVs in `data/` are flattened from these files.

`research/` is a copy of `experiments/autoresearch-audit/` in the site's repository, and its README assumes that layout: run its commands from inside `research/`. `note/build_note.py` writes the page into the site's `public/` folder, so it only works there.

## Cite

P. Titenkov. Run it again. Eirnor research note 02, December 2026. https://eirnor.com/research/run-it-again

## Licence

MIT. See [LICENSE](LICENSE).
