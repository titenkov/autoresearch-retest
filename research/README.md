# Autoresearch audit (Note 02)

This is the experiment behind Eirnor's research note 02. Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) loop keeps any `train.py` edit whose single 5-minute run beats the best `val_bpb` so far. Note 01 ([Improvements from nothing](https://eirnor.com/research/improvements-from-nothing)) showed that a greedy keep rule on noisy scores piles up "improvements" even when nothing changes. Note 02 asks how many of autoresearch's kept changes are real.

[PLAN.md](PLAN.md) has the full design (E0–E4), the reasoning behind it and the prior work. This README covers how to run it.

The code, every run and both notes are also published at [github.com/titenkov/autoresearch-retest](https://github.com/titenkov/autoresearch-retest), next to `retest.py`, a one-file tool for re-testing kept changes. Copy changes here to that repository's `research/` folder when this experiment moves on.

## Where it stands (17 December 2026)

- **E0 is done.** 90 runs (30 per arm) on an Apple M3 Max, 36 GB, batch 16, overnight 10–11 December. Results in `results/apple-m3-max-36gb-b16/` (`e0.jsonl`, logs, `analysis.txt`, `analysis.json`) and `e0_console.log`.
- **Result:** SD of `val_bpb` for unchanged code is 52.9 mbpb (arm A), 24.9 with different seeds (B) and 33.3 with a fixed step count (C). Identical runs diverge from rounding in the first 50 steps; seeds add nothing beyond that; the clock adds outliers (first run after a pause got 326 and 319 steps). `rigor.py` keeps 12% of null edits in one comparison (nominal 5%).
- **Note 02, “Run it again”, is drafted** from E0 and night 2: `note/index.src.html`, built by `note/build_note.py` into `public/research-notes/run-it-again/` (route `/research/run-it-again`). It leads with the re-test of seven claimed improvements; E0 and the nested seeds explain the noise. Run A2 overlapped with use of the machine (247 steps); it is kept and reported.
- The 16 GB M1 attempt is kept in `results/m1-16gb-b16-swapping/` for the record.
- **Night 2 (12–13 December) is done:** `night2.py`, 116 runs plus warm-ups, 19:38–07:08. Results in `results/apple-m3-max-36gb-b16/night2/` (`runs.jsonl`, logs, `analysis.txt`, `analysis.json`), `night2_console.log` and `night2_power.log`. The machine ran about 25% slower than on night 1 (about 240 steps per clock run instead of 300), so its clock runs are not comparable with E0's. Comparisons within the night hold: conditions were interleaved in shuffled rounds. Two clock runs made on a 60 W charger or while fast-charging are set aside in `runs_excluded_*.jsonl`.
  - Seed 42 is not unusual: its within-seed SD at fixed steps is 25 mbpb against 23 for five other seeds (p = 0.37). Seeds do matter, though: between-seed SD 20 mbpb, 41% of the variance at fixed steps (permutation p = 0.001). This corrects E0's reading that seeds add nothing.
  - Clean A and B: SD 50 and 46 mbpb, no difference (p = 0.27). Steps ranged 210–253 and cost 2.7 mbpb a step; corrected for steps, the SDs are 36 and 26.
  - Edits against B (8 runs each, negative = better): SiLU −114, matrix LR 0.02 −113, no logit cap −82 (partly speed: 279 steps against 240) — all |z| > 4. Undoing "halve the batch" +265 (z 9.7). 3x MLP −20, warmdown 0.7 +27 and weight decay 0.1 +40 cannot be told from zero. So the published LR keep is reversed in the final config, and three of the five README wins do not reproduce as tested here.
- **Night 3 (16–17 December) is done:** `night3.py`, 80 runs plus 2 warm-ups, 22:41–05:39, all at fixed steps, pre-registered in PLAN.md (with the outcome recorded there). Results in `results/apple-m3-max-36gb-b16/night3/` and `night3_console.log`.
  - No logit cap at equal steps: +4 mbpb [−31, +40], so its gain was speed. Longer decay +77 (established) and weight decay 0.1 +59 (p = 0.0073) are harmful. LR 0.04 vs 0.02: +87 at depth 4, +21 [−11, +53] at depth 8, so the original keep was most likely noise.
  - Paper 1 (`paper/`) carries these results as its section 4.
- E1–E4 have no scripts yet. E0 says single runs on this Mac resolve only large changes (about 13 runs a side for a 1σ gain), which bears on the machine decision at the end of PLAN.md.

## Run E0 on another Apple Silicon Mac

You need an Apple Silicon Mac with 32 GB or more, if possible. An M4 Max peaked at 20.7 GB on this model. You also need Python 3.10–3.13 (`brew install python@3.11`), about 1 GB of disk for data, and about 3.5 hours.

```bash
cd experiments/autoresearch-audit
./setup.sh                                        # clone pinned upstream, venv, data + tokenizer
upstream-mlx/.venv/bin/python e0_noise.py --dry   # show machine info and the train.py patch
caffeinate -i upstream-mlx/.venv/bin/python e0_noise.py 2>&1 | tee -a e0_console.log
```

- `caffeinate -i` keeps the Mac awake. Plug it in, quit heavy apps and leave it alone: background load is exactly the timing noise being measured, so do not add more of it.
- The first 3 runs (A1–A3) set the step count for arm C. If A1 reaches fewer than 30 steps, the script stops: the machine is swapping. Delete that results folder, then either free memory or rerun with `--device-batch 8`. That gives the same optimizer batch with less memory, but it is slower.
- The script can be resumed. If it is interrupted, run the same command again and it skips the runs it already has.
- Results go to `results/<chip>-<RAM>gb-b<batch>/`: `e0.jsonl` (one record per run, with machine info, mlx version and upstream commit) plus one log per run. At the end the script prints the mean and SD for arms A, B and C.
- Use the default `--device-batch 16` unless it swaps. Whatever you choose, keep the same machine and batch size for all later experiments (E1–E3).

## Analysis and the note

```bash
upstream-mlx/.venv/bin/python analyze_e0.py results/apple-m3-max-36gb-b16   # numbers, analysis.json
python3 art_note02.py results/apple-m3-max-36gb-b16 note                      # stipple plates (needs Pillow)
python3 note/build_note.py                                                     # writes the page under public/
```

Night 2:

```bash
caffeinate -ims upstream-mlx/.venv/bin/python night2.py      # about 10.5 h, resumable
upstream-mlx/.venv/bin/python analyze_night2.py              # prints and writes night2/analysis.json
```

Night 3:

```bash
caffeinate -ims upstream-mlx/.venv/bin/python night3.py      # about 7 h
upstream-mlx/.venv/bin/python analyze_night3.py              # prints and writes night3/analysis.json
```

## When it finishes

Commit `results/<that folder>/` and `e0_console.log`. Then read the three SDs:

- **A vs C:** the gap is the noise the wall-clock budget adds. C fixes the step count, so it removes timing from the noise.
- **B vs A:** how much the initialisation seed adds.
- **Go/no-go:** if the A arm's σ is so large that no plausible single change would clear it, E1–E3 need a rented GPU instead.

## Files

- `e0_noise.py`: the E0 runner. It patches a copy of upstream `train.py` into `variants/`: an env-var seed, an optional fixed step count, and the device batch size. Upstream itself is never edited.
- `setup.sh`: one-time setup. It is safe to re-run.
- `requirements.txt`: the exact package versions used so far (mlx 0.32.5).
- `PLAN.md`: the design, open decisions and citations.
- `upstream-mlx/` and `variants/`: generated, git-ignored.
