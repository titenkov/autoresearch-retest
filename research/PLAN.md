# Note 02: how many of autoresearch's improvements are real?

Decided 8 December 2026. Note 03 will be the Norwegian-statistics forecasting note (option #4 in `docs/next-publications.md`).

## Status, 11 December 2026

- E0 done on an Apple M3 Max, 36 GB (see README). σ_A = 52.9 mbpb, σ_B = 24.9, σ_C = 33.3. The timing hypothesis is only partly supported: fixing steps cuts the SD from 53 to 33, and most of what remains is GPU nondeterminism amplified in the first 50 steps.
- E4 done as a simulation from E0 (in `analyze_e0.py`): rigor.py keeps 12.2% of null edits in one comparison, about 1.05 per 100 null proposals; a Welch test on the same runs keeps 4.0% but has 22% power at 1σ.
- Note 02 drafted from E0 + E4. E1–E3 (real agent loop, re-test, null loop) remain for a follow-up.

## Night 2, 12–13 December 2026 (`night2.py`)

Follow-ups after reviewing the E0 draft: the headline σ_A depends on the disturbed run A2, and σ_A > σ_B cannot hold if seed 42 is a typical seed (the across-seed spread already contains each seed's own noise). The note also lacked any re-test of real kept changes.

- A, B rerun cleanly: 12 runs each, wall clock, balanced shuffled order, warm-up run W0 excluded.
- Nested seeds: seeds 42 and 51–55, 6 repeats each, at 306 fixed steps. The within-seed SD of seed 42 against the other five answers whether seed 42 is unusual.
- E2-lite: 7 single edits, each 8 runs at seeds 61–68, paired with B's seeds. Undone published keeps: total batch 2^17 (logged −78 mbpb), matrix LR 0.02 (logged −55; the previous value is an assumption). README repeated wins, one concrete edit each (the values are ours): 3x MLP, no logit cap, SiLU, warmdown 0.7, weight decay 0.1.
- Caveat: these wins were found on other Macs from other starting points, so a failure to replicate can mean non-transfer as well as noise. The port's README already notes that some Mac Mini wins did not transfer.
- Result (13 December): see README. Seed 42 is ordinary; seeds carry 41% of fixed-step variance. 3 of 7 claims hold clearly (batch halving, SiLU, no logit cap), the published LR keep reverses (−113 mbpb for going back to 0.02), and 3x MLP, warmdown 0.7 and weight decay 0.1 are indistinguishable from zero at 8 runs. The night ran at about 240 steps per clock run (machine about 25% slower than night 1); regime dependence of these effects is untested.

## Setup

- Upstream loop: karpathy/autoresearch. The agent edits `train.py`, trains for a fixed 5 minutes, and keeps the change if `val_bpb` beats the best so far; otherwise it reverts.
- We run the MLX port (trevin-creator/autoresearch-mlx, commit 766a25f, MIT). `./setup.sh` clones it into `upstream-mlx/` (git-ignored), builds `upstream-mlx/.venv` from `requirements.txt` (Python 3.11, mlx 0.32.5), and runs `prepare.py` once. `prepare.py` downloads 10 ClimbMix shards and the pinned val shard from Hugging Face into `~/.cache/autoresearch`, then trains the tokenizer.
- First machine: Apple M1, 16 GB. Too small; see E0.

## Why the time budget matters

- `train.py` stops after 300 s of measured training time.
- The LR schedule is driven by `progress = total_training_time / TIME_BUDGET`, not by the step count.
- Machine timing therefore changes both how many steps run and where each step sits in the schedule.
- The port's README says re-running the same `train.py` moves `val_bpb` by about 0.03. Seed noise reported elsewhere ranges from 1.9 mbpb (neon-autoresearch, H100, 5 seeds) to a pooled 38 mbpb (Zanolini & Le, arXiv:2611.14974).
- Hypothesis: timing jitter is a large share of the noise. This is to be tested, not assumed.

## Experiments, in order

**E0. Noise decomposition (no agent, about 3.5 h). Script: `e0_noise.py`.**
Log `val_bpb`, `num_steps` and `training_seconds` for every run.
- A: unchanged `train.py`, seed 42, 10 runs. Captures nondeterminism plus timing.
- B: seeds 1–10. Seed via an env var; the patch changes only `mx.random.seed`.
- C: a fixed step count equal to the median steps of A1–A3, with progress driven by step instead of time; seed 42, 10 runs. Removes the timing noise.
- The seed changes only the weight initialisation. The data order is fixed, because the dataloader has no randomness. A possible D: shift where the training stream starts, to add data-order noise. Zanolini & Le flag the same gap.
- Memory: depth 4 peaked at 20.7 GB on an M4 Max (port README) and at 7.5 GB on the M1 at DEVICE_BATCH_SIZE = 16.
- First attempt, 8 Dec, M1 16 GB: at the upstream DEVICE_BATCH_SIZE = 16 the run peaked at 7.5 GB, the machine swapped, and training ran at about 1k tok/s (7 steps in 5 min). Data in `results/m1-16gb-b16-swapping/`, not usable. At DEVICE_BATCH_SIZE = 8 with double accumulation (the same optimizer batch) it ran at about 14k tok/s, 4.7 s/step, peak 3.9 GB, so about 64 steps per 5-minute run. Per-step losses matched the batch-16 run to 3 decimals. The full 30-run E0 was still too slow and memory-tight to finish there.
- On a bigger Mac: use the upstream DEVICE_BATCH_SIZE = 16 (the script's default). Keep one machine and one batch size for all of E0–E3, because step counts, and therefore `val_bpb`, differ between machines.
- Caveat: few steps per run means a small, under-trained regime. One step more or less is 1.5% of training at 64 steps, which may exaggerate timing noise compared with an H100, where a run gets hundreds of steps. Report steps per run in the note. E0 on a GPU is the comparison.
- Go/no-go: if σ is so large that no plausible change clears it, the audit needs a rented GPU.

**E1. The real loop (one night, about 100 proposals).**
- Claude Code runs headless on `program.md` with the original single-run keep rule.
- Log every proposal, not only the kept ones.

**E2. Re-test.**
- Each kept change and its parent: 5 seeds each, paired.
- Report: K of N survive, and the share of the logged gain that is real.

**E3. Null loop.**
- Scripted edits that do not change the computation: rename variables, reorder imports, add comments. Each edit gets a fresh run under the greedy rule.
- Prediction from Note 01: about H_{T+1} − 1 kept changes, about 4.2 at T = 100. The E0 runs can also be reordered, as Note 01 did with seeds.

**E4. Test the port's own fix.**
- `rigor.py` keeps a change at bootstrap P(better) ≥ 0.95 on 3 seeds, and discards after one run if the first run is worse than the best mean.
- A bootstrap with n = 3 is coarse and probably anti-conservative.
- Estimate its false-keep rate on null changes from the E0/E3 samples (simulation, no new runs), and compare it with a paired test on the same budget.

## Open decisions for Pavel

- The bigger Mac or a rented GPU for E1–E3, to be decided after E0.
- Which agent and model drives E1, and the API budget for about 100 iterations.

## Prior work to cite

- Hu & Tang, arXiv:2610.09239: winner's curse in prompt loops.
- Zanolini & Le, arXiv:2611.14974: autoresearch-style challenges, noise, a renamed-variable payout.
- neon-autoresearch: a noise-floor gate, but only each model's final best is re-tested.
- Yu et al., arXiv:2608.15669: uses autoresearch as a benchmark, without noise analysis.
- arXiv:2603.07300 was withdrawn by arXiv. Do not cite it.
