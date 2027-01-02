---
id: bkal2k85clk1znvmmwejfjh
title: Ridge Sweep
desc: ''
updated: 1796941678514
created: 1796941678514
---

## 2026.12.10 - Ridge sweep replaces ordinary least squares in the E. coli baselines

Owner decision (2026-12-10), in his words: "we should do ridge including lambda 0 which is OLS then define a standard sweep we will use on all datasets for ridge. then post these for the datasets instead of ones we have." This reverses the 2026-11-25 "OLS for now" decision in [[experiments.050-ecoli-benchmark.scripts.linear_probes]].

### What is run

- Script: `experiments/050-ecoli-benchmark/scripts/linear_probes.py` (branch `exp/050-ridge-baselines`), one CPU slurm job per task through `scripts/gh_linear_probes.slurm` with `TORCHCELL_SRC` pointed at the worktree. No GPU.
- Tasks: `ecoli-growth-rate-campos2018`, `ecoli-morphology-campos2018`, `ecoli-gene-interaction-babu2014`, `ecoli-metabolome-fuhrer2017`; every pinned split; ten representations (random, one_hot, codon_frequency, calm, genslm_25m, genslm_250m, nt_v1_2500m, nt_v2_500m, esm2, prot_t5); `concat` and `sum` for the pair task. Embeddings are read from disk, not recomputed.
- Model: ridge on features standardized and targets centered with training statistics, objective `||y - Z w||^2 + lambda * n_train * ||w||^2`, at every value of the standard grid `RIDGE_LAMBDAS = (0, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)`. `lambda = 0` is the minimum-norm least squares fit the board carries today.
- Selection: per (task, split, representation, combine), the lambda with the highest mean validation Pearson over targets; `nan` loses to any finite value; ties go to the larger lambda; all-`nan` selects the largest lambda.
- Output: one row per lambda with `lambda` and `selected` columns, validation and test metrics at every lambda (the test part is unlocked once per split, as before), predictions of the seed-0 splits at the selected lambda and at lambda 0.

### Why

One standard tuned linear baseline for every dataset: a penalty chosen on validation from a fixed grid, with OLS kept as a labeled reference row. Under OLS a wide representation is not restrained, so it can score below a narrow one or below random features for that reason alone.

### Checks before the sbatch

- Smoke run (local, 4 threads, 28 s): growth rate, `codon_frequency` and `one_hot`, all 14 splits. The lambda-0 rows equal the committed OLS rows bitwise (28 runs, 224 numeric cells, max abs difference 0), and the lambda-0 prediction file equals the old prediction file array for array.
- Memory: the OLS metabolome jobs peaked at 9.4 GB MaxRSS (job 7949, 12 CPUs); the ridge path adds ten prediction sets of at most 357 x 7,534 per part, under 1 GB. The slurm script's 28 GB holds.

## 2026.12.10 - Ridge sweep results

Jobs 9139 (growth rate, 1 min 16 s, MaxRSS 1.9 GB), 9140 (morphology, 2 min 49 s, 2.0 GB), 9141 (genetic interactions, 22 min 20 s, 9.9 GB) and 9142 (metabolome, 2 h 4 min, 4.7 GB), each 7 CPUs, all COMPLETED, run from the worktree at `f5d3f738ed` plus the uncommitted ridge change. 760 probe runs at 10 penalties, 7,600 rows in `experiments/050-ecoli-benchmark/results/linear_probes.csv`.

- **Lambda 0 against the committed OLS table.** All 760 lambda-0 rows match the committed rows in every non-numeric column and in `rank`. Pearson, R2, MSE and MAE agree to a relative difference of at most 4e-7 (largest: Nucleotide Transformer v1 on genetic interactions); 2,393 of 8,088 numeric cells are bitwise equal. Spearman differs by up to 0.0028 for one-hot on genetic interactions, where near-tied predictions rank differently under rounding. The old and new fitting code give bitwise-identical predictions when called in one process on the same split (12 task, representation and split combinations checked, including one-hot on genetic interactions). Hypothesis (untested): the residual difference from the committed table is the BLAS thread count, 7 CPUs here against 6 to 12 in the November jobs.
- **Selected penalty, counts over the 760 runs.** Lambda 0 in 96 runs and the top of the grid (1e4) in 133, of which 42 are one-hot on the three single-gene tasks, where no penalty gives a defined validation Pearson. Per task: genetic interactions 29 at 0 and 23 at 1e4 of 340; growth rate 14 and 36 of 140; metabolome 14 and 36 of 140; morphology 39 and 38 of 140.
- **Seed-0 rows with the highest validation Pearson under ridge** (validation / test Pearson, selected lambda): genetic interactions `random_s0` Nucleotide Transformer v1 concat 0.451 / 0.471 (0.01), `gene_holdout_s0` ProtT5 concat 0.336 / 0.308 (0.1), `seqid30_gene_holdout_s0` ESM-2 concat 0.285 / 0.229 (1), `seqid50_gene_holdout_s0` one-hot sum 0.296 / 0.297 (1e4), `position_gene_holdout_s0` one-hot sum 0.368 / 0.309 (1e4); growth rate `random_s0` Nucleotide Transformer v2 0.226 / 0.096 (0.1), `seqid30_s0` GenSLM 250M 0.214 / 0.126 (100), `seqid50_s0` CaLM 0.178 / 0.076 (0.1), `position_s0` CaLM 0.150 / 0.104 (0.1); morphology at most 0.060 validation; metabolome at most 0.016 validation.
- **Boards.** `export_boards.py` wrote 13 board directories with 344 submissions (8 single-gene boards x 18, 5 pair boards x 40; one-hot is skipped on the single-gene boards because it predicts a constant). All 344 `metadata.json` files validate against `SubmissionMetadata` of the website branch. The previous board export was moved to the graveyard (`trash --restore 183507-boards`). Nothing was posted to staging.
- **Examples.** The four example scripts were rerun with torchcell 1.8.9 installed from PyPI into a fresh environment; their lambda-0 validation scores equal the scores the least squares versions printed.
