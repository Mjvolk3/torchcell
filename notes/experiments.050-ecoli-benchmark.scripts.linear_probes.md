---
id: hygtna7f9avv8mrporbohks
title: Linear_probes
desc: ''
updated: 1795561811848
created: 1795561811848
---

## 2026.11.24 - Linear probes

Ridge regression on five frozen gene representations for every task and split; penalty chosen on validation mean squared error; test unlocked once per split. Output: `results/probes/<task>.<feature>.csv`. Rendered by [[experiments.050-ecoli-benchmark.scripts.results_page]].

## 2026.11.25 - Ordinary least squares replaces ridge

Owner decision (2026-11-25): one standard, hyperparameter-free evaluation for every model, so the probes are ordinary least squares (minimum-norm solution when the fit is not unique), with no selection on validation. 760 runs; 172 board rows replaced on staging. Wide representations score lower than under ridge on the single-gene tasks (growth rate, mean test Pearson: codon frequency 0.059, ESM-2 0.027, Nucleotide Transformer v1 0.027 with test R2 -12.7).

## 2026.12.10 - Ridge over a standard grid, OLS kept as lambda 0

Owner decision (2026-12-10): "we should do ridge including lambda 0 which is OLS then define a standard sweep we will use on all datasets for ridge." The probes are fit at every penalty of `RIDGE_LAMBDAS = (0, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)` with objective `||y - Z w||^2 + lambda * n_train * ||w||^2` on standardized features, from the one eigendecomposition the least squares fit already took. Each result file has one row per penalty with `lambda` and `selected` columns; the selected penalty has the highest mean validation Pearson (`nan` loses, ties to the larger penalty, all-`nan` takes the largest). Test metrics are written for every penalty. Seed-0 predictions are kept as `<feature>.<combine>.ridge.npz` and `<feature>.<combine>.ols.npz`. Run record and numbers: [[experiments.050-ecoli-benchmark.campaign.ridge-sweep]].
