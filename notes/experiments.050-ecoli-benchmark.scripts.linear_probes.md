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

## 2026.12.29 - Two metric families, and empty target groups

`main` reads `task.spec.headline_metric` and scores a binary-label task with
`classification_metrics` (AUROC, average precision, Brier) instead of the five regression
metrics; the fit is unchanged, a least-squares fit of the 0/1 label whose prediction is
the score the genes are ranked by. `gene_matrix` reads the embeddings by
`task.genome.ASSEMBLY_SET`, which differs from `task.spec.assembly_set` for the Baba 2006
growth-yield tasks.

`fit_predict` now skips a target group with no training rows instead of raising. The
targeted Rapp 2026 platform measured some metabolites only in strains that a split puts in
validation or test, so that group's least squares has a zero-row design matrix; its
predictions stay nan, which drops the target out of the mean, and the reported rank is
`min(ranks, default=0)`. Job 13407 failed on this before the fix
(`zero-size array to reduction operation maximum`) and completed as 13417 in 38 s.

All 12 new tasks were probed under slurm on GilaHyper (`main`, `--mem=20G
--cpus-per-task=4`, jobs 13405 to 13417, 53 s to 6:52 each), giving 140 rows per task and
2,440 rows over the 16 tasks. Mean validation score on the random family, best
representation first:

| Task | Statistic | Best | Second | Random features |
| :-- | :-- | :-- | :-- | --: |
| `wang2018-essentiality` | Pearson | ProtT5 0.519 | CaLM 0.511 | -0.006 |
| `wang2018-auxotrophy` | Pearson | CaLM 0.111 | codon 0.100 | -0.031 |
| `wang2018-trp-biosynthesis` | Pearson | codon 0.091 | ESM-2 0.083 | 0.003 |
| `wang2018-furfural-tolerance` | Pearson | codon 0.145 | ESM-2 0.114 | -0.012 |
| `wang2018-isobutanol-tolerance` | Pearson | codon 0.073 | ESM-2 0.065 | -0.008 |
| `gene-essentiality-baba2006` | AUROC | ProtT5 0.828 | ESM-2 0.777 | 0.508 |
| `growth-auc-rapp2026` | Pearson | GenSLM 25M 0.133 | codon 0.128 | 0.006 |
| `growth-yield-baba2006-lb-22h` | Pearson | codon 0.126 | NT v2 0.092 | 0.013 |
| `growth-yield-baba2006-mops-24h` | Pearson | ESM-2 0.100 | CaLM 0.084 | -0.002 |
| `growth-yield-baba2006-mops-48h` | Pearson | codon 0.059 | ESM-2 0.057 | 0.005 |
| `metabolome-rapp2026` | Pearson | GenSLM 25M 0.022 | GenSLM 250M 0.016 | 0.003 |
| `targeted-metabolome-rapp2026` | Pearson | ProtT5 0.091 | NT v2 0.073 | 0.060 |

Only the Wang 2018 essentiality screen and Baba 2006 essentiality separate from random
features by a wide margin; both are essentiality, which a protein language model carries.
The two metabolome tasks are at the random-feature level, and on the targeted platform
random features (0.060) beat seven of the nine real representations, which is what 476
samples over 339 targets buys.
