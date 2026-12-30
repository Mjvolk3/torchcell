---
id: wofju6gzdzzlc53x38rur6y
title: 2026 12 29 R01 Arm Ladder
desc: ''
updated: 1798588635844
created: 1798588635844
---

## 2026.12.29 - Why

Owner, 2026-12-29: "we want to start training CGT _ metabolic modulde on ghyper gpus asap ... once the isoprenol exps on ghyper finish please start experiments for this with baselines and cgt+ .. then update this document." Round r01 is the first training round of experiment 052. It asks the three questions of the betaxanthin program on the E. coli query of [[experiments.052-ecoli-multitask-cgt]]: does the target gain over the target-only row or the linear baseline (objective 1), does the sick share of nominations fall when fitness labels are trained beside the target (objective 2), and does any co-label get worse than its matched control (objective 3).

## 2026.12.29 - Arms

Target: the three Rapp 2026 CRISPRi metabolome columns `pntoR[M+H]+` (primary), `succ[M-H]-`, `tyrL[M+H]+`. One cell per gene, one head per label block, five pinned gene folds (test fold k, validation fold k+1, train the other three); a held-out gene is held out of every block.

| arm | labels trained | reads |
|---|---|---|
| ridge | each block alone, ridge on CaLM + ProtT5 | linear row of objective 1, per block |
| A2 | target only | the row to beat |
| A3 | A2 with the iML1515 flux layer on the forward path | metabolic module on the target |
| A4 | A3 + fitness blocks | objective 2 |
| A5 | A4 + metabolome blocks | objectives 1 and 3 |
| A6 | A5 + morphology + essentiality | all nine blocks |

Not in r01: FBA as a pantothenate baseline (run for succinate only), single-block CGT controls for objective 3 (queued after r01 names the arms worth controlling), Kim 2013.

## 2026.12.29 - Decision rules, fixed before results

- Arms are ranked by `val/target/loss` (standardized mean squared error over the three target columns), the mean over five folds with its standard error, folds paired. Spearman on pantothenate is reported second (owner, 2026-12-28: validation loss ranks arms).
- Two readouts per run, both recorded: the epoch with the lowest `val/target/loss`, and the mean over the last 20% of epochs run.
- One seed per fold is a smoke of the ladder, not a result. An arm is called better than A2 only after three seeds per fold and a paired difference larger than twice its standard error.
- Objective 2 is scored in every arm: the share of the top 50 validation genes by predicted pantothenate whose measured growth is below the sick threshold, beside the base rate.
- The test folds stay locked in r01.
- The 048 isoprenol jobs keep their place in the queue. r01 is submitted behind them and takes at most the cards they leave free.
