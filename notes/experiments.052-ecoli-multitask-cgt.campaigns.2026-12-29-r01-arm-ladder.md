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

## 2026.12.30 - Preflight, measured

- Store (`scripts/multitask_store_052.py`, record `results/multitask_store_052.json`): 4,112 genes on one axis, nine blocks; kept single-gene records and gene counts agree with `results/query_census_052.json` in every block. 1,495 genes carry the target.
- Folds (`scripts/folds_052.py`, `results/gene_folds_052.csv`): 823/823/823/822/821 genes, 299 target genes in each.
- Ridge on CaLM + ProtT5, validation, mean over five folds (`scripts/ridge_baselines_052.py`): target standardized MSE 1.0400 against 1.0426 for the train-mean constant; pantothenate Spearman 0.036. The linear row on the target is the constant. Fitness blocks: Rapp AUC Pearson 0.313, Wang fitness 0.242, Baba yield 0.205. Essentiality AUROC 0.901.
- The 048 isoprenol queue was empty at submission (2026-12-30 12:31 CST).
- GPU smoke, job 13418 (A6, fold 0, seed 0): 10.3 to 11.1 s per epoch. Gate output:

```
OK zhao-group/torchcell_052-ecoli-multitask-cgt/r29c8a3f: every required key is logged on >= 2 rows
```

Required and found: `train/loss`, `val/loss`, `train/lr`, `train/grad_norm`, `val/target/pnto/spearman`, and the `train/<block>/loss` and `val/<block>/loss` pair for `target` and each of the nine blocks.

## 2026.12.30 - Queue

Submitted from `exp/052-ecoli-multitask-cgt` at `2dffd84d7`.

| jobs | what | shape |
|---|---|---|
| 13418 | A6, fold 0, seed 0 (the smoke, kept as a run) | 1 card, 60 epochs = 9,300 steps |
| 13419 to 13492 | arms A2 to A6, folds 0 to 4, seeds 0 to 2, less the smoke | 1 card each, `--time=1:30:00`, `--epochs 200 --max-steps 9300`, early stop at patience 15 on `val/target/loss` |

```bash
sbatch --time=1:30:00 --job-name=052-r01-$a-f$f-s$s \
  --export=ALL,ARM=$a,FOLD=$f,SEED=$s,TAG=r01,EXTRA="--epochs 200 --max-steps 9300" \
  experiments/052-ecoli-multitask-cgt/scripts/gh_train_052.slurm
```

All arms are capped at the same 9,300 optimizer steps. A2 and A3 see 897 target genes per epoch on fold 0, A4 to A6 see 2,466 genes. No arm was dropped.

## 2026.12.30 - Round r01 Results

All 75 jobs (13418 to 13492) completed. Tables and figures: `experiments/052-ecoli-multitask-cgt/scripts/analyze_r01_052.py` from `results/runs/r01_*.json`, written to `results/r01_summary_052.csv` and `results/r01_blocks_052.csv`. Mean over five folds with standard error, three seeds averaged within a fold, validation, test locked.

| row | `val/target/loss` at best checkpoint | minus A2, paired | last 20 % of epochs | pantothenate Spearman | `val/dead/share_top50` |
|---|---|---|---|---|---|
| train mean | 1.043 ± 0.071 | | | | |
| ridge | 1.040 ± 0.070 | | | 0.036 ± 0.019 | |
| A2 | 1.035 ± 0.070 | | 1.398 | 0.039 ± 0.024 | 0.073 ± 0.013 |
| A3 | 1.068 ± 0.070 | 0.033 ± 0.003 | 1.374 | 0.034 ± 0.021 | 0.099 ± 0.018 |
| A4 | 1.037 ± 0.067 | 0.002 ± 0.007 | 1.176 | 0.071 ± 0.023 | 0.104 ± 0.010 |
| A5 | 1.041 ± 0.067 | 0.005 ± 0.004 | 1.161 | 0.052 ± 0.031 | 0.085 ± 0.009 |
| A6 | 1.041 ± 0.068 | 0.006 ± 0.004 | 1.170 | 0.058 ± 0.025 | 0.093 ± 0.023 |

- By the decision rule no arm is better than A2. A3 is worse than A2 by more than two standard errors.
- No arm is below the train mean by more than the spread of the rows (0.033).
- Co-labels lower the last-20 % loss by 0.22 ± 0.02 (A4 minus A2, paired) and leave the best checkpoint unchanged.
- The dead share is below the base rate (0.14) in every arm, with a pantothenate rank correlation near zero, so it does not yet answer objective 2.
- Co-heads at the target-chosen checkpoint are at or below ridge on the blocks with linear signal: growth AUC r 0.261 to 0.291 against 0.313, Wang fitness 0.220 to 0.224 against 0.242, Baba yield 0.186 to 0.193 against 0.205, essentiality AUROC 0.858 against 0.901. Median best epoch is 9 of 25, so these are early readings. Objective 3 is not scored: no single-block control arms were run.
- Found after the round: every r01 run had `graph_reg_lambda` 0.0 (the default), so STRING did not enter. Round r02 addresses it: [[experiments.052-ecoli-multitask-cgt.campaigns.2026-12-30-r02-string-regularization]].

![](./assets/images/052-ecoli-multitask-cgt/r01_arms.svg)

![](./assets/images/052-ecoli-multitask-cgt/r01_target_loss_curves.svg)

Round view, then one run per arm (fold 0, seed 0: A2, A3, A4, A5, A6):

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt?nw=n2612z9usde

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/hj1tioni

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/pk849t1i

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/97w8j4lc

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/ryil1xrq

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/r29c8a3f
