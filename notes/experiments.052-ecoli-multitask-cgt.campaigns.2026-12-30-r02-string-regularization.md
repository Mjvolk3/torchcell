---
id: 9glqcrprjmeo91wl350ea5f
title: 2026 12 30 R02 String Regularization
desc: ''
updated: 1798659849196
created: 1798659849196
---

## 2026.12.30 - Round r02: STRING Regularization at a Fixed Budget

### Why

Round r01 (jobs 13418 to 13492, 75 runs) ran with `--graph-reg-lambda 0.0`, the trainer default, so the six STRING graphs did not enter any arm. No r01 arm went below the train mean on the target (validation target loss 1.035 to 1.068 against 1.043), and early stopping on `val/target/loss` ended runs at a median of 17 to 25 epochs with the checkpoint at epoch 1 to 9, which reads the co-heads early. Round r02 switches the regularization on and trains a fixed budget. The trainer is unchanged.

### Arms

| group | arm | `--graph-reg-lambda` |
|---|---|---|
| `r02_A2_l0` | A2, target only | 0 |
| `r02_A2_l1e-5` | A2 | 1e-5 |
| `r02_A2_l1e-4` | A2 | 1e-4 |
| `r02_A2_l1e-3` | A2 | 1e-3 |
| `r02_A6_l0` | A6, all nine blocks with the flux layer | 0 |
| `r02_A6_l1e-5` | A6 | 1e-5 |
| `r02_A6_l1e-4` | A6 | 1e-4 |
| `r02_A6_l1e-3` | A6 | 1e-3 |

Five folds, seeds 0 to 2, 120 runs. Every run trains exactly 9,300 optimizer steps (`--epochs 200 --max-steps 9300 --patience 1000`), so every arm is matched on steps: 60 epochs for A6 at 155 steps per epoch, 164 epochs for A2 at 57. Other settings are those of r01: hidden 96, 2 layers, 6 heads, batch 16, lr 1e-4.

The lambda grid is set from the smoke run: at lambda 0.1 the weighted regularization term was 1631 at epoch 0 against a task objective near 2 (run 05u77g2a, job 13493), so the term is near 0.16, 1.6 and 16 at initialization for 1e-5, 1e-4 and 1e-3.

### Decision rules

- Primary readout: the registered window, the mean of `val/target/loss` over the last 20 % of epochs, fixed before launch. The lowest-epoch value is reported beside it and named as a minimum over epochs.
- A lambda is called better than lambda 0 within its arm only at a paired difference over the five folds, seeds averaged within fold, above two standard errors.
- Co-head scores of A6 are read in the same window against the ridge rows of `results/ridge_baselines_052.csv`.
- `val/dead/share_top50` is reported for every arm. Test stays locked.
- Hypothesis (untested): the regularization lowers the late-training target loss of A2 the way co-labels did in r01. Nothing here assumes it.

### Gate

Smoke: job 13493, `r02smoke_A6_f0_s0`, lambda 0.1, 3 epochs, 465 steps, 21 s per epoch.

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/05u77g2a

```
epoch                 rows      3  ok
train/loss            rows      3  ok
val/loss              rows      6  ok
train/lr              rows      3  ok
train/grad_norm       rows      3  ok
val/target/loss       rows      3  ok
train/target/loss     rows      3  ok
val/loss              rows      6  ok
train/graph_reg_loss  rows      3  ok
val/baba_ess/auroc    rows      3  ok

OK zhao-group/torchcell_052-ecoli-multitask-cgt/05u77g2a: every required key is logged on >= 2 rows
```

### Queue

Submitted 2026-12-30 about 13:45 CST on GilaHyper, one card per job, four cards, `--time=1:30:00`, no dependencies.

| jobs | runs | tag | group | trainer budget | expected end |
|---|---|---|---|---|---|
| 13494 to 13613 | 120: arms A6 and A2, lambda 0, 1e-5, 1e-4, 1e-3, folds 0 to 4, seeds 0 to 2 | `r02-l<lambda>` | `r02_<arm>_l<lambda>` | 9,300 steps | about 9 h on four cards, estimated from 10 s per A6 epoch without the term and 21 s with it |

```bash
sbatch --job-name=052-r02-$arm-l$lam-f$fold-s$seed --time=1:30:00 \
  --export=ALL,ARM=$arm,FOLD=$fold,SEED=$seed,TAG=r02-l$lam,EXTRA="--graph-reg-lambda $lam --epochs 200 --max-steps 9300 --patience 1000 --group r02_${arm}_l$lam" \
  experiments/052-ecoli-multitask-cgt/scripts/gh_train_052.slurm
```

The tag carries the lambda because the run record is named `<tag>_<arm>_f<fold>_s<seed>.json`, and one shared tag would overwrite records across lambdas. No arm was dropped for budget. Not in this round: single-block control arms for objective 3 and a rescaled flux-head start, both of which need a trainer change.

## 2026.12.30 - Round r02 Results

All 120 jobs (13494 to 13613) COMPLETED by 22:04 CST; 120 run records, each at 9,300 steps. Numbers are validation, seeds averaged within a fold, mean over five folds with the standard error over folds, from `experiments/052-ecoli-multitask-cgt/scripts/analyze_r02_052.py` (`results/r02_summary_052.csv`, `results/r02_blocks_052.csv`). Test stays locked.

![](./assets/images/052-ecoli-multitask-cgt/r02_lambda.svg)

### Target

Reference rows: train mean 1.043 ± 0.071, ridge 1.040 ± 0.070.

| arm | lambda | window `val/target/loss` | window minus lambda 0 | lowest-epoch `val/target/loss` |
|---|---|---|---|---|
| A2 | 0 | 1.480 ± 0.077 | | 1.035 ± 0.070 |
| A2 | 1e-5 | 1.437 ± 0.069 | -0.043 ± 0.014 | 1.037 ± 0.071 |
| A2 | 1e-4 | 1.373 ± 0.063 | -0.107 ± 0.024 | 1.040 ± 0.069 |
| A2 | 1e-3 | 1.281 ± 0.060 | -0.199 ± 0.019 | 1.037 ± 0.070 |
| A6 | 0 | 1.344 ± 0.071 | | 1.040 ± 0.067 |
| A6 | 1e-5 | 1.332 ± 0.067 | -0.011 ± 0.016 | 1.048 ± 0.069 |
| A6 | 1e-4 | 1.345 ± 0.066 | 0.001 ± 0.017 | 1.050 ± 0.067 |
| A6 | 1e-3 | 1.304 ± 0.063 | -0.040 ± 0.021 | 1.055 ± 0.066 |

- By the decision rule, every nonzero lambda is better than lambda 0 in A2 on the registered window (paired difference above 2 SE), and none is in A6.
- No cell is below the train mean at either readout. The lowest-epoch value is a minimum over epochs.
- Window pantothenate Spearman 0.004 to 0.040; window `val/dead/share_top50` 0.095 to 0.109 against a base rate near 0.14.
- A6 minus A2 on the window: -0.137 ± 0.025 at lambda 0, 0.023 ± 0.016 at 1e-3.

### Co-heads of A6, window, against ridge

| block | metric | ridge | lambda 0 | lambda 1e-3 | paired gain 1e-3 minus 0 |
|---|---|---|---|---|---|
| wang_fit | Pearson | 0.242 ± 0.008 | 0.245 ± 0.015 | 0.311 ± 0.006 | 0.066 ± 0.015 |
| baba_yield | Pearson | 0.205 ± 0.014 | 0.206 ± 0.015 | 0.252 ± 0.014 | 0.047 ± 0.017 |
| baba_ess | AUROC | 0.901 ± 0.010 | 0.884 ± 0.006 | 0.917 ± 0.006 | 0.033 ± 0.005 |
| camp_gr | Pearson | 0.099 ± 0.011 | 0.064 ± 0.020 | 0.119 ± 0.019 | 0.055 ± 0.019 |
| camp_morph | Pearson | 0.008 ± 0.012 | 0.011 ± 0.010 | 0.070 ± 0.015 | 0.058 ± 0.016 |
| rapp_auc | Pearson | 0.313 ± 0.024 | 0.192 ± 0.031 | 0.272 ± 0.019 | 0.080 ± 0.029 |
| rapp_tgt | Pearson | 0.079 ± 0.089 | 0.104 ± 0.047 | 0.040 ± 0.037 | -0.064 ± 0.022 |

Both metabolome blocks stay below Pearson 0.02 at every lambda. The six gaining blocks still rise from 1e-4 to 1e-3, so the grid does not bracket the best lambda. The comparison with ridge is unpaired.

### Not measured

Objective 3 (single-block controls), any lambda above 1e-3, any test fold.

### Proposed r03, not run

Lambda 1e-2 and 1e-1 in A6; single-block control arms at 9,300 steps (trainer change, new smoke and gate); growth AUC as a second target.

### W&B

Views per lambda, ascending, then fold 0 seed 0 of A2 and A6 at lambda 0 and 1e-3.

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt?nw=k273ppnnem1

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt?nw=9qu2ckul6sc

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt?nw=dncltkgguz0

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt?nw=tiyx70tjrvr

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/johhh4ge

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/wpq90kg1

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/kworpay2

https://wandb.ai/zhao-group/torchcell_052-ecoli-multitask-cgt/runs/3ug5cto2
