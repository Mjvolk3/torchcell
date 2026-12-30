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

Submitted 2026-12-30 about 14:20 CST on GilaHyper, one card per job, four cards, `--time=1:30:00`, no dependencies.

| jobs | runs | tag | group | trainer budget | expected end |
|---|---|---|---|---|---|
| 13494 to 13613 | 120: arms A6 and A2, lambda 0, 1e-5, 1e-4, 1e-3, folds 0 to 4, seeds 0 to 2 | `r02-l<lambda>` | `r02_<arm>_l<lambda>` | 9,300 steps | about 9 h on four cards, estimated from 10 s per A6 epoch without the term and 21 s with it |

```bash
sbatch --job-name=052-r02-$arm-l$lam-f$fold-s$seed --time=1:30:00 \
  --export=ALL,ARM=$arm,FOLD=$fold,SEED=$seed,TAG=r02-l$lam,EXTRA="--graph-reg-lambda $lam --epochs 200 --max-steps 9300 --patience 1000 --group r02_${arm}_l$lam" \
  experiments/052-ecoli-multitask-cgt/scripts/gh_train_052.slurm
```

The tag carries the lambda because the run record is named `<tag>_<arm>_f<fold>_s<seed>.json`, and one shared tag would overwrite records across lambdas. No arm was dropped for budget. Not in this round: single-block control arms for objective 3 and a rescaled flux-head start, both of which need a trainer change.
