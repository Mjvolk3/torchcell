---
id: f3ktbq0wm0x9cdp0he932gr
title: 2026 12 22 Seeds and Flux
desc: ''
updated: 1797921134022
created: 1797921134022
---

## 2026.12.22 - Seeds on both arms, and the flux readout across the splits

**This note is the pick-up point for the round.** It carries the request, the
backlog, the decision rules fixed before any result, what the landed co-head arm
already says at one seed, the submit path and the job ids, and the decisions taken
here that the owner did not make.

Branch `exp/048-pputida-isoprenol-cgt`, worktree
`~/Documents/projects/torchcell.worktrees/exp/048-pputida-isoprenol-cgt`, PR
[#1179](https://github.com/Mjvolk3/torchcell/pull/1179). Prior round:
[[experiments.048-pputida-isoprenol-cgt.campaigns.2026-12-21-proteome-cohead]].

### The request

Continue the Carruthers modeling with all four GilaHyper cards available.

### What the landed co-head arm says at one seed, before this round

All 14 queued co-head runs completed on 2026-12-21 (jobs 11010 to 11023, the last
report written at 12:24). `paired_arm_comparison.py` pairs each with the `pooled`
run of the same split and seed and reads every difference against the
initialization scatter measured on this store (design R-squared 0.038, design
Spearman 0.076, from `scatter.json`).

| arm | pairs | dR2 median | R2 up / down beyond scatter | drho median | rho up / down beyond scatter |
|---|---|---|---|---|---|
| `cohead` | 12 | -0.080 | 3 / 7 | +0.015 | 3 / 4 |
| `cohead_w01` | 2 | -0.018 | 1 / 1 | -0.045 | 0 / 0 |
| `flux` | 2 | -0.110 | 0 / 1 | +0.091 | 1 / 0 |

The per-split table is `results/task_splits/paired_arms.md`. The shape is split
dependent and is not a verdict: the co-head raises the level on the
in-distribution design splits (`design_random_s0` +0.221, `s1` +0.194 R-squared)
and lowers it on the forward rounds (`dbtl_r1` through `dbtl_r4`, -0.119 to
-0.519), while rank moves far less than level in both directions. **At one seed
per pair that is a pattern, not a result**, which is what this round exists to
settle.

### The backlog, and why it is shaped this way

Four lanes, `queue_task_splits.sh 4`, dealt round robin:

1. **Seed 43 of BOTH arms on the twelve paired splits** (24 jobs), pair by pair,
   so a lane dying mid-round still leaves matched rows.
2. **The flux readout on the nine splits it has not run on** (9 jobs), at seed 42,
   so the metabolic module is read over eleven splits instead of two.
3. **Seed 44 of both arms on the same twelve splits** (24 jobs).

The `combo_lgo` folds with no report yet stay below the new work in the list and
fill whatever time is left.

### The results figure, which the prior round left owed

`figure_task_results.py` draws every run of `summary.csv` over the pinned splits:
panel **a** design-mean R-squared, panel **b** design-mean Spearman, one bar per
arm, with the ridge floor of each split as the black tick its bars are read
against and zero as the test-mean predictor. A bar below -1.0 in panel a is
clipped to the axis and prints its value, so three badly calibrated leave-gene-out
fits do not flatten the panel. An arm with three or more seeds on a split carries
the seed range as an error bar; today only `design_random_s0` and
`dbtl_r6_temporal` at `pooled` have one, which is exactly what this round extends.

![](./assets/images/048-pputida-isoprenol-cgt/task_split_results.svg)

**Figure 1. The CGT over the 34 pinned splits of the isoprenol task, against the
ridge floor of each split.** **a**, Design-mean R-squared, the task headline, with
zero marking the test-mean predictor and the black tick marking the ridge floor
fit under the same protocol. Bars below -1.0 are clipped and labeled. **b**,
Design-mean Spearman for the same runs. Error bars span the seeds of an arm that
has three or more; a bar with no error bar is one fit. Regenerate with
`python experiments/048-pputida-isoprenol-cgt/scripts/figure_task_results.py`.

### Decision rules, fixed before any result

1. A co-head difference is read per split over its three paired seeds, against the
   initialization scatter of the metric, never against zero. A split whose
   three-seed mean difference does not clear the scatter is reported as
   indistinguishable, not as a small effect.
2. R-squared leads, Spearman beside it, as in every table of this campaign.
3. `pooled` is re-run at the new seeds too. Comparing a seed-43 co-head run with a
   seed-42 pooled run would read initialization as an arm, which is the error the
   scatter exists to prevent.
4. The flux arm is scored the same way and is not promoted to the default on a rank
   win alone, since its R-squared has been at or below the pooled head's on every
   pair measured so far.

### Nothing in the trainer changed

The co-head trainer is the one committed at `c66327984`, and its gate output still
holds. Re-run this session on the smoke run `ymr88xob`: `epoch`, `train/loss`,
`val/loss`, `train/lr`, `train/grad_norm`, `train/proteome_loss` and
`val/proteome_loss` are each logged on at least 2 rows, verdict OK. No new smoke is
owed, because no code this round runs has changed.

<https://wandb.ai/zhao-group/torchcell_048-pputida-isoprenol-task/runs/ymr88xob>

### Cost, measured

From `summary.csv` over the landed runs: `pooled` averages 0.55 h (max 1.58 h),
`cohead` 0.96 h (max 2.66 h), `flux` 0.46 h. So 57 new jobs over four lanes is
roughly 11 to 12 h of wall clock, and every job is inside the launcher's 6 h
`--time`.

### How it was submitted

```bash
cd ~/Documents/projects/torchcell.worktrees/exp/048-pputida-isoprenol-cgt
bash experiments/048-pputida-isoprenol-cgt/scripts/queue_task_splits.sh 4
```

Submitted 2026-12-22 00:41 CST: **53 jobs, 11024 through 11076**, four serial
`--dependency` chains with lane tails 11076, 11073, 11074, 11075. The 57 entries
of the backlog less the four whose report already existed (`design_random_s0` and
`dbtl_r6_temporal`, `pooled`, seeds 43 and 44, which measured the scatter this
round reads against). 11024 through 11027 started immediately, one per card, so
all four GilaHyper cards are working and nothing of anyone else's was displaced:
the node was idle at submit time, `AllocTRES` empty and all four gres free.

### Pick-up

```bash
squeue -u $USER -n 048-task -o "%.10i %.9T %.10M %R"
python experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits.py
python experiments/048-pputida-isoprenol-cgt/scripts/paired_arm_comparison.py
```

Slurm output:
`/scratch/projects/torchcell-scratch/experiments/048-pputida-isoprenol-cgt/slurm/output/`.
W&B project `torchcell_048-pputida-isoprenol-task`, one group per split.
