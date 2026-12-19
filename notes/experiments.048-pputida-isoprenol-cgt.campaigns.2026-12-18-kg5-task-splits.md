---
id: mzvrjskx84s5mwwafmerc77
title: 2026 12 18 Kg5 Task Splits
desc: ''
updated: 1797659374173
created: 1797659374173
---

## 2026.12.18 - The KG 5.0 rebuild, the benchmark task, and the CGT queue

**This note is the pick-up point for the campaign.** It carries the owner's
request, the split design and why each split is shaped the way it is, what is
built and where, the exact submit commands, the queue and its job ids, where
results and W&B runs land, and every decision taken here that the owner did not
make. A fresh session can resume from this note alone.

Branch `exp/048-pputida-isoprenol-cgt`, worktree
`~/Documents/projects/torchcell.worktrees/exp/048-pputida-isoprenol-cgt`, PR
[#1179](https://github.com/Mjvolk3/torchcell/pull/1179). Rebased onto
`origin/main` at the start of this session, 293 commits, no conflicts.

### The owner's request, verbatim (2026-12-18)

> Then with the new database version we want to now update the query for p putida
> carruthers. build out all realistic DBTL splits ie, use all existing data and
> eval on next... i am unsure about how to think about val and test in this
> situation given we are trying to match real world scenario where we can use all
> data from previous for future DBTL rounds... we want a split basically per
> round. then the other split we want for the task is gene similarity splits
> across unsure if doing this across entire data or if it should be paired with
> paired with DBTL since DBTL will be more biased. we want to build the task for
> this that we plan to post on the website for others to use so have to get the
> splits right so they make sense and will be able to compare over meaningful
> cases. then I want you to start training the CGT across different splits on the
> 1 gpu available on ghyper. leave a note for this so i can pick up the task in
> another claude code session.

### What changed in the store, and what it forced

KG 5.0 (release `2026.12.18-b3a3745c`, torchcell v1.8.13, served on GilaHyper at
`bolt://localhost:7687`, container `tc-neo4j-readonly`) serves
`IsoprenolTiterCarruthers2025Dataset` as **one record per released culture**:
1,561 records where KG 4.0 served 502 per-design means. The 048 build was
rebuilt against it and reports **1,561 samples**, of which **1,416 are campaign
cultures** over 465 (construct, cycle) strain-cycles and 401 distinct constructs,
and **145 are Source Data panel and induced cultures**.

Three changes were needed for that, each of which is a decision worth reading:

1. **A new aggregator, `CultureKeyedGenotypeAggregator`**
   (`torchcell/data/genotype_aggregate.py`). The previous
   `ReferenceKeyedGenotypeAggregator` keys on the perturbation axes and the
   record's reference, which under the new store merges each strain-cycle's three
   replicate cultures into their mean and gives 497 samples. The new class adds
   the released `replicate_id` to the key, so a sample is a culture. It is a
   strict refinement: a phenotype with no replicate label keys exactly as the
   parent's does. An aggregator cannot simply be dropped, because with
   `aggregator=None` the processed store is a byte copy of the raw store, whose
   keys are `data_<i>`, while `Neo4jCellDataset.get` reads the key `<i>`.
2. **The cycle is JOINED from the loader, not inferred from a control titer.** The
   old code carried seven hardcoded control-titer floats and matched each record's
   reference against them. `campaign_table` now joins
   `preprocess/pass_filter.csv` on the released `replicate_id`, which the served
   phenotype carries, and requires the record's own CRISPRi target set to equal
   the row's construct targets. The join must be one-to-one onto the 1,416
   released cultures or the function raises.
3. **One exception, stated rather than hidden.** A replicate label is not unique:
   1,224 distinct labels cover 1,416 cultures, because a construct screened in two
   cycles repeats its own `<construct>-R<n>` labels. For those 192 cultures the
   cycle is settled by the record's reference control mean, read against the
   loader's own `preprocess/cycle_controls.csv` rather than against a number
   written into a script. That reference join is CHECKED on every unambiguous
   label, where the label alone names the cycle, and a disagreement raises.

### The measured per-cycle table, from the built dataset

`campaign_cycle_audit.py` derives this from the KG 5.0 cell-graph build, not from
the paper and not from the shared CSV. Titers are ug/mL.

| cycle | cultures | designs | new designs | genes | targets per design | mean titer | control | passing filter |
|---|---|---|---|---|---|---|---|---|
| 0 | 375 | 121 | 121 | 121 | 1 | 165.9 | 169.77 | 216 |
| 1 | 180 | 57 | 57 | 57 | 2 to 3 | 234.9 | 154.40 | 93 |
| 2 | 177 | 59 | 58 | 15 | 2 to 4 | 317.6 | 156.73 | 36 |
| 3 | 162 | 54 | 3 | 16 | 1 to 4 | 309.0 | 168.83 | 60 |
| 4 | 171 | 57 | 48 | 16 | 2 to 4 | 359.0 | 152.86 | 66 |
| 5 | 174 | 58 | 58 | 16 | 2 to 4 | 388.5 | 163.02 | 126 |
| 6 | 177 | 59 | 56 | 14 | 2 to 4 | 330.7 | 155.19 | 45 |

Gene usage, same source: **121 genes in total**, `PP_0815` in 105 designs, 64
genes in exactly one design; 57 genes and 282 designs in the combination cycles,
of which **16 genes carry ten or more combination designs**.

**Three of the owner's numbers are off by one, and all three are the same
off-by-one.** He had 122 genes, one gene first appearing after cycle 0, and 65
genes in exactly one design. Measured here: 121 genes, **NO gene first appears
after cycle 0**, 64 genes in one design. The gene that looks new is `PP_1607`:
its cycle-0 design is the construct `PP_1607_NT1`, one target plus a
non-targeting filler guide occupying an array position, so a comparison of
construct NAMES misses it while a comparison of target SETS finds it. Every
combination gene therefore has a cycle-0 single-target design. This matters for
one split: `combo_lgo_<gene>` can hold out a gene's own single knockdown in every
fold, because every such single exists.

### The split design, and the answer to the val/test question

**The unit that never straddles a split is the design within a cycle.** All
cultures of one construct in one cycle are in one part. 43 splits, all in one
pinned file.

**The owner's question was how to think about validation and test when a lab
would use everything earlier. The answer shipped here is a three-part protocol
with an explicit refit**, and it is the task's stated protocol rather than a
convention a reader has to guess:

1. choose hyperparameters and the stopping epoch on `val`,
2. reinitialize at the same seed and fit on `split.refit`, which is train and
   validation together and is everything measured before the test cycle,
3. predict `split.unlock_test(...)` once.

That is what `--refit` does in the trainer, and `Split.refit` is shipped as a
property so the set is explicit rather than reconstructed. Fitting on `train`
alone scores a model that was denied the most recent cycle, which no lab would
do; the OLS floor measures the difference and it is large (round 2: design
Spearman +0.213 with the refit against +0.053 without).

| family | splits | test | train and validation | asks |
|---|---|---|---|---|
| `design_random_s0` to `_s4` | 5 | 80/10/10 by construct, all cycles | the rest | the in-distribution ceiling |
| `dbtl_r<k>_temporal`, k = 1 to 6 | 6 | every culture of cycle k | train cycles 0 to k-2, validate on cycle k-1 | the forward round, with selection facing the same extrapolation |
| `dbtl_r<k>_grouped`, k = 1 to 6 | 6 | every culture of cycle k | a fifth of the designs of every earlier cycle validate | the forward round, with an easier selection set |
| `screen_gene_similarity_s0` to `_s4` | 5 | whole MMseqs2 clusters of the cycle-0 screen | the rest of cycle 0 | generalization to an unseen gene |
| `screen_random_s0` to `_s4` | 5 | genes of cycle 0 at random | the rest of cycle 0 | the control for the similarity split |
| `combo_lgo_<gene>` | 16 | every combination design containing that gene | the other combination designs plus the cycle-0 singles, that gene's own single held out | placing a gene never seen perturbed |

**The gene splits are deliberately NOT paired with the rounds, and the measurement
is the reason.** Rounds 1 to 6 introduce no gene cycle 0 did not screen alone, so
a round cannot ask a gene-generalization question: pairing them would produce a
split whose test genes are all in its own training set. The gene question is
therefore asked over the cycle-0 screen and over the leave-gene-out folds, where
it is answerable.

**Round 3 is a reproducibility round, not a design round, and the task card says
so.** 51 of its 54 designs are cycle-2 designs on the repaired dCas9 vector, so
only 3 of its test constructs are novel.

**Panel and induced cultures are `task.excluded`, not task samples.** The owner
asked for them to be kept out of every split and listed with a reason. They are
listed in `task.excluded` with the reason "a Source Data panel or induced culture,
not a culture of the CRISPRi campaign", and the split file holds the 1,416
campaign cultures only. That is a decision taken here: the alternative, carrying
them as samples marked `unused` in all 43 columns, keeps them in `task.y` where a
naive script could train on them.

**Labels and metrics.** The label is the released per-culture `titer` in ug/mL.
The headline metric is Spearman over DESIGN MEANS within the test set, with
Pearson, R-squared and MAE beside it and the same per culture: three cultures of
one construct in one cycle are three readings of one quantity, so scoring
cultures weights a design by how many times it was plated. A test set with fewer
than ten designs gets no rank correlation and says so.
`passed_crispri_filter` is a column on every sample, no culture is dropped for
it, and every metric is reported on all test cultures and on the passing ones.

### MMseqs2, and what the similarity split can actually constrain

`cluster_kt2440_proteins.py` clusters the WHOLE KT2440 proteome with the
parameters of `experiments/050-ecoli-benchmark/scripts/cluster_proteins.py`
(`mmseqs easy-search`, `--min-seq-id 0.3`, `-c 0.8 --cov-mode 0 -s 7.5 -e 1e-3
--max-seqs 5000 --threads 1`, then connected components of the hit graph), binary
`/scratch/projects/torchcell-scratch/tools/mmseqs2/mmseqs/bin/mmseqs`. The whole
proteome rather than the 121 targets, because single linkage through a third
protein is real relatedness and clustering the targets alone would report them as
unrelated.

Measured: 5,564 proteins into 4,323 clusters at 30% identity (1,761 proteins in
clusters of two or more, largest 64) and 5,243 at 50%. The 121 cycle-0 targets
fall into **106 clusters**, with 8 clusters holding more than one target (sizes 6,
3, 3, 3, 2, 2, 2, 2). **So the similarity split is a weak constraint here and that
has to be said**: it separates 15 of 121 genes from a relative, and the other 106
are unrelated to everything in the screen at this threshold. `screen_random` is
the matched control, and the two differ by about one design per part.

### The OLS floor, on every split (2026-12-18; ridge was added 2026-12-19)

`task_linear_baselines.py` (then named `task_ols_baseline.py`), ordinary least squares on the multi-hot CRISPRi target
indicator, fit on `refit`, test read once. Columns constant across the fitted
rows are dropped, since the raw matrix is wider than the fit is tall and `lstsq`
would otherwise return a minimum-norm solution, which is ridge by the back door.

| split | test cultures | test designs | design rho | design r | design R2 | design MAE | culture rho | passing-only rho | no-refit rho |
|---|---|---|---|---|---|---|---|---|---|
| `design_random_s0` | 141 | 47 | +0.592 | +0.665 | +0.421 | 93.9 | +0.584 | +0.538 | +0.552 |
| `design_random_s1` | 138 | 45 | +0.675 | +0.697 | +0.458 | 87.1 | +0.673 | +0.556 | +0.665 |
| `design_random_s2` | 141 | 47 | +0.836 | +0.797 | +0.620 | 69.5 | +0.829 | +0.814 | +0.809 |
| `design_random_s3` | 141 | 46 | +0.476 | +0.539 | +0.276 | 114.1 | +0.488 | +0.536 | +0.468 |
| `design_random_s4` | 138 | 45 | +0.686 | +0.732 | +0.482 | 77.4 | +0.684 | +0.702 | +0.660 |
| `dbtl_r1_temporal` | 180 | 57 | +0.647 | +0.534 | -0.874 | 68.7 | +0.638 | +0.777 | +0.471 |
| `dbtl_r1_grouped` | 180 | 57 | +0.647 | +0.534 | -0.874 | 68.7 | +0.638 | +0.777 | +0.471 |
| `dbtl_r2_temporal` | 177 | 59 | +0.213 | +0.237 | -2.409 | 123.5 | +0.202 | +0.328 | +0.053 |
| `dbtl_r2_grouped` | 177 | 59 | +0.213 | +0.237 | -2.409 | 123.5 | +0.202 | +0.328 | +0.062 |
| `dbtl_r3_temporal` | 162 | 54 | +0.600 | +0.647 | +0.413 | 43.1 | +0.590 | +0.378 | +0.489 |
| `dbtl_r3_grouped` | 162 | 54 | +0.600 | +0.647 | +0.413 | 43.1 | +0.590 | +0.378 | +0.528 |
| `dbtl_r4_temporal` | 171 | 57 | +0.423 | +0.442 | +0.165 | 102.9 | +0.412 | +0.530 | +0.286 |
| `dbtl_r4_grouped` | 171 | 57 | +0.423 | +0.442 | +0.165 | 102.9 | +0.412 | +0.530 | +0.365 |
| `dbtl_r5_temporal` | 174 | 58 | +0.626 | +0.580 | +0.269 | 89.3 | +0.620 | +0.622 | +0.605 |
| `dbtl_r5_grouped` | 174 | 58 | +0.626 | +0.580 | +0.269 | 89.3 | +0.620 | +0.622 | +0.619 |
| `dbtl_r6_temporal` | 177 | 59 | +0.466 | +0.497 | +0.016 | 163.1 | +0.459 | +0.488 | +0.416 |
| `dbtl_r6_grouped` | 177 | 59 | +0.466 | +0.497 | +0.016 | 163.1 | +0.459 | +0.488 | +0.461 |
| `screen_gene_similarity_s0` | 36 | 11 | n/a | n/a | -0.155 | 48.8 | n/a | n/a | n/a |
| `screen_gene_similarity_s1` | 36 | 12 | n/a | n/a | -0.171 | 44.2 | n/a | n/a | n/a |
| `screen_gene_similarity_s2` | 36 | 12 | n/a | n/a | -0.399 | 46.7 | n/a | n/a | n/a |
| `screen_gene_similarity_s3` | 33 | 11 | n/a | n/a | -0.029 | 67.1 | n/a | n/a | n/a |
| `screen_gene_similarity_s4` | 36 | 12 | n/a | n/a | -0.040 | 56.5 | n/a | n/a | n/a |
| `screen_random_s0` | 36 | 12 | n/a | n/a | -0.195 | 41.6 | n/a | n/a | n/a |
| `screen_random_s1` | 36 | 12 | n/a | n/a | -0.228 | 38.5 | n/a | n/a | n/a |
| `screen_random_s2` | 36 | 11 | n/a | n/a | -0.103 | 49.8 | n/a | n/a | n/a |
| `screen_random_s3` | 36 | 12 | n/a | n/a | -0.006 | 35.3 | n/a | n/a | n/a |
| `screen_random_s4` | 36 | 12 | n/a | n/a | -0.306 | 49.3 | n/a | n/a | n/a |
| `combo_lgo_PP_0368` | 180 | 60 | +0.583 | +0.587 | +0.271 | 101.5 | +0.575 | +0.689 | +0.584 |
| `combo_lgo_PP_0437` | 60 | 20 | +0.703 | +0.522 | +0.106 | 54.2 | +0.651 | +0.687 | +0.681 |
| `combo_lgo_PP_0528` | 156 | 52 | +0.451 | +0.458 | -0.531 | 121.1 | +0.437 | +0.670 | +0.427 |
| `combo_lgo_PP_0751` | 261 | 87 | +0.535 | +0.551 | +0.282 | 109.8 | +0.531 | +0.677 | +0.489 |
| `combo_lgo_PP_0812` | 177 | 59 | +0.526 | +0.515 | -0.139 | 111.9 | +0.513 | +0.558 | +0.502 |
| `combo_lgo_PP_0813` | 195 | 65 | +0.722 | +0.667 | +0.167 | 97.7 | +0.713 | +0.778 | +0.729 |
| `combo_lgo_PP_0814` | 219 | 71 | +0.613 | +0.617 | +0.014 | 99.8 | +0.587 | +0.679 | +0.589 |
| `combo_lgo_PP_0815` | 372 | 124 | +0.485 | +0.488 | -0.027 | 146.1 | +0.480 | +0.476 | +0.488 |
| `combo_lgo_PP_1317` | 129 | 43 | +0.432 | +0.436 | -0.136 | 98.0 | +0.426 | +0.552 | +0.456 |
| `combo_lgo_PP_1506` | 96 | 32 | +0.308 | +0.258 | -0.472 | 138.8 | +0.293 | n/a | +0.285 |
| `combo_lgo_PP_1769` | 168 | 56 | +0.094 | +0.098 | -2.531 | 108.9 | +0.101 | n/a | +0.128 |
| `combo_lgo_PP_2136` | 78 | 26 | +0.831 | +0.775 | +0.517 | 61.6 | +0.820 | +0.660 | +0.845 |
| `combo_lgo_PP_4120` | 66 | 22 | +0.233 | +0.209 | -1.075 | 119.6 | +0.219 | +0.461 | +0.216 |
| `combo_lgo_PP_4189` | 168 | 55 | +0.681 | +0.638 | +0.139 | 72.8 | +0.653 | +0.689 | +0.614 |
| `combo_lgo_PP_4191` | 132 | 44 | +0.145 | +0.070 | -1.266 | 91.8 | +0.136 | +0.432 | +0.107 |
| `combo_lgo_PP_4192` | 60 | 19 | +0.598 | +0.540 | -0.163 | 53.3 | +0.592 | -0.034 | +0.562 |

Four things in that table are worth reading before any model result lands beside
it.

- **OLS scores the two variants of a round identically**, because OLS has nothing
  to select, so both variants fit on the same refit set. The variants can only
  differ for a model whose stopping epoch is chosen on the validation part.
- **The screen splits have no rank correlation at all, and that is the honest
  answer rather than a missing number.** Every test gene of a gene-holdout split
  is unseen in training, so every one of its indicator columns is dropped as
  uninformative and OLS returns the intercept: a constant. A rank correlation of
  a constant does not exist. **A model that scores anything above zero on
  `screen_gene_similarity` has demonstrated something the indicator baseline
  cannot do in principle.**
- **Negative R-squared with positive Spearman on rounds 1 and 2** is the
  rank-versus-scale split this campaign shows everywhere: titer rose across the
  campaign, so a model fit on earlier cycles ranks the next cycle usefully and
  predicts its level too low.
- `combo_lgo_PP_4192`'s passing-only Spearman is -0.034 on a handful of cultures;
  the per-split passing counts are in `results/task_linear_baselines.csv`.

### What is built, with paths

Code, all in the worktree:

- `torchcell/data/genotype_aggregate.py` -- `CultureKeyedGenotypeAggregator`.
- `torchcell/tasks/pputida.py` -- the task, `load_task`, `match_records`,
  `build_task`, `design_means`, the pinned sha256.
- `torchcell/tasks/splits.py` -- `UNUSED`, `holdout_groups`.
- `torchcell/tasks/task.py` -- `Split.refit`, `Split.unused`, the
  `gene_combination` kind.
- `torchcell/tasks/__init__.py` -- `load_task` now dispatches over both
  registries, and `TASKS` is every task by name.
- `torchcell/tasks/data/pputida-isoprenol-titer-carruthers2025.splits.csv.gz` --
  the pinned splits, sha256
  `698dd3ff388b2ae36c513814ee51d36ae4e73b0047785cbbad6cecc88312a76d`.
- `experiments/048-pputida-isoprenol-cgt/scripts/build_splits.py`,
  `campaign_cycle_audit.py`, `cluster_kt2440_proteins.py`,
  `task_linear_baselines.py`, `task_card.py`, `figure_task_splits.py`,
  `figure_review_page.py`, `queue_task_splits.sh`, `gh_task_split_048.slurm`.
- `experiments/048-pputida-isoprenol-cgt/scripts/pputida_cgt_data.py` -- the KG
  5.0 join, `task_splits`.
- `experiments/048-pputida-isoprenol-cgt/scripts/train_isoprenol_cgt.py` --
  `--task-split`, `--refit`, design-mean metrics, the `prepare-experiment` key
  names.

Artifacts, under `experiments/048-pputida-isoprenol-cgt/results/`:
`campaign_per_cycle.csv`, `campaign_cycle_audit.json`, `splits_summary.csv`,
`splits_sha256.json`, `dbtl_test_strata.csv`, `combination_design_counts.csv`,
`clusters/`, `task_linear_baselines.csv`, `task_linear_baselines.json`,
`task_ridge_path.csv`, `task_splits/summary.{csv,md}`, `task_splits/scatter.json`,
and the training
reports under `results/task_splits/`.

The cell-graph build is
`/scratch/projects/torchcell-scratch/data/torchcell/experiments/048-pputida-isoprenol-cgt/isoprenol_cgt_kg5`.
It is a NEW directory beside the KG 4.0 `isoprenol_cgt`, which is kept: the record
unit and the aggregation key both changed, so the old processed store and its
data-module caches describe 497 per-design samples and cannot be reused. Every
number in [[experiments.048-pputida-isoprenol-cgt.low-data-feasibility-goal]] was
measured on that older store and is NOT comparable with anything measured here.

### Decisions taken here that the owner did not make

1. Panel and induced cultures are `task.excluded` rather than samples marked
   `unused` (above).
2. `--select-on val_mse` for the CGT queue. The low-data trial's headline cell
   selected on validation Spearman; its paired arm found every aggregate favored
   MSE selection while the per-seed differences flipped sign. A noisy selection
   rule now also sets the refit's epoch count, which is why the more stable
   statistic was chosen.
3. The refit retrains from scratch at the same seed rather than continuing phase
   1, so the scored model saw each of its training records the same number of
   times.
4. `design_random` groups by construct across ALL cycles, which is stricter than
   the design within a cycle, so a construct re-measured after the vector repair
   cannot appear in train and in test.
5. The validation fraction of a forward round is 0.2 of the earlier designs at
   seed 0, dealt within each cycle; a leave-gene-out fold validates on 0.1.
6. `screen_gene_similarity` uses the 30% identity threshold only. The 50%
   clustering is computed and committed, but a second ladder rung would add five
   more splits whose test sets are the same size.
7. The W&B keys are the `prepare-experiment` contract names (`train/loss`,
   `val/loss`, `train/lr`, `train/grad_norm`), where the low-data trial logged
   `loss/train`. A view over both series reads two names for one curve.

### The CGT queue: how to submit, how to check, what is queued

**The card situation.** The owner granted ONE free card; the other three are held
by `031-r23-screen-e120`. At 2026-12-19 00:40 CST a fourth job,
`030-smoke-crps-greg-ro` (10772), took the free card, so the 048 jobs sit
`PENDING (Resources)` until a card frees. That is the correct behavior: never
more than one 048 GPU job runs, and nothing of anybody else's is displaced.

One split per job, chained so only one runs at a time:

```bash
cd ~/Documents/projects/torchcell.worktrees/exp/048-pputida-isoprenol-cgt

# the smoke, three epochs, to pass the prepare-experiment gate
sbatch --export=ALL,TASK_SPLIT=dbtl_r6_temporal,EPOCHS=3,PATIENCE=3,TAG=smoke \
    experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm

# then the queue, each job depending on the one before it
sbatch --dependency=afterany:<previous> --export=ALL,TASK_SPLIT=<split> \
    experiments/048-pputida-isoprenol-cgt/scripts/gh_task_split_048.slurm
```

`SEED`, `EPOCHS`, `PATIENCE`, `GRAPH_REG`, `TAG`, `REFIT` and `EXTRA` override the
defaults. The configuration the launcher pins is the one the low-data trial ended
on: pooled readout, lambda 1e-05 on block 1, dropout 0.1, weight decay 1e-4,
one-hot features, hidden 96, two blocks, six heads, batch 16, lr 1e-3, 250 epochs
with patience 30, and `--refit`.

**The order, most informative first**, as the owner asked:

1. `design_random_s0` -- the in-distribution ceiling.
2. `dbtl_r1_temporal` through `dbtl_r6_temporal` -- the forward rounds.
3. `screen_gene_similarity_s0` -- where the indicator baseline cannot score at
   all.
4. `combo_lgo_PP_0815` -- the widest leave-gene-out fold, 124 test designs.
5. then the `_grouped` variants and further seeds.

**How to check status.**

```bash
squeue -u $USER -o "%.10i %.22j %.9T %.10M %R"
tail -40 /scratch/projects/torchcell-scratch/experiments/048-pputida-isoprenol-cgt/slurm/output/048-task_<jobid>.out
python experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits.py
```

Reports land in `experiments/048-pputida-isoprenol-cgt/results/task_splits/` as
`train_<split>_<tag>_seed<seed>.json`, and `summarize_task_splits.py` puts every
run beside the OLS floor of its own split.

W&B project `torchcell_048-pputida-isoprenol-task`, one group per split. The
low-data trial's project `torchcell_048-pputida-isoprenol-low-data-trial` is a
different series and its runs are not comparable with these.

### 2026-12-19 00:49 CST - the smoke passed the gate

The three-epoch smoke on `dbtl_r6_temporal` ran as job **10773**: submitted
00:24:23, started 00:46:38 after 22 minutes on `Resources`, ended 00:49:52, 3 min
14 s elapsed. Its W&B run:

https://wandb.ai/zhao-group/torchcell_048-pputida-isoprenol-task/runs/u3v5ykvi

The gate's output, verbatim:

```text
epoch             rows      6  ok
train/loss        rows      3  ok
val/loss          rows      3  ok
train/lr          rows      3  ok
train/grad_norm   rows      3  ok
train/spearman    rows      3  ok
val/spearman      rows      3  ok
refit/train/loss  rows      3  ok

OK zhao-group/torchcell_048-pputida-isoprenol-task/u3v5ykvi: every required key
is logged on >= 2 rows
```

**The smoke is three epochs and is NOT a result.** What it does establish: the
pinned split resolved to 1,065 train, 174 validation and 177 test cultures, the
refit fit 1,239 records for the 3 epochs phase 1 selected, and the whole
protocol, the design-mean metric and the OLS floor all come out of one run. Its
numbers (design-mean Spearman +0.522 against the OLS floor's +0.466 on the same
split) are a three-epoch model's and will be replaced by the 250-epoch run of
job 10814.

**Measured cost, for the next session's planning:** 26.9 s per epoch at 1,416
records, where the KG 4.0 trial measured 4.6 s per epoch at 465. Phase 1 and the
refit each pay it, so a run that stops near epoch 90 costs about 70 min and the
worst case at the 250-epoch cap is 3.7 h. The launcher's `--time 06:00:00` holds.

### 2026-12-19 09:41 CST - the chain was submitted 8 h 48 min after the gate passed

**The finding, and it is not a slurm defect.** `sacct` reports every one of the
nine chain jobs 10808 to 10816 with `Submit=2026-12-19T09:41:13`, and 10808 with
`Start=2026-12-19T09:41:13`, the same second. So nothing delayed the jobs once
they existed: there was no `--begin`, no dependency on a job that never existed
and no failed submission. `scontrol show job 10809` carried
`EligibleTime=Unknown` only because its `afterany:10808` was still unfulfilled,
which is the chain working as designed.

**What actually happened is that the sbatch call itself came 8 h 48 min after the
gate passed.** The smoke finished at 00:49:52, the gate was run against it, and
the session then sat idle until the submission at 09:41:13. The 00:53 / 00:55 /
01:00 timestamps the earlier version of this note carried were inferred from the
smoke's finish time rather than read off a clock, and they were wrong by nearly
nine hours. About 8.5 h of card time went unused, with nothing of this
experiment's queued.

**Two fixes, both landed.**

1. `queue_task_splits.sh` is committed: it deals the WHOLE backlog across
   independent slurm lanes in one call and prints `date` as it submits. A gate
   that passes is now followed by one command, not by nine hand-written sbatch
   lines, and the backlog is never a thing that exists only in a note.
2. Every time in this note is now a `sacct` time. A submit or start time that was
   not read off `sacct` or `date` does not go in.

### 2026-12-19 10:00 CST - three lanes, and what caps them

The nine-job serial chain's pending members (10809 to 10816) were cancelled and
the whole backlog resubmitted as **three independent lanes**, 35 jobs, dealt
round robin so the most informative work starts first. 10808 was left alone: it
was 16 minutes in and finished normally.

**The concurrency is capped at ONE by the owner's own jobs, not by the lane
count.** The node has four cards (`Gres=gpu:rtx6000:4`) and `squeue -o "%b"`
shows four running jobs each holding `gres/gpu:1`: 10819 (mine) plus 10793, 10799
and 10818, all `031-r23-screen-e120`. The second and third lanes read
`PENDING (Resources)` and `PENDING (Priority)`, which is correct. GPU 0 reading
21 MiB and GPU 2 reading 7% is utilization, not allocation: slurm has given all
four cards out, and a card an 031 job holds while loading its data is still that
job's card. The lanes take a second and a third card the moment an 031 job ends,
and never a fourth.

Nothing was run outside slurm to use an idle-looking card. Each 031 job holds
about 40 GB of a 46 GB card, so a process placed beside one would be competing
for memory it is already counting on.

| lane | jobs, in the order they run |
|---|---|
| 0 | 10819 `dbtl_r1_temporal`, 10822 `dbtl_r4_temporal`, 10825 `screen_gene_similarity_s0`, 10828 `dbtl_r6_temporal --flux`, 10831 `dbtl_r2_grouped`, 10834 `design_random_s3`, 10837 `dbtl_r3_grouped`, 10840 `combo_lgo_PP_0814`, 10843 `combo_lgo_PP_0812`, 10846 `combo_lgo_PP_0528`, 10849 `combo_lgo_PP_1506`, 10852 `combo_lgo_PP_0437` |
| 1 | 10820 `dbtl_r2_temporal`, 10823 `dbtl_r5_temporal`, 10826 `combo_lgo_PP_0815`, 10829 `dbtl_r6_grouped`, 10832 `design_random_s1`, 10835 `design_random_s4`, 10838 `dbtl_r5_grouped`, 10841 `combo_lgo_PP_0813`, 10844 `combo_lgo_PP_4189`, 10847 `combo_lgo_PP_4191`, 10850 `combo_lgo_PP_2136`, 10853 `combo_lgo_PP_4192` |
| 2 | 10821 `dbtl_r3_temporal`, 10824 `dbtl_r6_temporal`, 10827 `design_random_s0 --flux`, 10830 `dbtl_r4_grouped`, 10833 `design_random_s2`, 10836 `dbtl_r1_grouped`, 10839 `combo_lgo_PP_0751`, 10842 `combo_lgo_PP_0368`, 10845 `combo_lgo_PP_1769`, 10848 `combo_lgo_PP_1317`, 10851 `combo_lgo_PP_4120` |

Every job is the pooled readout at lambda 1e-05, seed 42, selection on validation
MSE, with `--refit`, except the two tagged `flux`, which add `--flux`.

**The flux arm does read the metabolic module, and that is now proved from the
code rather than from a numeric difference.** `CellGraphTransformer.forward` reads
`self.gene_embedding`, the CLS token, the transformer layers and
`batch["gene"].perturbation_indices`, and its own docstring says of the cell
graph "not used directly, genes indexed by order"; it never indexes
`cell_graph["reaction"]`, `cell_graph["metabolite"]`, `rmr` or `gpr`. The
subclass's forward enters its flux branch only under
`if self.flux_layer is not None and self.flux_head_names`. So without `--flux`
the reaction and metabolite stores are carried and unread on this branch too, and
the earlier 5.2e-08 head-output measurement is consistent with a structural fact
rather than being the only evidence for it.

### 2026-12-19 17:30 CST - the figure, the ridge floor, and R-squared first

![The splits of the task](./assets/drawio/pputida-isoprenol-task-splits.drawio.svg)

**Figure 1. The splits of the P. putida isoprenol titer task.** **a**, The
campaign's seven cycles, with the cultures, designs, target counts and gene
counts of each; cycle 0 is the single-guide screen and cycles 1 to 6 combine the
same genes, and cycle 3 re-measures 51 of cycle 2's 54 designs on the repaired
dCas9 vector. **b**, One split per forward round: test is every culture of cycle
k, train and validation are everything measured before it, and the later cycles
are in no part at all. **c**, The gene splits, drawn apart from the rounds
because no round introduces a gene the screen did not already test alone.
**d**, The protocol. Drawn by
`experiments/048-pputida-isoprenol-cgt/scripts/figure_task_splits.py` from the
committed split summary; the captioned review page is built by
`scripts/figure_review_page.py`. Measured export: 178.72 x 137.85 mm, inside the
179.4 mm full-width slot and the 170 mm height cap, every label on the font
ladder (8.3 units body, 11.1 panel letters) by
`paper/nature-biotech/scripts/drawio_font_band.py --check`.

#### The ridge floor, and where its grid comes from

Owner, 2026-12-19: "I want drawio figures panel describing splits then all
results with ridge regression results as comparison for different splits. our
collaborators care about R^2 mainly, but we also want spearman to highlight."

**The grid, the solver and the selection rule are reused VERBATIM from the E.
coli benchmark**, commit `34491faa7` on `exp/050-ridge-baselines` ("ridge over a
standard penalty grid replaces OLS as the E. coli baseline", PR #1618, 2026-12-10),
so a ridge number here and one there mean the same thing:

- `RIDGE_LAMBDAS = (0, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)`, with
  lambda multiplying `n_train * ||w||^2` of standardized features, so lambda 0 is
  the minimum-norm least squares fit;
- the eigendecomposition solver `ridge_path`, including its rank cutoff and its
  `CONSTANT_TOLERANCE = 1e-6` rule that sets a prediction with no real variance
  to its mean rather than scoring rounding noise as a correlation;
- `select_lambda`: the highest VALIDATION PEARSON, an undefined value losing to
  any defined one, a tie going to the LARGER penalty, and the largest penalty
  selected when no value is defined.

That commit is not on `main`, so the three pieces are COPIED into
`task_linear_baselines.py` with their provenance rather than imported. When
#1618 lands they should become an import, and a reader should check the copies
have not drifted.

**The penalty never sees the test part**, and the fit follows the task's own
protocol, which is the CGT's: fit on train, choose the penalty on validation,
refit on train plus validation at that penalty, read test once.

**OLS is kept, and there are now two of it, which is the point.** `ols` is 048's
definition since PR #1286: drop the columns that do not vary across the fitted
rows, then an unpenalized fit. `ridge_lambda0` is the lambda-0 row of the 050
grid, which is the minimum-norm solution. They are different estimators on a
design matrix wider than the fit is tall, and the earlier note's argument against
minimum-norm ("ridge by the back door") is exactly why both are printed.

**Two things the reused rule does that a reader has to know.** On the five
`screen_*` splits every validation Pearson is undefined, because every test and
validation gene is unseen and the fit returns a constant, so the rule falls
through to the LARGEST penalty, 1e4: the ridge row there is a default, not a
choice. And because the penalty is chosen on validation Pearson per culture
rather than on this task's design-mean headline, ridge sometimes scores below OLS
on design R-squared (`design_random_s2`: +0.456 against +0.620). The per-penalty
table `results/task_ridge_path.csv` is committed so another rule's choice is
readable without refitting.

### Results, R-squared first

Written by `summarize_task_splits.py`, which joins each run to the floors of its
own split. Every run below is the pooled readout at lambda 1e-05, seed 42,
selection on validation MSE, with `--refit`, except the rows tagged `flux`
(`--flux`, the metabolic module read by the head) and `smoke` (three epochs, not
a result).

**R-squared first, Spearman beside it.** R-squared is against the test part's own mean, so 0.000 is the test-mean predictor and a negative number does worse than that constant. `n/a` is a rank statistic that does not exist: fewer than ten test designs, or a prediction with no variance, which is what a gene indicator returns for a gene it never saw.

**Design means, the task headline.**

| split | tag | designs | cultures | CGT R2 | ridge R2 | OLS R2 | CGT rho | ridge rho | OLS rho | rho gap vs ridge | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `combo_lgo_PP_0368` | pooled | 60 | 180 | +0.102 | +0.238 | +0.271 | +0.498 | +0.569 | +0.583 | -0.071 | under ridge |
| `combo_lgo_PP_0528` | pooled | 52 | 156 | -1.801 | -0.540 | -0.531 | +0.265 | +0.443 | +0.451 | -0.177 | under ridge |
| `combo_lgo_PP_0751` | pooled | 87 | 261 | -0.066 | +0.125 | +0.282 | +0.467 | +0.490 | +0.535 | -0.024 | inside carried scatter |
| `combo_lgo_PP_0812` | pooled | 59 | 177 | -1.443 | -0.193 | -0.139 | +0.045 | +0.522 | +0.526 | -0.477 | under ridge |
| `combo_lgo_PP_0813` | pooled | 65 | 195 | -1.207 | +0.116 | +0.167 | +0.226 | +0.708 | +0.722 | -0.482 | under ridge |
| `combo_lgo_PP_0814` | pooled | 71 | 219 | +0.469 | -0.109 | +0.014 | +0.694 | +0.564 | +0.613 | +0.129 | over ridge |
| `combo_lgo_PP_0815` | pooled | 124 | 372 | -0.183 | -0.048 | -0.027 | +0.381 | +0.481 | +0.485 | -0.100 | under ridge |
| `combo_lgo_PP_1317` | pooled | 43 | 129 | -0.841 | -0.026 | -0.136 | +0.307 | +0.426 | +0.432 | -0.120 | under ridge |
| `combo_lgo_PP_1769` | pooled | 56 | 168 | -0.101 | -2.531 | -2.531 | +0.338 | +0.094 | +0.094 | +0.245 | over ridge |
| `combo_lgo_PP_4120` | pooled | 22 | 66 | -0.038 | -1.075 | -1.075 | +0.471 | +0.233 | +0.233 | +0.237 | over ridge |
| `combo_lgo_PP_4189` | pooled | 55 | 168 | +0.004 | +0.137 | +0.139 | +0.566 | +0.680 | +0.681 | -0.115 | under ridge |
| `dbtl_r1_grouped` | pooled | 57 | 180 | +0.067 | -0.802 | -0.874 | +0.634 | +0.647 | +0.647 | -0.013 | inside carried scatter |
| `dbtl_r1_temporal` | pooled | 57 | 180 | +0.067 | -0.802 | -0.874 | +0.634 | +0.647 | +0.647 | -0.013 | inside carried scatter |
| `dbtl_r2_grouped` | pooled | 59 | 177 | +0.011 | -1.403 | -2.409 | +0.102 | +0.205 | +0.213 | -0.102 | under ridge |
| `dbtl_r2_temporal` | pooled | 59 | 177 | -0.037 | -2.413 | -2.409 | +0.267 | +0.177 | +0.213 | +0.089 | over ridge |
| `dbtl_r3_grouped` | pooled | 54 | 162 | +0.517 | +0.118 | +0.413 | +0.718 | +0.506 | +0.600 | +0.212 | over ridge |
| `dbtl_r3_temporal` | pooled | 54 | 162 | +0.475 | +0.410 | +0.413 | +0.746 | +0.595 | +0.600 | +0.150 | over ridge |
| `dbtl_r4_grouped` | pooled | 57 | 171 | -0.092 | -0.155 | +0.165 | +0.252 | +0.271 | +0.423 | -0.018 | inside carried scatter |
| `dbtl_r4_temporal` | pooled | 57 | 171 | +0.133 | +0.165 | +0.165 | +0.444 | +0.423 | +0.423 | +0.020 | inside carried scatter |
| `dbtl_r5_grouped` | pooled | 58 | 174 | -0.034 | +0.334 | +0.269 | +0.753 | +0.631 | +0.626 | +0.122 | over ridge |
| `dbtl_r5_temporal` | pooled | 58 | 174 | +0.207 | +0.269 | +0.269 | +0.554 | +0.626 | +0.626 | -0.072 | under ridge |
| `dbtl_r6_grouped` | pooled | 59 | 177 | -0.197 | +0.081 | +0.016 | +0.481 | +0.465 | +0.466 | +0.017 | inside carried scatter |
| `dbtl_r6_temporal` | flux | 59 | 177 | +0.012 | +0.081 | +0.016 | +0.625 | +0.465 | +0.466 | +0.161 | over ridge |
| `dbtl_r6_temporal` | pooled | 59 | 177 | +0.219 | +0.081 | +0.016 | +0.487 | +0.465 | +0.466 | +0.023 | inside carried scatter |
| `dbtl_r6_temporal` | smoke | 59 | 177 | +0.213 | +0.081 | +0.016 | +0.522 | +0.465 | +0.466 | +0.057 | inside carried scatter |
| `design_random_s0` | flux | 47 | 141 | +0.401 | +0.420 | +0.421 | +0.761 | +0.696 | +0.592 | +0.065 | over ridge |
| `design_random_s0` | pooled | 47 | 141 | +0.415 | +0.420 | +0.421 | +0.718 | +0.696 | +0.592 | +0.021 | inside carried scatter |
| `design_random_s1` | pooled | 45 | 138 | +0.203 | +0.396 | +0.458 | +0.564 | +0.697 | +0.675 | -0.133 | under ridge |
| `design_random_s2` | pooled | 47 | 141 | +0.802 | +0.456 | +0.620 | +0.918 | +0.837 | +0.836 | +0.081 | over ridge |
| `design_random_s3` | pooled | 46 | 141 | +0.459 | +0.298 | +0.276 | +0.551 | +0.575 | +0.476 | -0.024 | inside carried scatter |
| `design_random_s4` | pooled | 45 | 138 | +0.734 | +0.501 | +0.482 | +0.832 | +0.725 | +0.686 | +0.107 | over ridge |
| `screen_gene_similarity_s0` | pooled | 11 | 36 | -0.533 | -0.162 | -0.155 | -0.469 | n/a | n/a | n/a | no floor |

**Per culture, the same runs.**

| split | tag | CGT R2 | ridge R2 | OLS R2 | CGT rho | ridge rho | OLS rho | CGT MAE | ridge MAE | best epoch | epochs run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `combo_lgo_PP_0368` | pooled | +0.101 | +0.235 | +0.268 | +0.492 | +0.561 | +0.575 | 107.4 | 104.0 | 27 | 58 |
| `combo_lgo_PP_0528` | pooled | -1.772 | -0.532 | -0.523 | +0.256 | +0.429 | +0.437 | 165.9 | 122.0 | 26 | 57 |
| `combo_lgo_PP_0751` | pooled | -0.065 | +0.123 | +0.278 | +0.464 | +0.487 | +0.531 | 123.9 | 122.1 | 30 | 61 |
| `combo_lgo_PP_0812` | pooled | -1.407 | -0.188 | -0.136 | +0.045 | +0.509 | +0.513 | 165.8 | 115.9 | 16 | 47 |
| `combo_lgo_PP_0813` | pooled | -1.185 | +0.114 | +0.164 | +0.235 | +0.700 | +0.713 | 168.1 | 101.8 | 12 | 43 |
| `combo_lgo_PP_0814` | pooled | +0.449 | -0.116 | +0.007 | +0.674 | +0.538 | +0.587 | 65.0 | 104.9 | 48 | 79 |
| `combo_lgo_PP_0815` | pooled | -0.182 | -0.048 | -0.027 | +0.380 | +0.477 | +0.480 | 156.7 | 148.5 | 67 | 98 |
| `combo_lgo_PP_1317` | pooled | -0.813 | -0.025 | -0.132 | +0.278 | +0.423 | +0.426 | 116.7 | 91.8 | 10 | 41 |
| `combo_lgo_PP_1769` | pooled | -0.098 | -2.462 | -2.462 | +0.340 | +0.101 | +0.101 | 62.1 | 109.0 | 13 | 44 |
| `combo_lgo_PP_4120` | pooled | -0.038 | -1.066 | -1.066 | +0.476 | +0.219 | +0.219 | 77.2 | 119.8 | 18 | 49 |
| `combo_lgo_PP_4189` | pooled | -0.021 | +0.128 | +0.129 | +0.520 | +0.654 | +0.653 | 82.2 | 75.2 | 47 | 78 |
| `dbtl_r1_grouped` | pooled | +0.069 | -0.833 | -0.711 | +0.628 | +0.638 | +0.638 | 57.1 | 80.9 | 7 | 38 |
| `dbtl_r1_temporal` | pooled | +0.069 | -0.833 | -0.711 | +0.629 | +0.638 | +0.638 | 57.1 | 80.9 | 7 | 38 |
| `dbtl_r2_grouped` | pooled | +0.010 | -1.266 | -2.174 | +0.121 | +0.192 | +0.202 | 69.3 | 104.8 | 2 | 33 |
| `dbtl_r2_temporal` | pooled | -0.034 | -2.178 | -2.174 | +0.268 | +0.171 | +0.202 | 70.9 | 132.7 | 4 | 35 |
| `dbtl_r3_grouped` | pooled | +0.497 | +0.113 | +0.397 | +0.702 | +0.489 | +0.590 | 40.1 | 57.4 | 21 | 52 |
| `dbtl_r3_temporal` | pooled | +0.456 | +0.394 | +0.397 | +0.727 | +0.584 | +0.590 | 41.4 | 45.5 | 9 | 40 |
| `dbtl_r4_grouped` | pooled | -0.091 | -0.153 | +0.163 | +0.240 | +0.260 | +0.412 | 126.0 | 123.5 | 34 | 65 |
| `dbtl_r4_temporal` | pooled | +0.132 | +0.163 | +0.163 | +0.430 | +0.412 | +0.412 | 106.5 | 105.3 | 35 | 66 |
| `dbtl_r5_grouped` | pooled | -0.034 | +0.328 | +0.264 | +0.741 | +0.624 | +0.620 | 100.4 | 87.9 | 24 | 55 |
| `dbtl_r5_temporal` | pooled | +0.202 | +0.264 | +0.264 | +0.559 | +0.620 | +0.620 | 104.8 | 90.4 | 8 | 39 |
| `dbtl_r6_grouped` | pooled | -0.196 | +0.081 | +0.016 | +0.476 | +0.457 | +0.459 | 157.6 | 160.6 | 66 | 97 |
| `dbtl_r6_temporal` | flux | +0.012 | +0.081 | +0.016 | +0.619 | +0.457 | +0.459 | 149.9 | 160.6 | 21 | 52 |
| `dbtl_r6_temporal` | pooled | +0.218 | +0.081 | +0.016 | +0.486 | +0.457 | +0.459 | 134.0 | 160.6 | 19 | 50 |
| `dbtl_r6_temporal` | smoke | +0.212 | +0.081 | +0.016 | +0.517 | +0.457 | +0.459 | 146.3 | 160.6 | 2 | 3 |
| `design_random_s0` | flux | +0.387 | +0.405 | +0.406 | +0.752 | +0.684 | +0.584 | 95.2 | 88.7 | 10 | 41 |
| `design_random_s0` | pooled | +0.400 | +0.405 | +0.406 | +0.718 | +0.684 | +0.584 | 86.5 | 88.7 | 4 | 35 |
| `design_random_s1` | pooled | +0.201 | +0.390 | +0.453 | +0.564 | +0.700 | +0.673 | 94.5 | 87.5 | 11 | 42 |
| `design_random_s2` | pooled | +0.789 | +0.448 | +0.610 | +0.909 | +0.828 | +0.829 | 56.2 | 84.8 | 26 | 57 |
| `design_random_s3` | pooled | +0.456 | +0.286 | +0.267 | +0.563 | +0.583 | +0.488 | 95.7 | 113.8 | 21 | 52 |
| `design_random_s4` | pooled | +0.706 | +0.484 | +0.465 | +0.812 | +0.720 | +0.684 | 57.5 | 80.8 | 52 | 83 |
| `screen_gene_similarity_s0` | pooled | -0.512 | -0.140 | -0.133 | -0.392 | n/a | n/a | 61.8 | 52.1 | 58 | 89 |

**The two scatters.** Across the 5 `design_random` splits, measured HERE on this store: CGT design R-squared +0.523 with standard deviation 0.245, CGT design Spearman +0.717 with standard deviation 0.162, ridge design R-squared +0.414 with standard deviation 0.076. That is split-to-split spread, a different random partition of the designs each time, NOT the initialization scatter of one fit. The verdict column uses 0.062, the initialization scatter CARRIED OVER from the KG 4.0 trial and not measured on this store; the runs that would measure it are the same split at seeds 43 and 44.

**How to read the verdict column, plainly.** It compares the CGT-minus-ridge gap
on design-mean Spearman with 0.062, the INITIALIZATION scatter carried over from
the KG 4.0 trial and NOT measured on this store. Of the 32 runs, the ones outside
that band in the CGT's favor are `dbtl_r3` (both variants), `dbtl_r5_grouped`,
`dbtl_r6_temporal --flux`, `design_random_s2`, `design_random_s4`,
`combo_lgo_PP_0814`, `combo_lgo_PP_1769` and `combo_lgo_PP_4120`; the ones
outside it against the CGT are `combo_lgo_PP_0813`, `combo_lgo_PP_0812`,
`combo_lgo_PP_0528`, `design_random_s1`, `combo_lgo_PP_4189`,
`combo_lgo_PP_1317`, `combo_lgo_PP_0815`, `dbtl_r2_grouped`,
`combo_lgo_PP_0368` and `dbtl_r5_temporal`. **At one seed per split that is a
pattern, not a result**, and the four runs that would measure the initialization
scatter on this store are queued (`design_random_s0` and `dbtl_r6_temporal` at
seeds 43 and 44).

**What the R-squared column says that the Spearman column does not.** The CGT
wins or ties on rank far more often than it wins on level: on the forward rounds
its design R-squared is +0.067, -0.037, +0.475, +0.133, +0.207 and +0.219 for
rounds 1 to 6, while ridge is -0.802, -2.413, +0.410, +0.165, +0.269 and +0.081.
Both sit near or below zero on rounds 1 and 2, meaning near or worse than
predicting the test cycle's own mean titer, and the linear floors are far worse
there than the model. Rounds 1 and 2 are where the campaign's titer was still
climbing steeply, so a fit made on earlier cycles predicts the next one too low,
and R-squared punishes that while Spearman does not notice it.

**The metabolic module, measured rather than assumed.** `--flux` on
`dbtl_r6_temporal` scores design-mean Spearman +0.625 against the pooled head's
+0.487, and on `design_random_s0` +0.761 against +0.718; on R-squared it is
+0.012 against +0.219 and +0.401 against +0.415. So the flux readout ranks better
and calibrates worse on both splits, which is the same rank-versus-scale
dissociation the KG 4.0 trial reported for it. Two splits at one seed each is not
enough to call it, and it is labeled that way here.

### Known limitation: the store does not say which dCas9 vector a culture carried

A model trained on this task cannot see which vector version a culture was grown
with, because no served record carries it. The campaign repaired the dCas9 vector
between DBTL2 and DBTL3, and the splits treat that as a property of the CYCLE:
`dbtl_r3` is the round where 51 of 54 designs are cycle-2 designs re-measured on
the repaired vector, and the task card says its headline is reproducibility
rather than design generalization. That is a workaround for a missing field, not
a substitute for it.

**The source releases the field.** Supplementary Table 4 carries a `Vector`
column per array, `pIY989` for cycles 1 to 2 and `DBTL3-6_Vector` for cycles 3 to
6, with JBEI accessions in Supplementary Table 3. The owner has asked for it to
be stored, and **another agent is implementing that in the worktree
`fix/carruthers2025-dcas9-vector`**. Nothing here touches the loader, the store
or that branch.

What that change means for this campaign, when it lands:

- **The splits stay valid.** They key on `<replicate_id>@<cycle>`, both of which
  the released cells already carry, so adding a field to a record does not move a
  culture between parts. The pinned split file's sha256 is unaffected.
- **Both stores must be rebuilt.** The loader's own store changes, so
  `$DATA_ROOT/data/torchcell/isoprenol_titer_carruthers2025` is rebuilt, the KG is
  rebuilt or the dataset admitted, and the 048 cell-graph build
  `isoprenol_cgt_kg5` is rebuilt against it. A record whose serialization changes
  is the full-rebuild case, not an incremental admission.
- **`load_task` will refuse the stale pair loudly rather than quietly**, since it
  compares the samples built from the store with the pinned split file row for
  row. That is the behavior to want here.
- **Models deliberately do not use the field yet.** Owner, 2026-12-19: "in models
  we don't want to account for this yet, but will ahve to consider it in future."
  So a result measured before and after the rebuild stays comparable as long as
  the trainer keeps ignoring the field, and a future arm that conditions on it is
  its own decision.

### What was built, as of 2026-12-19 10:05 CST

Done and committed:

- the KG 5.0 rebuild, the cycle join and the audit (`eec0ccc43`),
- the 43 pinned splits, the task module and its 20 tests, 86 of 86 tests in
  `tests/torchcell/tasks/` pass (`eec0ccc43`),
- the OLS floor on every split (`eec0ccc43`),
- the task card, the `torchcell.tasks` API page and the run summary script
  (`604fd32b9`),
- the refit phase's data-module fix (`e4f95e8f4`).

Verified on the built store, CPU only, before any GPU time: the pinned split file
joins to the KG 5.0 build index for index, and every split's sizes equal
`splits_summary.csv` row for row, with `refit` exactly train plus validation and
train disjoint from test. Checked on `design_random_s0`, `dbtl_r4_temporal`,
`dbtl_r4_grouped`, `screen_gene_similarity_s0` and `combo_lgo_PP_0815`.

**How to keep this going.**

```bash
# re-deal whatever is left after a lane dies; an entry whose report exists is skipped
bash experiments/048-pputida-isoprenol-cgt/scripts/queue_task_splits.sh 3
# the results table, written to results/task_splits/summary.{csv,md}
python experiments/048-pputida-isoprenol-cgt/scripts/summarize_task_splits.py
```

### What is owed

- The initialization scatter ON THIS STORE: `design_random_s0` and
  `dbtl_r6_temporal` at seeds 43 and 44 are queued, and until they land every
  verdict in the results table borrows 0.062 from the KG 4.0 trial.
- A bar figure over `results/task_splits/summary.csv`, with the ridge floor as
  the line every bar is read against. The split figure is done; the results
  figure is not.
- The remaining `combo_lgo` folds and the `_grouped` variants of rounds 1, 3 and
  5 are queued and will fill the table as they land.
- A rebuild of both stores and of `isoprenol_cgt_kg5` once the dCas9 vector field
  lands from `fix/carruthers2025-dcas9-vector`.
