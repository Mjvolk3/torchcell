---
id: 5fuj9lgecslllqr9763p5hw
title: 2026 12 21 Proteome Cohead
desc: ''
updated: 1797839592929
created: 1797839592929
---

## 2026.12.21 - The proteome co-head arm, and the overnight queue over the paired splits

**This note is the pick-up point for the campaign.** It carries the request, the
arms, the decision rules fixed before any result, what is built and where, the
flag-off equivalence evidence, the smoke run, the exact submit path and the job
ids, and every decision taken here that the owner did not make.

Branch `exp/048-pputida-isoprenol-cgt`, worktree
`~/Documents/projects/torchcell.worktrees/exp/048-pputida-isoprenol-cgt`.

### The request

Train the isoprenol CGT to predict the titer AND the Carruthers campaign proteome
jointly, behind a flag that turns the second head off, so the with and without
rows can be compared over the pinned splits of the benchmark task. Titer metrics
stay the comparison axis. The overnight priority is that both free GilaHyper cards
are working by morning on splits whose without-co-head report already exists, so
the review has paired rows.

### The arms

| arm | flag | report tag | what it answers |
|---|---|---|---|
| without co-head | none | `pooled` | already measured, 41 seed-42 reports under `results/task_splits/` |
| with co-head, weight 1.0 | `--proteome-cohead` | `cohead` | does a second supervised modality help or crowd out the titer |
| with co-head, weight 0.1 | `--proteome-cohead`, `PROTEOME_WEIGHT=0.1` | `cohead_w01` | is the answer a function of how hard the second term pulls |

Everything else is the configuration the task-split chain already runs: pooled
readout, graph regularization 1e-05 on block 1, dropout 0.1, weight decay 1e-4,
hidden 96, 2 blocks, 6 heads, batch 16, lr 1e-3, one-hot gene features, selection
on `val_mse`, the task's forward protocol (`--refit`), 250 epochs, patience 30,
seed 42.

### Decision rules, fixed before any result

1. The comparison is per split and per seed: a `cohead` row against the `pooled`
   row of the SAME split and seed, on the task's headline (test over design means)
   and on test Spearman and R-squared per culture.
2. The checkpoint is selected on the TITER objective in both arms. A model chosen
   on the proteome would not be the model the ablation is about.
3. The proteome loss is reported but is not a success criterion. The arm is about
   the titer.
4. A difference is read against the initialization scatter already measured on
   this store (`design_random_s0` and `dbtl_r6_temporal` at seeds 42, 43, 44),
   not against zero.

### What is built, and the two decisions inside it

**The store is a second store.** `queries/isoprenol_titer_proteome_048.cql` is a
SIBLING of the titer-only query, admitting
`CampaignProteomeCarruthers2025Dataset` beside
`IsoprenolTiterCarruthers2025Dataset` and `phen.graph_level IN ['global','node']`:
2,968 records. It builds to
`$DATA_ROOT/data/torchcell/experiments/048-pputida-isoprenol-cgt/isoprenol_cgt_kg5_proteome`,
leaving the titer-only store and its asserted 1,561-record count untouched.

**The sample is the culture, and the pairing is proved, not trusted.**
`CultureJoinAggregator` keys a record on its axis-aware perturbation set plus a
culture token. The token is `<replicate_id>@<cycle>`, and the cycle is read from
each side's own evidence: a titer record states it through its reference control
mean, as `campaign_table` already does, and a proteome record through
`(replicate_id, n_proteins)`, which is unique over all 1,407 rows of the proteome
loader's `preprocess/strain_cycles.csv` including the 381 cultures whose replicate
label alone names two cycles. Measured by
`scripts/verify_proteome_pairing.py` over both loader builds before any store was
built: **1,561 samples, 1,407 of them a titer plus a proteome, 154 titer-only (145
Source Data panel and induced cultures plus the 9 campaign cultures the deposit
does not cover), no group holding two of either.**

**The column set is pinned to the dense core, 1,016 proteins.** The COO contract
flattens a dict-valued label key-sorted and DISCARDS the keys, and a culture
quantifies 1,147 to 1,626 proteins, so position j is a different protein in
different cultures. The columns are therefore the proteins quantified in all
1,407 released cultures: 1,016 of the 1,842-locus union, cached in
`results/proteome_dense_core.json`. The union was not used because 826 of its loci
are absent from at least one culture, a mass-spectrometry non-detection is not
missing-at-random (a protein below the detection limit is a low-abundance protein,
not an unmeasured one), and a column detected in a minority of cultures would be
supervised by the minority that detected it. A per-sample observed mask is carried
anyway, so a non-dense column set stays expressible without a trainer change.

**The alignment is written by the graph processor, not decoded from the batch.**
This is the one place the plan for this work was wrong: since the keys are
discarded and the key sets differ, NO function of a collated batch can say which
protein a value is. `ProteomeAlignedPerturbation` subclasses `Perturbation` and
writes `gene.proteome_values` and `gene.proteome_mask` at `get()` time, where the
record's own keys still exist.

**The target transform is a modeling choice, stated as one.** Stored values are
percent of proteome spanning 1e-05 to 8.94. The target is `log1p` then per-protein
standardization computed on the TRAIN SPLIT ONLY; validation and test cultures
never contribute to those statistics. A column with fewer than two training
observations, or zero training variance, raises rather than being filled in. The
refit phase keeps phase 1's statistics rather than recomputing them over train plus
validation, so both phases minimize the same objective and the refit is a longer fit
of one model rather than a fit of a differently scaled one.

**The model needed no change.** The second head is the backbone's inherited
`per_gene` readout (`PerGeneHead`), whose [B, 5729] output is gathered to the
1,016 measured columns. Adding it shifts the RNG stream the titer head is drawn
from, so the two arms are not initialized identically; that is the arm, not a
defect.

### The correctness fix that had to land first

`titer_targets` averaged EVERY value of a sample through `phenotype_values_batch`
and never read `phenotype_type_indices`. With one label that is the titer. With a
proteome label in the store it returns the mean of the titer and ~1,443 protein
percentages, which would have been trained on and scored as a titer with no error
anywhere. The titer is now selected by its position in that graph's own
`phenotype_types`, per graph, because collation leaves the type indices local to
each graph. `tests/torchcell/trainers/test_048_train_isoprenol_cgt.py` pins it:
the two-label batch decodes the same titer as the one-label batch, and the old
decode's number (34.0 and 126.0 on the fixture) is asserted to be different.

### Flag-off equivalence

`screen_random_s0`, seed 42, 4 epochs, no refit, identical flags, run before and
after the change (`results/cohead_equivalence/`): `history`, `cgt`,
`cgt_test_design_means`, `best_epoch`, `lower_order_nulls`, `test_observed` and
`test_predicted` are all identical object for object. Test Spearman +0.118513,
Pearson +0.052325, standardized MSE 0.607238 in both.

### The smoke run

`screen_random_s0`, seed 42, 3 epochs, `--proteome-cohead --proteome-weight 1.0`,
GPU 0, report `results/cohead_smoke/train_screen_random_s0_coheadsmoke_seed42.json`.

W&B run `ymr88xob`:

<https://wandb.ai/zhao-group/torchcell_048-pputida-isoprenol-task/runs/ymr88xob>

The store built from the served graph in about six minutes and every assertion of
`campaign_table` passed on it. The co-head reports 1,016 columns at weight 1.0 with
all 375 samples of the split paired (train 300, val 39, test 36) and an observed
fraction of 1.0, which is what the dense-core column set guarantees. Both heads
emit and both losses log on one axis, nothing NaN:

| epoch | train/loss | val/loss | train/proteome_loss | val/proteome_loss |
|---|---|---|---|---|
| 0 | 0.9158 | 0.5172 | 1.0184 | 0.8768 |
| 1 | 0.5011 | 0.9157 | 1.0006 | 0.8692 |
| 2 | 0.1731 | 0.4649 | 0.9906 | 0.8812 |

Three epochs is a smoke, not a result: the titer numbers it prints are a
three-epoch model's and are not comparable with anything.

**Cost.** 15.3 s per epoch against 6.8 s for the titer-only arm on the same
300-record split, so the co-head is about 2.2x per epoch, and 9,409 added
parameters of 17.4 M. On the full splits (about 1,100 training records) the pooled
arm ran 30 to 45 s per epoch including its refit, so expect roughly a minute per
epoch here. Measured on the first queued run (`design_random_s0`, job 11010, W&B
`gs4fpinj`): 58.1, 58.3 and 52.6 s for its first three epoch intervals, so about
55 s per epoch at 1,134 training records, and 1.2 to 1.8 h per run once the refit
of the same length is counted.

### How it is queued

`scripts/queue_task_splits.sh` with `LANES=2`, which deals the `WORK` list round
robin into two independent serial `--dependency` chains of
`scripts/gh_task_split_048.slurm`. The co-head arm travels as
`EXTRA=--proteome-cohead`, and the weight as its own `PROTEOME_WEIGHT` variable
rather than a second word inside `EXTRA`, because `EXTRA` rides inside a
comma-separated `--export` list. The skip test reads the report file rather than
the queue, so the deal is run ONCE and then verified with `squeue`.

The backlog, in deal order (lane = position mod 2):

| # | split | tag | weight |
|---|---|---|---|
| 1 | `design_random_s0` | cohead | 1.0 |
| 2 | `dbtl_r6_temporal` | cohead | 1.0 |
| 3 | `dbtl_r4_temporal` | cohead | 1.0 |
| 4 | `dbtl_r2_temporal` | cohead | 1.0 |
| 5 | `design_random_s1` | cohead | 1.0 |
| 6 | `dbtl_r5_temporal` | cohead | 1.0 |
| 7 | `design_random_s0` | cohead_w01 | 0.1 |
| 8 | `dbtl_r6_temporal` | cohead_w01 | 0.1 |
| 9 | `dbtl_r3_temporal` | cohead | 1.0 |
| 10 | `dbtl_r1_temporal` | cohead | 1.0 |
| 11 | `design_random_s2` | cohead | 1.0 |
| 12 | `design_random_s3` | cohead | 1.0 |
| 13 | `design_random_s4` | cohead | 1.0 |
| 14 | `screen_gene_similarity_s0` | cohead | 1.0 |

Reports land in `results/task_splits/train_<split>_<tag>_seed42.json`, beside the
`pooled` reports they pair with, and `summarize_task_splits.py` rolls them up with
an `arm` column. W&B runs go to project
`torchcell_048-pputida-isoprenol-task`, one group per split.

### The cards, as they actually are

The 031 betaxanthin program and a 030 depth run hold slurm GPU indices 0, 1 and 2
on `gilahyper`, with their own dependency chains pending behind them; index 3
carries a 031 training process of its own. Only one gres is free by slurm's
accounting, so of the two lanes dealt here the first starts immediately and the
second PENDS until a card frees, which is the intended behavior and is what keeps
this campaign from taking a card away from 031.

### Pick-up

- `squeue -u $USER -n 048-task` for the lane state; slurm output under
  `/scratch/projects/torchcell-scratch/experiments/048-pputida-isoprenol-cgt/slurm/output/`.
- Re-running the deal is safe ONLY after the first deal has finished submitting:
  the skip test reads the report file, not the queue.
- What is owed after the runs land: the roll-up with the `arm` column, the paired
  comparison per split against the `pooled` row, and a verdict read against the
  initialization scatter rather than against zero.
