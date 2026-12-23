---
id: oms0dm08d9dc2ev4vjvxz3o
title: 2026 12 22 Dbtl Encoder Label Grid
desc: ''
updated: 1797982518972
created: 1797982518972
---

## 2026.12.22 - The 48 hour grid: encoders, label arms, metabolic readout, on the forward rounds

Written before the first `sbatch` of this campaign, per the standing rule. The
owner's instruction for the next 48 hours: train CRPS over BOTH labels, measure the
proteome three ways (co-head, absent, and as node features), find a GENERAL gene
encoding rather than gene identity, keep the best measured configuration as the
reference row, and score everything on the forward design-build-test-learn rounds,
because the headline he wants is R-squared against the DBTL round with the ridge
floor beside it.

### What was cancelled, and why

The queue held 79 jobs of the 2026-12-21 seeds-and-flux backlog, 75 of them pending.
They were cancelled at 2026-12-22 17:2x; the four jobs already running were left to
finish. The backlog was third and fourth seeds of the co-head arm on splits that the
new program does not lead with, at roughly 10 hours of wall time over four cards,
which is a fifth of the whole budget. The flux readout it carried is not lost: it is
re-queued below as its own arm with the metabolic side SIZED, which the cancelled
jobs did not do. Re-running any cancelled cell is one line of the queue script, since
the skip test reads the report file and not the queue.

### Four trainer changes this campaign needs, all on `train_isoprenol_cgt.py`

1. `--proteome-loss {mse,crps}`, defaulting to the titer's `--loss`. The per-gene head
   widens to K atoms and `masked_crps` scores it entry by entry, so a CRPS run now
   trains BOTH labels under a proper scoring rule. Before this the second head emitted
   a point under squared error and the arm could only be read as a regularizer on the
   trunk.
2. `--proteome-input`, the third label arm. The 1,016 measured columns are scattered
   onto their gene nodes and enter through the backbone's observed-label encoder, which
   adds an encoding of (value, observed flag) to every gene token before the readout
   pools them. **This arm is not a design-time predictor**: it reads a measurement
   taken on the culture whose titer it predicts. It answers whether the proteome
   carries titer information the genotype does not, and its number must never be
   quoted as a prediction of what a new design will produce. It refuses to run with
   `--proteome-cohead`, which would feed the second head its own target.
3. `--flux-hidden` and `--flux-reaction-embed`. The flux layer was pinned to the
   transformer's width; it now sizes beside it. The capacity sweep measured width and
   depth to be nearly inert on this task, so a ladder that moves only `--hidden` is not
   a size ladder of this model.
4. `--learnable-embedding N`, a free learned row per gene concatenated to the encoder's
   features. This is the arm that separates "the sequence encoders are worse than
   identity" from "this model needs identity at all": a general encoder plus a small
   learned identity says whether the sequence adds anything once identity is available.

Every report now also carries `param_breakdown`, the parameter count per child module,
so a score can be read against where the parameters are and not only how many there
are.

### The grid

One split family leads: the six forward rounds `dbtl_r1_temporal` to
`dbtl_r6_temporal`. `design_random_s0` rides along as the in-distribution ceiling on
the arms that reach it.

| Block | Arms | Splits | Seeds | Cells |
| :-- | :-- | :-- | --: | --: |
| A, encoder | one-hot, GenSLM, GenSLM + learned 64, each with and without the graph prior | 6 forward rounds | 2 | 72 |
| B, label | titer only, + proteome co-head, proteome as input, all CRPS on both labels | 6 forward rounds | 2 | 36 |
| C, readout and size | pooled against the flux readout at flux width 96, 192, 384 | 6 forward rounds | 1 | 24 |

Block A answers the general-encoding question the report is built around, B answers
the proteome question, C answers whether the metabolic node is worth reading and
whether sizing the metabolic side moves anything. A is queued first because the report
needs it.

### What is pinned

Objective CRPS with 32 atoms on the titer, selection on validation CRPS, the forward
protocol (`--refit`), graph prior 1e-05 on block 1 where it is on, six attention heads
whenever it is, width 96 and depth 2 from the capacity sweep's validation ranking.
Three smoke runs (11244 CRPS on both labels, 11245 proteome as input, 11246 flux
sizing) gate the queue: a block is not dealt until its smoke has written a report.

## 2026.12.22 - Block D: titer read from the metabolic module

Owner, 2026-12-22 23:40: "for readouts on titer we want to use the metabolic module that way we have the entire description of metabolism available."

Blocks A and B read titer from the pooled head. Block D repeats block B's three label arms (titer only, proteome co-head under CRPS, proteome as input) with `--flux`, one-hot genes, the graph prior on, `HIDDEN=96`, `FLUX_REACTION_EMBED=16`, seeds 42 and 43, all six forward rounds: 36 cells, tags `flux_titer`, `flux_cohead`, `flux_protinput`, results in `results/dbtl_grid/`. The pending cells of blocks A to C stay queued as the pooled controls and are given `Nice=100` so block D runs first.

State of the grid when this was queued: 79 of 138 cells reported, none failed. Measured so far (design-mean R-squared, mean of two seeds): one-hot with the graph prior is the best arm, +0.341 on round 6 against ridge +0.081; every GenSLM cell predicts a near constant (predicted sd under 1% of observed), not yet diagnosed.

Owner, 2026-12-22 23:52: "ok ppoled and metabolic ndoe read out are both legitamate." Both readouts are scored going forward rather than one replacing the other. Block B (pooled label arms) was restored to full slurm priority beside block D (the same three label arms with `--flux`), so each flux cell has its pooled twin on the same round and seed.

Owner, 2026-12-23 00:00: three seeds for every arm Figure 2 plots. Blocks B and D gained seed 44, 36 more cells, jobs 11424 to 11459, so each of the six rounds carries a three-seed range on both the pooled and the flux readout. `queue_dbtl_grid.py` gained `--seeds`, because the skip test is the report file and a cell already queued but not yet run would otherwise be dealt twice.

## 2026.12.23 - The report rebuilt for the collaborators

Owner, 2026-12-23 00:20, on the Dec 22 report: "we ant the splits, the model cgt+metabolic
module . which seq embeddings, gem, gene-gene networks are used. optimization equations.
then our resutls over different splits. we need to try to beat ridge! ... then we want to
show code snipper for how to access task after downloading torchcell to get exact same
task. and we shoudl leavel link to leaderboard where we show the ridge results on these
splits uploaded." And at 00:45: "we plan to dileer to colleagurs so instead of what runs
next it shoudl be conclusion. main point is to show we can produce some model that can
beat ridges, and that tasks are freely available on torchcell for upload and comparison."

The report is now seven sections: the task and its splits, what the model reads, what is
optimized, the results over every family of split, the encoder ladder, the interval, and a
conclusion. Two tables are new, both generated by `report_tables.py`: `reference_table.tex`
names the six STRING v12.5 channels with their edge counts and the GEM with its sha256, and
`split_family_table.tex` puts the titer-only transformer against ridge on all five families
rather than on the six forward rounds alone. The objective section now prints the CRPS sum,
the graph-prior KL term and the step objective. The closing section carries a runnable
`load_task` snippet and points at the board.

Paid for out of the same document, so it stays at six pages: the planned-grid table, the
parameter table and the step-profile table are no longer printed, and the sweep table is cut
to six rows. The generators for all three are kept.

### Corrections taken from the Astra review

The 2026-12-23 review note (`notes/scratch.2026.12.23.000550-codex-cgt-metabolic-module-isoprenol.md`)
checked the frozen Dec 22 attachment against the source files and found several real errors.
Fixed in this rewrite: a negative design R-squared is worse than the HELD-OUT mean, not the
training mean, and round 1 at +0.067 is not "no better than a constant"; the split inventory
is 12 forward, 5 random-design, 16 leave-gene-out, 5 similarity-screen and 5 random-screen;
cycle 3 has 54 designs of which 51 are cycle-2 repeats, and cycle 2 has 59; ridge leads three
rounds, not two; the ladder whiskers are an observed seed range and panel d averages over both
graph-prior states; the capacity sweep's best test score (+0.374) sits at validation rank 11
of 18, not rank 7, so the claim that both criteria pick the same configuration was wrong and is
replaced by the 0.052 that selection on validation gave up; the coverage conclusion is
restricted to the one level measured.

### Two failed smoke jobs, both already fixed

`sacct` shows 11245 and 11246 FAILED on 2026-12-22. 11246 is the flux-size smoke: it built the
flux layer at a width other than the trunk's and raised `mat1 and mat2 shapes cannot be
multiplied (23584x96 and 128x1)` at the availability gate. That is the measurement behind the
comment in `queue_dbtl_grid.py:155`, and block C now scales `HIDDEN` and the flux layer
together. 11245 is the proteome-as-input smoke: it finished training and scoring, then raised
`KeyError: 'test_loss'` writing a W&B summary key that arm has no head for. The guard at
`train_isoprenol_cgt.py:2139` is that fix. Neither failure is open.

### The first grid flux cell repeats the round-6 pattern

`train_dbtl_r3_temporal_readout_flux_s_seed42.json`, the first flux cell of block C to land:
design R-squared -0.744, Spearman +0.789, MAE 82.7 ug/mL. On the same round the pooled
`task_splits` run scores R-squared +0.373 and Spearman +0.650, and ridge +0.410 and +0.595.
So the metabolic readout again ranks the held-out designs better than anything else measured
on that round and predicts their concentrations worse, which is the same split by metric the
round-6 flux run showed. Two rounds, one seed each, no pooled twin inside the grid yet.
Hypothesis (untested): the flux readout's location and scale are mis-set while its ordering is
informative, which is what an R-squared far below a strong Spearman decomposes into. A paired
pooled cell on round 3 at the same seed is queued and settles whether this is the readout or
the round.

## 2026.12.23 - A replicate floor, measured by accident

Three blocks deal the same cell. Block A's `onehot-greg`, block B's `label_titer` and block
C's `readout_pooled` agree in EVERY argument the trainer takes, the seed included, and differ
only in the tag. `replicate_spread.py` finds those collisions from the reports rather than
assuming them, and reports the gap between two runs of one configuration at one seed.

Measured over 12 pairs covering 6 configurations on rounds 1, 3 and 5: design R-squared gap
mean 0.070 and max 0.193, Spearman gap mean 0.053 and max 0.187, MAE gap up to 11.2 ug/mL.
The round-1 pairs agree to three decimals because they stop in their first epoch; the pairs
that train separate. Hypothesis (untested): nondeterministic reductions in the scattered
graph attention accumulate once training proceeds, which one pair rerun under deterministic
kernels would settle.

**This floor is tighter than seed scatter and it is the one every comparison has to clear.**
Re-seeding changes the initialization and the shuffling, so the 0.038 R-squared and 0.076
Spearman scatter now printed in the report mixes those in. A replicate pair changes nothing a
caller can set, so whatever separates it is the irreducible floor. The consequence for the
headline: the round-6 lead over ridge, +0.221 against +0.081, is a gap of 0.140, which is
above the mean replicate gap and BELOW the largest one measured. Round 6 therefore needs its
seeds more than the campaign needs another arm, and blocks B and D already carry seed 44 on
every round.

The duplication is not waste as long as it is read this way: it is the only replicate
measurement the campaign has. It is left running rather than cancelled.

### Tooling for the overnight rebuild

`summarize_task_splits.py` now takes `--runs` and `--out`, so the grid rolls up beside the
first rounds without overwriting the summary the published figures read:
`--runs task_splits dbtl_grid --out dbtl_grid`. `figure_dbtl_rounds.py` takes `--summary` and
`--arms published|grid`; a grid draw writes `dbtl_rounds_grid.*` and its own table, because an
`--arms grid` draw over a grid that has only reached rounds 1, 3 and 5 would otherwise empty
the report's Figure 3. One series never mixes objectives: the first rounds are squared error
selected on validation MSE, every grid cell is CRPS selected on validation CRPS.

A fixed-seed replicate also shows that `split_scatter` was counting rows, not splits, so three
seeds of `design_random_s0` were reported as three splits and pulled the spread toward the one
partition that was re-seeded. It now dedupes by split.

## 2026.12.23 - The flux readout at width 192 beats ridge on round 3

Block C's size ladder now has all three widths on round 3 at seed 42, and the width is
what decides the arm:

| round | flux_s (96) | flux_m (192) | flux_l (288) | pooled | ridge |
|---|---|---|---|---|---|
| 1 | +0.233 | **+0.283** | | +0.067 | -0.802 |
| 3 | -0.744 | **+0.454** | -0.701 | +0.373 | +0.410 |
| 5 | +0.121 | **+0.323** | | +0.072 | +0.269 |

Design-mean R-squared, one seed each. **`readout_flux_m` is the first arm in the campaign
to beat ridge on round 3**, +0.454 against +0.410, and it is the best arm on every round it
has been dealt. Against the replicate floor (mean 0.070, max 0.193 in design R-squared)
the round-3 and round-5 leads clear the largest gap measured; the round-1 lead over
`pooled` does not.

The optimum is interior rather than monotone. On round 3 both ends of the ladder fail on
magnitude while the middle succeeds, and they fail differently: `flux_s` keeps its ranking
(Spearman +0.789, the highest of any flux cell) while `flux_l` loses it too (-0.049).
`readout_pooled_l` is also negative on rounds 1 and 5 (-0.330, -0.292), so width 288 hurts
the plain readout as well and is not a flux-specific failure. Hypothesis, untested: 288 is
too wide for 1,416 cultures, and the width-96 magnitude failures are a mis-set location and
scale on the flux readout rather than a capacity limit, which the preserved ranking is
consistent with.

**A decision for the owner, not taken here: block D runs at width 96.** It sets
`FLUX_REACTION_EMBED` to 16 and leaves `HIDDEN` at the launcher default, which is the
`flux_s` rung, so its 54 queued cells (3 label arms x 3 seeds x 6 rounds) sit at the width
that loses to 192 on all three rounds measured. Its one landed cell, `flux_titer` on round
1, scored -4.393. Moving block D to `HIDDEN=192, FLUX_REACTION_EMBED=32` would re-deal 54
cells and break comparability with that cell. The queue was left alone: it keeps four cards
busy, the width-96 label arms are still a real measurement, and re-shaping the campaign
while the owner sleeps is his call to make, not an overnight one.

`label_titer` also reached round 6 at +0.349, now the best round-6 number, with
`onehot-greg` at +0.341. Those two are the same configuration under two tags, so the 0.008
between them is the replicate floor at work rather than a difference.

## 2026.12.23 - Two cells that correct the block above

**The block-D width concern recorded above is weaker than it reads.** `flux_titer` on round 3
scores +0.420 with Spearman +0.779, which beats ridge (+0.410) and comes within 0.034 of
`readout_flux_m` at twice the width. Block D's weak cells are rounds 1 and 2 (-4.393 and
-0.199); its round-3 cell is strong. Width 96 therefore carries the metabolic readout on some
rounds and not others, and the earlier sentence that it "loses to 192 on all three rounds
measured" covered block C only. The queue was left alone last night, which was the right
call for a reason that was not yet visible.

**`label_protinput` on round 6 scores +0.437**, the best number in the campaign on any round
against the hardest floor to beat on its own terms: ridge reaches +0.081 there. Proteome as
node features is the arm that produced it, which is the third label arm rather than either of
the two the report currently leads with. One seed.

Width 288 is now negative on every round it has: `readout_flux_l` -0.020, -0.701, -0.004, and
`readout_pooled_l` -0.330, -2.247, -0.292. That is six cells across both readouts, so the
widest rung fails independently of the flux layer.

## 2026.12.23 - The 06:00 draft, and the replicate pair that retracts the flux result

131 cells reported, 75 queued, four cards busy, and no job failed overnight. The four
CANCELLED jobs in `sacct` never started, cancelled at 17:32 on 2026-12-22 when the grid was
re-dealt.

**The flux result reported at 03:13 is withdrawn.** `flux_titer` and `readout_flux_s` on
round 3, seed 42, are the SAME configuration: identical in every training argument, 17,695,445
parameters each. They score design R-squared +0.420 and -0.744, mean absolute error 42.9 and
82.7 ug/mL, and Spearman +0.779 and +0.789. The claim that the flux readout beats ridge on
round 3 rests on which of two identical runs is read, so it is not a result. The width story
told at 02:13 and 03:13 goes with it, since flux_s and flux_m were never compared at matched
reproducibility.

The replicate floor now splits by readout, and the split is the method point of the draft:

| pairs | n | design R2 gap mean / max | Spearman gap mean / max | MAE gap mean / max |
|---|---|---|---|---|
| pooled readout | 20 | 0.052 / 0.193 | 0.044 / 0.187 | 3.2 / 11.2 |
| metabolic readout | 3 | 1.968 / 4.626 | 0.203 / 0.506 | 50.0 / 103.1 |

The metabolic readout is irreproducible at fixed seed by a factor of 38 in design R-squared
against the pooled readout. On round 3 its rank order is stable to 0.009 in Spearman while its
magnitude moves 1.163, which is the rank-versus-magnitude split reported since 2026-12-22,
now located inside one configuration rather than between arms. Hypothesis, untested: the flux
readout reaches a stable ordering and an unstable location and scale. One pair rerun under
deterministic kernels separates that from a defect in the layer, and it is the next thing to
run on the metabolic side.

### Where the model stands against ridge

Design-mean R-squared, CRPS arms at two seeds, forward temporal rounds, ridge under the same
protocol:

| round | ridge | titer only | proteome co-head | observed proteome |
|---|---|---|---|---|
| 1 | -0.802 | -0.833 | -0.418 | -0.363 |
| 2 | -2.413 | -0.036 | +0.017 | -0.112 |
| 3 | +0.410 | +0.015 | +0.040 | +0.154 |
| 4 | +0.165 | -0.038 | +0.025 | -0.126 |
| 5 | +0.269 | +0.166 | +0.247 | +0.156 |
| 6 | +0.081 | +0.349 | +0.312 | **+0.404** |

The transformer leads rounds 1, 2, and 6, and the round-6 margin of 0.323 is the only lead
that is more than twice the replicate floor. Ridge leads rounds 3 and 4 by more than the
floor and round 5 by less than it.

**Selection on validation CRPS costs the early rounds.** The squared-error runs on rounds 1,
3, and 4 select at epoch 30 or later and score +0.067, +0.373, and +0.134, against -0.363,
+0.154, and +0.025 for the CRPS arms, which select at epoch 0 to 3. That brings rounds 3 and
4 to within 0.037 and 0.032 of ridge. The two objectives are never plotted as one series.

### The draft

Six pages, Figure 1 on page 1, 0 errors. Figure 3 was switched from the published arms to the
grid arms, below the three-seed threshold the brief set, because the published series plots a
`flux` arm with one point and an objective the report does not define, while the grid arms
cover all six rounds at two seeds under the CRPS objective the report does define. The
caption names the objective and the replicate floor. The sweep table dropped from 6 rows to 4
and the code listing moved after the closing paragraph, both to hold six pages.

The volk-voice sweep reports 17 candidates and 1 prose semicolon. Fixed: one sentence with
four `and`s, and four property uses of `carry`. Left alone: the straight quotes and
parentheses inside the Python listing, the `?` in the board URL, and the colon in
`Hypothesis, untested:`, which the repo's evidence discipline requires. The word `arm` is
kept as the document's unit for a grid configuration, used consistently and read against the
gate's objection to `arm` for a research direction.

## 2026.12.23 - Astra's corrections table, checked one by one against the draft

Astra appended an evidence review to `notes/scratch.2026.12.23.000550-codex-cgt-metabolic-module-isoprenol.md`
at 11:19, with a table of corrections to the frozen Dec 22 Zotero attachment
(GKN2UDRN, 00:07:52). Most of the ten rows were already answered by the 06:00 and
11:34 drafts: every reference to the training mean now reads held-out mean and the
definition is stated; the Figure 1 caption already attributes 54 designs to cycle 3
and 51 of them to cycle-2 repeats; the prose already says ridge leads rounds 3 to 5;
the sweep is already described as rank 11 of 18; the parameter prose already cites
20.83 M, matching the table's largest row; the coverage conclusion is already
restricted to the one level measured.

Four were still open, and two of those are number errors.

- **The squared-error selection epoch was wrong.** The draft said those runs
  "select at epoch 30 or later". Measured from `results/task_splits/summary.csv`,
  the `val_mse` runs on the three rounds quoted select at epoch 7 (round 1), 9 and
  14 (round 3) and 35 (round 4). Only one of the four is at or past 30. Corrected
  to "between epoch 7 and epoch 35".
- **Round 4's squared-error score was rounded up.** `cgt_design_r2` is 0.133399,
  so the number is +0.133, not +0.134, and its gap to ridge (0.1648371) is 0.031,
  not 0.032. Both corrected.
- **The CRPS table promised a column it did not print.** The caption defined a
  spread column; `crps_table()` selected `test_atom_spread` in the groupby and then
  never rendered it. The column is now printed, and the caption says what a row is:
  the mean of one encoder's six runs, three seeds at each of two graph-regularization
  settings, which is why the fourteen arm means quoted in the text span a wider
  coverage range than the seven rows.
- **The split inventory collapsed two families.** "Ten splits over the cycle-0
  screen" is five similarity splits and five random splits; both are now named.

Also measured and acted on: `results/campaign_per_cycle.csv` shows mean titer at
165.9, 234.9, 317.6, 309.0, 359.0, 388.5, 330.7, so it does not rise at every step.
The Figure 1 caption said "titer is higher in the later cycles" without that
qualification and now names the two cycles that fall.

Astra's reproducibility check at 11:15 found `torchcell/tasks/pputida.py` and the
task page's two CSV links absent from `main`. That check predates the landing: the
branch landed at 4fe95a4bb and v1.9.0 published at about 11:30, and all four paths
now answer 200 through the contents API. `export_task_boards.py` set `docs_url` to
null while the task page was unpublished; the page answers 200 on staging since
11:24, so the bundles now carry it. The 43 dataset records already posted to the
staging service keep the null they were posted with until their bundles are pushed
again, which the index's `staging_note` now records.
