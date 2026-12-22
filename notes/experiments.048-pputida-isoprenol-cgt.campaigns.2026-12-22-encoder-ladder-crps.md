---
id: c9wx02p1ynqbldbdz445byx
title: 2026 12 22 Encoder Ladder Crps
desc: ''
updated: 1797925418966
created: 1797925418966
---

## 2026.12.22 - The encoder ladder, CRPS, and the four-page report

**This note is the pick-up point for the round.** It carries the request, the
decisions taken before any result, what is being built, and the submit path. It
is written BEFORE the first sbatch of the round, which is the standing rule.

Branch `exp/048-pputida-isoprenol-cgt`, worktree
`~/Documents/projects/torchcell.worktrees/exp/048-pputida-isoprenol-cgt`. Prior
round: [[experiments.048-pputida-isoprenol-cgt.campaigns.2026-12-22-seeds-and-flux]].

### The request

Continue 048 on GilaHyper with a 24 h budget, and have a first draft of a three
to four page report from the current best models at 11:00 MST. The model is CGT
plus the metabolic module, made analogous to the yeast line by running a
sequence-encoder ladder: ESM2, Nucleotide Transformer (v1 and v2), ProtT5,
GenSLM, against the random and one-hot floors, with and without graph
regularization, at small depth (under 8 layers, starting near 4). Train on CRPS
first, so the model carries a confidence bound. Also check whether several
models train at once on one card.

### What was settled before any job was submitted

**The 165 non-coding loci do not block the nucleotide encoders.** The prior
round's note said the encoder ladder was blocked until it was decided what the
165 loci with no CDS and no protein contribute. That was too broad, and the
owner pushed back correctly. Measured this session on the KT2440 genome:
`PP_16SA` carries no `.cds` and no `.protein`, and yet `len(gene.seq)` is 1,522,
`gene.window(1000)` returns 1,000 bp and
`gene.window_five_prime(1003, allow_undersize=True)` returns 1,003 bp. `Gene.seq`
is the genomic locus span, so every one of the 5,729 loci has a nucleotide
sequence. The gap is therefore **protein and CDS only**: ESM2 and ProtT5 have no
protein for those 165, and codon frequency and GenSLM have no reading frame to
codon-tokenize.

| encoder family | input | loci with no input |
|---|---|---|
| nucleotide (NT v1, NT v2) | locus span, `gene.seq` | 0 of 5,729 |
| protein (ESM2, ProtT5) | `gene.protein.seq` | 165 of 5,729 |
| codon (codon frequency, GenSLM) | `gene.cds.seq` | 165 of 5,729 |

**Typed absence for the protein and codon arms.** Those 165 genes get an
all-zero vector plus one indicator dimension carried by every gene of that
encoder, so the width is uniform and the absence is readable rather than
imputed. The gene set stays all 5,729 loci for every encoder, which is what
keeps the encoder arms like for like.

**The nucleotide window is the GENE BODY, not a promoter window.** KT2440's
median intergenic gap is 88 bp and only 0.7% of genes have 1,000 bp of clear
upstream (`results/kt2440_sequence_window_budget.json`), and
`window_five_prime` is strictly upstream of the start codon, so any promoter
window reads the neighboring gene for about 99% of genes. The locus span is
median 834 bp and p95 2,188 bp, which fits a v2 context whole.

**CRPS buys an interval, not a calibrated interval.** With K atoms per record
the head emits a predictive distribution and the central interval is read off
the sorted atoms with no post-hoc step, because CRPS is a proper scoring rule.
The caveat is measured, on the 030 campaign rather than here: by epoch 200 the
intervals had gone too narrow, 0.68 of validation labels inside the nominal
central 80% for the interaction and 0.48 for fitness. So **coverage is reported
beside every CRPS number in this round**, and an interval is never quoted
without it. The point prediction read off the distributional head is its median,
so design-mean R-squared and Spearman stay comparable with every MSE run already
in `results/task_splits/`.

**The 030 rows-only optimization does not port to this model.** The sibling
branch `feat/030-token-affine` skips the per-record rows no readout reads. This
branch does not carry that path, and more to the point the 048 titer head is
built with `use_gene_pool=True`, which pools over ALL gene rows, so the fast path
is blocked by construction rather than by absence. The honest move is to MEASURE
where a step goes here instead of porting it.

### Decision rules, fixed before any result

1. R-squared leads, Spearman beside it, as in every table of this campaign, and
   both are over design means.
2. Every CRPS number is reported with the empirical coverage of the central 80%
   and the mean spread of the atoms. A coverage far from 0.80 makes the interval
   a finding about miscalibration, not a confidence bound to quote.
3. An encoder difference is read against the initialization scatter measured on
   this store (design R-squared 0.038, design Spearman 0.076, from
   `results/task_splits/scatter.json`), never against zero.
4. The ridge floor of each split, fit under the same protocol, stays the line
   every bar is read against.
5. Nothing is promoted on a rank win alone.

### Not yet measured

Nothing in this section is a result. The encoder stores are being built, the
CRPS objective is being added and verified against a brute-force reference, and
the step profile and the concurrent-model throughput are being measured. Each
is filled in below with the command that produced it as it lands.

### Submitted first: the capacity sweep, because it runs on code that already works

The encoder stores and the CRPS objective were still being built, and the
standing instruction is that every GilaHyper card stays occupied, so the first
thing queued is the capacity sweep, which needs neither.

**The draw had to be fixed before it could be submitted.** As first written,
`hparam_sweep.py` drew `HEADS` from the divisors of the width and `LAYERS` from
1 to 4 independently of `GRAPH_REG`. The trainer builds the regularizer only
when lambda is above zero (`train_isoprenol_cgt.py:1158`) and then
`graph_regularization` refuses any head count other than the six STRING
channels, and any regularized block index at or above the stack depth. Checked
against the draw: **28 of the 36 configurations would have died at model
construction**, which spends the queue rather than the search. The head count is
now pinned to six whenever the regularizer is on, the depth is raised to at
least two there, and the head count stays a free axis only when it is off.
`LAYERS` also gained 6, so the depth axis runs 1 to 6, inside the under-eight
range the request asked for. Verified: 0 of 36 configurations now violate either
constraint.

Submitted 2026-12-22 01:47 CST: **36 jobs, 11077 through 11112**, four serial
`--dependency=afterany` chains with lane tails 11109 to 11112. `afterany` rather
than `afterok` on purpose, so one configuration that fails does not stall its
whole lane. Ten configurations have the regularizer off and 26 have it on, so
the graph-prior axis is inside this sweep rather than beside it.

```bash
python experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep.py plan
python experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep.py submit --lanes 4
python experiments/048-pputida-isoprenol-cgt/scripts/hparam_sweep.py summarize
```

**Ranking is on validation, never on test**, which is the property that makes
this sweep usable in the report: `summarize` orders configurations by the
validation MSE of the selected epoch, the same statistic the trainer selects on,
and prints the test columns only as a confirmation of configurations already
chosen.

At 01:50 CST all four cards are occupied, two by the previous round's last jobs
(11025, 11028) and two by the sweep (11077, 11078), with 34 pending.

### The window question, answered with the genome rather than by analogy

The request asked what window size to select for. Measured on the KT2440
assembly and written to `results/kt2440_encoder_window_coverage.json`:

| quantity | value |
|---|---|
| loci | 5,729 |
| loci with no CDS and no protein | 165 |
| locus length, median / p95 / p99 / max (bp) | 834 / 2,188 / 3,430 / 26,049 |
| locus fits NT v1 context whole (1,000 tokens, 6 bp each) | 99.86%, 8 exceed |
| locus fits NT v2 context whole (2,048 tokens, 6 bp each) | 99.95%, 3 exceed |
| locus fits GenSLM 25M context whole (2,048 codons) | 99.86%, 8 exceed |
| proteins | 5,564, median 284 residues, p95 729, max 8,682 |
| proteins inside ESM2's default 1,022-residue limit | 98.51%, 83 exceed |

**So the window is not a tuning knob on this genome, it is a choice of unit.**
Taking the gene body as the unit, essentially nothing is truncated: three loci
exceed NT v2's context and eight exceed NT v1's, out of 5,729. The yeast habit
of selecting a window size exists because a yeast promoter is a real, separable
stretch of sequence; in KT2440 the median intergenic gap is 88 bp, so there is
no promoter window to select that does not mostly contain the neighboring gene.
The protein side has a real truncation, 83 of 5,564 proteins past ESM2's 1,022
residues, which is 1.5% and is a property of the encoder rather than of the
genome.

### The encoder ladder is unblocked: ten stores, every one over all 5,729 loci

Built 2026-12-22 02:00 to 02:24 CST, recorded in `results/encoder_provenance.json`
with the checkpoint, the sequence rule, the build wall clock and the device for
each. `build_node_embeddings` takes the short name and `EMBEDDING_ALIASES` maps
it to the variant actually on disk.

| short name | checkpoint | dim | typed absent | build s |
|---|---|---|---|---|
| `one_hot` | none, identity over loci | 5,729 | 0 | 0.3 |
| `random_768` | none, fixed random vector | 768 | 0 | 0.5 |
| `codon_frequency` | none, counted codons | 65 | 165 | 1.3 |
| `nt_v2` | NT v2 50M multi-species | 512 | 0 | 34.4 |
| (`nt_v2_500m_gene_body_12288`) | NT v2 500M | 1,024 | 0 | 211.3 |
| `esm2` | ESM2 t12 35M | 481 | 165 | 53.9 |
| (`esm2_t33_650M_UR50D_typed_absence`) | ESM2 t33 650M | 1,281 | 165 | 374.3 |
| `prot_t5` | ProtT5 XL UniRef50 | 1,025 | 165 | 207.3 |
| `genslm` | GenSLM 25M PATRIC | 513 | 165 | 45.8 |
| (`genslm_250M_patric_typed_absence`) | GenSLM 250M PATRIC | 1,841 | 165 | 264.9 |

The dimension of a typed-absence encoder is the model's width PLUS ONE: the
indicator dimension every gene of that encoder carries. The nucleotide arms
carry no indicator because they have nothing absent, which is the measured
asymmetry the ladder was blocked on.

**Nucleotide Transformer v1 was NOT provisioned.** Only v2, at 50M and 500M. The
request asked whether both exist; v1 exists in the repo and is about a 35 s
build, but nothing in this round uses it, and no v1 number should appear in the
report.

### CRPS, verified against a different computation

`crps_loss` in the trainer scores the K atoms as the mean pinball loss at the
midpoint levels `q_k = (k - 1/2)/K` applied to the SORTED atoms. Checked this
session against the energy form of the same quantity,
`E|X - y| - 0.5 E|X - X'|`, which shares no code with it:

| K | pinball form | energy form | difference |
|---|---|---|---|
| 4 | 0.61648536 | 0.61648536 | 0 |
| 8 | 0.68595630 | 0.68595630 | 0 |
| 32 (6 trials) | - | - | 0 in every trial |
| 64 | 0.93726188 | 0.93726200 | 1.19e-07 |
| 128 | 0.43200541 | 0.43200541 | 0 |

So the midpoint grid makes the pinball sum EXACTLY the CRPS of the equal-weight
K-atom distribution, not an approximation of it. The point prediction is the
median, which keeps every R-squared and Spearman comparable with the
squared-error runs already on disk, and coverage is logged on train and
validation every epoch.

The trainer's interface is `--loss {mse,crps}`, `--quantile-atoms K` and
`--select-on {val_mse,val_spearman,val_crps}`; the launcher pairs `LOSS=crps`
with `SELECT_ON=val_crps` automatically.

### What a step costs, and how many models share a card

Measured on one RTX 6000 Ada at batch 16 on `dbtl_r6_temporal`, 25 timed steps
after 5 warmup, written to `results/step_profile.json`.

| configuration | params | graph reg | ms/step | records/s | process footprint |
|---|---|---|---|---|---|
| 96 wide, 2 deep | 17.4 M | off | 63 | 253 | 2.1 GB |
| 96 wide, 2 deep | 17.4 M | on | 229 | 70 | 8.9 GB |
| 192 wide, 4 deep | 19.9 M | off | 103 | 155 | 4.0 GB |
| 192 wide, 4 deep | 19.9 M | on | 305 | 52 | 13.1 GB |
| 264 wide, 6 deep | 24.2 M | off | 203 | 79 | 4.9 GB |
| 264 wide, 6 deep | 24.2 M | on | 380 | 42 | 18.3 GB |

**Graph regularization costs 3.6x the step time and 4.3x the memory** at the
small size, and it is the single largest multiplier in the table. That is a
scheduling fact as much as a modeling one.

**Concurrency, measured by actually running the processes rather than projected
from memory:** on one card at the small configuration, 1 process reaches 61.3
records/s, 2 reach 97.5 aggregate (1.59x) and 3 reach 130.1 aggregate (2.12x),
at 2.1 GB each. So models DO pack, throughput saturates long before the card's
45 GB does, and a future round can run three arms per card. This round does not,
because slurm allocates one GPU per job and the ladder is short enough that
repacking it is not worth the launcher change.

Note the parameter count barely moves with width and depth here (17.4 M to
24.2 M) because the one-hot input projection over 5,729 genes dominates it. That
is exactly why the ladder figure plots parameters against score: a sequence
encoder with a 512-wide input is a SMALLER model than the one-hot floor, not a
bigger one.

### Correction: the concurrency and step numbers quoted mid-round were intermediate

`step_profile.json` was read while it was still being written, and the figures
taken from it were reported before the final ones existed. The final file says:

| quantity | reported from the partial file | measured |
|---|---|---|
| three models on one card | 2.12x aggregate | **1.29x** (199.3 to 257.5 records/s) |
| two models on one card | 1.59x | **1.22x** (242.8) |
| graph prior, step time at 96 wide 2 deep | 3.6x | **2.0x** (109 to 221 ms) |
| graph prior, memory | 4.3x | 4.3x, unchanged |

**The conclusion reverses with the numbers.** Packing models onto one card buys
about 29%, not a doubling, so it does not pay for a launcher change, and one job
per GPU stays the right arrangement. Memory would allow five regularized models
per card by arithmetic on the 9,154 MiB footprint, but throughput is saturated
near one process.

A caveat the profile records about itself: every timed row shared its card with
one or two foreign slurm jobs, because all four cards were deliberately kept
busy. **Step times are therefore an upper bound**; the memory figures are exact.

### The CRPS interval is not yet a confidence bound, measured here and not borrowed

The 030 miscalibration was quoted going in as the reason for the coverage rule.
It now reproduces on this task, from `results/crps_smoke/`, at five epochs:

| run | coverage, nominal 0.80 | mean atom spread | test CRPS |
|---|---|---|---|
| CRPS, no refit | **0.554** | 0.858 | 0.867 |
| CRPS, with refit | **0.429** | 1.131 | 0.949 |

Both are partial runs of five epochs and neither is an outcome; what they
establish is that the predicted interval is already far too narrow and that the
refit makes it narrower. So the objective gives a distribution, and the point
prediction read from its median is unaffected, but **no interval from this round
is quotable as a confidence bound** until coverage is near nominal.

The metric is not the problem. Two independent checks of `crps_loss` against the
energy form agree, one written in this session (difference exactly 0 at K in
{4, 8, 32, 128}, 1.19e-07 at K = 64) and one by the implementer in float64 with
an explicit double loop (worst gap 4.26e-14 over K in {1,2,3,4,5,8,16,32,64} and
scales {0.01, 1, 50}). On a well-specified Gaussian with 20,000 labels the same
code returns coverage 0.8051 against nominal 0.80, and 0.400 at 0.4x spread. So
the miscalibration is a property of the fitted model, not of the score.

The squared-error path is unchanged: the edited code scores validation MSE
0.977491034 against two pristine runs at 0.977490821 and 0.977491270, a gap of
2.1e-7 inside the pristine-to-pristine scatter of 4.5e-7, with the same selected
epoch.

### The sweep's answer on capacity, and the ladder it fired

Eighteen of twenty configurations reported; the ranking is on validation MSE and
the test columns confirm a choice already made, never make it.

| tag | width x depth | dropout | lr | graph reg | val MSE | val R2 | overfit gap | best epoch | test design R2 | test design rho |
|---|---|---|---|---|---|---|---|---|---|---|
| **hp15** | **96 x 2** | **0.3** | 1e-3 | 1e-05 | **0.8213** | 0.4307 | **0.325** | 17 | +0.3224 | +0.6090 |
| hp11 | 96 x 2 | 0.0 | 3e-4 | 1e-04 | 0.8424 | 0.4161 | 0.414 | 4 | +0.2800 | +0.5353 |
| hp09 | 256 x 2 | 0.1 | 3e-4 | off | 0.8434 | 0.4154 | 0.368 | 11 | +0.2905 | +0.5803 |
| hp02 | 96 x 2 | 0.0 | 3e-4 | 1e-05 | 0.8469 | 0.4130 | 0.421 | 9 | +0.2857 | +0.5652 |
| hp06 | 192 x 2 | 0.0 | 3e-4 | 1e-05 | 0.8476 | 0.4125 | 0.407 | 7 | +0.1941 | +0.5230 |
| hp03 | 96 x 4 | 0.0 | 1e-3 | off | 0.9118 | 0.3680 | 0.411 | 31 | +0.2760 | +0.6402 |
| hp07 | 96 x 1 | 0.1 | 3e-3 | off | 0.9256 | 0.3584 | 0.343 | 22 | +0.3742 | +0.5824 |
| hp10 | 192 x 6 | 0.3 | 1e-3 | 1e-03 | 1.2261 | 0.1502 | 0.114 | 6 | -0.1595 | NaN |

Three answers to the depth question that was asked out loud, "4-ish layers,
definitely under 8":

- **Depth 2 wins at every width.** Depth 1, 4 and 6 all score worse at matched
  width, and the single structural collapse in the set is the deepest arm, 192
  wide by 6 deep, at validation R2 0.150 and test design R2 -0.160.
- **Width buys nothing here.** 96, 192 and 256 wide sit inside 0.03 validation
  MSE of one another at depth 2, so the task does not support the extra capacity.
- **The winner is regularized rather than merely small.** Dropout 0.3 carries the
  smallest overfit gap among the leaders, 0.325 against roughly 0.41, and trains
  the longest before its best epoch, 17.

One caution on reading the test column: hp07 shows the highest test design R2 in
the table, +0.3742, from seventh place on validation. Ranking on test would have
picked it, and that is the ranking this protocol forbids. **No arm was selected
on a test number.**

#### The ladder, as submitted

Jobs 11118 to 11159, 42 cells, four serial lanes, launcher
`gh_task_split_048.slurm`, at hp15's capacity, every arm on CRPS with 32 atoms,
selection on `val_crps`:

- 7 encoders: `one_hot`, `random_768`, `codon_frequency`, `nt_v2`, `esm2`,
  `prot_t5`, `genslm`
- the graph prior off and at 1e-05
- 3 seeds, 42 / 43 / 44
- the split `dbtl_r6_temporal`, and no flux arm, so the metabolic module is
  decorative in every cell of this ladder

**Seeds are dealt seed-major, not interleaved**, which is a deadline decision as
much as a statistical one: the whole 14-cell ladder finishes at seed 42 before
seed 43 begins, so a queue cut short at any hour still holds a COMPLETE ladder at
the seeds it finished. The alternative ordering leaves every encoder partially
covered and nothing comparable. Three seeds is also the minimum the summarizer
will draw scatter from, `MIN_SEEDS_FOR_SCATTER = 3`, so a single-seed ladder
would have produced seven bare numbers with no way to tell a real encoder gap
from run-to-run noise.

### The ladder's result: sequence buys nothing over identity on this task

All 42 cells reported, every one of the 14 arms at three seeds. The ridge floor
fit under the same protocol on the same split is **R2 +0.081, Spearman +0.465**.

| encoder | prior | design R2 | design rho | coverage |
|---|---|---|---|---|
| one_hot | on | **+0.203 +- 0.122** | **+0.610 +- 0.021** | 0.456 |
| one_hot | off | +0.136 +- 0.206 | +0.186 +- 0.666 | 0.669 |
| codon_frequency | on | **+0.179 +- 0.282** | **+0.524 +- 0.154** | 0.646 |
| codon_frequency | off | -0.104 +- 0.028 | +0.314 +- 0.199 | 0.708 |
| random_768 | off / on | -0.113 / -0.125 | +0.138 / +0.104 | 0.734 / 0.751 |
| nt_v2 | off / on | -0.095 / -0.134 | +0.139 / +0.006 | 0.731 / 0.727 |
| esm2 | off / on | -0.062 / -0.080 | -0.006 / +0.354 | 0.699 / 0.742 |
| prot_t5 | off / on | -0.076 / -0.113 | +0.058 / -0.023 | 0.770 / 0.725 |
| genslm | off / on | -0.112 / -0.100 | +0.026 / -0.078 | 0.719 / 0.719 |

**Eleven of the fourteen arms carry a negative design-mean R2**, meaning they
predict a held-out design's titer worse than the training mean does. Three arms
clear the ridge floor on R2 and two clear it on Spearman, and all of them use
gene identity or codon counts. **Nucleotide Transformer v2, ESM2, ProtT5 and
GenSLM are below zero and below the floor in both graph-prior states.** On this
split, at this capacity, a pretrained sequence encoder buys nothing over knowing
which gene is which.

The graph prior is the one intervention that earns its place, and it moves rank
rather than magnitude: Spearman rises +0.186 to +0.610 for one-hot, +0.314 to
+0.524 for codon frequency, -0.006 to +0.354 for ESM2, while R2 barely moves. It
is not uniform, lowering Spearman for NT v2, ProtT5 and GenSLM, and it costs
2.0x the step time and 4.3x the memory.

#### Why the seeds were worth the queue

At one seed the codon-frequency prior-on arm scored **+0.443** and was on its way
into the report as the headline. At three seeds the same arm is
**+0.179 +- 0.282**. The single-seed number was noise, and the decision to spend
the queue on seeds rather than a second split is what caught it. The measured
initialization scatter, design R2 up to +-0.206 and design Spearman up to
+-0.666, **exceeds every difference between encoders in the table**, so no
ranking among the encoders is claimed; what the ladder supports is the coarser
statement that identity and codon counts reach the floor and pretrained sequence
does not.

#### Calibration, measured on the ladder rather than borrowed from 030

Coverage of the nominal central 80% runs **0.456 to 0.770 and reaches nominal in
none of the fourteen arms**. It is worst on the best-ranking arm, one-hot with
the prior, at 0.456: fewer than half its held-out labels fall inside an interval
meant to hold four in five. The round therefore delivers a distribution and a
median, and every R2 and Spearman above is computed from that median, but **no
interval here is quotable as a confidence bound.**

#### A confound that is stated rather than resolved

The ladder is matched on trunk capacity, 96 wide by 2 deep in every cell, but
NOT on total parameters: the input projection scales with encoder width, so
one-hot carries 17.36M parameters against 0.40M to 1.01M for the rest. Whether
one-hot wins on identity or on size is not settled by a controlled run, because
none was made. What the ladder does show is that parameter count does not order
the results: there is no relation between size and design R2 across the arms,
and the best prior-on arm after one-hot is codon frequency, the smallest model
in the set at 0.40M.
