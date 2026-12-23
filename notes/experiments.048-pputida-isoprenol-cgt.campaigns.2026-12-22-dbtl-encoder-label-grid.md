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
