---
id: a5mv5xfd4usuox6onf5b194
title: Douglas2012
desc: ''
updated: 1796489834592
created: 1796489834592
---

## 2026.12.05 - Dev store build and L0-L4 verification

Built under slurm (jobs 8533, 8534, 8535) with `--retire-existing --verify`. All three verifications passed.

| Store | Records stored | Size (MB) | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|---|---|
| barflex_overexpression_douglas2012 | 5256 | 22 | ok | ok | ok | ok | gene_containment_sgd 0.995 (4223 genes) |
| barflex_colony_size_douglas2012 | 422 | 2 | ok | ok | ok | ok | gene_containment_sgd 0.998 (423 genes) |
| dun1_sdl_confirmation_douglas2012 | 84 (51 growth rate, 33 categorical) | 1 | ok | ok | ok | ok | gene_containment_sgd 0.962 / 0.943 |

Genome-reference rules are findings, not gates: `canonical_gene_names` and `current_genome_genes` are reported (overexpression: 23 systematic names absent from the current genome over 5256 records; colony size: `ho` x422; Dun1 confirmation: `dun1` and `ho`), and none failed a store. Total stored: 5762.

## 2026.12.05 - Independent review

Raw recount from the mirror workbooks: Table S10 4,246 log2 cells; Tables S14 to S18 two measured columns each, 104 + 394 + 270 + 152 + 90 = 1,010 cells with two empty Table S17 MMS cells; 5,256 measured pooled cells, all stored. Table S11 422 rows, all stored. Table S14 51 growth-curve fitness scores (one `#N/A` row, YHR087W) and 33 spot calls (19 `not tested`), all stored. The difference columns of S14 to S18 and S14's `1-fitness` recompute exactly from the stored cells. The two empty S17 MMS rows carry a difference equal to minus the standard value (the empty cell read as 0), so they hold no MMS measurement. Table S10's 361 green rows are the toxic set; Table S14's yellow cells repeat its `yes` calls (16 growth curve, 8 spot).

Fixes: the `ho` locus and the 30 C assay temperature are now sourced quotes (`HO_LOCUS`, `ASSAY_TEMPERATURE`); the Barcoder collection label is Table S1's verbatim `Barcoders v2` (was `Barcoder v2`), with a test that re-reads the pinned Table S1 for the strain numbers; the verification registry named the wrong mirror files (`si10`, `si11`, `si14` for Tables S10, S11, S14; the loader reads `si15`, `si16`, `si19`). Rebuilt under slurm (jobs 8536, 8537, 8538, `--retire-existing --verify`): 5,256, 422 and 84 records, all PASS, genome findings reported and not gated.

Not stored, by column: Table S11 `Calibrated P (Believability)` (422 cells; undefined in the article and SI, 121 cells are exactly 1, so it is not asserted to be a p-value); the second `valid Spots` count where the two differ (2 rows, `4;3`; the smaller is `n_samples`).
