---
id: pqfyhc3eqbnlalsfaxcp2ic
title: Sharifpoor2012
desc: ''
updated: 1796685313681
created: 1796685313681
---

## 2026.12.07 - Dev store build and L0-L4 verification

Built under slurm (jobs 8717, 8718, 8719) with `--retire-existing --verify`; verified by `run_gene_interaction` of `torchcell.verification.runners` (filtered to these three stores; scratch driver `verify_run.py`). Reports: `$DATA_ROOT/data/torchcell/<store>/preprocess/verification_report.json`.

| Store | Released rows | Stored records | L0 | L1 | L2 | L3 | L4 (genome-reference, findings only) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sdl_sharifpoor2012 | 934 | 934 | pass | pass (count 934, 934 unique pairs) | pass | pass | gene containment 0.995 of 653 genes; 3 names absent from current genome (YDR210W-D, YER109C*, YMR306W*), reported |
| sdl_spot_assay_sharifpoor2012 | 626 | 626 | pass | pass (count 626, 2 repeated release rows) | pass | pass | containment 0.998 of 448 genes; YML010W-A absent from current genome, reported |
| dmi_sharifpoor2012 | 7427 | 7427 | pass | pass (count 7427, 47 repeated release rows) | pass | pass | 2 genome findings, reported |

Genome-reference rules are findings and never gate a store.
