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
