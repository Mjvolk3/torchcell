---
id: yzxpvrx6mw5gjf70dpi54zl
title: Ling2022
desc: ''
updated: 1796697336805
created: 1796697336805
---

## 2026.12.07 - Dev store build and verification (MuconateTiterLing2022Dataset)

Slurm job 8824, `--retire-existing --verify`. Store: `/scratch/projects/torchcell-scratch/data/torchcell/muconate_titer_ling2022`. 71 records stored (released 71), gene_set 25, 5 references. Estimated size 0.001 GB.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | pass, 71 records validated |
| L1 | count | pass, observed 71, expected 71 |
| L2 | value_fidelity | pass, 71 values checked |
| L2 | cross_method (two checks) | pass, 71 pairs agree within 0.0 |
| L3 | titer on the unit its block released | pass, no source value scaled |
| L3 | one record per replicate, typed absent uncertainty | pass |
| L3 | productivity only where released | pass, shake-flask records carry a typed gap |
| L4 | cross_source | pass, 71 overlapping entities agree within 0.0 |
| L4 | perturbed_gene_containment_assembly | finding (reported, never gated): 0.182 of 11 measured genes are loci of pputida_KT2440_ASM756v2 |
