---
id: yzxpvrx6mw5gjf70dpi54zl
title: Ling2022
desc: ''
updated: 1796697336805
created: 1796697336805
---

## 2026.12.07 - Dev store build and verification (MuconateTiterLing2022Dataset)

Slurm job 8824, `--retire-existing --verify`. Store: `/scratch/projects/torchcell-scratch/data/torchcell/muconate_titer_ling2022`. 71 records stored, gene_set 25, 5 references. Estimated size 0.001 GB.

Count accounting (muconate titer phenotype family). The Source Data workbook (`si/si9.xlsx`) releases 98 per-strain muconate titer measurements in this family: 71 stored and 27 held out.

- Stored, 71 = 66 shake-flask (22 Yield-calculation blocks x 3 biological replicates: Figure 1c, 2c, 2d, 4g-i; Suppl. Figure 6g-j, 10a-e, 11d-f) + 5 bioreactor records (Figure 5a 2 reactors, 5b 2 reactors, 5c 1 reactor).
- Held out, 27, counted in `records_released` and left out of `records_stored` under database constitution principle 2 (an identifiable perturbation the release itself states), listed in `preprocess/held_out.csv`:
  - Suppl. Figure 3, 12: the 12 ALE pre-screen isolates, labeled only by lineage (`Lineage_1-1` through `Lineage_4-3`); no per-isolate genotype is released.
  - Suppl. Figure 4, 15: 5 ALE isolates (`Isolate-1` through `Isolate-5`) on three carbon sources (30 mM xylose, 30 mM glucose, 30 mM glucose + 15 mM xylose), named only by partial xylE/aroG alleles in prose. The release does not state a genotype-bearing strain identity in the titer table, so no row is resolved at load time.

Other released data not in this phenotype family (not titer records): growth-rate / lag / OD600 curves (Figure 2b, 4b, 4d; Suppl. Figure 2, 6a, 9, 11a-c, 12a-c), intracellular / extracellular metabolomics Z-scores and intensities (Figure 3a-e, 3g, 6b), and RT-qPCR fold change (Suppl. Figure 7, 8).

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
