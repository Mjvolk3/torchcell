---
id: o2puk7xr81n8m75m57knm40
title: Valenti2025
desc: ''
updated: 1796613443449
created: 1796613443449
---

## 2026.12.06 - Dev store build and verification (L0-L4)

Built under slurm (jobs 8639, 8640) with `--retire-existing --verify`. Output files: `/scratch/projects/torchcell/database/slurm/output/8639_build_dataset_lmdb.out`, `.../8640_build_dataset_lmdb.out`.

| Level | Rule | DegronGrowthValenti2025Dataset | ProteinFluorescenceValenti2025Dataset |
|---|---|---|---|
| L0 | structural | 15447 records validated | 41342 records validated |
| L1 | count | observed 15447, expected 15447 | observed 41342, expected 41342 |
| L1 | uniqueness | 15447 unique (study, strain, condition) | 41342 unique reading keys, 0 repeats |
| L1 | provenance_gaps | 92682 documented gaps, 1 deferred field (inchikey) | 72352 documented gaps, 1 deferred field (inchikey) |
| L2 | value_fidelity | 15447 values checked | 41342 values checked; all equal a released (center, spread, n) triplet |
| L2 | uncertainty | 0 labeled; 15447 records with n_samples >= 2 and no uncertainty | 41342 of 41342 state a typed spread, none zero |
| L3 | measurement | single type condition_growth_ratio, reference response 1 for all | units, reporter, readout declared; references are the untagged control |
| L3 | environment, compound, media | perturbed in all 15447; 3 media deriving from library | 1 medium deriving from library |
| L4 | gene_containment_sgd (finding) | 1.000 of 5162 measured genes | 1.000 of 5171 measured genes |
| L4 | current_genome_genes (finding) | OsTIR1(F74G) x15447 absent from genome | OsTIR1(F74G) x41342 absent from genome |

Genome-reference rules (canonical_gene_names, current_genome_genes) are reported findings and gate nothing. Stored records: 15447 and 41342.
