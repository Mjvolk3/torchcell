---
id: s9gv71qv978ddx1qlyfwpqe
title: Sousa2013b
desc: ''
updated: 1796610017468
created: 1796610017468
---

## 2026.12.06 - Dev store build and verification (EnvChemgenSousa2013bDataset)

Build: slurm job 8635, 2,589 records stored (2,583 screening calls, 6 individual-test calls; 32 individual-test calls held out by the loader's stated rule; 12 ORF names listed twice). Gene set 2,571; 3 references. Store: `/scratch/projects/torchcell-scratch/data/torchcell/env_chemgen_sousa2013b`. Report: `preprocess/verification_report.json` (family runner `environment_response`, PASS).

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 2,589 records validated |
| L1 | count | observed 2,589, expected 2,589 |
| L1 | pair_uniqueness | 2 duplicate (study, strain, condition) triples, both declared by the loader |
| L1 | provenance_gaps | 7,749 documented gaps over 2,583 records; 0 deferred |
| L2 | value_fidelity, se_nonnegative, interval_orientation, uncertainty_sanity | 0 values checked (categorical calls); 6 records n_samples >= 2 with no uncertainty |
| L3 | measurement_type, reference_zero, environment_perturbed, compound_identity, media_compound_identity, media_membership | all ok (categorical; baseline 'no_change'; 1 shared medium) |
| L4 | gene_containment_sgd | 0.963 of 2,571 genes in S288C (finding) |
| L4 | canonical_gene_names | finding: 4 genes with conflicting spellings (8 records); 94 names not current |
| L4 | current_genome_genes | finding: 94 names absent from current genome over 95 records |

Genome-reference rows are findings, reported and never gated. Stored names are the released names.
