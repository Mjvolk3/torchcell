---
id: gfcc8fs7m11rp2cgwta4boq
title: Flynn2020
desc: ''
updated: 1796458883849
created: 1796458883849
---

## 2026.12.05 - Dev build and verification (DmsHsp90Flynn2020Dataset)

Built under slurm job 8467 (`--retire-existing --verify`), 102259 records stored, 806 MB on disk. Family-runner verification (environment-response family, job 8468): PASS. Report: `/scratch/projects/torchcell-scratch/data/torchcell/dms_hsp90_flynn2020/preprocess/verification_report.json`.

The raw-mirror manifest carried a hand-written `retrieval.command` field that `RetrievalRecord` forbids (`extra="forbid"`), so the loader's `load_manifest` failed in job 8466. The field was dropped from the mirror manifest (original kept in the scratch directory); file sha256 pins are unchanged.

| Level | Rule | Result | Class |
|---|---|---|---|
| L0 | structural | 102259 records validated | gate |
| L1 | count | observed 102259, expected 102259 | gate |
| L1 | pair_uniqueness | 102259 unique (study, strain, condition) | gate |
| L1 | provenance_gaps | 204518 documented gaps over 102259 records | gate |
| L2 | value_fidelity | 102259 values checked | gate |
| L2 | se_nonnegative / interval_orientation / uncertainty_sanity | 0 checked (no uncertainty released) | gate |
| L3 | measurement_type_consistent | single type `relative_fitness` | gate |
| L3 | reference_zero | reference response 0 for all records | gate |
| L3 | environment_perturbed | 29208 of 102259 carry no environmental edit, as declared | gate |
| L3 | compound_identity, media_compound_identity, media_membership | pass | gate |
| L1 | canonical_gene_names | 2 systematic names not current; 2 common names resolve to another gene | finding |
| L1 | construct_placement_states | 204518 additions composition-only with typed gap | finding |
| L4 | gene_containment_sgd | 0.000 of 2 measured genes are S288C reference genes | finding |
| L4 | current_genome_genes | hsc82 x102259, hsp82 x306777 absent from current genome | finding |

Genome-reference rules are findings, never gates.
