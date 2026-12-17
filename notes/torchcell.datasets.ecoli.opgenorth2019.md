---
id: dii8kxe8fhyct7mx2epjqkw
title: Opgenorth2019
desc: ''
updated: 1797490505266
created: 1797490505266
---

## 2026.12.17 - Dev store build and L0-L4 verification

Build: slurm job 9855, `--retire-existing --verify`, store `dodecanol_titer_opgenorth2019` (4.0 MB on disk). Records stored: 952 of 952 released master cells.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 952 records validated |
| L1 | count | observed 952, expected 952 |
| L2 | value_fidelity | 952 values checked |
| L2 | uncertainty_nonnegative / se_is_the_uncertainty_over_sqrt_n | 0 values (no uncertainty released) |
| L3 | titer_unit_is_the_pinned_unit | g/L |
| L3 | uncertainty_is_typed_or_gapped, replicate_design_is_sourced_or_gapped | ok |
| L3 | heterologous_pathway_gene_counts | [1], as declared |
| L3 | replicate_id_names_one_replicate | 952 of 952 |
| L3 | product_is_the_declared_one | dodecan-1-ol, hexadecan-1-ol, octadecan-1-ol, tetradecan-1-ol |
| L3 | every_record_is_one_master_cell | 952 keys against 952 released cells |
| L3 | the_reference_titer_is_a_declared_absence | typed gap |
| L4 | stored_titer_is_the_master_cell | 952 agree within 1e-12 |
| L4 | perturbed_gene_containment_assembly | FINDING, not gated: 0.000 of 3 measured genes are loci of ecoli_K12_MG1655_ASM584v2 |

Verdict: PASS (1 genome-reference finding reported, not gated).
