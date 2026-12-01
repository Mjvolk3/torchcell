---
id: t5bbm41sw6oz34cskj8nc23
title: Segregant_multiomics
desc: ''
updated: 1796058528203
created: 1796058528203
---

## 2026.11.30 - Grossbach 2022 multi-omics verifier

L0-L4 gate for the five Grossbach 2022 stores ([[torchcell.datasets.scerevisiae.grossbach2022]]), registered as `SEGREGANT_MULTIOMICS_DATASETS` with `run_segregant_multiomics` in `torchcell.verification.runners` (called from `run_all` after `run_segregant_perturbation`), and reachable per store through the loader's `verify_build` (the `build_dataset_lmdb --verify` rule 3). The released workbooks are re-read with pandas, independently of the loader's openpyxl reader.

Rules: `structural`; `count`, `culture_uniqueness`, `held_out_partition`, `ledger_balance` and the shared record rules; `value_fidelity` (every stored number equals its released cell exactly, every `NA` is a per-key gap), `trait_identity`, `mosaic_round_trip`; `reference_mean` (BY4716 mean), `measurement_typed`, `parent_orientation`, `sourced_values`; `parents_pinned` and `gene_containment_sgd` (report rules).

Measured on the 2026-11-30 dev builds, every rule passes: transcriptome 150 records (814,350 values, 0 NA gaps), proteome 161 (295,183 values, 4,599 gaps, 9 cultures held out), phosphoproteome 160 (330,590 values, 7,970 gaps, 9 held out), protein residuals 150 (274,207 values, 4,343 gaps), phosphoresiduals 150 (127,504 values, 4,346 gaps). SGD containment: 1,861/1,862 proteome ids (R0040C, a 2-micron plasmid ORF, is not in the R64 ORF FASTA), every other sheet complete.
