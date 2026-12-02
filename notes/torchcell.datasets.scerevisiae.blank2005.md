---
id: bayhu1nu0iq99rgv9zpf7gs
title: Blank2005
desc: ''
updated: 1796248493719
created: 1796248493719
---

## 2026.12.02 - Dev build and L0-L4 verification (FluxBlank2005Dataset)

Build: slurm job 8298, `--retire-existing --verify`. Released flux-map sheets 37, stored records 37, stored fluxes 1258. Not stored (typed, counted): 297 RATIOS rows, 1110 METABOLITE BALANCES rows, 37 extracellular-flux cells (no served phenotype class holds them); see `preprocess/not_stored.json`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 37 records validated |
| L1 | one_record_per_released_sheet | 37 records; none off the roster |
| L2 | value_fidelity_to_workbook | 3774 stored values equal the workbook |
| L3 | flux_type_level_gap_and_ho_reference | 0 records without the confidence-level gap; 0 references off the HO map |
| L3 | provenance_audit, sol2_orf_sourced_from_additional_file_1 | verbatim quotes found; sha256 ok |
| L4 | deleted_gene_containment_sgd (finding, not a gate) | 37 of 37 ORFs are S288C R64 gene names |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/flux_blank2005/preprocess/verification_report.json`
