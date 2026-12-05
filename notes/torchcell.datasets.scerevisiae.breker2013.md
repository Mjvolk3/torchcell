---
id: i2ylw9vhonuo3sm6vely30u
title: Breker2013
desc: ''
updated: 1796500391682
created: 1796500391682
---

## 2026.12.05 - Dev store build and L0-L4 verification

Built under slurm (jobs 8546 and 8547, commit 99dfbbde5, `--retire-existing --verify`). Stores under `/scratch/projects/torchcell-scratch/data/torchcell/`.

| Store | Released cells | Stored | Difference |
|---|---|---|---|
| gfp_abundance_breker2013 | 31,980 | 30,776 | 1,204 'NA' medians (no intensity released); 73 SDs beside an NA median are among them; 15,107 FoldChange cells are derived ratios of stored medians |
| protein_localization_breker2013 | 31,980 | 31,779 | 201 cells flagged `technical_problem` by the authors |

| Level | gfp_abundance | protein_localization | Class |
|---|---|---|---|
| L0 structural | 1 pass | 1 pass | gate |
| L1 | 4 gate pass; 1 report pass | 4 gate pass; 1 report pass | gate / report |
| L2 | 3 pass | 2 pass | gate |
| L3 provenance and quote | 34 pass | 34 pass | gate |
| L4 genome reference | 1 report pass (1.000 of 5,329 genes S288C R64); 1 report finding: YFL057C absent from current genome (6 records) | 1 report pass (1.000 of 5,330 genes); same YFL057C finding (6 records) | report (never fails a store) |
