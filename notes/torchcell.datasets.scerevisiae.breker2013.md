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

## 2026.12.05 - Review: FoldChange columns are stored

An independent recount of Table S1 (`si/si7.xlsx`, sha256 `b7719e24...`) found 5,330 strains and 31,980 (strain, column group) cells: 30,776 numeric medians, 1,204 `NA` medians (73 of them with a `Control STD` beside them), 31,779 localization calls and 201 `technical problem` cells, as the loader reports.

The first build left out the three `FoldChange` columns (15,107 numbers) as "the ratio of two stored medians". That holds for 14,923 of them, which equal the stress median over the `Control Median` to the release's two decimals. The other 184 (DTT 67, H2O2 63, Starvation 54) stand beside an `NA` `Control Median`, for example YBL061C DTT (median 26.75, FoldChange 0.91, Control Median `NA`). For these the authors held a reference intensity they did not print, so the ratio cannot be recovered from stored medians. Every FoldChange now sits on the stress record beside its median (a ratio is released exactly where its stress median is), as `fold_change` with `fold_change_scale = linear` and `fold_change_reference_basis` naming the `Control` group. The fields are an additive extension of `GfpFluorescenceAbundancePhenotype`, which no served closure holds yet; the schema-change record was refreshed.

What the release carries that no record stores, after the fix:

| Cells | Count | Reason |
|---|---|---|
| `NA` medians | 1,204 | no intensity released for the strain in the column group |
| `Control STD` beside an `NA` `Control Median` | 73 | a spread with no intensity; among the 1,204 above, kept out of the abundance leaf, whose intensity is required |
| `technical problem` localization cells | 201 | the authors' statement that the well gave no observation |
| `Description` column | 5,330 | SGD annotation text, not a measurement |

Rebuilt under slurm at commit 0dc2206f8 (`--retire-existing --verify`): job 8548 wrote 30,776 `gfp_abundance_breker2013` records and job 8549 wrote 31,779 `protein_localization_breker2013` records from 31,980 released cells each. Both stores PASS L0-L4, each with one genome-reference finding reported and not gated (YFL057C, as before).
