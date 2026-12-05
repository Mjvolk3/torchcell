---
id: kuf30re44jotzyf8kngga7t
title: Newman2006
desc: ''
updated: 1796444495438
created: 1796444495438
---

## 2026.12.04 - Dev store build and L0-L4 verification

Built under slurm (jobs 8410 and 8412, `--retire-existing --verify`). Released: Table S1 (`raw/si3.xls`, sha256 8bbda9e9...14ab) has 8318 strain-medium cells; 4978 carry a protein abundance and 4271 carry a protein noise CV. Stored: 4978 abundance records, 4271 noise records; 0 released and not stored, 0 duplicated keys.

| Level | Rule | Class | ProteinAbundance (4978) | ProteinNoise (4271) |
| --- | --- | --- | --- | --- |
| L0 | structural validation | gate | pass | pass |
| L1 | count; stored equals released cells; one record per released cell; build ledger matches release | gate | pass | pass |
| L2 | raw file on pin; values match Table S1 exactly | gate | pass | pass |
| L3 | experiment and measurement type; n_replicates is the sourced 2; reference matches record; 17 quotes verbatim | gate | pass | pass |
| L3 | cv_scale is percent | gate | n/a | pass |
| L4 | gene_containment_sgd | finding | 2755 of 2763 ORFs in R64; outside: YAR044W, YFL006W, YFR024C, YGL046W, YJL012C-A, YJL018W, YJL021C, YPR090W | 2487 of 2495 ORFs in R64; outside: the same eight, YAR044W, YFL006W, YFR024C, YGL046W, YJL012C-A, YJL018W, YJL021C, YPR090W |

Genome-reference rules are findings, reported and never gated; the eight ORFs outside R64 are stored as released.

## 2026.12.04 - Independent review of the release accounting

Recounted from `si3.xls` and `si4.xls` with `xlrd`, independent of the loader's parser (script: `/scratch/projects/torchcell-scratch/tmp/torchcell-onboarding/newman2006/review/recount.py`). Sheets 2 and 3 of both workbooks are empty.

| What the release carries | Count | Stored | Reason |
| --- | --- | --- | --- |
| Table S1 strain rows (distinct ORFs) | 4159 (4159) | n/a | one row per GFP strain |
| Table S1 abundance with error, YEPD / SD | 2528 / 2450 | 4978 abundance records | every cell with a number; no abundance lacks its error |
| Table S1 CV with DM, YEPD / SD | 2213 / 2058 | 4271 noise records | every cell with a number; no CV lacks its DM |
| Table S1 `Reason Absent?` labels, YEPD / SD | 1631 / 1709 | 0 | a label with no number; each cell is a number or a label, never both or neither |
| Table S1 ratio, log2 and flag columns | 2215 rows | 0 | exact functions of the stored abundances and errors (max deviation below 1e-12) |
| Table S2 GFP log2 ratio (SD/YEPD) | 2204 | 0 | not loaded, flagged for a follow-up loader: 2145 restate Table S1 `Log2` within 1.3e-3; 59 have no Table S1 `Log2` (54 with one medium's abundance, 5 with neither) |
| Table S2 mRNA log2 ratio (SD/YEPD) | 2204 | 0 | not loaded, flagged for a follow-up loader: a microarray assay on untagged strains |

Dev LMDB entry counts: 4978 (`protein_abundance_newman2006`) and 4271 (`protein_noise_newman2006`). The L4 row above previously listed seven ORFs for the noise store; its report names the same eight as the abundance store, and the row is corrected.
