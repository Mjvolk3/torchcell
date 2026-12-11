---
id: s9btgwdtnxzxsq2n0qieczp
title: Gasch2001
desc: ''
updated: 1796992258937
created: 1796992258937
---

## 2026.12.11 - Dev store build and L0-L4 verification

Built under slurm (jobs 9243, 9244) with `--retire-existing --verify`.

| Level | MicroarrayRatioGasch2001Dataset | GenomicDnaRatioGasch2001Dataset |
|---|---|---|
| L0 structural | 49 records validated | 3 records validated |
| L1 count | observed 49, expected 49 | observed 3, expected 3 |
| L1 released_value_count | 289972 stored of 289972 released cells (49 mrna columns) | 18102 of 18102 (3 genomic_dna columns) |
| L2 released_column_fidelity | 49 of 49 columns verbatim | 3 of 3 columns verbatim |
| L3 sourced_value_audit | 34 of 34 quoted | 34 of 34 quoted |
| L4 released_name_containment_sgd (finding, not a gate) | 6121 of 6167 released ORF names are S288C gene ids | 6121 of 6166 |

Estimated store size: 0.0069 GB and 0.00054 GB; measured on disk 9 MB and 2 MB.

## 2026.12.11 - Independent review

- Recount from `DNAcomplete_dataset.cdt` (sha256 `49678a53...`): 6,167 ORF rows, 52 headed array columns (49 mRNA, 3 genomic DNA), 12 unheaded Cluster spacer columns that hold 0 in every row and no `EWEIGHT`. Non-blank cells: 289,972 mRNA and 18,102 genomic DNA. Every one of the 52 released columns is stored as one record, its ratio dict equal to the released cells; nothing is held out.
- Quotes reopened in the mirror and found verbatim: the MMS dose sentence, the 170 Gray sentence, the Y581 Table 1 row (with the OCR's U+0003 where the page prints a delta; the deletions are also stated in prose, "deletion of the essential MEC1 gene", "deletion of DUN1", "deletion of CRT1"), and the Hu 2001 W303 sentence.
- No column of the Gasch 2000 complete data set matches a Gasch 2001 column (at most 0.6% of cells equal), so the two loaders hold no duplicate content.
- Fixed: the ROX1 array's "2% galactose" was recorded as w/v, a basis the source does not state; it now carries `ConcentrationUnit.percent`. Rebuilt under slurm (jobs 9245, 9246) with `--retire-existing --verify`: both stores PASS with the counts of the table above.
