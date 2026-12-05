---
id: g3y5twpybceoagbx3386082
title: Keren2013
desc: ''
updated: 1796484810145
created: 1796484810145
---

## 2026.12.05 - Dev store build and verification

Build: slurm job 8527, `PromoterReporterKeren2013Dataset`, `--retire-existing --verify`. Result: PASS. 8,413 records stored; 8,413 released; no difference. Processed store 67 MB.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 8413 records validated |
| L1 | count | observed 8413, expected 8413 |
| L1 | reading_uniqueness | 8413 records over 8413 distinct (well, read time) keys |
| L2 | value_fidelity | 8413 values checked |
| L2 | released_values | all 8413 carry the released number, largest difference 0 |
| L3 | units_declared | all 8413 name units, reporter and readout |
| L3 | reference_is_the_control_reading | all 8413 references read the same promoter at the same time |
| L3 | provenance_audit | all quotes backed in si1.md and paper.md |
| L3 | promoter_gene_is_a_locus | finding (reported, not gated): 1 of 859 promoter genes do not resolve to themselves |
| L4 | gene_containment_sgd | finding (reported, not gated): 0.999 of 859 measured genes are S288C reference genes |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/promoter_reporter_keren2013/preprocess/verification_report.json`

## 2026.12.05 - Independent review: counts and what is not stored

Correction to the line above: "8,413 released; no difference" counts numeric cells only. Recounted from the raw-mirror workbook `si/si2.xlsx` (sha256 `df8963a1...`) with openpyxl, independently of the loader:

| Quantity | Count | Source |
|---|---|---|
| Table S3 promoter rows | 859 | rows 3 to 861 of the sheet, none blank |
| Table S3 condition cells (859 x 10) | 8,590 | columns `Glucose` to `Ethanol` |
| Numeric cells (8,409 float + 4 int `0`) | 8,413 | stored, one record each |
| Cells holding the string `NaN` | 177 | not stored: no number to store; listed in `preprocess/unmeasured_cells.csv` |
| Records in the dev LMDB | 8,413 | 8,413 distinct `well_id`, every value equal to the released cell |

Per condition, stored records: Glucose 851, Fructose 836, Sorbitol 1M 827, Growth at 39o 838, NaCl 1M 826, Glucose lacking amino acids 849, Galactose lacking amino acids 841, Galactose 852, Glycerol 843, Ethanol 850.

Released but not stored, each with its count:

- 177 Table S3 cells written `NaN` (no measurement; `promoter_activity` is a required float).
- 859 Table S3 `Cluster` values (735 integers 1 to 5, 124 `NaN`): an analysis output, not a measurement.
- 859 x 3 Table S1 annotation cells taken from other sources (`TFIID/SAGA*`, `OPN/DPN**`, `Divergent/Unique***`) and 859 x 2 primers.
- 8 promoters that failed construction (Table S1, below the strain block): no measurement exists.
- Table S9 (E. coli promoter activities): another host.

Twelve records' promoters carry a typed `promoter_sequence` gap instead of the sequence, because the schema accepts only upper-case ACGT: two `NoSeq` cells, eight sequences with `N`, two with `:`. The records themselves are stored; the released strings are in `preprocess/promoters.csv`.

Follow-up for the owner, not a loader change: the reference of each record restates the record's own reading, because the release names no control arm. The paper does use glucose as an analysis reference ("using glucose as a reference condition", `paper.md` line 67) when it calls a promoter condition specific. Pointing references at the same strain's glucose reading would leave the other-condition records of the 8 strains whose glucose cell is `NaN` with no reference reading, so the self-reference was kept.
