---
id: dkpqmj45hzgp0vr2yce2xfn
title: Lahtvee2017
desc: ''
updated: 1796511218913
created: 1796511218913
---

## 2026.12.05 - Dev store build and L0-L4 verification

Built under slurm (jobs 8561, 8562) with `--retire-existing --verify`; both verdicts PASS.

| Level | ProteomeLahtvee2017Dataset | ProteinTurnoverLahtvee2017Dataset |
|---|---|---|
| L0 structural | 10 records validated | 1 record validated |
| L1 count | 10 stored, 10 expected | 1 stored, 1 expected |
| L2 value fidelity | 17782 stored values equal the Table S3 cells (10 profiles) | 1384 proteins, 4152 values (rate, lower, upper) equal the Table S5 cells |
| L3 consistency | one record per condition; unperturbed CEN.PK113-7D; reference is the REF profile (1786 proteins); SE absent as a typed gap | genotype is the lys1 deletion (YIR034C); no wild-type turnover released, reference restates the measured profile |
| L4 genome reference (finding, never a gate) | 1847 of 1847 released ids are S288C systematic names | none reported |

Each record is one condition (proteome) or one turnover profile, so the store holds 11 records carrying 1847 and 1384 per-protein values.

## 2026.12.05 - Review: release accounting and the heavy-lysine source

Recounted from the pinned workbooks (`si3.xlsx` sha256 `cc0d6c0e...`, `si5.xlsx` sha256 `8d65a92e...`) independently of the loader, and from the rebuilt LMDBs.

| Store | Released | Stored | Difference |
|---|---|---|---|
| ProteomeLahtvee2017Dataset, records | 10 condition columns | 10 records | none |
| ProteomeLahtvee2017Dataset, values | 2,141 rows, 21,410 abundance cells: 17,802 numbers, 3,608 `NA` | 17,782 (gene, condition) values | 20: rows 1262/1263 (`YKR059W`) and 2101/2102 (`YPR080W`) are identical in all 29 columns, so each repeat is stored once under its released key; `NA` is key absence (292 rows are `NA` in all ten conditions) |
| ProteinTurnoverLahtvee2017Dataset, records | 1 turnover experiment | 1 record | none |
| ProteinTurnoverLahtvee2017Dataset, values | 1,384 rows, 1,384 distinct `Protein ID` | 1,384 rates, each with both bounds | none |

Released but not stored in a record, each counted in the store's ledger:

- Table S3 "log2 Fold Change" block, 15,693 cells. Every cell equals `-log10(condition / REF)` of the stored abundances to within 5.0e-10 (against `log2` it is off by up to 6.0), so it is derived from stored values under a mislabeled header.
- Table S3 "adjusted p-value" block, 14,376 cells. No proteome class carries a contrast p-value, and the paper names no test or correction for it. Owner decision if these are wanted.
- Table S5 adjusted p-value, gene name, category and gene id columns (1,384 rows each; `XXX` gene id on 210 rows), written verbatim to `preprocess/lahtvee2017_table_s5_annotations.json`.

Follow-up for the paper note, not a record field: the two repeated Table S3 ids are `TIF1` and `TEF1`, each of which has a paralog encoding an identical protein (`TIF2` `YJL138C`, `TEF2` `YBR118W`). The second row of each pair may have been meant for the paralog. Hypothesis (untested), and stored as released.

Review fix: the heavy lysine component was named `L-lysine-13C6,15N2` with quotes that say only "heavy 13C, 15N-Lysine". It now also cites the Key Resources Table row "| L-LYSINE:2HCL (13C6, 99%; 15N2, 99%) | Cambridge Isotope Laboratories | CNLM-291-H-PK |" (`paper.md`, sha256 `04c0affc...`).
