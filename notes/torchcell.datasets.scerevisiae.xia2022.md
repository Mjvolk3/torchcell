---
id: g89ppkw93mxvws3ob7lhlzp
title: Xia2022
desc: ''
updated: 1796503781930
created: 1796503781930
---

## 2026.12.05 - Dev store build and verification

Store: `$DATA_ROOT/data/torchcell/proteome_xia2022` (ProteomeXia2022Dataset), built under slurm job 8550 with `--retire-existing --verify`. Released sample columns 27, stored records 27, protein rows 2821, values 58551 stored of 58551 (17616 empty cells in the release, not values). Estimated size 0.0035 GB. Verification: slurm job 8555 (family runner `run_protein`, this store only). Report: `preprocess/verification_report.json`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 27 records validated |
| L1 | count | observed 27, expected 27 |
| L1 | orf_uniqueness | 0 knocked-out ORFs (wild type, no perturbation) |
| L2 | value_fidelity | 58551 values checked |
| L2 | se_nonnegative | 0 values checked (no SE released) |
| L3 | reference_finite | finite and key-matched for all 58551 values |
| L3 | measurement_type_consistent | one type, absolute_protein_molecules_per_cell_silac_spike_in_ibaq_ups2 |
| L3 | replicate_id_names_one_replicate | 27 of 27 carry a replicate_id, 0 break the rule |
| L4 | gene_containment_scmd_ohya2005 | finding (reported, not gated): 0 deletion genes, nothing to compare |

Not stored: the mRNA profiles of si/si6.xlsx (9 profiles, 5401 mRNAs), no served leaf for mRNA molecules per cell (see `preprocess/dropped_records.json`).

## 2026.12.05 - Independent review

Recount of `si/si4.xlsx` (sha256 `4e6e2eb7...`), read independently with openpyxl: one sheet, 2821 protein rows (index 1 to 2821, contiguous), 27 sample columns, 58551 values, 17616 empty cells, no zero, no negative, no column past `Categories`, 2821 unique accessions. The store holds 27 records and 58551 values; every record's `protein_abundance` equals its released column exactly (27 of 27 compared). Quotes re-read against the mirror: the culture, feed and trace-metal quotes in `paper.md` (sha256 `b880cb65...`) and all five description quotes in `si/si3.docx` are verbatim.

Fixed: the not-stored accounting now names, with counts, what the release carries beyond the mRNA table. `si/si8.zip` (Supplementary Software) holds `TotalProteinMeasured.csv`, 59 total-protein fractions; the triples of S1 to S27 average to Supplementary Table 6 (29.9, 31.2, 37.1, 41.9, 32.0, 37.8, 39.1, 41.9, 39.1 percent), so 27 are per-sample measurements of these records with no served leaf (owner decision). Also counted: Supplementary Table 6 (36 aggregate values), `si5.xlsx` gene lists (3556 rows), `si7.xlsx` (derived), and the deposits outside the SI (PRJNA523289, PXD012891, MTBLS697). The growth-rate note now says the workbook rates are measured specific growth rates (AVG +/- SD in Supplementary Table 6), stored as `dilution_rate_per_hour` because the paper states no per-condition setpoint.

Rebuild: slurm job 8556 (`--retire-existing --verify`), 27 records, 2821 keys; family verifier job 8557, passed.
