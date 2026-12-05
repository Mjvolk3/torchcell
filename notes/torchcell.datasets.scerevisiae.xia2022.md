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
