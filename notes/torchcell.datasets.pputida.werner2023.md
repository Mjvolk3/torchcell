---
id: pyuvv9geedley7qaoa97upr
title: Werner2023
desc: ''
updated: 1796690024364
created: 1796690024364
---

## 2026.12.07 - Dev build verification (job 8788)

BetaKetoadipateTiterWerner2023Dataset: 549 records stored; 59 numeric beta-ketoadipate cells on the "Choice Adehyde Analysis" sheet held out (they re-present bioreactor samples with the time axis stripped). Estimated store size 0.0038 GB. Store: `/scratch/projects/torchcell-scratch/data/torchcell/beta_ketoadipate_titer_werner2023`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 549 records validated |
| L1 | count | observed 549, expected 549 |
| L2 | value_fidelity | 549 values checked |
| L3 | every_titer_is_on_the_unit_its_worksheet_released | units g/L, mM; no released value scaled |
| L3 | every_record_is_one_culture_at_one_time_with_no_dispersion | uncertainty fields carry a typed gap |
| L3 | an_absent_yield_or_productivity_is_a_typed_gap | pass |
| L4 | stored_values_vs_the_released_workbook | 1171 overlapping entities agree within 0.0 |
| L4 (finding, not a gate) | perturbed_gene_containment_assembly | 0.000 of 6 measured genes are loci of pputida_KT2440_ASM756v2; released symbols (pcaIJ, crc, ...) are not locus tags |
