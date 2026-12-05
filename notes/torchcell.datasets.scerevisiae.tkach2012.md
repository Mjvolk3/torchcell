---
id: kgysnirpfnvtr54ymjcl8qm
title: Tkach2012
desc: ''
updated: 1796498556432
created: 1796498556432
---

## 2026.12.05 - Dev store build and verification (L0-L4)

Built under slurm with `--retire-existing --verify` (jobs 8542, 8543).

| Level | ProteinAbundanceTkach2012Dataset | ProteinFoldChangeTkach2012Dataset |
|---|---|---|
| L0 structural | 12203 records validated | 8125 records validated |
| L1 count | observed 12203, expected 12203 | observed 8125, expected 8125 |
| L1 uniqueness | 4069 ORFs, 4067 with multiple strains | 8125 distinct contrasts, one record each |
| L2 value fidelity | 12203 stored numbers are the 12203 Table S1 cells | 8125 stored numbers are the 8125 Table S1 cells |
| L3 | reference finite and key-matched; single measurement_type; 6 replicate_id records consistent | reference is the log2 neutral value; single scale `log2`; single measurement_type |
| L4 genome (report, not gate) | gene_containment_sgd 0.9971 of 4069 ORFs are S288C names | gene_containment_sgd 0.9970 of 4063 ORFs are S288C names |

Outside S288C (first ten): YAR044W, YBR100W, YCL027C-A, YDR474C, YFL006W, YFR024C, YGL046W, YGR272C, YJL012C-A, YJL017W. Stored as released.

## 2026.12.05 - Review: released and not stored

Independent recount of `si/si2.xls` (sha256 `d2c8e1d5...`, sheet `Abundance Measurements`): 4,148 data rows, 4,144 distinct ORFs. Numeric cells: Control 4,067, MMS 4,067, HU 4,069 (12,203), MMS ratio 4,062, HU ratio 4,063 (8,125). The LMDBs hold 12,203 and 8,125 entries. Every difference between the release and the stores:

| Released, not stored | Count | Reason |
|---|---|---|
| Table S1 `NA` cells | 81 Control, 81 MMS, 79 HU medians; 86 MMS, 85 HU ratios (412) | the release prints no number; 78 rows are `NA` in every cell |
| Table S2 localization descriptions (`si/si3.xls`) | 254 Control, 189 MMS, 173 HU (616) | categorical localization call; no served phenotype class |
| Table S4 rescreen calls (`si/si5.xls`) | 171 MMS, 160 HU | same kind as Table S2 |
| Table S8 CMR1 (YDL156W) SGA scores (`si/si9.xls`) | 70 rows (score, SD, P-value) | genetic-interaction measurement, outside the two protein classes; cut by the authors at the intermediate threshold; overlap with a served SGA compendium not checked |

Tables S3, S5, S6, S7 and S10 are comparisons, an SGD list, overlap statistics, enrichments and annotations, not per-strain measurements. Counted by `experiments/database/scripts/tkach2012_inventory.py` and pinned in `tests/torchcell/datasets/scerevisiae/test_tkach2012.py`.

Rebuilt at 9ceadd7d6 under slurm with `--retire-existing --verify` (jobs 8544, 8545): 12,203 and 8,125 records, verification passed; the only failing rule is `gene_containment_sgd`, a report-class finding (0.9971 and 0.9970), not a gate. The superseded stores were retired, not deleted.
