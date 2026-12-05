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
