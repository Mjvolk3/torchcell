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
