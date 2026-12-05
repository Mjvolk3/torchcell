---
id: 96r2ntfnje1e0e20x7zd37o
title: Boer2010
desc: ''
updated: 1796439777907
created: 1796439777907
---

## 2026.12.04 - Dev store build and L0-L4 verification

Build: slurm job 8406, `MetabolomeBoer2010Dataset`, 136 released rows -> 136 stored records (104 experimental, 32 reference), 0.0016 GB. Verification: slurm job 8407, family runner `run_metabolite`, PASS.

| Level | Rule | Class | Result |
| --- | --- | --- | --- |
| L0 | structural | gate | 136 records validated |
| L1 | count | gate | observed 136, expected 136 |
| L1 | genotype_uniqueness | gate | 136 unique (strain, protocol) pairs, one record per released replicate |
| L2 | value_fidelity | gate | 14416 values checked |
| L2 | se_nonnegative | gate | 0 values checked |
| L3 | reference_finite | gate | finite and key-subset for all 14416 values |
| L3 | measurement_type_consistent | gate | 2 protocol measurement types, each reference on its own protocol |
| L4 | gene_containment_scmd_ohya2005 | finding (report) | 0.000 of 2 deletion genes in Ohya (>= 0.9); reported, not gated |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/metabolome_boer2010/preprocess/verification_report.json`
