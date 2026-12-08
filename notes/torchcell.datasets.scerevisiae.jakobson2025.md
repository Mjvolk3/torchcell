---
id: hkq0kjwsg3pf8zc5lfqwgqy
title: Jakobson2025
desc: ''
updated: 1796697220243
created: 1796697220243
---

## 2026.12.07 - Dev store build and verification

Store: `/scratch/projects/torchcell-scratch/data/torchcell/proteome_segregant_jakobson2025` (slurm job 8821, 887 records, 23 s). Report: `preprocess/verification_report.json`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 887 records validated |
| L1 | count | observed 887, expected 887 |
| L1 | run_uniqueness | 887 distinct run labels over 887 segregants |
| L1 | release_partition | 887 stored + 382 held out of 1,269 released runs (QC pool 117, blank 50, parental isolate 77, wild isolate 132, no genotype call 3, no quantity 3) |
| L2 | values_match_release | 1,987,581 quantities over 887 runs equal report.pg_matrix.tsv; 0 differ |
| L2 | single_acquisition | 0 violations (n_replicates 1, no SE) |
| L2 | genotypes_match_release | 606,606 blocks and 178 site-conflict markers re-derive from phasedGenotype.mat; 0 differ |
| L3 | reference_is_rm11_parental_mean | 887/887 carry the mean of 36 RM11 parental runs over 2,836 protein groups |
| L3 | measurement_type_consistent | one measurement type |
| L3 | sourced_quotes_verbatim | 21/21 |
| L4 | parents_on_genomes_tier | 887/887 pin RM11 and YJM975 (finding class, not a gate); 0 genome-reference findings |
