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

## 2026.12.07 - Independent review

Recount from the raw mirror with a script independent of the loader (pandas + scipy on `si/metadata_all-segregants.tsv`, `si/report.pg_matrix.tsv`, `data/phasedGenotype.mat`, `data/variantInfoStructure.csv`):

| Quantity | Raw files | Store ledger |
|---|---|---|
| released runs | 1,269 (metadata rows = matrix run columns, no repeat) | 1,269 |
| F6 segregant runs | 893, 893 distinct strains | 887 stored + 3 + 3 held out |
| F6 strains with every marker 0 | 3 (F6_haploid_160, 215, 610) | segregant_without_genotype_call 3 |
| F6 runs with an empty column | 3 | segregant_without_quantity 3 |
| stored quantities | 1,987,581 | 1,987,581 |
| QC pool / blank / RM11 + YJM975 / SGRP isolate runs | 117 / 50 / 36 + 41 / 132 (22 isolates) | 117 / 50 / 77 / 132 |
| repeated marker coordinates | 113 coordinates on 226 rows | site-conflict markers 178 in 51 strains |

Values parse identically with `float_precision="round_trip"` (0 of 2,719,387 cells differ). F6_haploid_54 (A5Z2X5 43826.6, D6VTK4 21370.5, 2,497 quantified groups, first eight called markers YJM on chrI 1025..27498) and F6_haploid_100 (chrV:266246 called -1 and 1) match the raw files. Quotes checked verbatim in the mirror: growth, exclusion, QC pool, plate layout and parents in `paper.md` (sha256 pinned), and the four genotype-coding lines in the three mirrored `.m` files.

The 209 parental and SGRP isolate runs are held out because their construction (table S2, data S1) is behind the publisher download page; storing them is a follow-up once those files are deposited by hand.
