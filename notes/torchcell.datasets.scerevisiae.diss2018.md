---
id: 2elmffhelefh1v2kzeuvm7k
title: Diss2018
desc: ''
updated: 1796465884093
created: 1796465884093
---

## 2026.12.05 - Dev store build and L0-L4 verification

Built under slurm with `--retire-existing --verify` (job 8452 Cis, job 8451 Trans). Genome-reference rules: 0 findings reported, none gate.

| Level | Rule | PpiCisDiss2018Dataset | PpiTransDiss2018Dataset |
|---|---|---|---|
| L0 | structural | 53055 records validated | 326499 records validated |
| L1 | count | observed 53055, expected 53055 | observed 326499, expected 326499 |
| L1 | variant_replicate_uniqueness | 53055 distinct keys | 326499 distinct keys |
| L2 | released_values | all match, max abs delta 0.0 | all match, max abs delta 0.0 |
| L2 | value_fidelity | 53055 checked | 326499 checked |
| L3 | interactors_are_on_the_genotype | 53055 of 53055 | 326499 of 326499 |
| L3 | provenance_audit | 15 values quoted verbatim, all ok | 15 values quoted verbatim, all ok |
| L3 | replicate_design_is_stated | 53055 per-replicate, 0 aggregates | 326499 per-replicate, 0 aggregates |
| L3 | score_is_stated_or_gapped | 53055 state a score, 0 gaps | 326499 state a score, 0 gaps |
| L3 | units_declared | all records | all records |
| L4 | count_coverage | 53055 of 53055, smallest input 11 | 326499 of 326499, smallest input 11 |

Released rows equal stored records for both stores (no difference). The Trans verification pass took about 2.5 hours.
