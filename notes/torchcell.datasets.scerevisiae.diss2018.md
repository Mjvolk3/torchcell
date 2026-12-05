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

## 2026.12.05 - Independent review: release accounting

Recounted from the pinned raw-mirror workbooks, separately from the loader, and read back from the two dev LMDBs.

| Store | Released rows | Single mutants | Per-replicate scores released | Records stored | Difference |
|---|---|---|---|---|---|
| `PpiTransDiss2018Dataset` (Supplementary file 1, `table1.txt`) | 107,618 | 1,215 (607 Fos + 608 Jun) | 3 x (107,618 + 1,215) = 326,499 | 326,499 | 0 |
| `PpiCisDiss2018Dataset` (Supplementary file 4, `Table4.txt`) | 17,467 | 218 Fos | 3 x (17,467 + 218) = 53,055 | 53,055 | 0 |

Read-back checks on the stores: every (Fos variant, Jun variant, replicate) key is distinct (0 repeats in either store); record 0 of the trans store is Fos 1aA x Jun 1aA replicate 1, score 0.925482502446659 on 64 input and 115 output UMIs, as the first row of the table prints; the first single-mutant record (index 322,854) is Fos 1aA replicate 1, score 1.01633417551103 on 1,238 and 4,870 UMIs. Each single mutant prints the same nine numbers on every row that carries it (at most one distinct value per column per id), so storing it once is not a collapse.

What the release carries that is not stored, each with its count:

- Supplementary file 3 (restricted trans library): 19,462 rows, every one a row of Supplementary file 1 with all 36 leading value columns identical (19,462 of 19,462), so its 59,694 per-replicate scores are copies of stored records.
- Epistasis columns (multiplicative and thermodynamic, per replicate, means, p, FDR, FDR SD, hit) of the three tables: 144,547 rows x 2 models x 3 replicates = 867,282 per-replicate epistasis scores. A derived quantity computed from the stored scores; held out pending an owner decision on whether a residue-pair epistasis score enters as a `GeneInteractionPhenotype` record.
- The 14 variants re-tested individually (Figure 1D), Supplementary file 2 (per-position variance explained) and Supplementary file 5 (primers): no per-variant values released.
- The paper's prose says "we obtained data for 107,625 of the 369,664 possible double mutants" and "n = 108,840 mutation combinations"; the file holds 107,618 double mutants and 108,833 variants. The seven rows are in no released table.
