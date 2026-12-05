---
id: 83h44s4dx48478drrkx07pr
title: Tengolics2024
desc: ''
updated: 1796438591489
created: 1796438591489
---

## 2026.12.04 - Dev store build and L0-L4 verification

Built under slurm (jobs 8398 amino acid, 8399 untargeted, 8400 TCA) with `--retire-existing --verify`. All three: `VERIFY OUTCOME: passed`. Reports: `$DATA_ROOT/data/torchcell/<store>/preprocess/verification_report.json`.

| Level | Rule | Class | Amino acid | Untargeted | TCA |
|---|---|---|---|---|---|
| L0 | structural | gate | 652 records pass | 890 pass | 532 pass |
| L1 | count | gate | 652 = 652 | 890 = 890 | 532 = 532 |
| L1 | profile_uniqueness | gate | pass | pass | pass |
| L1 | isolates_in_peter_panel | gate | 54 isolates | 50 | 51 |
| L1 | release_accounting | gate | 780 released = 652 + 128 held out | 1328 = 890 + 438 | 822 = 532 + 290 |
| L1 | provenance_gaps | gate | 1304 documented | 1780 | 1064 |
| L1 | isolate_genotype_identity | gate | pass | pass | pass |
| L2 | released_value_fidelity | gate | pass | pass | pass |
| L2 | uncertainty_sanity | gate | pass | pass | pass |
| L2 | isolate_genotype_round_trip | gate | pass | pass | pass |
| L3 | measurement_type_consistent, reference_is_population_mean, sourced_quotes_are_verbatim | gate | pass | pass | pass |
| L3 | compound_identity, media_compound_identity, media_membership | gate | pass | pass | pass |
| L4 | isolate_descriptor_matches_table_s1, loss_of_function_calls_match_release | gate | pass | pass | pass |
| L1 | canonical_gene_names | report (finding) | no gene perturbations | same | same |
| L4 | s288c_gene_containment | report (finding) | 1.000 of 5954 | 1.000 | 1.000 |

Held-out rows are strains for which the release gives no Peter 2018 genome (minimal-criterion rule: no host sequence); counted in released, not stored.
Processed store sizes: 47 MB, 49 MB, 45 MB.

## 2026.12.04 - Independent review and rebuild

Fixed: released values were parsed with `pd.to_numeric`, which is not correctly rounded in pandas 2.3.3, so some stored doubles differed from the released ones in the last digits (Dataset S1 Proline of `Scer_HN15`: released `-0.00317719719138408`, stored `-0.003177197191384`). The L2 fidelity rule did not catch it because it read the release through the same parser. `_as_float` now parses each cell with Python `float()`; a test pins that value. Rebuilt under slurm (jobs 8403, 8404, 8405, `--retire-existing --verify`), all `VERIFY OUTCOME: passed`. Every stored strain-level profile (108, 50, 102) matches the released cells exactly, and every stored replicate value is a released value.

Recount from the raw workbooks (profiles = records):

| Store | Released profiles | Stored | Held out | Released values | Stored values |
|---|---|---|---|---|---|
| Amino acid (S1) | 780 | 652 | 128 (17 strains, no Peter 2018 id in Dataset S6) | 14820 | 12388 |
| Untargeted (S2) | 1328 | 890 | 438 (17 no Peter id, 3 not listed in Dataset S6) | 103584 | 69420 |
| TCA (S3) | 822 | 532 | 290 (17 no Peter id, 7 not listed in Dataset S6) | 6576 | 4256 |

Total: 2930 released, 2074 stored, 856 held out for the owner to decide. Strains held out because their Peter id is missing from the genome panel: 0. All 11 paper and SI quotes are verbatim at the stated `paper.md` / `si/si1.md` lines; the six description-sheet quotes are verbatim in their workbooks.

Still flagged for review: 40 Dataset S1 strain-level profiles (20 isolates with no replicate rows) carry `n_replicates` 6, the lowest count the sheet releases; the 14 stored Dataset S3 cultures with tied OD are paired in release order.
