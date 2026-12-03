---
id: 18oprd8zgoyl6nir3x4eykb
title: Jariani2020
desc: ''
updated: 1796020834018
created: 1796020834018
---

## 2026.11.30 - Dev build and L0-L4 verification

Build job 8169 (`gilahyper_build_dataset_lmdb.slurm`, `--retire-existing --verify`): `ScRnaSeqLagPhaseJariani2020Dataset`, 6118 records, 5 references, verdict PASSED. Released rows 6118 (cells of GSE144820), stored 6118, difference 0.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 6118 records and 5 references validated |
| L1 | count | observed 6118, expected 6118 |
| L1 | cell_uniqueness | 6118 cells, each a released (library, barcode), none with a gene perturbation |
| L1 | provenance_gaps | 19040 documented gaps over 6118/6118 records |
| L2 | release_fidelity | 6118 records equal their released column; totals equal sum of counts |
| L2 | reference_fidelity | 5 references, each the sum of its sample's cells |
| L2 | release_totals | 6118 cells, 19651004 UMIs; per sample 1695, 1096, 1172, 1469, 686 cells |
| L2 | uncertainty_sanity | 0 labeled uncertainties, none zero |
| L3 | measurement_type_consistent | single type `scrnaseq_umi_count` |
| L3 | feature_universe | 7105 released feature names, every key inside |
| L3 | samples_documented | 5 environments; 686 cells on an unnamed mix medium |
| L3 | sourced_values | 21 quotes audited against the mirror |
| L3 | compound/media identity | 5432 media compound references carry identifiers; 686 records typed gap `not_released_by_primary` |
| L4 | feature_containment (report) | 1635 of 7105 names (0.23012) are SGD systematic names; rest stored as released |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/scrnaseq_lag_phase_jariani2020/preprocess/verification_report.json`

## 2026.11.30 - Review: mix temperature sourced, rebuild

The mix-glucose-maltose environment stored 30 C with no quote; it now carries a `CultureFormat` holding only the mix-sample and temperature quotes (commit b10f733eb). Rebuild job 8171 (`--retire-existing --verify`): 6118 records, 5 references, 17 of 17 rows passed. Independent recount of the five GEO tables (the full GSE144820 filelist): 6118 cells, 7105 features, 19651004 UMIs, 5845364 nonzero counts; a per-cell round trip of the store against the raw columns gave 0 mismatches. Released 6118, stored 6118, difference 0.
