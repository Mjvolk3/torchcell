---
id: 9vqzyov9w5emmvb8c0vdeuf
title: Genotype_census_043
desc: ''
updated: 1793661526125
created: 1793661526125
---

## 2026.11.02 - Distinct genotypes and environments on the census store

Written for the dissertation's data-size table (`table_data_size_043.py`, Table 6.1), whose
columns now follow the chemogenomic table beside it: genotypes, environments, and records,
the parts of an experiment. The record counts are the census of `build_043_store.py`
(`results/build_043_store_census_v2.json`); this script reads the same raw store (the
census's `dataset_root`, `raw_043_v2/raw/lmdb`) and counts, per dataset, the distinct
genotype objects and environment objects of its records, each serialized with sorted keys
and hashed. A record's genotype starts about 100 bytes into the value, so each read decodes
the first 64 KB and falls back to the whole value only when the object runs past it (the
natural isolates, whose genotypes carry thousands of variants).

Every record of the thirteen table datasets is read; the morphology and turnover datasets
the table leaves out are not. A cold random read costs about 37 ms on GilaHyper, so the
readers run in a process pool (`--workers`, 32 here): 63 s for 169,032 records on the first
full run, 34 s once the pages were cached.

A genotype is what the store's genotype object distinguishes, so it is one strain, one
segregant, or one promoter variant. Jackson 2020's 72 genotypes are its 12 deletions in six
barcoded strains each, and Boocock 2025's 79,516 records are 79,516 segregants (each de novo
cell is its own segregant). Across the thirteen datasets there are 163,971 distinct
genotypes and 23 distinct environments, against 165,132 genotypes summed per dataset: the
Sameith single deletions are Kemmeren's arrays, and other deletions recur across datasets.

| Dataset | Genotypes | Environments | Records |
|---|---:|---:|---:|
| Kemmeren 2014 | 1,484 | 1 | 1,484 |
| Sameith 2015, singles | 82 | 1 | 82 |
| Sameith 2015, doubles | 72 | 1 | 72 |
| Hu 2007 | 263 | 1 | 263 |
| Jackson 2020 | 72 | 11 | 784 |
| Nadal-Ribelles 2025 | 3,150 | 2 | 6,188 |
| Caudal 2024 | 943 | 1 | 943 |
| Boocock 2025 | 79,516 | 2 | 79,516 |
| N'Guessan 2025 | 2,951 | 1 | 2,951 |
| Vaishnav 2022 | 71,158 | 1 | 71,158 |
| Messner 2023 | 4,549 | 1 | 4,699 |
| Muenzner 2024 | 795 | 1 | 795 |
| Zelezniak 2018 | 97 | 1 | 97 |
| **All, distinct** | **163,971** | **23** | **169,032** |

Output: `results/genotype_census_043.json`.
