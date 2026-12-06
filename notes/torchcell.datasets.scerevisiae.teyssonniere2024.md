---
id: hmjvtjv2hhwcztbkb2cdnfo
title: Teyssonniere2024
desc: ''
updated: 1796058837205
created: 1796058837206
---

## 2026.11.30 - Loader for the two released proteome matrices

Teyssonniere et al. 2024, "Species-wide quantitative transcriptomes and proteomes reveal distinct genetic control of gene expression variation in yeast", PNAS 121:e2319211121, doi 10.1073/pnas.2319211121, citation key `teyssonniereSpecieswideQuantitativeTranscriptomes2024`. The mirror records no PubMed ID, so `Publication` carries the DOI alone.

### What is built

| store (`$DATA_ROOT/data/torchcell/...`) | class | released strain columns | records | released measured cells | stored values |
|---|---|---|---|---|---|
| `proteome_teyssonniere2024` | `ProteomeTeyssonniere2024Dataset` | 942 | 941 | 574,019 (630 proteins, 19,441 `NA`) | 573,570 |
| `proteome_detection30_teyssonniere2024` | `ProteomeDetection30Teyssonniere2024Dataset` | 942 | 941 | 729,078 (887 proteins, 106,476 `NA`) | 728,503 |

Both are `ProteinAbundanceExperiment` records, one per strain column, value = the released linear MaxLFQ quantity. A released `NA` is key-absent.

### Every difference between release and store

- 942 columns, 941 records: `XTRA.DCZ` (F25, ploidy 3 in the deposit's `FinalStrainInfo1040.csv`) is not one of the 1,011 Peter 2018 genomes, so no genotype can be written and the column is held out (constitution principle 2; the Muenzner 2024 `XTRA.DGU` precedent). It carries 449 measured cells in the 630-protein matrix and 575 in the 887-protein matrix: 574,019 - 449 = 573,570 and 729,078 - 575 = 728,503. The ledger `preprocess/teyssonniere2024_ledger.json` names it with both counts.
- 940 columns are Peter isolates (81 of them spelled `SACE.xxx` in the release, mapped to `SACE_xxx`).
- `Reference` is FY4 (`FY4;Reference;Lab strain` in `FinalStrainInfo1040.csv`): built with no perturbation off S288C and `ReferenceGenome(strain="FY4")`, as Muenzner 2024 stores it. That FY4 descends from S288C is not mirrored.
- The paper says "942 isolates" and the deposit README "943 strains". The files have 943 columns: the protein column and 942 strain columns, the Reference column among them.
- Not stored: the `imputed_KNN` and `imputed_minVal` members. They repeat the 630-protein matrix with its 19,441 `NA` cells filled; every measured cell equals the non-imputed member (data test), so they add no measurement.
- Not read: the other members of `data_upload.zip` (Caudal 2024 RNA-seq matrix, GWAS tables, LD tables, annotation and tree files; `230719_turnover_data_export.txt`, the protein degradation rates the paper takes from its ref. 45, Muenzner 2024, whose turnover store already serves them; `CV_control.csv`, per-precursor CVs, a computed QC statistic and not a strain measurement).

### Reference

The release's own `Reference` column (the FY4 sample of the same experiment, "the reference strain" in the paper): 578 of 630 proteins measured (679 of 887 in the 30% matrix). A protein FY4 lacks has no reference key; 43,855 stored values (126,541 in the 30% matrix) sit on such proteins, counted in the ledger. The paper states no population baseline, so none is computed.

### Sources

- Raw mirror `data/data_upload.zip`, sha256 `a44335e5d9174a14bd67687df4f4e86c535d0eb52132b61201b539c0ab6fea38`, Zenodo record 10567083 (`https://zenodo.org/api/records/10567083/files/data_upload.zip/content`). Each member read is pinned again by its own sha256 (`MATRIX_MEMBER_SHA256`, `DETECTION30_MEMBER_SHA256`, `STRAIN_INFO_MEMBER_SHA256`, `README_MEMBER_SHA256`).
- Library `paper.md`, sha256 `8c38b3b0b30d14a62c9bc71838aa25b8bc17ee70f5d2d8a205610fc4f5abb11c`: medium, growth (8 h, 30 C, 1,000 rpm), acquisition, 80% detection filter, MaxLFQ quantification. The OCR renders "6.7 g/L", "8 h" and "30 °C" as LaTeX runs; the quotes are the verbatim OCR text.
- Environment: library `SC` restated with the paper's statements, 30 C, `duration_hours` 8.
- `protein_abundance_se` is a typed gap (`not_applicable_single_measurement`): one sample per strain column. The paper's replicate experiment (seven isolates, minimal medium, another instrument) is not in the deposit.

### Registration

Both stores are registered with their adapters and with the verifier. `verify_natural_isolate_proteome` takes `expected_cells_without_reference`, since this reference is one measured strain and is partial by construction; the gate holds the cells without a reference key to the ledger's `n_measured_without_reference` (the turnover verifier's rule is the precedent).

## Build verification (L0-L4)

| Level | Check | detection80 (ProteomeTeyssonniere2024Dataset) | detection30 (ProteomeDetection30Teyssonniere2024Dataset) |
|---|---|---|---|
| L0 | structural | 941 records validated | 941 records validated |
| L1 | count, strain uniqueness, genotype/isolate identity | 941 = 941; 940 isolates | 941 = 941; 940 isolates |
| L2 | value fidelity, single acquisition, genotype round trip | 573570 of 574019 released values stored | 728503 of 729078 released values stored |
| L3 | shared reference, coverage, measurement type | 578 reference proteins; 43855 cells without reference | 679 reference proteins; 126541 cells without reference |
| L4 | Caudal overlap, Table S1, LoF calls, SGD containment | 888 isolates overlap; 630/630 SGD names | 888 isolates overlap; 887/887 SGD names |

Difference from release: 942 strain columns, 941 stored. The XTRA.DCZ column (no Peter 2018 genotype) is refused and counted in the ledger (449 and 575 values respectively). All rules passed.
