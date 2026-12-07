---
id: wprchtlpwbgvnl73zzn3jag
title: Goldstein2025
desc: ''
updated: 1796617237934
created: 1796617237934
---

## 2026.12.06 - Loader: respiratory lineage tables of the Hale 2024 pool

Goldstein, Hale and Ehrenreich 2025 (Genetics, doi:10.1093/genetics/iyaf136; candidate row "Bloom 2025 (global epistasis in a yeast cross)") re-assay the Hale 2024 double-barcoded CRISPRi x BYx3S pool in SC-Ura with 2% glycerol and 2% ethanol. `CrispriSegregantGoldstein2025Dataset` (`torchcell/datasets/scerevisiae/goldstein2025.py`) stores one record per double-barcode lineage per respiratory assay with the Hale 2024 record shape; no schema symbol is added. Related: [[torchcell.datasets.scerevisiae.hale2024]].

### Counts (measured on the figshare deposit 10.25386/genetics.29150642)

| table | released rows | gene rows (records) | control-gRNA rows (held out) |
|---|---|---|---|
| Supplemental Information 10 (`R_ATC`, aTc) | 3,101,845 | 3,063,933 | 37,912 |
| Supplemental Information 11 (`R_CON`, no aTc) | 3,039,903 | 3,003,157 | 36,746 |
| total | 6,141,748 | 6,067,090 | 74,658 |

- 172 backgrounds carry records: 171 segregant columns plus the BY parent `x_BY_BYx` (`BYa_1C_D8` only in `R_CON`, 74 rows). 8,126 guides in `R_ATC`, 8,125 in `R_CON`, 1,723 target ORFs plus `NA`.
- 335,342 gene rows have `gene_name` `NA` (170,069 + 165,273); the ORF stands in, as in Hale 2024.
- No (geno_bc, guide_bc) pair repeats inside a table; 2,882,293 lineages are in both tables, 3,259,455 in either.
- `fitness - raw_fitness` is one constant per table (-0.110562 `R_ATC`, -0.122638 `R_CON`); the `R_CON` mean of `fitness` is 2.0e-15.

### Released but not stored

- **Control-gRNA lineages, 74,658 rows over 85 guides.** Same reason as Hale 2024 (#1171): the schema has no genotype for a CRISPRi guide aimed at a locus with no gene. Owner decision; ledgered in `preprocess/dropped_records.json`. The paper says 83 control gRNAs; the tables carry 85 guides with `gene_orf` `NA`.
- **Pre-QC PyFitSeq tables in `source_data.zip`** (`R_ATC_normalized_fitness_v1.csv` 7,149,294 rows, `R_CON_normalized_fitness_v1.csv` 6,646,048 rows, nine columns: two barcodes, T0-T3, fitness, error, log likelihood). Every Supplemental Information 10 / 11 row is one of their rows. The other 4,047,449 + 3,606,145 = 7,653,594 rows are the lineages the authors removed before analysis ("any lineages with ${ < } 5$ reads at the first time point (T0) were removed from the data set", plus the log-likelihood, sparse-barcode and non-essential-library rules in `1_R_BAR_CLEAN_V20.R`); 2,686,202 of them have T0 below 5. They carry no segregant, guide, target or normalized fitness, so they are not records. Flagged for the owner: storing them would need the barcode link tables joined by the loader.
- **Fermentative lineage tables** are not in the deposit (the two `lineagetable_normalized_fitness_*_V18.csv` entries of `source_data.zip` are dangling symlinks); they are `CrispriSegregantHale2024Dataset`.
- **Supplemental Information 1-9 and 12-15** are derived statistics of the lineage tables.

### Genotype matrix differs in density from the Hale 2024 store

The deposit's `genotype_array_HMM_rmdup_version3_PanelOnly_SmallFix1.txt` (5,717 markers) and `FitnessAssay1_genotypes_version9.txt` are byte-identical to Hale 2024 Supplemental Data 2 and 1. The Hale 2024 store encodes the same segregants from the 14,395-marker Supplemental Data 12, which this deposit does not release. One segregant therefore has the same parent calls but coarser block boundaries here, and a different `SegregantGenotype` content hash. Open question for the owner: encode both stores from one matrix (this loader would then read the Hale 2024 mirror), or join the two by `segregant_id` downstream.

### Sourced values

Paper (`paper.md`, sha256 `e1b9c18c...`): 30 C with shaking, 24 h transfers, the respiratory medium, aTc 250 ng/mL, the CON-mean zero. Deposit: `READ_ME.txt` (allele coding, which table is induced), `code/EIGHT_fitseq.job` (`-t 0 2 4 6`), `code/2_R_BAR_flasknorm_V20.R` (normalization), `code/1_R_BAR_CLEAN_V20.R` (QC thresholds). The effector (`dCas9-Mxi1`) and the PyFitSeq error type are deferred to Hale 2024 ("Fitness estimation was performed as previously described (Hale et al. 2024 )."). `duration_hours = 72` is 3 x 24 h over T0 to T3; each factor is stated, the product is ours.

### Raw mirror

`deposit_zip_members()` extracted five zip members beside the figshare files and added them to `manifest.json` with `zip_member` retrieval records (25 files now): the two genotype tables under `data/source_data/` and three code files under `code/`.

### Store size estimate

A store built from the first 200,000 rows of each real table (395,229 records) has a 1,567,259,098-byte `processed/` directory, 3,965 bytes per record (one 1,889-byte record per 4 KB LMDB leaf page). Times 6,067,090 records: about 24.1 GB. The served Hale 2024 store is 32.8 GB for 8,692,635 records (3,777 bytes per record).
