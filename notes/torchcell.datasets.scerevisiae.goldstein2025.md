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

## 2026.12.06 - Registration: verifier, adapter, runner entry

### Verifier

`CrispriSegregantGoldstein2025Dataset` is verified by the perturbation-on-segregant family (`SEGREGANT_PERTURBATION_DATASETS["crispri_segregant_goldstein2025"]`, `expected_count` 6,067,090). The family's verifier (`torchcell/verification/segregant_perturbation.py`) was written against Hale 2024 alone, so what differs between the two releases is now a `Release` object: `hale_release()` is the old behavior, rule for rule, and `goldstein_release()` describes this deposit (assays R_ATC and R_CON, R_CON as the zero-mean control, the 5,717-marker matrix, the paper and deposit quotes plus the four values deferred to Hale 2024). No verification rule was removed for Hale 2024.

Two L4 rules differ, because the deposit carries one matrix and no guide table:

- `matrix_shared_with_hale2024` replaces `matrix_subset_agreement`: the deposit's matrix must hash to Hale 2024 Supplemental Data 2's pinned sha256.
- `guide_targets` reads Hale 2024 Supplemental Data 3 from that paper's raw mirror (bytes checked against Hale 2024's pin) and compares every served guide's released ORF with it.

### Measured release constants

Output of `experiments/database/scripts/goldstein2025_normalization_check.py` on the raw mirror (Supplemental Information 10 and 11, all 6,141,748 rows):

| quantity | value |
|---|---|
| control gRNAs (`gene_orf` NA) per table, and in both | 85, 85 |
| control gRNAs retained by the `2_R_BAR_flasknorm_V20.R` rule | 78 (7 have a negative mean raw fitness in a table) |
| released offset `raw_fitness - fitness`, R_ATC / R_CON | 0.110562198 / 0.122638205 |
| largest difference, recomputed vs released offset | 2.3e-15 |
| largest within-table spread of the offset | 6.0e-15 |
| backgrounds with a gene-targeting row, R_ATC / R_CON / either | 171 / 172 / 172 |
| served guides whose ORF equals Hale 2024 Supplemental Data 3's | 8,041 of 8,041 |

The paper's text gives 83 control gRNAs; the released tables carry 85, and the verifier pins the measured 85 and 78.

### Adapter

`CrispriSegregantGoldstein2025Adapter` (`torchcell/adapters/goldstein2025_adapter.py`, conf `crispri_segregant_goldstein2025_adapter.yaml`) enables exactly the Hale 2024 conf's 19 node and 17 edge methods; no BioCypher schema class is added. At 6.07 M records the adapter is in the `large` generation tier (`generation_tiers.yaml`, the tier for stores above 5 M records).

The store has not been built yet, so no L0-L4 table exists; the verifier has run only on the synthetic store of `tests/torchcell/verification/test_segregant_perturbation_goldstein2025.py`.

## 2026.12.07 - Dev store build and L0-L4 verification

Built under slurm job 8641 (`--retire-existing --verify`, commit 4fc4895c5, 1210 s): 6,067,090 records stored at `data/torchcell/crispri_segregant_goldstein2025`. Released rows 6,141,748 (R_ATC 3,101,845, R_CON 3,039,903); the 74,658 not stored are control gRNAs that target no gene (R_ATC 37,912, R_CON 36,746), counted in `preprocess/dropped_records.json` (rule `control_guide_targets_no_gene`, owner decision #1171). Served plus ledgered minus released is 0 per assay. The build CLI found no per-dataset verifier; the family runner (`run_segregant_perturbation`, slurm job 8642) wrote `preprocess/verification_report.json`.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | pass, 6,067,090/6,067,090 validate as SegregantPerturbationExperiment |
| L1 | count | gate | pass, 6,067,090 (expected 6,067,090) |
| L1 | lineage_uniqueness | gate | pass, 0 duplicate, 0 unreleased lineages |
| L1 | screen_partition | gate | pass, R_ATC 3,063,933 and R_CON 3,003,157 gene rows |
| L1 | ledger_balance | gate | pass, 85 control gRNAs ledgered |
| L1 | provenance_gaps | gate | pass, 0 documented gaps |
| L1 | canonical_gene_names | report | pass, 1,723 systematic names |
| L2 | uncertainty_sanity | gate | pass, none a zero dispersion |
| L2 | value_fidelity | gate | pass, 6,067,090 equal their released cell |
| L2 | normalization_reproduced | gate | pass, offsets 0.110562 / 0.122638 from 78 control gRNAs |
| L2 | mosaic_round_trip | gate | pass, 172/172 backgrounds |
| L3 | compound_identity, media_compound_identity, media_membership | gate | pass |
| L3 | reference_zero, environment_documented, measurement_typed | gate | pass |
| L3 | sourced_values | gate | pass, 25/25 quotes present in pinned sources |
| L4 | gene_containment_sgd | report | 1.000 of 1,723 genes are reference genes |
| L4 | current_genome_genes | report | all 1,723 current in the genome |
| L4 | matrix_shared_with_hale2024 | gate | pass, matrix sha256 matches Hale 2024 Supplemental Data 2 |
| L4 | variant_reference | report | 43,828/43,828 rows carry the S288C R64-4-1 base |
| L4 | guide_targets | gate | pass, 8,041/8,041 guides carry their Supplemental Data 3 ORF |
| L4 | parents_pinned | report | parents 3S and BY pinned |

Genome-reference rules (`canonical_gene_names`, `gene_containment_sgd`, `current_genome_genes`, `variant_reference`, `parents_pinned`) are findings and gate nothing.

## 2026.12.07 - Independent review

Scripts: `recount.py`, `spot.py` and `overlap.py` in the onboarding scratch directory, run with `python -I` on the raw mirror (the strings are read with the `csv` module, so no NA coercion).

- Released rows recounted from the two zips: 3,101,845 (`R_ATC`) and 3,039,903 (`R_CON`), 6,141,748 total. Literal `gene_orf` `NA`: 37,912 and 36,746, so 6,067,090 gene rows; the dev store's LMDB holds 6,067,090 entries and `dropped_records.json` ledgers 74,658 (85 guides). Released minus stored minus ledgered is 0 per assay. Every row is `guide_category` `E`, every `fitness` and `error` parses as a float, and no (`geno_bc`, `guide_bc`) pair repeats inside a table.
- The lineage overlap of the Counts section (2,882,293 in both tables, 3,259,455 in either) is over all released rows; over the gene rows the store holds it is 2,847,103 and 3,219,987, the figures `summary.json` reports.
- Ten stored records (five per assay, seeded random draws plus the first gene row) equal their raw rows: `replicate_id`, `fitness`, `error`, `screen_id`, background name and target ORF.
- Quotes re-read verbatim in the mirror: the respiratory medium, the aTc dose and the CON-mean sentence in `paper.md` (sha256 `e1b9c18c...`); the allele coding in `READ_ME.txt`; `-t 0 2 4 6` in `code/EIGHT_fitseq.job`; the CON-mean line in `code/2_R_BAR_flasknorm_V20.R`. The candidate-table host names are in `paper.md` line 24: "BY4716 (BY) laboratory strain and the 322134S (3S) clinical isolate".
- `verification_report.json`: 19 gate rules and 5 report rules, all passed; the genome-reference rules are report class.
- The control-gRNA holdout follows Hale 2024; #1171 is closed and the open follow-up for both datasets is #1277 (a genotype shape for a guide aimed at an intergenic or noncoding locus). The 7,653,594 pre-QC `source_data` rows are lineages the authors removed before release (`QC_REMOVAL`, quoted); they are not stored.
- No violation found; the loader and the store are unchanged by this review.
