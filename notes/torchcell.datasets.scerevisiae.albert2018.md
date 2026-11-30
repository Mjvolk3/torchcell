---
id: c94bhc9o5n44bo9bykzgyk7
title: Albert2018
desc: ''
updated: 1796054827680
created: 1796054827680
---

## 2026.11.30 - Loaded: bulk RNA-seq of 1,012 BY x RM segregants

Albert et al. 2018, eLife 7:e35471, doi 10.7554/eLife.35471, citation key `albertGeneticsTransregulatoryVariation2018`. Loader `torchcell/datasets/scerevisiae/albert2018.py`, class `SegregantRNASeqAlbert2018Dataset`, tests `tests/torchcell/datasets/scerevisiae/test_albert2018.py`.

### Released files (eLife CDN, sha256 pinned in the module)

| file | member / sheet | rows x columns (counted) |
|---|---|---|
| `elife-35471-data1-v2.zip` | `SI_Data_01_expressionValues.txt` | 1,012 segregants x 5,720 transcripts |
| `elife-35471-data2-v2.xlsx` | `SI_Data_02_covariates` | 1,012 segregants x (batch, OD_covariate) |
| `elife-35471-data3-v2.zip` | `SI_Data_03_genotypes.txt` | 1,012 segregants x 42,052 markers |

The three files list the same segregants in the same order (asserted row by row on the segregant token and the batch token of the sample labels).

### Counts

- Released expression rows: 1,012. Stored records: 1,012. Difference: 0.
- Released expression cells: 5,788,640 (1,012 x 5,720). Stored TPM values: 5,788,640.
- Released genotype calls: 42,556,624 (21,111,423 BY, 21,445,201 RM), stored as 73,835 haplotype blocks (46 to 118 per segregant); every record's blocks are re-expanded and compared to its released row at build.
- The paper's "11,530 unique markers" is the number of distinct columns of the released 42,052-marker matrix (measured). All 42,052 are encoded.
- Author filters applied before release, so nothing of them is in a released file: segregants under one million reads, and 993 of 6,713 transcripts.

### Decisions

- Phenotype leaf: the existing `RNASeqExpressionPhenotype`. The release prints `log2(TPM + 0.5)`; the stored value is `2 ** x - 0.5`. Measured on the real file: minimum exactly -1.0 at 39,079 cells (TPM 0), per-segregant TPM sums between 990,000 and 1,000,000, `log2(tpm + 0.5)` equal to the released float on 99.14 percent of cells and within 2.3e-16 on all. The Source data 1 legend says "log2(TPM)"; the Methods' offset of 0.5 is what the file carries.
- `expression_count` is a typed gap (no counts released).
- Experiment class: new additive pair `SegregantRNASeqExpressionExperiment` / `...Reference` (record `database/schema_changes/2026-11-30-segregant-rnaseq-expression-experiment.json`), because no class paired `SegregantGenotype` with the RNA-seq leaf.
- Reference phenotype: panel mean TPM per transcript (derived; no parent or wild type is in the release).
- `cross` is `BYxRM`, the release's own label. Observation, not used by the loader: 918 of the 1,012 segregant ids also appear among the 951 ids of Bloom 2019 cross A, and Boocock 2025's pooled panel uses this same 42,052-marker matrix (`gdata_42k.RData`) under cross label `A`. Whether the three stores should share one cross label is a question for the owner.
- Source data 2's batch and OD covariate are not record fields (no schema field states them); they are written to `preprocess/data.csv` with the released sample labels.
- Parent genotypes are stored as printed (`MATa hoD::hphMX4 flo8D::natMX4 AMN1-BY` for RM): the PDF text layer and the OCR both render the alpha and the delta as `a` and `D`.

## Build verification (SegregantRNASeqAlbert2018Dataset, slurm job 8192)

| Level | Rule | Result |
|---|---|---|
| L0 | structural | PASS, 1012 records validated |
| L1 | count | PASS, observed 1012, expected 1012 |
| L1 | strain_uniqueness | PASS, 1012 unique (strain, condition) over 1012 strains |
| L2 | tpm_value_fidelity | PASS, 5788640 values checked |
| L2 | count_value_fidelity | PASS, 0 counts (none released) |
| L3 | measurement_type_consistent | PASS, rnaseq_tpm_from_released_log2_tpm_plus_half |
| L3 | reference_finite | PASS, 5788640 values |
| L4 | gene_containment_sgd | finding only, 0.999 of 5720 measured genes in S288C |
