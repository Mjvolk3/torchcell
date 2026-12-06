---
id: ksztmzpp6eryk1fyn1vc1ad
title: Dong2021
desc: ''
updated: 1796059172492
created: 1796059172492
---

## 2026.11.30 - Dong 2021 MAGIC SAM-biosensor RNA-seq (12 libraries)

`RnaseqDong2021Dataset` -- the transcriptomes of the four strains of the three-round
MAGIC genome-scale engineering campaign for S-adenosyl-L-methionine (Metab Eng 66:319,
doi:10.1016/j.ymben.2021.03.005).

- **Records**: 12 = 4 strains (WT, R1, R2, R3) x 3 biological replicates, one record per
  sequenced library, each carrying all 7,127 released gene rows (85,524 stored values,
  exactly the released matrix of `si/si2.xlsx` sheet "Read counts").
- **Genotype**: the round's accumulated CRISPRa cassettes as
  `ReleasedIdentifierPerturbation(kind=crispr_activation)` on the common names the paper
  writes (SNZ3, then RFC4, then RPS18B), each with the MAGIC `dLbCas12a-VP` construct.
  RFC4 (`Sg581`) and RPS18B (`Sg635`) keep their Table S2 spacers; SNZ3's cassette is
  named without saying which of the seven listed SNZ3-SNO3 Activation guides it carries,
  so its `guide_sequence` is None. WT carries no perturbation: it IS the host.
- **Host**: `biosensor_background()` = Lian 2019's shared `baid_background()` (bAID6 =
  BY4742-iAID6) plus the SAM biosensor cassette `X4::[ADH1p-MetJ-VP16]-[metO-CYC1p-
  mVenus]`, carried on a `StrainReferenceGenome`.
- **Environment**: `media.SED_MET_URA_G418`, the SAM screening medium (new media key,
  with its dropout base `SED_MET_URA`), 30 C, oxygen regime a typed `aerobicity` gap
  (the paper states none), no added compound.
- **Phenotype**: `RNASeqExpressionPhenotype`, `measurement_type=
  rnaseq_tpm_from_released_counts`. Counts are the release's own cells; TPM is
  `(count/length)/sum(count/length)*1e6` over the release's own `Length` column (the
  paper releases counts only). `n_mapped_reads` is the "Total reads" sheet's "Mapped
  reads" cell, and the stored counts of every library sum to it exactly.
- **Reference**: the WT strain's mean profile (mean TPM, mean count), `replicate_id`
  None and a typed gap on `n_mapped_reads`.
- **Not loaded here**: `si/si3.xlsx` (LC/MS metabolomics) and `si/si4.xlsx` (per-sgRNA
  library read counts), both a different measurement family.

## Build verification (RnaseqDong2021Dataset)

Store: `/scratch/projects/torchcell-scratch/data/torchcell/rnaseq_dong2021` (12 records; 12 released libraries, 0 dropped), rebuilt by slurm job 8210 after the review fix that made `aerobicity` a typed gap; the earlier store is kept as `processed.superseded.20261130-122216`. Report: `preprocess/verification_report.json` (rewritten, all levels pass).

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 12 records validated |
| L1 | count | observed 12, expected 12 |
| L1 | replicate_groups | 12 distinct profiles over 4 (genotype, environment) groups |
| L1 | replicate_id_per_library | 12 records each name their own library |
| L2 | tpm_value_fidelity | 85524 values checked |
| L2 | count_value_fidelity | 85524 non-negative integer counts |
| L3 | measurement_type_consistent | rnaseq_tpm_from_released_counts |
| L3 | reference_finite | finite for all 85524 values |
| L4 | gene_containment_sgd (finding) | 0.941 of 7127 measured genes are S288C reference genes |

## Review audit (2026-11-30)

- Released: "Read counts" sheet of `si/si2.xlsx`, 7,127 gene rows x 12 library
  columns = 85,524 integer cells (2,892 zeros); each library's column sum equals its
  "Mapped reads" cell. Stored: 12 records x 7,127 keys = 85,524 counts, every one equal
  to its released cell (independent openpyxl recount against the rebuilt store, 0
  mismatches). Difference: none.
- Not stored as data: the release's "Common name" column (the record key is the
  `Geneid` the release writes; the schema has no per-gene label field) and the "All
  reads" row (no schema field; `n_mapped_reads` holds "Mapped reads").
- Fixed: `Environment.aerobicity` had been set to a guessed `aerobic`; the paper and SI
  state no oxygen regime, so it is now `None` beside a `not_reported_by_primary` gap.
