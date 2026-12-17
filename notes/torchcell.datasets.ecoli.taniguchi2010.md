---
id: 0adf46l9awmob96np4g5fa3
title: Taniguchi2010
desc: ''
updated: 1797491117160
created: 1797491117160
---

## 2026.12.17 - Loader for the Table S6 protein copy numbers

`ProteinCopyNumberTaniguchi2010Dataset` stores one `ProteinFluorescenceExperiment` per row of Table S6 (`si/si2/TableS6.xls`, sha256 `c170d9b14e9d6e446eb05602b7d8b7f9dbb3686b29718b037a92878ba495b197`, manual_browser deposit). No schema change.

### Counts

| quantity | count |
|---|---|
| Table S6 data rows | 1018 |
| distinct b-numbers | 1018 |
| stored records | 1018 |
| dropped | 0 |

84 rows carry the b-number in the `Gene Name` cell too; they are stored as released.

### What a record holds

- Genotype: `MarkedAllelePerturbation` on the released b-number (MG1655 b-number namespace), tag `Venus`, terminus `C`, cassette `CAM`, `allele_effect = not_stated`.
- Background: DY330 on the W3110 assembly (`ecoli_K12_W3110_ASM1024v1`). The papers stating DY330's genotype (Yu 2000, Hu 2009) are not mirrored, so no genotype string and no typed allele is stored.
- Environment: M9 with 0.4% glucose, amino acids and vitamins (supplement members and amounts not stated), 30 C, aerobic.
- Phenotype: `Mean_Protein` as `protein_fluorescence` (YFP copies per average cell volume), `SD_Protein` as the `sample_sd` over cells, `Mean err_Protein` as `protein_fluorescence_se` (the released bootstrap error of the mean). `n_samples` is a typed gap: Table S6 has no cell-count column and the SOM gives only "500-20,000 cells".
- Reference: the fluorophore-free control, zero YFP copies by construction of the autofluorescence deconvolution; its distribution is not released.

### Released and not stored by this class

| released item | rows | why it is not in this class |
|---|---|---|
| Table S6 noise and gamma parameters (`SD err`, `Noise`, `A`, `B`, errors, `p(Gamma)`) | 1018 | a distribution-shape measurement; the closest symbol is `ProteinNoisePhenotype` of open PR #1388, which holds a CV and would need a squared-CV scale and gamma fields |
| Table S6 localization (`Edge/Inside`, `Spot%`, deviations) | 1018 | two scores of different kinds with deviations; `SubcellularLocalizationPhenotype` has one `score_type` and no deviation field |
| Table S6 FISH mRNA mean, noise, Fano | 137 | single-molecule mRNA counting, no leaf yet |
| Table S6 fixed-cell protein mean and noise | 137 | the table states neither the unit of the column nor the kind of its error |
| Table S6 mRNA-protein correlation | 137 | a single-cell correlation coefficient, no leaf yet |
| Table S6 RNA-seq mean | 841 | untagged DY330, reads in GEO GSE21341, a separate deposit |
| Table S6 mRNA lifetime, `A`, `B` (RNA-seq) | 585 | same |
| Table S1 | 4431 | list of strains measured, no measurement |
| Table S2 | 25 | correlations between parameters over genes |
| Table S3 | 446 x 3 sheets | per-category medians and Z scores |
| Table S4 | 3 | real-time burst parameters, printed in the SOM text |
| Table S5 | 740 | Butland 2008 genetic interactions republished beside `Mean_Protein` |

### Follow-ups

- `torchcell.verification.protein_fluorescence.l2_uncertainty_over_cells` requires a positive `n_samples` wherever a spread is stated, while the schema allows `sample_sd` with a gapped `n_samples`. The register stage has to make that rule read the gap, or this store fails L2 on a value the source did not release.
- Dev store size estimate: a 100-row slice store is 477,658 bytes (`du -sb` of `processed/`), 4,777 bytes per record, so 1,018 records are about 4.9 MB.

## 2026.12.17 - Dev store build and L0-L4 verification

Built under slurm job 9857 (`--retire-existing --verify`): 1,018 records stored, 1,018 released rows, no difference. Family runner `run_protein_fluorescence`, report `preprocess/verification_report.json`: PASS.

| Level | Rule | Result | Class |
|---|---|---|---|
| L0 | structural | 1018 records validated | gate |
| L1 | count | observed 1018, expected 1018 | gate |
| L1 | reading_uniqueness | 1018 distinct keys, 0 repeats | gate |
| L1 | provenance_gaps | 1018 documented gaps over 1018 records | gate |
| L2 | value_fidelity, released_values | all 1018 equal a released triplet; every released triplet stored | gate |
| L2 | uncertainty_over_cells, uncertainty_sanity | 1018 with typed spread, none zero dispersion | gate |
| L3 | units_declared, reference_is_the_untagged_control | 1018 of 1018 | gate |
| L3 | compound_identity, media_compound_identity, media_membership | ok (1 medium) | gate |
| L3 | provenance_audit | all quotes backed in paper.md and si1.md | gate |
| L4 | gene_containment_sgd | 0.000 of 1018 genes are W3110 locus genes | finding, not a gate |
| L4 | current_genome_genes | 1018 b-number names absent from the current genome | finding, not a gate |

The L4 findings reflect b-numbers stored as released; the genome never gates a record.

## 2026.12.17 - Independent review

- Recount from `si/si2/TableS6.xls` (sha256 `c170d9b1...b197`, one sheet, 35 columns): 1,018 data rows, 0 empty rows, 1,018 distinct b-numbers, 84 rows whose `Gene Name` repeats the b-number; `Mean_Protein`, `Mean err_Protein` and `SD_Protein` are numeric in all 1,018 rows, none zero.
- Dev store read back: 1,018 LMDB entries, 1,018 distinct b-numbers, one record each; yaaA (b0006), tufA (b3339) and glcF (b4467) carry the released mean, error and SD exactly. Released 1,018, stored 1,018, difference 0.
- All 17 `SOURCED_VALUES` quotes are verbatim, single-occurrence substrings of `paper.md` and `si/si1.md` at their pinned sha256.
- Fixed: the C-terminal fusion value (`Q_FUSION`) was backed by a quote that did not state the terminus; it now quotes the whole sentence, "We converted the C-terminal tags ... using λ-RED recombination (21)". The quote is not carried by any stored record, so the store is unchanged and was not rebuilt.
- One more report-class L1 row the table above omits: `canonical_gene_names`, "1018 systematic names are not the genome's current name; 686 common names resolve to another gene", a finding from b-numbers checked against the W3110 RefSeq locus tags, not a gate. Verifier overall: passed.
