---
id: lc2d5y2ffhpi9zopvot8d3a
title: Weinberg2016
desc: ''
updated: 1796607398062
created: 1796607398062
---

## 2026.12.06 - Dev store build and verification (jobs 8622, 8623, 8629)

Stores under `/scratch/projects/torchcell-scratch/data/torchcell/`. Released rows equal stored values; no row is dropped (43 released zero RPF values are stored as zeros).

| Store | Records | Values stored | Released |
| --- | --- | --- | --- |
| ribosome_footprint_weinberg2016 | 1 | 5,295 RPF RPKM | 5,295 rows, 0 differences |
| rnaseq_rpkm_weinberg2016 | 4 | 21,172 RPKM (4 x 5,293) | 5,293 rows per table, 0 differences |

| Level | ribosome_footprint | rnaseq_rpkm |
| --- | --- | --- |
| L0 structural | pass, 1 record | pass, 4 records |
| L1 count | observed 1 = expected 1 | observed 4 = expected 4 |
| L1 replicate_groups | pass, 1 distinct profile | pass, 4 distinct profiles |
| L2 rpkm_value_fidelity | pass, 5,295 values | pass, 21,172 values |
| L3 measurement_type_consistent | pass, `ribosome_profiling_rpf_rpkm` | pass, `rnaseq_rpkm` |
| L3 reference_finite | pass | pass |
| L4 gene_containment_sgd (finding, never gates) | 1.000 of 5,295 | 0.962 of 5,293 (suffixed ORFs printed without the hyphen, stored as released) |

Reports: `<store>/preprocess/verification_report.json`. The CLI reports `no_per_dataset_verifier`, so the family runner (`verify_rnaseq_store`) was run for these two stores only, under slurm.

## 2026.12.06 - Independent review (jobs 8632, 8633)

- Recount from the raw mirror (gzip and tar read directly, not through the loader): RPF 5,295 rows, Ribo-Zero 5,293, Unselected 5,293, Dynabeads 5,293, RiboMinus 5,293; 26,467 values, every line two fields, no repeated name, no NaN, no negative value. Zero counts 43, 29, 43, 24, 89. The three tar-member sha256s match the loader pins.
- Readback of the rebuilt LMDBs: the RPF record and the RPF reference equal the released table exactly; each of the four RNA-seq records equals its own released table exactly, in release order, and every reference is the Ribo-Zero library. Released 5 tables, stored 5 records; released 26,467 values, stored 26,467; 0 differences.
- Fix: `BuildAccounting.stored_values` counted the parsed tables, so it could not see a value lost between a table and its record. It now counts the vector each built record carries (`stored_vector`), with a test.
- Quotes checked verbatim in `paper.md` (sha256 `d82ab3a3...`): "Aliquots of the same sample were subjected to either no enrichment", the Ribo-Zero Discussion sentence, the Dynabeads poly(A) sentence, and the culture sentence, whose degree sign the OCR prints as the byte 0x04.
- SI Tables S1 to S5 (si1.md) are codon-level and summary analyses, not per-gene measurements, so the GEO tables are the whole per-record release.

## 2026.12.07 - Owner ruling on RNA-seq units and the ribosome-profiling parent

The owner ruled on schema audit findings Q1 and P6 (tables `rnaseq_rpkm`, `rnaseq_log` and `ribo` of the 2026-12-07 schema audit).

- An RNA-seq release with no TPM is stored in the unit it releases; conversion happens at model time. RNA-seq becomes a parent with unit siblings, following the two-channel microarray precedent (record `2026-10-12-two-channel-microarray-parent-and-ratio-leaf`). This branch adds the RPKM sibling only, `RNASeqRPKMExpressionPhenotype`; the served `RNASeqExpressionPhenotype` is not re-parented or changed. The sibling declares all four of its fields itself, so a later re-parenting changes its base class and moves no field.
- Ribosome footprints and the matched mRNA library go in separate leaves. The footprint leaf sits under a new abstract parent, `RibosomeProfilingPhenotype`, with siblings by released quantity. `RibosomeFootprintPhenotype` is its RPKM leaf; the integer-count leaf of McManus 2014 (pull request #1389) builds on the parent.
- The parent declares no field, is never a union member and is not a graph class, so the stored records, the node labels and the adapter output are unchanged. The schema-change record `2026-12-06-ribosome-footprint-and-rnaseq-rpkm-leaves` was refreshed with the parent and the ruling.
- Pull requests #1389, #1303, #1300 and #1304 depend on these decisions.

Record counts are unchanged: 5 released tables, 26,467 values, 5 stored records (1 footprint, 4 RNA-seq), no difference.

## 2026.12.07 - Second independent review (after the parent class)

- Recount from the raw mirror with `zcat` and `tar`, not through the loader: RPF 5,295 rows, Ribo-Zero 5,293, and the three `GSE75897_RAW.tar` members (Unselected, Dynabeads, RiboMinus) 5,293 each; 26,467 values, every line two fields, every value printed as digits with two decimals, no repeated name. Zero counts 43, 29, 43, 24, 89. Tar-member sha256s equal the loader pins. The RPF table prints 203 hyphenated names; with the hyphen removed it holds the RNA-seq name set plus `YER109C` and `YOR031W`.
- Readback of the stores rebuilt 2026-12-07 14:59 (after `RibosomeProfilingPhenotype` was added): the RPF record and its reference equal the released table exactly; the four RNA-seq records equal the Ribo-Zero, Unselected, Dynabeads and RiboMinus tables in that order, with `rna_selection` matching, and the reference is the Ribo-Zero table. Released 5 tables, stored 5 records; released 26,467 values, stored 26,467; 0 differences. Environment 30 C liquid YPD, no perturbations.
- `verification_report.json` of both stores (14:59): every gate rule passes; `gene_containment_sgd` is `report` class.
- Quotes re-checked verbatim in `paper.md` and `si/si1.md` (both sha256s equal the loader pins): the BY4741 culture sentence, the RiboMinus selection sentence, the Ribo-Zero Discussion sentence, "Aliquots of the same sample ...", and Equation S6. The OCR loses the degree sign (0x04) and prints the microgram sign as "m"; neither is a value the loader stores, so no re-OCR is needed.
- Gates: 1,088 tests pass over the dataset, adapter, schema, ontology, runner and pin suites; strict mypy (CI's diff-scoped command, 26 files) and ruff clean; diff-cover against `origin/main` 100% of 375 changed lines; `check_schema_change_records.py`, `check_candidate_verdicts.py` and `browser_style --check` pass; `onboarding register --check` with both classes changes nothing; the regenerated ontology figure equals the committed SVGs.
- No loader change, so no rebuild.
