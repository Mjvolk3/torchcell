---
id: szx0rdnzv3ijkddjrnbk793
title: Sun2013
desc: ''
updated: 1796438517201
created: 1796438517201
---

## 2026.12.04 - Dev build and L0-L4 verification

Build: slurm job 8401 (`--retire-existing --verify`), `MrnaTurnoverSun2013Dataset`, 18 s. Store: `/scratch/projects/torchcell-scratch/data/torchcell/mrna_turnover_sun2013` (101 MB). Released comparisons 53, stored records 50, held out 3 (release rows 45 xrn1pm, 47 XRN1-AA, 48 xrn1). Reason: the reference of each is not the host background, and `ExperimentReference` carries a reference genome and no reference genotype. Ledger: `preprocess/held_out.json`. Owner decision needed.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 50 records validated |
| L1 | count | observed 50, expected 50 |
| L1 | one_record_per_contrast | 50 pairs, 0 repeated |
| L1 | provenance_gaps | 301 documented gaps over 100/100 records |
| L1 | released_design_accounted | 53 released, 50 stored, 3 held out |
| L2 | reference_side_carries_no_contrast | 50 references, 0 contrast fields set |
| L2 | stored_cells_are_the_released_cells | 8,930,578 cells re-read, 0 differ |
| L2 | rated_orfs_have_levels | 427,985 rates, 0 without a level |
| L3 | measurement_type_consistent | single measurement type |
| L3 | reference_shares_measurement_basis | 50 pairs, 0 differ |
| L3 | provenance_audit | every value backed by a verbatim quote in si1.md |
| L4 | table_s2_folds_match_per_orf_median_folds | mean abs diff 0.0176 / 0.0085 / 0.0127 (tolerance 0.05) |

Genome-reference findings: 0 (reported, never gated). Verdict: PASSED.

## 2026.12.04 - Review: the held-out reasons, restated

An independent review recounted the release from the raw mirror: Table S2 has 53 data rows, and each of Tables S3 to S5 has 4,305 ORF rows and 638 columns (`orf`, `gene` and 53 blocks of 12). 50 comparisons are stored and 3 held out, matching the build. The 253 unreadable interval cells (239 in S3, 14 in S4, 0 in S5) are spreadsheet date serials in the `(confidence)` columns; their verbatim strings are kept in `preprocess/cell_census.json`.

The earlier reason, "`ExperimentReference` carries a reference genome and no reference genotype", was not accurate: `genome_reference` accepts a `StrainReferenceGenome`, whose typed background carries alleles. The reasons, per row:

| Row | Comparison | What blocks storage | Owner question |
|---|---|---|---|
| 45 | xrn1pm vs Isogenic WT | Both strains carry a pFA6a XRN1-3HA-His3MX construct at the XRN1 locus (Table S1 rows 51, 52). `BackgroundAllele.edit` has no tag-insertion kind, and no served leaf states an engineered amino-acid substitution (D206A, D208A) with its residues | Which leaf types the reference construct and the substitution, or an additive leaf |
| 47 | XRN1-AA vs XRN1-AA w/o Treatment | Host is the W303 derivative Y40343; W303 is not a `ReferenceStrain` with a deposited assembly set. Table S2's reference label also disagrees with the column header | Deposit W303 in the genomes tier, or keep it held out |
| 48 | xrn1 vs xrn1pm | The sample (BY4741 xrn1::kanMX4) is not derived from the reference strain (xrn1pm), and `genome_reference` is the sample's background | Add a reference-genotype field (schema change), or keep it held out. Its sample columns are byte-identical to stored row 46's sample, and its reference columns to row 45's sample; only its 8 contrast columns per table and its Table S2 row are its own |

The row 48 duplication is pinned by `test_the_release_is_the_pinned_supplement`.

Rebuilt after the review under slurm job 8402 (`--retire-existing --verify`, 37 s): L1 count observed 50, expected 50; released_design_accounted 53 released, 50 stored, 3 held out; L4 mean abs diff 0.0176 / 0.0085 / 0.0127; 0 genome-reference findings; verdict PASSED. Records are unchanged; only the `held_out.json` reasons changed.

## 2026.12.07 - Owner ruling: mRNA label, and the contrast moves to its own leaf

Owner ruling of 2026-12-07 on schema audit finding Q2: `MRNATurnoverPhenotype` stays a separate leaf from the served `ProteinTurnoverPhenotype`, with two fixes, both applied on this branch.

1. The label says mRNA. `label_name` is `mrna_degradation_rate` (it was `degradation_rate`, the served protein leaf's label). `label_name` must name a field, so the field and its two bounds are `mrna_degradation_rate`, `mrna_degradation_rate_lower` and `mrna_degradation_rate_upper`.
2. Contrast statistics left the leaf. The three `*_contrast` blocks and `global_fold_summary` are now on a sibling contrast leaf, `MRNATurnoverContrastPhenotype`, with its own experiment pair (`mrna_turnover_contrast`). `FitnessContrastPhenotype` was read first and does not fit: it is one scalar t, p and q of one gene's fitness per record, and this contrast is per-ORF maps of three mRNA quantities with folds, a log-odds and a call it has no field for, and no q-value. The adjusted p-value is `p_value_adjusted` with `p_value_adjustment_method` on the leaf, the naming of `ProteinFoldChangePhenotype` and `EnvironmentResponsePhenotype`.

The loader now writes two stores from the same four pinned files:

| Class | Leaf | Records | Released cells stored |
|---|---|---|---|
| `MrnaTurnoverSun2013Dataset` | `MRNATurnoverPhenotype` (both arms: medians and interval bounds) | 50 of 53 comparisons | 3,856,447 |
| `MrnaTurnoverContrastSun2013Dataset` | `MRNATurnoverContrastPhenotype` (eight contrast columns per table, Table S2 row) | 50 of 53 comparisons | 5,074,131 |

The two cell counts sum to 8,930,578, the count the 2026.12.04 build re-read from one store, so every released cell of a stored comparison is in exactly one store (pinned by `test_the_release_satisfies_its_own_verification_rules`, which counts with `_n_cells` on the pinned bytes). The three held-out comparisons (release rows 45, 47, 48) are held out of both stores with the same reasons as above; nothing about them changed.

Typed gaps on the contrast leaf: `test_name` and `p_value_adjustment_method` (`not_reported_by_primary`). Tables S3 to S5 print `t`, `P.Value`, `adj.P.Val` and `B` columns, and neither `paper.md` nor `si/si1.md` names the test or the correction; the table legends are on the publisher page a script cannot fetch. The reference of a contrast record carries three typed gaps, one per block, because a reference arm tests nothing (the `FitnessContrastPhenotype` precedent). `contrast_label` is the tables' own header text, `<sample column> vs <reference column>`, identical across the three tables.

Verification: `verify_build` reads the store's leaf from its records' `experiment_type`. The per-arm store keeps `rated_orfs_have_levels` (L2); the cross-table rule `table_s2_folds_match_per_orf_median_folds` (L4) moved to the contrast store, which holds both the per-ORF folds and the Table S2 row.

The L0-L4 table of 2026.12.04 describes the single pre-ruling store and is superseded: both stores need a build under slurm (`--retire-existing --verify`) before a new table is appended here. Size estimate before any build, from a 400-ORF slice of the real release scaled by 4,305/400 (`du -sb` of each `processed/`): 0.036 GB for the per-arm store and 0.075 GB for the contrast store.

## 2026.12.07 - Dev builds after the owner ruling and L0-L4 verification

Builds under slurm, `--retire-existing --verify`: job 8724 (`MrnaTurnoverSun2013Dataset`, 32.2 MB `processed/`) and job 8725 (`MrnaTurnoverContrastSun2013Dataset`, 72.1 MB `processed/`), both COMPLETED 0:0. Stores: `/scratch/projects/torchcell-scratch/data/torchcell/mrna_turnover_sun2013` and `/scratch/projects/torchcell-scratch/data/torchcell/mrna_turnover_contrast_sun2013`. Each store: 53 released comparisons, 50 stored records, 3 held out (release rows 45, 47, 48; ledger `preprocess/held_out.json`). This table supersedes that of 2026.12.04.

| Level | Rule | Per-arm store | Contrast store |
|---|---|---|---|
| L0 | structural | 50 records validated | 50 records validated |
| L1 | count | observed 50, expected 50 | observed 50, expected 50 |
| L1 | one_record_per_contrast | 50 pairs, 0 repeated | 50 pairs, 0 repeated |
| L1 | provenance_gaps | 301 gaps over 100/100 records | 250 gaps over 100/100 records |
| L1 | released_design_accounted | 53 released, 50 stored, 3 held out | 53 released, 50 stored, 3 held out |
| L2 | reference_side_carries_no_contrast | 50 references, 0 contrast fields set | 50 references, 0 contrast fields set |
| L2 | stored_cells_are_the_released_cells | 3,856,447 cells re-read, 0 differ | 5,074,131 cells re-read, 0 differ |
| L2 | rated_orfs_have_levels | 427,985 rates, 0 without a level | not applicable |
| L3 | provenance_audit | 58 checks, all backed by a verbatim quote (paper.md, si1.md) | 58 checks, all backed by a verbatim quote |
| L4 | table_s2_folds_match_per_orf_median_folds | not applicable | 46 deletion records; mean abs diff 0.0176 (total), 0.0085 (labeled) |

Genome-reference findings: 0 non-gate findings in either report (reported, never gated). Verdict: PASSED for both.

## 2026.12.07 - Independent review: recount, quotes and the drug-dose units

Recount from the raw mirror with a script that does not import the loader: Table S2 has 53 data rows; Tables S3 to S5 each have 4,305 ORF rows and 638 columns (53 blocks of 12). Over the 50 stored comparisons, the per-arm cells (medians plus readable interval bounds, both arms) are 3,856,447 and the contrast cells (seven numeric columns plus the call, plus 13 Table S2 numbers per row) are 5,074,131. Both equal the build. Of the 253 date-serial interval cells, 224 fall in stored comparisons (212 in S3, 12 in S4) and 29 in held-out ones. The serials decode as 2013 dates (41591 is 2013-11-13 beside a median of 11.991), so the source string was probably an integer `a - b` interval that a spreadsheet read as a month and day; the rounding of the original is not recoverable, so they stay out of the bound maps and verbatim in `cell_census.json`.

Fix: each held-out comparison now carries the verbatim quotes its reason rests on (`held_out_source` in `held_out.json`): Table S1 rows 51 and 52 for row 45, rows 49 and 50 for row 47, and for row 48 the Experimental Procedures sentence "The xrn1pm strain is generated by transforming the construct containing point mutation into the xrn1D strain" with Table S1 row 51. Row 48's reason is restated accordingly: the reference derives from the sample. Rebuilt under slurm jobs 8731 (per-arm, 31 MB) and 8732 (contrast, 69 MB), `--retire-existing --verify`, both COMPLETED 0:0: 53 released, 50 stored, 3 held out each; 3,856,447 and 5,074,131 cells re-read, 0 differ; 71 rules, 0 failed. Records unchanged.

Open (needs re-OCR): the PDF prints "0.1 μg/ml" cycloheximide and "25 μg/ml" 1,10-phenanthroline (page 5, Results; page 9, Experimental Procedures), and the stored doses match it. The canonical `paper.md` garbles the unit's "ml" in all three quotes (`g / m } } |`, `g / \ m \mu`, `g / \mathrm { m } \mu`), and the `ocr/mineru-4.2.3-standard` variant reads them as "mg/ml", which is wrong. The quotes therefore do not state the unit the store carries; a re-OCR variant that prints the unit is needed before the dose quotes are final.

## 2026.12.07 - Dose units read from the 300 dpi OCR variant

The pipeline re-OCRed `paper.pdf` into `ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md` (slurm job 8735, sha256 `abfe6a6a0014d72d7db8261285ad32afe7c4d8ee2ca85ab91afc2d9e29014357`). It prints the units the page images print: "at a low concentration of 0.1  $\mu$ g/ml," (cycloheximide), "a final concentration of 25 μg/ml as described" (1,10-phenanthroline) and "grown at 30°C in 50 ml aliquots of YPD medium." The loader's `CYCLOHEXIMIDE_UG_PER_ML`, `PHENANTHROLINE_UG_PER_ML`, `MEDIUM` and `TEMPERATURE_C` quotes now point at that file and its sha256; the "OCR renders the unit" notes are gone. Every other quote stays on `paper.md` and `si/si1.md`. Stored values are unchanged (0.1 and 25 μg/ml, YPD liquid, 30 C).

Rebuilt under slurm jobs 8748 (per-arm) and 8749 (contrast), `--retire-existing --verify`, both COMPLETED 0:0: 50 records each of 53 released (rows 45, 47, 48 held out); 3,856,447 and 5,074,131 cells re-read, 0 differ; 71 rules, 0 failed, the four quotes on the 300 dpi variant among the passing L3 audits.
