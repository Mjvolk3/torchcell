---
id: r68zchz9m9t0x85msocy64n
title: Deutschbauer2005
desc: ''
updated: 1796689348250
created: 1796689348250
---

## 2026.12.07 - Dev store build and L0-L4 verification

Builds: slurm jobs 8771 (FitnessDeutschbauer2005Dataset) and 8772 (TagFitnessDeutschbauer2005Dataset), `--retire-existing --verify`. Reports written by the environment-response family runner (`verify_environment_response_entry`).

| Level | Rule | OrfGeneData store (fitness_deutschbauer2005) | TagData store (tag_fitness_deutschbauer2005) |
|---|---|---|---|
| L0 | structural | 41665 records validated | 105832 records validated |
| L1 | count | observed 41665, expected 41665 | observed 105832, expected 105832 |
| L1 | pair_uniqueness | 41665 unique | 105832 unique |
| L1 | provenance_gaps | typed gaps on 41665/41665 records | typed gaps on 105832/105832 records |
| L2 | value_fidelity | 41665 checked | 105832 checked |
| L2 | uncertainty_sanity | no labeled uncertainty; n_samples >= 2 reported without one | same |
| L3 | measurement_type, reference_zero | relative_growth_rate, reference == 1 | same |
| L3 | media_membership | 2 distinct media | 2 distinct media |
| L4 | gene_containment_sgd (finding) | 0.989 of 5878 genes in S288C | 0.989 of 5878 genes in S288C |
| L4 | current_genome_genes (finding, not gated) | 67 names absent, 497 records | 67 names absent, 1189 records |
| L1 | canonical_gene_names (finding, not gated) | 67 not current, 64 resolve to another gene | same |

Released rows: OrfGeneData.txt 5922 rows with 5711 ND cells; TagData.txt 23578 rows with 35636 ND cells. ND cells hold no measurement and store no record.

Reports: `$DATA_ROOT/data/torchcell/fitness_deutschbauer2005/preprocess/verification_report.json` and `$DATA_ROOT/data/torchcell/tag_fitness_deutschbauer2005/preprocess/verification_report.json`.

## 2026.12.07 - Review: released versus stored accounting

Independent recount of the raw mirror files (sha256 as pinned in the loader), compared with the LMDB entry counts of both dev stores.

| Store | Released rows | Fitness cells (rows x columns) | ND cells (no record) | Numeric cells | LMDB entries |
|---|---|---|---|---|---|
| `fitness_deutschbauer2005` (OrfGeneData.txt) | 5922 | 47376 | 5711 | 41665 | 41665 |
| `tag_fitness_deutschbauer2005` (TagData.txt) | 23578 | 141468 | 35636 | 105832 | 105832 |

Every numeric fitness cell is one record. In TagData.txt each probability cell is numeric exactly where its fitness cell is numeric (no probability is released beside an ND fitness), so no probability is lost. No ORF repeats in OrfGeneData.txt and no `TAG_coordinate` repeats in TagData.txt; the two tables name the same 5922 ORFs.

Released cells not stored, each with its rule:

- Slow-growth call tokens on a row whose fitness cell is `ND` (the call has no released value to ride on, and the ReadMe states the criteria "are not based solely on the calculated fitness values", so the token on an undetermined row is not a determination): `slow_ypd_het` 145 `no`; `slow_ypd_hom` 85 `no` and 1102 `Essential`; `slow_mm_het` 250 `no`; `slow_mm_hom` 146 `NO` and 1102 `Essential`. Total 626 call tokens plus 2204 `Essential` tokens (no homozygous strain exists for an essential gene). Counted per column in `preprocess/cell_accounting.json` (`calls_without_value`).
- Annotation columns of OrfGeneData.txt (`go_process`, `go_function`, `go_component`, `essential`; 5922 rows each) and the `essential` column of TagData.txt: gene annotations, not measurements. The OrfGeneData `essential` column holds 1102 `YES`, 4757 `NO`, 62 blanks and one spreadsheet-mangled `YES23NOYES899`.

OCR note: `paper.md` lost the `<` glyph in "values <1 indicate a fitness defect" and in the minimal-medium threshold "< 0.95". Neither is a stored value: the direction below 1 follows from the sourced definition (1 + the regression slope of a pool-normalized intensity), and the slow-growth calls are stored as released, never re-derived from the threshold.
