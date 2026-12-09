---
id: asniumb0vbfl6ogabr287ey
title: Handfield2013
desc: ''
updated: 1796742535756
created: 1796742535756
---

## 2026.12.08 - Dev store build and L0-L4 verification

Slurm job 8868 (`ObjectFeaturesHandfield2013Dataset`, `--retire-existing --verify`) completed in 1155 s. Released 1,818,979 per-object rows in 4,015 wells; stored 1,815,851 records (4,006 wells); held out 3,128 rows of the 9 wells whose `ORF` and `Name` cells are `-------` (the release does not state the tagged protein; `preprocess/dropped_records.json`). Gene set 4005, 1 reference. Processed store 14 GB (estimate 15 GB). Log: `/scratch/projects/torchcell/database/slurm/output/8868_build_dataset_lmdb.out`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 1,815,851 records validated |
| L1 | count | observed 1,815,851, expected 1,815,851 |
| L1 | object_identity_unique | every record has a distinct replicate_id |
| L1 | assay_coverage | 36 to 100 of the 100 features per record, none outside the assay |
| L1 | provenance_gaps | 7,263,404 documented gaps; 0 deferred fields |
| L2 | object_values_are_numbers | no NaN in 174,907,009 values (19,179 released infinity) |
| L2 | object_counts_match_release | all 4,006 released groups match the per-class counts |
| L2 | uncertainty_sanity | 0 labeled uncertainties; no violations |
| L3 | object_class_declared | classes a, b, d, l, m |
| L3 | reference_unmeasured | typed gap on all records |
| L3 | media_membership | 1,815,851 on a medium the source does not name (typed gap) |
| L4 | gene_containment_sgd (finding) | 0.997 of 4005 genes in SGD R64-4-1 |
| L4 | current_genome_genes (finding) | 12 systematic names absent from the current genome over 5,454 records; reported, not gated |
| L1 | canonical_gene_names (finding) | 12 names not current, 16 common names resolve to another gene; reported, not gated |

Outcome: verification PASSED (genome-reference rules are findings only).

## 2026.12.08 - Independent review: count reconciliation

An independent pass over the pinned files (`HOwtdata.tar.gz` sha256 `188ae630...`, `Table_Summary.txt` sha256 `19a73af2...`), reading every tar member without the loader's code, counted (`experiments/database/scripts/handfield2013_release_recount.py --store <dev LMDB>`, writing `experiments/database/results/handfield2013_release_recount.json`):

| Quantity | Count |
|---|---|
| Summary rows (wells) | 4,015 |
| Archive data files (one per well; 3 AppleDouble forks and 1 directory entry besides) | 4,015 |
| Released object rows (103 columns each, no blank lines, no empty cells) | 1,818,979 |
| Rows in the 9 wells named `-------` (plate 11, row 14: 11_014002, 004, 008, 010, 012, 014, 016, 018, 024) | 3,128 |
| Expected stored | 1,815,851 |
| Store LMDB entries | 1,815,851 |
| Distinct `replicate_id` in the store | 1,815,851 |
| Feature cells stored + undetermined (`nan`) | 174,907,009 + 6,678,091 = 100 x 1,815,851 |

The only difference between released and stored rows is the 3,128 held-out rows. Neither the summary, the read_me nor any of the six SI workbooks names the 9 wells (searched for `11_0140`), so the tagged protein is not stated anywhere in the release. YBR163W occupies two wells and both are stored.
