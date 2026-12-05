---
id: 4ic9aynz4vocq0un2qvesag
title: Mira2010
desc: ''
updated: 1796453732120
created: 1796453732120
---

## 2026.12.05 - Dev store build and L0-L4 verification

Store: `/scratch/projects/torchcell-scratch/data/torchcell/env_chemgen_mira2010` (slurm job 8449, `--retire-existing --verify`). Released rows in Table S1: 636; stored records: 636 (629 graded, 7 ungraded; 625 distinct strains, 11 duplicate-token rows stored as released). Nothing held out. Report: `preprocess/verification_report.json` (family runner `env_chemgen_mira2010`, job 8450). Estimated size 0.008 GB.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 636 records validated |
| L1 | count | observed 636, expected 636 |
| L1 | pair_uniqueness | 11 duplicates declared by the loader, 625 unique triples |
| L1 | provenance_gaps | 1915 documented gaps over 636/636 records |
| L2 | value_fidelity | 629 values checked |
| L2 | se_nonnegative, interval_orientation, uncertainty_sanity | 0 values (ordinal, no uncertainty) |
| L3 | measurement_type_consistent | single type `ordinal` |
| L3 | reference_zero | reference response 0 for all 636 |
| L3 | environment_perturbed | all 636 carry an environmental edit |
| L3 | compound_identity, media_compound_identity, media_membership | pass |
| L1 (finding) | canonical_gene_names | 545 systematic names not current, 544 common names resolve elsewhere; reported, not gated |
| L4 (finding) | gene_containment_sgd | 0.128 of 625 genes are S288C reference genes; reported, not gated |
| L4 (finding) | current_genome_genes | 545 names absent from current genome over 555 records; reported, not gated |

## 2026.12.05 - Independent review

- Recount from the pinned `si/si1.xls` (sha256 `8588198e...b0a88b1`) with a reader written apart from the loader: 692 rows below the header = 32 blank + 24 functional-class headings + 636 gene rows (311 `+`, 318 `++`, 7 empty grade cells); 625 distinct tokens. The dev LMDB holds 636 records (311 rank 1.0, 318 rank 2.0, 7 ungraded), so released 636 = stored 636, no difference.
- All 12 `SourcedValue` quotes are verbatim substrings of `paper.md` (sha256 `a59bb1a2...db973d`) or the Table S1 footnote cell.
- The G3 inventory script folded the 7 ungraded gene rows into "headings or notes" and printed 629 gene rows; it now classifies rows the way the sheet does and prints 636.
- Follow-up for the owner, not a record: the bold `Gene` cells (25 rows, 19 `++`, 6 `+`) are a second observation, "slightly reduced" growth on the acid-free control plate, with no value. No existing phenotype class holds a valueless qualitative growth call without inventing a number, so the flag stays in `release_ledger.json` (`control_growth_slightly_reduced`).
