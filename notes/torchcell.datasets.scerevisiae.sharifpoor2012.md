---
id: pqfyhc3eqbnlalsfaxcp2ic
title: Sharifpoor2012
desc: ''
updated: 1796685313681
created: 1796685313681
---

## 2026.12.07 - Dev store build and L0-L4 verification

Built under slurm (jobs 8717, 8718, 8719) with `--retire-existing --verify`; verified by `run_gene_interaction` of `torchcell.verification.runners` (filtered to these three stores; scratch driver `verify_run.py`). Reports: `$DATA_ROOT/data/torchcell/<store>/preprocess/verification_report.json`.

| Store | Released rows | Stored records | L0 | L1 | L2 | L3 | L4 (genome-reference, findings only) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sdl_sharifpoor2012 | 934 | 934 | pass | pass (count 934, 934 unique pairs) | pass | pass | gene containment 0.995 of 653 genes; 3 names absent from current genome (YDR210W-D, YER109C*, YMR306W*), reported |
| sdl_spot_assay_sharifpoor2012 | 626 | 626 | pass | pass (count 626, 2 repeated release rows) | pass | pass | containment 0.998 of 448 genes; YML010W-A absent from current genome, reported |
| dmi_sharifpoor2012 | 7427 | 7427 | pass | pass (count 7427, 47 repeated release rows) | pass | pass | 2 genome findings, reported |

Genome-reference rules are findings and never gate a store.

## 2026.12.07 - Independent review: Table S9 stored, counts restated

Recounted from the pinned workbook (`si/si3.xlsx`, sha256 `c80d9f8a...c58ea327`), every sheet read independently of the loader:

| Store | Sheet | Released | Stored | Difference and reason |
| --- | --- | --- | --- | --- |
| sdl_sharifpoor2012 | Table S3 | 934 rows | 934 | none |
| sdl_spot_assay_sharifpoor2012 | Table S4 | 691 rows | 626 | 65 PHO85 rows print `Sopko et al, 2006` in the value and bin cells: no measurement in this release, held out and listed in `release_accounting.json` |
| dmi_sharifpoor2012 | Table S7 | 7,427 rows | 7,427 | none; 47 pairs printed twice (23 byte-identical) are stored row for row |
| synth_rescue_sharifpoor2012 | Table S9 | 40 calls (10 genes x 2 kinases x 2 drugs) | 40 | none; the 11 motif rows beside the grid are derived from Tables S3/S7 and ledgered |
| (none) | Table S6 | 89 rows | 0 | confirmed conditional SDL hit lists with no score, no p-value and no tested non-hits; held out with the rule in the S3 store's ledger |

The earlier L0-L4 table above gives 626 as the spot-assay store's released count; the sheet releases 691 rows, of which 626 carry a value.

Table S9 had been described as holding no per-strain measurement and was neither stored nor counted. It is 40 yes/no calls of whether a gene deletion suppresses the caffeine or calcofluor white sensitivity of `bck1Δ` or `slt2Δ`, stored as `SyntheticRescueExperiment` records (`SynthRescueSharifpoor2012Dataset`, `torchcell/datasets/scerevisiae/sharifpoor2012_suppression.py`): released-name deletions (`ReleasedIdentifierPerturbation`, `released_kind=deletion`, NAT^R kinase and KAN^R deletion-collection gene per the Methods), the Methods' YEPD with 10 mM caffeine or calcofluor white, 4 days, temperature a typed gap. The Methods print the CFW dose as "64μg" with no volume, and the PDF page (printed page 24) prints the same, so the dose is `DoseBasis.fixed` with no value. The sheet's own summary agrees with the stored calls (Smy1 and Snf7 suppress in all four cells, Sbe22 in one).

Build: slurm job 8739, `--retire-existing --verify`, `VERIFY OUTCOME: passed`.

| Store | L0 | L1 | L2 | L3 | L4 |
| --- | --- | --- | --- | --- | --- |
| synth_rescue_sharifpoor2012 | pass (40 of 40) | pass (count 40) | pass (released cells) | pass (reference negative; 4 quotes audited) | no genome-reference rule in this verifier |

No value overlap with the served Costanzo 2016 store: of the 7,427 Table S7 rows, 6,533 name a (query ORF, array ORF) pair Costanzo 2016 also holds, and 0 carry the same score and p-value (Table S7 carries the Costanzo 2010 scoring), so the store is not a second copy of served records.
