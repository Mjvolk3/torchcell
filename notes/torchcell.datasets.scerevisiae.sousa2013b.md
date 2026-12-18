---
id: s9gv71qv978ddx1qlyfwpqe
title: Sousa2013b
desc: ''
updated: 1796610017468
created: 1796610017468
---

## 2026.12.06 - Dev store build and verification (EnvChemgenSousa2013bDataset)

Build: slurm job 8635, 2,589 records stored (2,583 screening calls, 6 individual-test calls; 32 individual-test calls held out by the loader's stated rule; 12 ORF names listed twice). Gene set 2,571; 3 references. Store: `/scratch/projects/torchcell-scratch/data/torchcell/env_chemgen_sousa2013b`. Report: `preprocess/verification_report.json` (family runner `environment_response`, PASS).

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 2,589 records validated |
| L1 | count | observed 2,589, expected 2,589 |
| L1 | pair_uniqueness | 2 duplicate (study, strain, condition) triples, both declared by the loader |
| L1 | provenance_gaps | 7,749 documented gaps over 2,583 records; 0 deferred |
| L2 | value_fidelity, se_nonnegative, interval_orientation, uncertainty_sanity | 0 values checked (categorical calls); 6 records n_samples >= 2 with no uncertainty |
| L3 | measurement_type, reference_zero, environment_perturbed, compound_identity, media_compound_identity, media_membership | all ok (categorical; baseline 'no_change'; 1 shared medium) |
| L4 | gene_containment_sgd | 0.963 of 2,571 genes in S288C (finding) |
| L4 | canonical_gene_names | finding: 4 genes with conflicting spellings (8 records); 94 names not current |
| L4 | current_genome_genes | finding: 94 names absent from current genome over 95 records |

Genome-reference rows are findings, reported and never gated. Stored names are the released names.

## 2026.12.06 - Independent review

Recount from `si/si3.xlsx` (sha256 `3ae3ddc2...6f16`, sheet `Folha2`, read with openpyxl outside the loader): 2,583 strain rows under the header (2,170 `+`, 413 `-`; the only other rows with a filled second column are the two legend rows above the header), 38 `Individual Test` calls (32 `+`, 6 `-`), 2,621 released calls, no cell content outside columns A to D. Dev store LMDB: 2,589 entries (2,170 screening `+` at 350 min, 413 screening `-` at 100 min, 6 individual-test `-` at 100 min). Difference 32 = the `+` individual-test calls, held out and listed in `dropped_records.json`.

- The hold-out is needed because `SmallMoleculePerturbation.concentration` is required and has no typed gap: Figure 2 (100 mM, 100 min, 31 strains: SAG1, which the sheet does not list, the six `-` strains and 24 `+`) and Figure S2C (120 mM, 120 min, 8 strains) name their `+` strains only in the figure images. Figure S2C is `word/media/image1.png` inside `si/si2.docx`; Word holds no chart text for it. Admitting the 32 calls is an owner decision: read the strain labels from the two images, or get OCR for them.
- Row-shift check: the genes the paper names (ATP10, CYC7, AAC1, NDI1, YSP2 and MCA1 resistant; ATP2 and POR1 sensitive; HTA1, ISC1, KEX1, STM1, TOR1, MDV1 and the seven Set3 complex genes resistant) carry those calls in the sheet, each beside its own ORF.
- Every `SourcedValue` quote in the loader (ten) is a substring of its pinned file: nine of `paper.md` (sha256 `ddc6ab88...99aa`) and one of the `w:t` text of `si/si2.docx`.
- No annotation or synonym table is consulted, and nothing is deduplicated: the twelve repeated ORF names give 24 records.

## 2026.12.17 - Reprinted rows stored once (2,589 to 2,587 records)

The full KG build 10299 was refused by the `mapped_store_collisions` preflight: the store held two pairs of byte-identical records. Read cell by cell in the pinned `si/si3.xlsx` (`Folha2`, 42 columns; `Folha3` is empty), sheet rows 422 and 1444 (GIS4, YML006C, `+`) and 1420 and 1711 (AIM29, YKR074W, `+`) are equal in every column. Each pair differs only in the functional-category heading above it and in the alignment of cell A1420. The paper says the hits "were manually clustered into functional categories, without repetitions" (`_CLUSTERING` in the loader), so each pair is one screen call printed twice (PR #1658 recorded this evidence).

Owner ruling, 2026-12-17: "yes we shouldn't be too literal and store duplicates." The loader now applies a rule read off the data (`printed_twice`): a strain row whose `Gene`, `ORF name`, `Screening result` and `Individual Test` cells equal an earlier row's builds no record. It is listed in the ledger's `printed_twice` with its sheet row, ORF, gene, call, heading and the row it repeats. On the pinned release the rule catches exactly rows 1444 (repeats 422) and 1711 (repeats 1420). The other ten repeated ORF names differ in a released cell (gene spelling or call) and stay two records each.

| Count | Before | After |
|---|---|---|
| Strain rows / released calls | 2,583 / 2,621 | 2,583 / 2,621 |
| Screening records | 2,583 | 2,581 |
| Individual-test records | 6 | 6 |
| Stored records | 2,589 | 2,587 |
| Held out (`+` individual tests) | 32 | 32 |
| Reprinted rows not stored twice | 0 | 2 |
| Content-id collisions (`walk_store`) | 2 groups, 2 lost | 0 |

Throwaway build at `/scratch/tmp/dedupe-sousa2013b/data/torchcell/env_chemgen_sousa2013b`: 2,587 records, 2,587 distinct experiment dumps, verifier PASS (L1 count 2,587 of 2,587, `pair_uniqueness` 2,587 unique). The dev store under `$DATA_ROOT/data/torchcell/env_chemgen_sousa2013b` still holds the 2,589-record build and must be rebuilt.
