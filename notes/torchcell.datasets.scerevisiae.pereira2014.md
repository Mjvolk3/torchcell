---
id: uwu4eqnj7evnk1d2eeqp2sd
title: Pereira2014
desc: ''
updated: 1796688002857
created: 1796688002857
---

## 2026.12.07 - Loader for the Pereira 2014 hydrolysate screen

`EnvChemgenPereira2014Dataset` (`torchcell/datasets/scerevisiae/pereira2014.py`) stores the two supplementary tables of Pereira et al. 2014 (doi:10.1007/s10295-014-1519-z, key `pereiraGenomewideScreeningSaccharomyces2014`) as ordinal `EnvironmentResponseExperiment` records, the shape the Mota 2024 screen already uses. No schema symbol is added.

### Count accounting

| Table | File | sha256 (first 12) | Scored rows | `-` | `--` | Category headings | Stored records |
|---|---|---|---|---|---|---|---|
| S1, wheat straw hydrolysate (WSH) | `si/si1.xlsx` | `c2f9673aa36a` | 241 | 199 | 42 | 20 | 241 |
| S2, synthetic hydrolysate (SH) | `si/si2.xlsx` | `bbebf38759db` | 216 | 183 | 33 | 19 | 216 |
| Total | | | 457 | 382 | 75 | 39 | 457 |

Counted by `parse_table` on the pinned mirror files and asserted by `test_released_tables_hold_457_scored_rows_and_the_named_grades` (run with `--data`). Released scored rows 457, stored records 457, dropped 0.

- The abstract and Results say 242 WSH determinants; Table S1 carries 241 scored rows (240 distinct tokens). The file is what is stored.
- `PPT2` is listed twice in each table (under "Mitochondrial function" and under "Intracellular traficking and protein sorting") with the same grade `-`. Both rows are stored, so each table holds one pair of records with identical content. A later stage has to declare that pair as an expected content-id collision.
- 13 records sit on `KanMxDeletionPerturbation` (token in the S288C systematic form) and 444 on `ReleasedIdentifierPerturbation` (gene symbols and the sheets' lower-case-strand spellings such as `YDL009c`), verbatim.
- Not stored: the "Cellular function" description column and the category heading rows (annotation, not a measurement); `si/si3.pdf` (Figure S1, a Venn diagram with no per-record data). The strains with no inhibition are not released.

### Sourced values

Every non-column value is a `SourcedValue` quoting `paper.md` (sha256 `92492a662c56...`): background BY4741, MM4 recipe, 2 % agar, SH inhibitor doses (30 mM acetic acid, 4.5 mM furfural, 0.67 mM HMF), WSH liquor preparation, WSH pH 4.5 with NaOH, WSH supplements, the HPLC inhibitor values in WSH, 30 C, the 72 h scoring anchor, the `-` / `--` definitions, the `n.i` reference call and the replicate statement.

- `n_samples = 2`: "At least two independent replicates" is a lower bound with nothing to back-solve from, so the conservative lower end is stored.
- The HPLC sentence for WSH prints no unit; millimolar follows from "the exact same concentrations" used for SH, which the Methods give in mM.
- The paper states no pH for the SH plates, so the SH environment carries no pH perturbation.
- The paper prints BY4741 as MATα; the strain name is stored and the spelling stays in the quote.
- Source inconsistency left as released: the Discussion says only Sod2 confers SH resistance, while Table S2 lists `SOD1` and not `SOD2`.
- mg/L amounts are stored in the identical unit `ug/mL`, the existing `ConcentrationUnit` member.

### Store size

The trial build of the full release (457 records) under the scratch directory measured 5,663,194 bytes for `processed/` (`du -sb`), 12,392 bytes per record, 0.0057 GB.

## 2026.12.07 - Registration, adapter and the media library

- Verification entry `env_chemgen_pereira2014` in `ENVIRONMENT_RESPONSE_DATASETS` (`torchcell/verification/runners.py`): `expected_count` 457, `expected_duplicated_pairs` 2 (the `PPT2` row printed twice in each table).
- Adapter `EnvChemgenPereira2014Adapter` (`torchcell/adapters/pereira2014_adapter.py`, conf `torchcell/adapters/conf/env_chemgen_pereira2014_adapter.yaml`, test `tests/torchcell/adapters/test_pereira2014_adapter.py`), the Mota 2024 shape: 17 node and 15 edge methods. No BioCypher schema change.
- The two plate media moved from the loader into the shared library (`torchcell/datamodels/media.py`, keys `MM4_AGAR_PEREIRA2014` and `WSH_AGAR_PEREIRA2014`, each its own base), because the gating L3 rule `media_membership` fails a medium that is neither a `MEDIA_LIBRARY` object nor derived from one. Composition, quotes and sha256 are unchanged; only `base_medium` is new. Both keys are pinned in `tests/torchcell/datamodels/test_media_bacterial.py`.
- A trial store rebuilt under the scratch directory (457 records) passes `verify_environment_response_entry` on all 17 rules at L0-L4. Three report-class genome-reference findings are listed and do not gate: `canonical_gene_names`, `gene_containment_sgd` (11 of 289 released tokens are current S288C systematic names, since the tables release gene symbols) and `current_genome_genes`.

## 2026.12.07 - Dev store build and L0-L4 verification

Build: slurm job 8767, `EnvChemgenPereira2014Dataset`, 457 records stored (241 WSH + 216 SH; released rows 457, difference 0), gene set 289, 2 references. Store: `$DATA_ROOT/data/torchcell/env_chemgen_pereira2014`. Report: `preprocess/verification_report.json` (family runner `env_chemgen_pereira2014`, run after the build CLI reported no per-dataset verifier). Result: PASS.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | 457 records validated |
| L1 | count | gate | observed 457, expected 457 |
| L1 | pair_uniqueness | gate | 2 duplicate (study, strain, condition) triples, both declared by the loader; 455 unique |
| L1 | provenance_gaps | gate | 698 documented gaps over 457/457 records |
| L1 | canonical_gene_names | finding | 0 conflicting spellings; 278 systematic names not current, 277 common names resolve elsewhere |
| L2 | value_fidelity | gate | 457 values checked |
| L2 | se_nonnegative / interval_orientation | gate | 0 values (no uncertainty released) |
| L3 | measurement_type, reference_zero, environment_perturbed | gate | ordinal; reference 0 for 457; all 457 carry an environmental edit |
| L3 | compound_identity, media_compound_identity, media_membership | gate | 241 typed gaps (1 compound); 0 media gaps; 2 shared library media |
| L4 | gene_containment_sgd | finding | 0.038 of 289 genes are S288C reference genes (released as symbols, 444 of 457 records); reported, never gated |
| L4 | current_genome_genes | finding | 278 names absent from the current genome over 446 records |

## 2026.12.07 - Review: the paper's Table 1 was not stored

An independent review recounted both sheets (241 and 216 scored rows, 20 and 19 headings, matching the ledger) and confirmed every `SourcedValue` quote is a verbatim substring of `paper.md` (sha256 `92492a662c56...`); the HPLC sentence prints no unit on the PDF page either (J Ind Microbiol Biotechnol 41:1756), so the millimolar chain through "the exact same concentrations" stands.

It found one released table the loader did not read. The paper's own Table 1 (page 1758) prints a WSH and an SH call for 29 mutants, 58 cells: 41 `-`, 5 `--` and 12 `(n.i)`. Its footnote: "Two levels of inhibition were considered [(-) and (--)] based on increasing levels of growth deficiency of the deletion mutants, compared to the parental strain. No inhibition (n.i) phenotypes are also represented". The earlier statement that no `n.i` call is released was wrong: Table 1 is the only place a named mutant is called `n.i`.

The loader now quotes Table 1 verbatim from `paper.md` (`_TABLE_1_HTML`, one `SourcedValue`) and stores one record per cell after the two sheets, with `identifier_kind` taken from its own "Gene name" header. The OCR table was checked cell by cell against the printed page, and the test types the 29 rows from the page, independent of the parser.

| Table 1 against Tables S1 and S2 | Cells |
|---|---|
| repeat a supplementary row (same medium, token, grade), stored as a second record | 45 |
| `n.i` for a mutant the supplementary table does not list | 9 (DBP7 on WSH; PAN6, THI2, FZO1, MRPL3, SOD2, LOC1, REI1, RML2 on SH) |
| `n.i` for a mutant the supplementary table lists as `-` | 3 (PPT2 and SSQ1 on WSH, BUD21 on SH) |
| `-` for a mutant the supplementary table does not list | 1 (RPL13B on SH) |
| Total | 58 |

The four disagreements are the source's and are stored as printed, beside the supplementary rows; the ledger lists them under `table_1_disagreements`. Follow-up for the paper note: the paper contradicts its own supplement in these four cells.

### Counts after the fix

| Source | Released | Stored |
|---|---|---|
| Table S1 (WSH), `si1.xlsx` | 241 | 241 |
| Table S2 (SH), `si2.xlsx` | 216 | 216 |
| Table 1 WSH column, `paper.md` | 29 | 29 |
| Table 1 SH column, `paper.md` | 29 | 29 |
| Total | 515 | 515 |

Dropped 0. 13 records on `KanMxDeletionPerturbation`, 502 on `ReleasedIdentifierPerturbation`. Gene set 289 (every Table 1 token is also a supplementary token). Store size 6,379,994 bytes for `processed/` (`du -sb`), 0.0064 GB.

### Dev store build and L0-L4 verification

Build: slurm job 8785 (`--retire-existing --verify`, commit `ec5eef70b`), 515 records, gene set 289, 2 references. The build CLI has no per-dataset verifier for this class; the family runner `verify_environment_response_entry("env_chemgen_pereira2014", ...)` wrote `preprocess/verification_report.json`. Result: PASS.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | 515 records validated |
| L1 | count | gate | observed 515, expected 515 |
| L1 | pair_uniqueness | gate | 50 duplicate (study, strain, condition) triples, all declared (2 PPT2 sheet repeats, 45 Table 1 repeats, 3 Table 1 n.i contradictions); 465 unique |
| L1 | provenance_gaps | gate | 785 documented gaps over 515/515 records |
| L1 | canonical_gene_names | finding | 0 conflicting spellings; 278 systematic names not current, 277 common names resolve elsewhere |
| L2 | value_fidelity | gate | 515 values checked |
| L2 | se_nonnegative / interval_orientation / uncertainty_sanity | gate | 0 values (no uncertainty released) |
| L3 | measurement_type, reference_zero, environment_perturbed | gate | ordinal; reference 0 for 515; all 515 carry an environmental edit |
| L3 | compound_identity, media_compound_identity, media_membership | gate | 270 typed gaps (1 compound, sodium hydroxide on the WSH pH edit); 0 media gaps; 2 shared library media |
| L4 | gene_containment_sgd | finding | 0.038 of 289 genes are S288C reference genes; reported, never gated |
| L4 | current_genome_genes | finding | 278 names absent from the current genome over 504 records; reported, never gated |

## 2026.12.17 - PPT2 printed twice: stored once

Owner ruling 2026-12-17, relayed by the coordinator: "yes we shouldn't be too literal and store duplicates". The two PPT2 pairs were the store's only `Experiment` content-id collisions (LMDB keys 89/107 on WSH, 323/341 on SH), so job 10299's preflight refused the build.

Evidence, checked cell by cell against the pinned sheets: Table S1 rows 117 and 141 and Table S2 rows 110 and 134 are equal in all 23 cells A:W (token `PPT2`, the same description, grade `-`). Only the heading above each differs: "Mitochondrial function" against "Intracellular traficking and protein sorting". The paper assigns those headings to genes after the screen ("Groups of genes that are overrepresented in our dataset, compared to yeast genome, were assigned to determined functional groups using the GOToolBox tool"), and its "intracellular trafficking (34 genes)" counts PPT2 among Table S1's 34 rows under that heading.

Rule (`split_printed_twice`): within one sheet, a scored row equal to an earlier row in token and grade builds no record; the first printing is stored. A token listed again under a different grade stays a second record. The heading does not enter the comparison. Each skipped row goes to `printed_twice` in `dropped_records.json` (beside `processed/`) with its sheet, row, grade, heading, and the row and heading it repeats.

| Source | Released | Stored |
|---|---|---|
| Table S1 (WSH), `si1.xlsx` | 241 | 240 |
| Table S2 (SH), `si2.xlsx` | 216 | 215 |
| Table 1 WSH column, `paper.md` | 29 | 29 |
| Table 1 SH column, `paper.md` | 29 | 29 |
| Total | 515 | 513 |

Dropped 2 (Table S1 row 141, Table S2 row 134). 13 records on `KanMxDeletionPerturbation`, 500 on `ReleasedIdentifierPerturbation`.

Throwaway build at `/scratch/tmp/dedupe-pereira2014/data/torchcell/env_chemgen_pereira2014` (raw from the real mirror): 513 records; `walk_store` reports 513 distinct content ids, 0 groups. `verify_environment_response_entry` passes every gate: count observed 513, expected 513; pair_uniqueness 48 duplicated (study, strain, condition) triples, 48 declared (45 Table 1 repeats, 3 Table 1 n.i contradictions), 465 unique. The served store and the dev store still hold 515 until they are rebuilt.

## 2026.12.17 - Table 1 reprints: no second record

The same owner ruling covers the paper's Table 1, which reprints calls Tables S1 and S2 already release. Rule (`split_table_1_reprints`): a Table 1 cell builds no record when a kept sheet row of the same medium carries the same released token string and the same grade. It is ledgered in `printed_twice` (table `Table 1`, its 1-based gene row and heading, the sheet row it repeats) with the reason "Table 1 reprints a Table S1/S2 row of the same paper". Tokens are compared as released, with no genome or alias table.

On the pinned release 45 of 58 cells are reprints (26 WSH, 19 SH) and 13 stay records: the twelve `(n.i)` calls, which no sheet prints, and `-` for RPL13B on SH. Table S2 prints that mutant as `RPL13b` (row 156) with the same `-`; the spelling differs, so the rule keeps it. It is the one kept cell that may still be a reprint, left for the owner to rule on.

| Source | Released | Stored |
|---|---|---|
| Table S1 (WSH), `si1.xlsx` | 241 | 240 |
| Table S2 (SH), `si2.xlsx` | 216 | 215 |
| Table 1 WSH column, `paper.md` | 29 | 3 |
| Table 1 SH column, `paper.md` | 29 | 10 |
| Total | 515 | 468 |

Dropped 47 (2 sheet rows printed twice, 45 Table 1 reprints). 13 records on `KanMxDeletionPerturbation`, 455 on `ReleasedIdentifierPerturbation`.

Throwaway build at `/scratch/tmp/dedupe-pereira2014/data/torchcell/env_chemgen_pereira2014`: 468 records, 468 distinct content ids, 0 groups. `verify_environment_response_entry` passes every gate: count observed 468, expected 468; pair_uniqueness 3 duplicated (study, strain, condition) triples, 3 declared, 465 unique. The 3 are the Table 1 `n.i` calls that contradict a sheet row (PPT2 and SSQ1 on WSH, BUD21 on SH), stored beside it as printed.

## 2026.12.17 - RPL13B matched to RPL13b ignoring case

Owner ruling 2026-12-17, relayed by the coordinator: "i think we do need to match and leave comment on dataset with this assumption." `split_table_1_reprints` now compares a Table 1 token with a kept sheet token ignoring letter case; the grade must still be equal, and no genome or alias table is consulted. The assumption, stated in the loader docstring, the retention rule and the ledger row: two tokens that differ only in case name one mutant.

Measured on the pinned release, ignoring case adds exactly one match: Table 1's `-` for RPL13B on SH against Table S2 row 156, `RPL13b` `-`. No other Table 1 token matches a sheet token only once case is ignored, on either medium and under any grade, and no two kept rows of one sheet differ only in case (the loader refuses if they ever do). The cell's ledger reason ends "matched ignoring letter case: Table 1 prints RPL13B, Table S2 row 156 prints RPL13b; assumed one mutant, owner ruling 2026-12-17". The stored record is the Table S2 row under its released `RPL13b`. The cell is no longer a Table 1 disagreement, so the ledger lists three (the `n.i` calls for PPT2 and SSQ1 on WSH, BUD21 on SH).

| Source | Released | Stored |
|---|---|---|
| Table S1 (WSH), `si1.xlsx` | 241 | 240 |
| Table S2 (SH), `si2.xlsx` | 216 | 215 |
| Table 1 WSH column, `paper.md` | 29 | 3 |
| Table 1 SH column, `paper.md` | 29 | 9 |
| Total | 515 | 467 |

Dropped 48 (2 sheet rows printed twice, 46 Table 1 reprints). Throwaway build at `/scratch/tmp/dedupe-pereira2014/data/torchcell/env_chemgen_pereira2014`: 467 records, 467 distinct content ids, 0 groups. `verify_environment_response_entry` passes every gate: count observed 467, expected 467; pair_uniqueness 3 duplicated triples, 3 declared, 464 unique.
