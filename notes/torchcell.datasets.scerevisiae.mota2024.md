---
id: e7kukrfh295qa787sn2rvzi
title: Mota2024
desc: ''
updated: 1789272459497
created: 1789272459497
---

## 2026.09.12 - Serve-50 pass: pH as a typed edit, the ordinal grade, one gene under two names

Rebuilt `EnvChemgenMota2024Dataset` (`torchcell/datasets/scerevisiae/mota2024.py`). The July
build failed L0 on 100% of its 1,273 records (its first error on every record was
`Experiment.environment.media.is_synthetic Field required`, input `{'name': 'YPD, pH 4.5',
'state': 'solid'}`), so a rebuild was mandatory.

### What changed

- **Medium and pH.** `Media(name="YPD, pH 4.5", state="solid", is_synthetic=False)` was free
  text with zero components; its node hash `9bd652b78792a9f9` joined nothing. The paper
  states the recipe AND the acid: *"in liquid YPD medium containing, 20 g/L glucose ...
  10 g/L yeast extract and 20 g/L peptone ... acidified with HCl until pH 4.5. Solid media
  were prepared by addition of 20 g/L agar."* The medium is now the shared
  `media.YPD_AGAR` (`base_medium="YPD"`), and the acidification is a typed
  `EnvironmentPhysicalPerturbation(factor=ph, magnitude=Concentration(4.5, pH),
  agent=resolved_compound("hydrochloric acid"))` on BOTH the treated and the reference
  environment. pH is never a medium name.
- **Ordinality is stored instead of erased.** `measurement_type` was `categorical` with
  `environment_response=None`, which threw away the order and left L2 value fidelity
  checking nothing. The source scale `0 < + < ++` is exactly `MeasurementType.ordinal`:
  the rank rides on `environment_response` (0.0 / 1.0 / 2.0), the shared call on `category`
  (`no_change` / `reduced` / `severely_reduced`), and the source's own symbol on
  `category_label` (`"0"` / `"+"` / `"++"`). The reference is the parental strain, which the
  paper scores `0` = *"an absence of a detectable susceptibility phenotype"*, so its rank is
  0.0 and L3 reference_zero now holds NUMERICALLY over 1,270 records.
- **Gene resolution.** `if _SYSTEMATIC_RE.match(gene): return gene` accepted any token that
  merely LOOKED systematic, which stored four stale systematic names on seven records (L4
  read 0.993, above its 0.90 floor, so it passed). All four are RENAMED, not retired:
  YGR272C -> YGR271C-A, YJL021C -> YJL020C, YML010W-A -> YML009W-B,
  YML013C-A -> YML012C-A. Every token now goes through `resolve_gene_name`.
- **`assay_type=AssayType.spot_dilution`**, with a note that the collection screen itself is
  a single-density 96-pin stamp (the serial dilutions chose the doses).
- **`n_samples` / `sample_unit` are TYPED GAPS**
  (`ProvenanceGap(not_reported_by_primary)`). The paper's *">= 3 independent experiments"*
  statements attach to the CFU-viability and intracellular-pH assays; the disruptome screen
  states no replicate count. This was previously a silent `None` documented only in a
  docstring.
- **Every metadata number is a `SourcedValue`** quoting the mirrored `paper.md`:
  `_BACKGROUND`, `_MEDIUM`, `_PH`, `_TEMPERATURE`, `_CONCENTRATIONS`, `_SCREEN_DESIGN`,
  `_ASSAY`, `_DURATION`, `_SCORING`, `_FIGURE_S2`.

### One gene under two names: EFG1 and YGR272C

All three acid tables list EFG1 and YGR272C as separate rows, and the SI's own annotation of
YGR272C says they are one gene: *"YGR272C was originally annotated as an independent ORF,
but as a result of a sequence change, it was merged with an adjacent ORF into a single
reading frame, designated YGR271C-A"*. Correct resolution maps both to YGR271C-A, merging
them, which is why the record count falls by 3 rather than staying at 1,273.

### Dedup and drop rules, and the counts

`_DEDUP_RULE`: one record per (resolved systematic ORF, acid); where two source rows claim
one gene the MORE SEVERE grade wins (`++` > `+`) and a tie is broken by the
lexicographically smallest source token. Where two DIFFERENT tokens claim one gene the
genome's canonical common name is stored in `perturbed_gene_name` instead of either token,
so the gene carries one spelling across the three acids (here: `EFG1`).

`DROP_RULE`: a token whose resolver status is neither CURRENT nor RENAMED is dropped. Six
tokens are genuinely RETIRED in R64-4-1: REF1, RLM2, SBR2 (all three acids), ILM2 (butyric),
VPS236 (butyric, octanoic), SIW15 (octanoic) -- 13 records. Likely SI typos (VPS236->VPS36?,
SIW15->SIW14?, ILM2->ILM1?, RLM2->RLM1?), a flagged follow-up; they are never guessed.

| acid | raw susceptible rows | records |
|---|---|---|
| acetic | 377 | 372 |
| butyric | 422 | 415 |
| octanoic | 490 | 483 |
| total | 1,289 | **1,270** |

1,289 - 3 RNR4 duplicates - 3 EFG1/YGR272C merges - 13 retired-token drops = 1,270 (was
1,273). The raw counts reproduce the paper's own totals exactly (*"377 deletion mutants were
found to be more susceptible ... 46 ... 331 ... butyric ... 422 ... 51 ... 371 ... octanoic
... 490 ... 53 ... 437"*). The accounting is written to `dropped_records.json` beside
`processed/`.

### The duration rule, written down

The Methods give a RANGE for when the acid plates were photographed: *"Photographs were
taken after 24 h of incubation for control plates (YPD medium) or 36-48 h in the presence of
the acids."* The SCORING definition this dataset stores is anchored at a point: *"(++) if no
growth was observed after 48 h of incubation"*. `duration_hours` is the time at which the
STORED call was made, so the rule is **48.0**, and the 36-48 h photograph window plus the
24 h control reading are recorded in `_DURATION.note`.

### Provenance chain

- The three BMC supplementary spreadsheets (Additional files 1-3 = Tables S1/S2/S3) are
  deposited at `$DATA_ROOT/torchcell-raw/motaSharedMoreSpecific2024/si/` with a
  `manifest.json` recording `RetrievalMethod.springer_esm`, the exact
  `torchcell.literature.retrieve.springer_esm` retriever and its URL, and the per-file
  sha256. Re-running the retrieval on 2026-09-12 produced all three bit-identically, which
  is recorded as each record's `SourceCheck`. `download()` now prefers the mirror and only
  falls to the CDN when the mirror lacks the file, so a rebuild does not depend on a live
  URL surviving.
- Methods quotes anchor to the library mirror's `paper.md`, sha256
  `a19769f757fd912139551f39736dd2b67581cb03f83a7a9b9385e28516b1f1b6`. Every quote in the
  loader was verified to be an exact substring of that file.

### Verifier result (verbatim, 2026.09.12)

```
env_chemgen_mota2024: PASS
  [ok] L0 structural: 1270 records validated
  [ok] L1 count: observed 1270, expected 1270
  [ok] L1 pair_uniqueness: 1270 unique (study, strain, condition) records, one each
  [ok] L1 canonical_gene_names: 600 systematic names, one canonical spelling each, each current in the genome
  [ok] L2 value_fidelity: 1270 values checked
  [ok] L3 measurement_type_consistent: single measurement_type: ordinal
  [ok] L3 reference_zero: numeric rule: reference response == 0 for all 1270 records
  [ok] L3 compound_identity: 2540 compound references carry a structure identifier
  [ok] L3 media_membership: 1270 records on a shared MEDIA_LIBRARY medium (1 distinct media)
  [ok] L4 gene_containment_sgd: 1.000 of 600 measured genes are S288C reference genes
  [ok] L4 current_genome_genes: every one of the 600 measured systematic names is a gene of the current genome
```

### Open flags

- **The pH perturbation's `factor`, `magnitude` and `agent` are NOT projected columns.**
  `CellAdapter._environment_perturbation_node_from` reads `compound` and `concentration`
  only, so an `EnvironmentPhysicalPerturbation` carries its identity in `serialized_data`
  alone. Projecting them means editing a method a served dataset uses, which is adapter
  drift; no served dataset emits an `EnvironmentPhysicalPerturbation`, so no served node's
  properties would change, but the change is a shared-layer decision and not this dataset's
  to make. The perturbation serializes correctly either way.
- **The octanoic dose is written "0.3 mM" in the Methods and "0.30 mM" in the Figure S2
  caption.** The same number; stored as 0.30.
- **This dataset does NOT join the served YPD datasets at the media-node level** (they emit
  their own inline `Media(name="YPD")`), but it joins Auesukaree 2009 and Bloom 2019 at
  `base_medium == "YPD"`.

### Files

- `torchcell/datasets/scerevisiae/mota2024.py`
- `torchcell/adapters/mota2024_adapter.py`, `torchcell/adapters/conf/mota2024_adapter.yaml`
- `tests/torchcell/datasets/scerevisiae/test_mota2024.py`, `tests/torchcell/adapters/test_mota2024_adapter.py`

## 2026.09.30 - Raw sha256 pin verified at build time

Issue #518 (sweep); the whole sweep is in [[torchcell.data.experiment_dataset]] (2026.09.30). Before: download-only check: yes; PyG skips `download()` when `raw/` is populated, so a file placed or edited in `raw/` built unchecked; copy before check: yes (mirror copy and ESM write before hash); refused deposit leaving a directory: partial.

Now `process()` starts with `verify_raw_files(self.raw_dir, ...)` against `_ACID_SPECS` pins, before any record is read, and raises `RawSha256MismatchError` ("sha256 mismatch for <file>: expected <pin>, observed <digest>") with no store written. `download()` stages files through the shared `copy_verified` / `write_verified` / `link_verified` helpers, which hash before writing, so a refusal leaves nothing in `raw/`. Records built from a verified raw file are unchanged. Test: `test_a_raw_file_off_the_pin_is_refused_at_build_time` (or the renamed former Finding test) in the paired test file.

## 2026.10.01 - Unknown grade symbol and missing header refuse

Previous behavior: `_parse_acid` skipped a score outside `0`, `+`, `++` before `n_raw` was counted, so a malformed or new grade vanished uncounted, and the header search `next(...)` had no default, so a missing `Gene/ORF name` row raised a bare `StopIteration`.

Fix (issue #520): an unknown score refuses with the file, the symbol, the token and the known symbols; a sheet with no header row refuses naming the file.

Record-neutral, measured on the three pinned sheets: header found in each (row 5, 5, 7), scored rows acetic 331 `+` / 46 `++`, butyric 371 / 51, octanoic 437 / 53, 0 other symbols.

Tests: `test_unknown_grade_symbol_refuses_naming_file_symbol_and_token`, `test_a_sheet_without_the_header_row_refuses_naming_the_file`.

Review follow-up (same day): both refusals used to fire inside the write transaction, after `processed/lmdb` existed, so a retry served an empty dataset. `process()` now parses all three sheets before the store is opened and iterates the parsed results inside the transaction. On the synthetic edge build, the LMDB (4 records) is byte-identical to main's: key and value digest `91482078...`, from the b4-zelezniak scratchpad `equiv_build.py`.

## 2026.10.12 - Every released name stored as released on the released-gene-name leaf (#1045, PR #1085)

The loader no longer takes a genome. Every scored row of the three acid tables is one record under the token its `Gene/ORF name` cell releases (whitespace and a trailing non-breaking space stripped, nothing else): a systematic name on `KanMxDeletionPerturbation`, any other token on `ReleasedGeneNamePerturbation` (kind `deletion`, marker KanMX). EFG1 and YGR272C, one gene since SGD merged the ORFs, are two records in every table they share; the six tokens the resolver called retired (REF1, RLM2, SBR2, ILM2, VPS236, SIW15) are records; RNR4, which every table lists twice, is two records per table, with its two different octanoic grades both stored. The ledger beside `processed/` lists each repeated token with its grades, and the runner spec declares the three repeated (strain, condition) pairs through `expected_duplicated_pairs`, which the environment-response verifier's `pair_uniqueness` row now takes (it passes on exactly the declared count).

Measured: acetic 377, butyric 422, octanoic 490 = 1,289 records (115 under a systematic name), against 1,270 before. The L0-L4 table from the rebuild follows below once job 4606 finishes.

### L0-L4 from the rebuilt stores (slurm arrays 4457 and 4604, family verifiers job 4658)

**env_chemgen_mota2024**: verdict PASS (/scratch/projects/torchcell-scratch/data/torchcell/env_chemgen_mota2024/preprocess/verification_report.json)

| level | rule | class | outcome | message |
|---|---|---|---|---|
| L0 | `structural` | gate | ok | 1289 records validated |
| L1 | `count` | gate | ok | observed 1289, expected 1289 |
| L1 | `pair_uniqueness` | gate | ok | 3 records duplicate an earlier (study, strain, condition) triple (3 declared by the loader); 1286 unique triples |
| L2 | `value_fidelity` | gate | ok | 1289 values checked |
| L2 | `se_nonnegative` | gate | ok | 0 values checked |
| L2 | `interval_orientation` | gate | ok | 0 of 0 stored intervals do not bracket their value, as declared |
| L3 | `measurement_type_consistent` | gate | ok | single measurement_type: 'ordinal' |
| L3 | `reference_zero` | gate | ok | numeric rule: reference response == 0 for all 1289 records |
| L3 | `environment_perturbed` | gate | ok | all 1289 experiments carry an environmental edit (perturbation, non-baseline temperature, or non-baseline media; baseline temp=30.0, media='YPD (solid, 2% agar)') |
| L1 | `provenance_gaps` | gate | ok | 3867 documented provenance gaps over 1289/1289 records; 0 deferred field(s): []; 47540 undeclared None values over 25 carrier fields (top: Compound.inchi x7734, Compound.chebi_id x5578, Compound.smiles x3867, Compound.inchikey x2578, Compound.pubchem_cid x2578) |
| L1 | `canonical_gene_names` | report | finding | 0 genes carry conflicting common-name spellings (0 records; 0 case-only); 553 systematic names are not the genome's current name; 547 common names resolve to another gene |
| L2 | `uncertainty_sanity` | gate | ok | 0 labeled uncertainties, none a zero dispersion; 0 records report n_samples >= 2 with no uncertainty |
| L3 | `compound_identity` | gate | ok | environment edits: 2578 compound references carry a structure identifier; 0 declare a typed gap (0 distinct compounds, unencodable) |
| L3 | `media_compound_identity` | gate | ok | medium components: 2578 compound references carry a structure identifier; 0 declare a typed gap (0 distinct compounds, unencodable) |
| L3 | `media_membership` | gate | ok | 1289 records on a shared MEDIA_LIBRARY medium, 0 on a medium deriving from one (1 distinct media) |
| L4 | `gene_containment_sgd` | report | finding | 0.089 of 607 measured genes are S288C reference genes (>= 0.9) |
| L4 | `current_genome_genes` | report | finding | 553 systematic names are absent from the current genome over 1181 records: ADA2 x1, ADE8 x1, ADH1 x3, ADK1 x3, AEP2 x1, AFG3 x3, AGE1 x2, AGP2 x3, AIM10 x3, AIM22 x3 |

## 2026.10.15 - The acetic and butyric RNR4 pairs are one measurement printed twice (lane V)

Lane Q's content-id scan ([[experiments.database.scripts.content_id_collision_scan]])
found 2 of this store's 1,289 records sharing an `Experiment` content id with another
record, in a dataset served by KG 3.0. The finding is that nothing is wrong with the
loader: the source printed one measurement twice, and this is the one of the four
colliding datasets with no fix.

Measured cell by cell against the pinned sheets. Table S1's sheet rows 186 and 187 are
EQUAL in every released column but the gene-name cell: the `Encoded Protein Function`
text is byte-identical, `Growth inhibition` is `+` on both, the three trailing columns
are empty on both, and column 0 is `RNR4` against `RNR4` with a trailing non-breaking
space. Table S2's rows 216 and 217 are the same pair. The trailing non-breaking space is
formatting noise across the whole release (19 of Table S1's parsed rows carry one, 21 of
Table S2's and 23 of Table S3's, `ADA2` among them), so it names no second strain and is
not a distinguishing cell. Table S3's two RNR4 rows DO differ, in the grade: row 271 is
`+` and row 475 is `++`, sitting in the sheet's `++` block, so they are two released
values, two records and two nodes, and they never collided.

So the store keeps all 1,289 released rows, because a released row is stored as released
and the authors withdrew nothing (constitution principle 2), and the graph holds 1,287
`Experiment` nodes, because the acetic and butyric pairs are one measurement each. No
positional index or sheet row is invented to make two nodes out of one measurement. What
changes is that the number is now DECLARED rather than unobserved:
`EXPECTED_CONTENT_ID_COLLISIONS["EnvChemgenMota2024Dataset"] = 2` in
[[torchcell.database.build_dataset_lmdb]], which is what the rebuild preflight checks the
store's measured count against, so this dataset passes and any dataset that starts losing
records does not.

Tests in `tests/torchcell/datasets/scerevisiae/test_mota2024.py`:
`test_the_two_released_rnr4_rows_are_one_measurement_printed_twice` (the synthetic
build's two RNR4 records are byte-equal, share one digest, leave the store with
`len(built) - 1` distinct ids, and the declaration is 2) and the `@pytest.mark.data`
`test_the_released_rnr4_rows_differ_only_in_a_non_breaking_space`, which reads the
mirrored sheets and pins the differing-column sets per acid ([0], [0], [0, 2]).

## 2026.12.17 - A measurement printed twice is stored once

Owner ruling, 2026-12-17: "yes we shouldn't be too literal and store duplicates. but we also shoulnd't be storing data that is just republished / repurposed from previous studies. I would rather make the c orrection now..."

The evidence of 2026.10.15 stands; the consequence changes. A scored row EQUAL to an earlier scored row of the same table in every released cell, the gene-name cell compared with its whitespace stripped, is one measurement printed twice. The loader keeps the first printed row's record and does not build the later one (`_split_printed_twice` in [[torchcell.datasets.scerevisiae.mota2024]]). The rule compares rows; it names no gene.

Row numbers here are 1-based spreadsheet rows, as the sheet numbers them; the 2026.10.15 section counted from 0, so its 186/187, 216/217 and 271/475 are the same rows.

| table | acid | skipped row | gene cell | grade | duplicates row |
|---|---|---|---|---|---|
| Table S1 | acetic | 188 | `RNR4` + nbsp | `+` | 187 (`RNR4`) |
| Table S2 | butyric | 218 | `RNR4` + nbsp | `+` | 217 (`RNR4`) |

Both rows go to `DropLog.printed_twice` in `dropped_records.json` beside `processed/`, with the reason "the source printed one measurement twice". Table S3's RNR4 rows (272 `+`, 476 `++`) differ in the grade and stay two records, the one repeated (strain, condition) pair the verifier now expects.

Counts: 1,289 scored rows, 1,287 records (acetic 376, butyric 421, octanoic 490), 2 ledgered. Measured on a throwaway build (`/scratch/tmp/dedupe-mota2024/data/torchcell/env_chemgen_mota2024`, 2026-12-17): 1,287 LMDB values, 0 byte-identical; `walk_store` reports `n_records_lost=0`; the L0-L4 verifier passes with L1 count 1,287/1,287 and pair uniqueness 1 declared. The dataset no longer needs an entry in `EXPECTED_CONTENT_ID_COLLISIONS`; the declaration table is emptied in a separate change, and `test_no_two_stored_records_share_a_content_id` asserts the dataset is absent from it.
