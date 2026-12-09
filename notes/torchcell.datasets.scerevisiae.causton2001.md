---
id: oyi29cpqyna47aai5g5facd
title: Causton2001
desc: ''
updated: 1796809668400
created: 1796809668401
---

## 2026.12.09 - Causton 2001 environmental-change transcriptomes (45 Affymetrix arrays)

`SingleChannelMicroarrayCauston2001Dataset`: the per-gene GeneChip signals of the six
environmental time courses and the `msn2 msn4` acid series of Causton et al. 2001
(Mol Biol Cell 12:323, doi:10.1091/mbc.12.2.323).

- **Source**: `si/si1.txt`, the Young-lab `environ.txt` (Wayback capture
  20101210050841), 6,191 ORF rows by 45 sample columns, a value and a `Call:1=P, 0=A`
  cell per sample. `si/si2.txt` (ExpressDB `EDS64data.txt`) is the same table a second
  time; the build checks it equal in every value and call and stores nothing from it.
- **Records**: 45, one per released sample column (one array). Released cells with a
  value and a call: 275,419; empty cells: 3,176 (176 ORFs in each of the 12 S98
  columns, 56 ORFs in each of 19 YE6100 columns). Stored: 45 records, 275,419 values,
  275,419 calls. Nothing dropped, filtered or collapsed.
- **Phenotype**: `SingleChannelMicroarrayExpressionPhenotype` (new leaf, issue #1608,
  record `database/schema_changes/2026-12-09-causton2001-single-channel-microarray-leaf.json`):
  `expression_intensity` and `detection_call` keyed by the released ORF,
  `intensity_floor` 20 ("The normalized data were floored at 20"), `array_platform`
  YE6100 or S98, `replicate_id` the released column label.
- **Genotype**: `ATCC-201388` (S288c, typed four-allele background, no perturbation);
  `Z985 (1097)` = `msn2D::HIS3 msn4D::TRP1` in W303 (two released deletions);
  `wt-P82a` = `hsc82D::LEU2 hsp82D::LEU2 his3::HSP82` in W303 (two released deletions
  and the HSP82 copy integrated at `his3`). W303 records pin the S288C release their
  ORF names are written in, under strain name `W303`.
- **Environment**: liquid YPD; 25 C then 37 C (heat) or 30 C; succinic acid 0.05 M and
  pH 4.0, Tris 0.1 M and pH 7.9, hydrogen peroxide 0.4 mM, NaCl 1.0 M, sorbitol 1.5 M;
  minutes of the column label as `duration_hours`; `aerobicity` a typed gap.
- **Reference**: each series' time-0 profile (the per-ORF mean of the A and B arrays
  with a typed `detection_call` gap, or the single time-0 array).

Follow-ups, stored as released and not reconciled:

- The release labels the last peroxide column `Peroxide 120'`; the Methods say 100 min.
- The release has NaCl columns at 15, 30, 45, 60, 120 and sorbitol columns at 15, 30,
  45, 90, 120 with one time-0 column each; the Methods say 15, 30, 45, 60, 90, 120 and
  duplicate time-0 cultures for both.
- Three time-0 columns are released twice under two labels with identical cells
  (`Acid 0' (A)` = `Alkali 0' (A)`, `Acid 0' (B)` = `Alkali 0' (B)`, `NaCl 0'` =
  `Sorbitol 0'`); each label is its own record.
- The two copies' `Gene` symbol columns differ in 284 rows; no record is keyed by it.

What the release carries that the store does not hold, with counts (review,
2026.12.09, recounted from `si/si1.txt`):

- The `Gene` column, 6,191 cells (one per ORF row): a symbol label beside the `ORF`
  key, not a measurement. Every value is stored under its row's released `ORF` cell;
  the symbol has no schema field and the two public copies disagree on it in 284 rows,
  so it is a served-site annotation rather than the record's identity. Nothing is
  dropped because of it.
- 3,176 empty cells (no value and no call printed): not measurements, so not keys.
- `si/si2.txt` in full: the same 275,419 values and calls a second time, checked equal
  by the build and stored once (from `si/si1.txt`).
- Records: released 45 sample columns, stored 45; values: released 275,419, stored
  275,419; calls: released 275,419 (207,452 present, 67,967 absent), stored 275,419.
- `wt-P82a` deletes HSC82 and HSP82 and re-adds HSP82 at `his3`; the paper calls the
  strain "functionally wild type". The three edits are stored as stated.

Dev store size: 9,050,586 bytes for the whole processed directory of a scratch build
of all 45 records (201 kB per record), 0.009 GB.

## 2026.12.09 - Registration and `verify_build`

Registered in `ENVIRONMENT_EXPRESSION_DATASETS` (the environment-series microarray
family, which dispatches to the loader's own `verify_build`), `expected_count` 45.
`verify_build` re-reads the store's pinned `raw/si1.txt`. On a scratch build of the
pinned release:

| Level | Rule | Result |
|-------|------|--------|
| L0 | structural | pass, 45 records validated |
| L1 | count | pass, observed 45, expected 45 |
| L1 | released_value_count | pass, 275,419 signals and 275,419 calls against 275,419 released cells with a value |
| L2 | released_value_fidelity | pass, 45 records equal the 45 released sample columns exactly |
| L3 | reference_is_series_time_zero | pass, 0 of 45 off their series' time-0 profile |
| L3 | sourced_value_audit | pass, 32 sourced values backed by verbatim quotes |
| L4 | released_name_containment_sgd | finding, never a gate: 6,146 of 6,191 released ORF names are S288C gene ids |

## Dev build verification (L0-L4)

Store: `$DATA_ROOT/data/torchcell/single_channel_microarray_causton2001`, 45 records, ~0.009 GB (10.6 MB on disk).

| Level | Rule | Result |
| --- | --- | --- |
| L0 | structural | pass, 45 records validated |
| L1 | count | pass, observed 45 = expected 45 |
| L1 | released_value_count | pass, 275419 signals and 275419 calls = 275419 released cells |
| L2 | released_value_fidelity | pass, 45 records equal the 45 released sample columns |
| L3 | reference_is_series_time_zero | pass, 0 violations |
| L3 | sourced_value_audit | pass, 32 sourced values with verbatim quotes |
| L4 | released_name_containment_sgd | finding only (not gated): 6146 of 6191 released ORF names are S288C gene ids |
