---
id: o2puk7xr81n8m75m57knm40
title: Valenti2025
desc: ''
updated: 1796613443449
created: 1796613443449
---

## 2026.12.06 - Dev store build and verification (L0-L4)

Built under slurm (jobs 8639, 8640) with `--retire-existing --verify`. Output files: `/scratch/projects/torchcell/database/slurm/output/8639_build_dataset_lmdb.out`, `.../8640_build_dataset_lmdb.out`.

| Level | Rule | DegronGrowthValenti2025Dataset | ProteinFluorescenceValenti2025Dataset |
|---|---|---|---|
| L0 | structural | 15447 records validated | 41342 records validated |
| L1 | count | observed 15447, expected 15447 | observed 41342, expected 41342 |
| L1 | uniqueness | 15447 unique (study, strain, condition) | 41342 unique reading keys, 0 repeats |
| L1 | provenance_gaps | 92682 documented gaps, 1 deferred field (inchikey) | 72352 documented gaps, 1 deferred field (inchikey) |
| L2 | value_fidelity | 15447 values checked | 41342 values checked; all equal a released (center, spread, n) triplet |
| L2 | uncertainty | 0 labeled; 15447 records with n_samples >= 2 and no uncertainty | 41342 of 41342 state a typed spread, none zero |
| L3 | measurement | single type condition_growth_ratio, reference response 1 for all | units, reporter, readout declared; references are the untagged control |
| L3 | environment, compound, media | perturbed in all 15447; 3 media deriving from library | 1 medium deriving from library |
| L4 | gene_containment_sgd (finding) | 1.000 of 5162 measured genes | 1.000 of 5171 measured genes |
| L4 | current_genome_genes (finding) | OsTIR1(F74G) x15447 absent from genome | OsTIR1(F74G) x41342 absent from genome |

Genome-reference rules (canonical_gene_names, current_genome_genes) are reported findings and gate nothing. Stored records: 15447 and 41342.

## 2026.12.06 - Independent review: recount, value check, quotes

Recounted from `torchcell-raw/valentiProteomewideYeastDegron2024/si/table_s1_library.xlsx` (sha256 `c651d218...`, sheet `SupTable1`, 5,170 strain rows, no blank rows, no repeated systematic name) with openpyxl, independently of the loader.

| Released column(s) | Numbers | `N/A` | Stored |
|---|---|---|---|
| Growth ratio rich / minimal / respiration media | 5,161 / 5,151 / 5,135 | 9 / 19 / 35 | 15,447 |
| GFP triplets, short induction (4 x 5,168) | 20,672 | 4 x 2 | 20,672 |
| GFP triplets, long induction 0 h (2 x 5,166) and 24 h (2 x 5,169) | 20,670 | 2 x 4 + 2 x 1 | 20,670 |
| MitoTracker mean, MitoTracker total, mitochondria count (3 x 5,169) | 15,507 | 3 x 1 | 0, held out |
| `% reduction` after 30 min / after 24 h | 2,695 / 2,651 | categorical text otherwise | 0, derived |

Per-record measurements released: 72,296 (15,447 + 41,342 + 15,507); stored: 56,789 (15,447 + 41,342). The difference is exactly the 15,507 MitoTracker and mitochondria-count values, held out under the rule in the loader (`HELD_OUT_RULE`) and counted in `valenti2025_accounting.json`. The 5,346 `% reduction` numbers are the authors' contrast of two stored sessions and are not counted as measurements.

Value check: the multiset of stored (systematic name, medium, ratio) equals the released one for all 15,447 growth records, and the multiset of stored (tagged gene, center, SD, n) equals the released one for all 41,342 fluorescence records. Every `SOURCED_VALUES` quote (24 from `paper.md`, sha256 `d570dbc6...`; 3 from Table S2; 1 from the Table S1 legend) and the 8 session control quotes were found verbatim in the mirror bytes.

Follow-ups for the owner:

- The MitoTracker intensities and the mitochondria count (15,507 values) have no served leaf; storing them needs a new phenotype leaf (a dye signal and an organelle count with per-cell SD and n).
- Every fluorescence record states SD complete, the imaging medium. The microscopy cultures grew overnight in YPD with antibiotics and 4 h in a YPD back-dilution first, and the 24 h induced arm spent 20 of its 24 h in that YPD back-dilution with 5-Ph-IAA. `Environment` holds one medium, and `CultureEnvironment.pre_culture` would carry the YPD log-phase step but not a medium change inside the induction; the loader docstring now says so.
- The 24 h cells were stained with 50 nM MitoTracker Orange CMTMRos for 15 min before imaging; the stain is described in the docstring and not typed in the environment.

## 2026.12.07 - Owner ruling: one fusion-fluorescence leaf

Owner ruling of 2026-12-07 (schema audit finding P1): the fluorescence of a fluorescent-protein fusion gets one leaf, `ProteinFluorescencePhenotype`, and every dataset uses it. Fluorescence is never written into the served mass-spectrometry leaf `ProteinAbundancePhenotype`.

Changes on this branch:

- `tagged_gene` is renamed `tagged_protein`, the name every leaf uses. It stays `str | None`: this release has a record with no fusion, the reference record of each imaging session, which reads the non-fluorescent control strain YMS3553.
- The leaf gains the fields of pull request #1471's `GfpFluorescenceAbundancePhenotype` that it lacked: `replicate_id` (`str | None`) and the released ratio triple `fold_change` (`float | None`), `fold_change_scale` (`FoldChangeScale | None`) and `fold_change_reference_basis` (`str | None`), set together or not at all. Valenti 2025 releases none of them, so all four are None on its 41,342 records.
- A `sample_sd` over cells requires `sample_unit` but no longer `n_samples`, so a release that prints the spread without a cell count (Breker 2013) fits; the derived standard error then stays None.
- The adapter projection, the graph yaml and the verifier follow the rename and carry the four new properties.

Record counts are unchanged (15,447 growth records, 41,342 fluorescence records). The dev store of `ProteinFluorescenceValenti2025Dataset` built on 2026-12-06 holds the old field name, so the L0-L4 table above describes a store that must be rebuilt with `--retire-existing --verify` before it is read again.

## 2026.12.07 - Dev store rebuild after the schema ruling (L0-L4)

Both stores were rebuilt under slurm with `--retire-existing --verify` (jobs 8681 and 8682, both COMPLETED, verification PASSED). Stored records: 15,447 growth records and 41,342 fluorescence records, equal to the released row counts.

| Level | Rule | DegronGrowthValenti2025Dataset | ProteinFluorescenceValenti2025Dataset |
|---|---|---|---|
| L0 | structural | 15447 records validated | 41342 records validated |
| L1 | count | observed 15447, expected 15447 | observed 41342, expected 41342 |
| L2 | value_fidelity | 15447 values checked | 41342 values checked |
| L2 | uncertainty | none labeled; 15447 records with n_samples >= 2 and no uncertainty | 41342 of 41342 state a spread with type, n_samples and sample_unit; released_values: every released triplet stored |
| L3 | measurement and reference | single measurement_type condition_growth_ratio; reference response == 1 | units_declared 41342; reference is the untagged control 41342 |
| L3 | media_membership | 15447 on a derived medium (3 media) | 41342 on a derived medium (1 medium) |
| L4 | gene_containment_sgd (finding) | 1.000 of 5162 measured genes | 1.000 of 5171 measured genes |
| L4 | current_genome_genes (finding) | OsTIR1(F74G) x15447 absent from genome | OsTIR1(F74G) x41342 absent from genome |

Genome-reference rules are findings, never gates.

## 2026.12.07 - Second independent review: Table S6 was a silent hold-out

Recounted Table S1 (`SupTable1`, 5,170 rows, 5,170 distinct systematic names, no blank rows) and Table S6 (`OCR`, sha256 `36908543...`) with openpyxl, independently of the loader. Table S1 counts match the loader and the earlier review: 15,447 growth ratios, 41,342 GFP triplets, 15,507 MitoTracker and mitochondria-count values, 2,695 + 2,651 `% reduction` numbers.

Finding: Table S6 is in the raw mirror but the loader neither read nor counted it. It holds 378 Seahorse wells (20 library strains, the control strain and background wells; induced and uninduced; 3 repetitions x 3 wells), each with nine timed oxygen consumption readings (`Measurement 1` to `Measurement 9`), 3,402 released numbers, and the authors' per-phase averages after them. The Methods say "Raw measurements are listed in Table S6."

Fix (commit `304e74c5e`): Table S6 is now a pinned raw file of both datasets (`RAW_PINS`), `oxygen_consumption_count` counts its readings from the sheet, and the ledger lists it under `held_out` with that Methods sentence. Every held-out ledger entry now carries its source quote (`SOURCED_VALUES` keys `held_out_mitotracker`, `held_out_percent_reduction`, `held_out_oxygen_consumption`, all verbatim in `paper.md`).

Rebuilt under slurm with `--retire-existing --verify` (jobs 8689 and 8690, both COMPLETED, verification PASSED): 15,447 growth records and 41,342 fluorescence records, unchanged.

| Source | Released per-record numbers | Stored | Reason not stored |
|---|---|---|---|
| Table S1 growth ratios | 15,447 | 15,447 | |
| Table S1 GFP triplets | 41,342 | 41,342 | |
| Table S1 MitoTracker mean, total, mitochondria count | 15,507 | 0 | dye signal and object count; no served leaf with per-cell SD and n |
| Table S6 oxygen consumption readings | 3,402 | 0 | respirometry rate; no served leaf |
| Total | 75,698 | 56,789 | |

The 5,346 `% reduction` numbers are the authors' contrast of two stored sessions and are counted in the ledger, not as measurements. Storing the MitoTracker values and the Seahorse readings each needs an additive phenotype leaf; both are follow-ups.

Quotes opened in the mirror and found verbatim: `tir1_integration`, `inducer_solvent`, `growth_normalization`, `short_induction`, `fluorescence_statistic`, `imaging_medium`, plus a programmatic check that every `paper.md` quote in `SOURCED_VALUES` is a substring of `paper.md` (sha256 `d570dbc6...`).
