---
id: nfdndcerd4z532l5mguoyl4
title: Crook2016
desc: ''
updated: 1796069217879
created: 1796069217879
---

## 2026.11.30 - What the loader stores

Crook 2016 (doi:10.1007/s00253-016-7791-2, PMID 27654654) releases per-strain numbers in
three article tables, and nothing else machine-readable: Table 1 (2 isobutanol
cassettes), Table 2 (7 first-round 1-butanol cassettes) and Table 3 (2 second-round
1-butanol cassettes). 11 released rows, 11 stored `EnvironmentResponseExperiment`
records, no drop and no merge.

- The measured value is the released growth rate in h^-1 (`MeasurementType.growth_rate`,
  `AssayType.liquid_od_growth`), with the released `+/-` stored as a
  `standard_error` (conservative: the tables state no kind and the figures of these
  strains state both SEM and SD) over `n_samples=3` biological replicates.
- A knocked-down target is a `ReleasedIdentifierPerturbation` with the new
  `ReleasedKind.rnai_knockdown` (SO:0000337 `RNAi_reagent`, schema-change record
  `2026-11-30-released-kind-rnai-knockdown`), one per "Maps to" entry, under the
  identifier the table writes (a symbol, a chromosome range, a repeat-family label).
- The cassette, the RNAi machinery and the second-round parent's integrated ADH1 KD (3)
  are `GeneAdditionPerturbation`s; their `placement` is a typed gap, since Table S11
  releases insert sequences as SI text but no construct contig is deposited.
- Table 1's isobutanol dose is `DoseBasis.fixed` with NO value: the paper never states
  the concentration its Table 1 growth rates were measured at (its 33.8 % cell does not
  match the 47 % at 11 g/L or the 64 % at 12 g/L the text reports).

Every stored row is asserted verbatim against the pinned article PDF's text layer at
build time, and every Table S11 insert must have exactly the length its row's
"Size (bp)" cell states (all 11 agree, which is what proves the cassette-to-row map).

## Build verification (RnaiToleranceCrook2016Dataset, 11 records)

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 11 records validated |
| L1 | count | observed 11, expected 11 |
| L1 | pair_uniqueness | 11 unique |
| L1 | provenance_gaps | 46 documented gaps over 11/11 records |
| L2 | value_fidelity, se_nonnegative, interval_orientation, uncertainty_sanity | pass |
| L3 | measurement_type, reference_zero, environment_perturbed, compound_identity, media_compound_identity, media_membership | pass |
| L1 | canonical_gene_names, construct_placement_states | finding (not gated) |
| L4 | gene_containment_sgd 0.000 of 39; current_genome_genes 39 absent | finding (not gated) |

## 2026.11.30 - Review pass

Audited against the PDF's own text layer, independently of the loader: Table 1 has 2
rows, Table 2 has 7 and Table 3 has 2, so 11 released rows; the rebuilt store holds 11
records whose 11 growth rates are the tables' cells exactly (0.103, 0.089, 0.046, 0.046,
0.063, 0.045, 0.044, 0.047, 0.049, 0.075, 0.081 h^-1). Nothing is dropped, filtered or
merged, no annotation is consulted to decide what exists, and the SI holds no further
measurement table (Tables S1-S10 are strains, plasmids, fragments and primers; Table S11
is the 11 insert sequences, each exactly its row's "Size (bp)").

Three fixes came out of the review, all rebuilt under slurm (job 8243, store
`rnai_tolerance_crook2016`, verification PASS, 11 records):

- `strain_id` on every released target was the bare `BY4741`, while Table S4's Host
  column names `BY4741 Δtrp1` for the nine first-round cassettes and
  `BY4741 trp1::adhkd3` for the two second-round ones; the loader had already sourced
  both and used neither. The host is now the round's host, verbatim from the quote.
- the cassette's `source_organism` and `replicon_statement` were literals; they are now
  bound to `CASSETTE_SOURCE` and the new `CASSETTE_REPLICON` / `MACHINERY_REPLICON`
  sourced values (stored strings unchanged).
- the four percentages the Results read off Figs S4, 6d and 7b (75 %, 39 %, 284 %,
  347 % / 3100 %) were not in the accounting. They are ratios to controls the paper
  never releases, with no absolute value, so they stay out of the store, but they are
  now listed verbatim in `FIGURE_RELATIVE_STATEMENTS` and in `dropped_records.json`.
  The Fig. 7b one is quoted from the PDF text layer because the MinerU OCR drops a
  digit there ("over 34 %" for "over 347 %") - the same OCR defect that made the loader
  read Tables 1-3 from the PDF layer.

Checked and left as they were: the `DoseBasis.fixed` isobutanol dose with no value
(Table 1's 33.8 % matches neither the 47 % at 11 g/L nor the 64 % at 12 g/L the text
reports, and the Methods say only "the indicated amount"); the 9 g/L and 10 g/L
1-butanol doses (five text percentages match Table 2's cells at 9 g/L, and Table 3 is
named at 10 g/L); reading the tables' "+/-" as a standard error over 3 biological
replicates; and keeping the "% Improvement" column out of the store, since the L1
`pair_uniqueness` rule is one record per (strain, condition) and the percentage is that
record's own value over an unreleased control.
