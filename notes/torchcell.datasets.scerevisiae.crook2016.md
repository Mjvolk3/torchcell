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
