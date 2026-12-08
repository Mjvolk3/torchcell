---
id: 62mgjqjwyuaq0li6g751yv0
title: Kochanowski2017
desc: ''
updated: 1796696542335
created: 1796696542335
---

## 2026.12.07 - Dev store build and L0-L4 verification

Four stores built under slurm with `--retire-existing --verify` (jobs 8816-8820). `Gate` rows fail a store; `report` rows are genome-reference findings and never do. Stored records equal released rows in every store (promoter 5612, metabolite 23, relative metabolite 23, growth 199); the held-back cells are the typed gaps counted in each store's `dropped_records.json`.

### promoter_activity_kochanowski2017 (5612 records)

| Level | Rule | Passed | Result |
|---|---|---|---|
| L0 | structural | yes | 5612 records validated |
| L1 | count | yes | observed 5612, expected 5612 |
| L1 | reading_uniqueness | yes | 5612 records over 5612 distinct (well, read time) keys |
| L2 | value_fidelity | yes | 5612 values checked |
| L3 | units_declared | yes | all 5612 records name units, reporter and readout |
| L3 | promoter_gene_is_a_locus | no (finding) | 53 of 57 promoter genes do not resolve to themselves |
| L3 | reference_is_the_control_reading | yes | all 5612 references read the same promoter at the same time |

### metabolite_kochanowski2017 (23 records)

| Level | Rule | Passed | Result |
|---|---|---|---|
| L0 | structural | yes | 23 records validated |
| L1 | count | yes | observed 23, expected 23 |
| L1 | genotype_uniqueness | yes | 23 unique (strain, environment) pairs per released replicate, one record each |
| L2 | value_fidelity | yes | 795 values checked |
| L2 | se_nonnegative | yes | 795 values checked |
| L3 | reference_finite | yes | reference level finite + key-subset for all 805 values |
| L3 | measurement_type_consistent | yes | single measurement_type: 'absolute_intracellular_concentration_mM_lc_msms' |
| L4 | gene_containment_assembly | no (finding) | no measured genes, so containment in ecoli_K12_BW25113_ASM75055v1 has nothing to check |

### metabolite_relative_kochanowski2017 (23 records)

| Level | Rule | Passed | Result |
|---|---|---|---|
| L0 | structural | yes | 23 records validated |
| L1 | count | yes | observed 23, expected 23 |
| L1 | genotype_uniqueness | yes | 23 unique (strain, environment) pairs per released replicate, one record each |
| L2 | value_fidelity | yes | 274 values checked |
| L2 | se_nonnegative | yes | 274 values checked |
| L3 | reference_finite | yes | reference level finite + key-subset for all 276 values |
| L3 | measurement_type_consistent | yes | single measurement_type: 'intracellular_concentration_relative_to_m9_glucose_lc_msms' |
| L4 | gene_containment_assembly | no (finding) | no measured genes, so containment in ecoli_K12_BW25113_ASM75055v1 has nothing to check |

### growth_rate_kochanowski2017 (199 records)

| Level | Rule | Passed | Result |
|---|---|---|---|
| L0 | structural | yes | 199 records validated |
| L1 | count | yes | observed 199, expected 199 |
| L1 | pair_uniqueness | yes | 199 unique (study, strain, condition) records, one each |
| L2 | value_fidelity | yes | 199 values checked |
| L2 | se_nonnegative | yes | 176 values checked |
| L2 | interval_orientation | yes | 0 of 0 stored intervals do not bracket their value, as declared |
| L3 | measurement_type_consistent | yes | 2 measurement_types, all declared: ['growth_rate', 'optical_density'] |
| L3 | reference_zero | yes | absolute rule: reference value finite and on the record's own scale for all 199 records (['growth_rate', 'optical_density']) |
| L3 | environment_perturbed | yes | all 199 experiments carry an environmental edit (perturbation, non-baseline temperature, or non-baseline media; baseline temp=37.0, media='M9 minimal medium, no |
| L1 | provenance_gaps | yes | 589 documented provenance gaps over 199/199 records; 2 deferred field(s): ['inchikey', 'placement']; 5672 undeclared None values over 41 carrier fields (top: Co |
| L1 | canonical_gene_names | no (finding) | 0 genes carry conflicting common-name spellings (0 records; 0 case-only); 2 systematic names are not the genome's current name; 1 common names resolve to anothe |
| L2 | uncertainty_sanity | yes | 176 labeled uncertainties, none a zero dispersion; 0 records report n_samples >= 2 with no uncertainty |
| L3 | compound_identity | yes | environment edits: 344 compound references carry a structure identifier; 9 declare a typed gap (5 distinct compounds, unencodable) |
| L3 | media_compound_identity | yes | medium components: 0 compound references carry a structure identifier; 0 declare a typed gap (0 distinct compounds, unencodable) |
| L3 | media_membership | yes | 0 records on a shared MEDIA_LIBRARY medium, 0 on a medium deriving from one (0 distinct media), 199 on 1 media the source labels with no library recipe, stored  |
| L1 | construct_placement_states | yes | 0/176 additions are sequence-backed, 0 are placed at a named host site with no coordinate, 176 are composition-only with a typed gap |
| L4 | gene_containment_sgd | no (finding) | 0.000 of 2 measured genes are ecoli_K12_BW25113_ASM75055v1 locus genes (>= 0.9) |
| L4 | current_genome_genes | no (finding) | 2 systematic names are absent from the current genome over 176 records: Crp x24, gfp x176 |

Gate options added to make the shared rules fit this release: a declared readout set for the growth store (rate and optical density), a zero dispersion allowed when the value itself is 0 (no growth), the reference key rule counting typed-gap metabolites, and an optional same-time reference rule for a first-time-point time course.

## 2026.12.07 - Independent review: released SDs stored

Recount from the raw workbooks (openpyxl, independent of the loader): EV3-1 64 x 26 = 1664, EV3-4 64 x 6 = 384, EV3-5 3 promoters x 2 strains x 12 doses = 72, EV3-6 3 x 12 = 36 (the wild-type columns are the EV3-1 reprint the sheet names), EV5-1 64 x 54 = 3456: 5612 promoter records. EV6-1 35 absolute metabolites x 23 = 805 cells, 10 marked -1: 795 values; EV6-2 12 relative-only metabolites x 23 = 276, 2 marked -1: 274 values; 23 records each. Growth 26 + 6 + 24 + 12 + 23 + 54 + 54 = 199. Stored counts equal these in every store (jobs 8822, 8823 rebuilt with `--retire-existing --verify`; the metabolite stores were unchanged).

Fixed: the SD blocks of EV3-1 and EV3-4 were left out as derivable, with a typed gap saying no dispersion was printed. They are the authors' released uncertainty (Appendix Figure S4, "Error denote standard deviation"), so each is now the record's `sample_sd`: n = 2 for EV3-1 conditions 1-9 (576 records), n = 1, the conservative lower end, for the other 17 conditions and the six stress conditions (1472 records). With the diauxic SDs (3456, n = 3) that is 5504 records with an uncertainty; the 108 cAMP and Crp-carbon records have none in the release.

Fixed: the `uncertainty_sanity` exemption for a value of 0 with an SD of 0 applied to every store; it is now opt-in (`zero_dispersion_at_zero_value`) and on only for the growth store.
