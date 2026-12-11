---
id: 1jfcobv23ktq4hn1taezamr
title: Sadhu2016
desc: ''
updated: 1797005977667
created: 1797005977667
---

## 2026.12.11 - Dev store build and L0-L4 verification

Built under slurm (jobs 9257, 9258, 9259) with `--retire-existing --verify`. Every gate rule passed; the three level 4 genome-reference rules are `report` findings and passed as well. Reports: `$DATA_ROOT/data/torchcell/<store>/preprocess/verification_report.json`.

| Level | Rule (class) | Diploid mosaic | Fine mapping mosaic | Segregant |
|---|---|---|---|---|
| L0 | structural (gate) | 11134 valid | 6261 valid | 20124 valid |
| L1 | count (gate) | 11134 of 13056 slots; 0 held out | 6261 of 7680 slots; 472 value slots of 26 strains with no released genotype held out | 20124 of 22272 slots; 263 value slots of 8 strains with no released genotype held out |
| L1 | pair_uniqueness, trait_counts, strain_coverage, provenance_gaps (gate) | pass, 384 strains, 16 traits | pass, 358 strains, 9 traits | pass, 760 strains, 19 traits |
| L2 | value_fidelity, mosaic_round_trip, mosaic_invariants (gate) | pass, 384 mosaics of 40742 markers | pass, 358 mosaics of 40647 markers | pass, 760 mosaics of 28220 markers |
| L2 | uncertainty_sanity (gate) | pass, 0 labeled uncertainties | pass | pass |
| L3 | compound identity, media membership, conditions, phenotype statement, reference zero, sourced values (gate) | pass, 10/10 quotes | pass, 10/10 quotes | pass, 10/10 quotes |
| L4 | parents_pinned (report) | pass | pass | pass |
| L4 | marker_reference (report) | 2000/2000 | 2000/2000 | 2000/2000 |
| L4 | gene_containment_sgd (report) | 6478/6478 | 6461/6461 | 6310/6310 |

Stored records: 11134 (diploid mosaic), 6261 (fine mapping), 20124 (segregant); total 37519. Rows with no value in the release (blank slots) are not records. The rows held out are those whose strain has no released genotype (constitution principle 2).
