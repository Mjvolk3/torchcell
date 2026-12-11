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

## 2026.12.11 - Review: release accounting, held-out strains and flagged values

Independent recount from the pinned raw files (`code_release/` at `add64318`), compared with the three dev LMDBs (entries counted from `processed/lmdb`):

| Store | Strains | Traits | Slots | Released values | Stored records | Held out |
|---|---|---|---|---|---|---|
| Diploid mosaic (`phenos.RData` `Lpheno`) | 384 | 16 | 13056 | 11134 | 11134 | 0 |
| Segregant (`phenos.RData` `Spheno`) | 768 | 19 | 22272 | 20387 | 20124 | 263 values of 8 segregants |
| Fine mapping (`Lphenos.RData`) | 384 | 9 | 7680 | 6733 | 6261 | 472 values of 26 lines |

Slots minus released values are `NA` entries (colonies removed in image processing), not measurements. Stored values were spot-checked against the raw vectors for `BY-A2-1`, `RM-G8-3`, `A01_01`, `A10_40`, `by-1-a3-2-1` and `rm-1-g8-2-1` (manganese sulfate 10 mM and YPD, every replicate slot): equal to the last bit, `replicate_id` equal to the slot position.

### Held-out strains

- **Segregants (8: `A01_78`, `A03_96`, `A05_32`, `A05_46`, `A05_51`, `A05_52`, `A05_58`, `A06_74`; 263 values).** No row in `1000BYxRM_with_names.RData`, the segregant genotype file the release names. The authors' own mapping code drops the same 8 (`full_panel_mapping.R`: "might as well ignore segregants that never have a phenotype", which keeps only the genotyped rows). Follow-up: `A03_96`, `A05_51` and `A05_52` have genotypes in Bloom 2019 `genotype_A.tsv.gz`, and `A05_51` also in Bloom 2013 `BYxRM_GenoData.txt` (both in the raw mirror). Storing them would join another release's genotype on a different marker set into this store, against the authors' own exclusion; not done.
- **Fine-mapping lines (26; 472 values).** No column in `LOH.384.BYxRM.fm.w.Sanger.RData`. SI: "Analysis was carried out on 358 lines with genotypes that passed quality control filters." `processGenotypes_fm.R` removes 19 lines by coverage and call-count filters ("# down to 365") and 7 more after Sanger re-genotyping ("# down to 358"). Those 7 (`by-1-a3-1-7`, `by-1-b3-1-13`, `by-2-b3-2-9`, `by-3-b3-1-10`, `rm-1-g8-2-12`, `rm-1-g8-2-3`, `rm-3-g8-4-16`; 140 values) keep 13-marker Sanger calls near PMR1 in `fm_hand_annot_sanger.csv` and `calls_v3_for_R.csv`, which the authors excluded from the genotype matrix: an author exclusion of the genotype, so no record.

The test `test_release_row_and_value_counts_match_the_pins` pins these names against the mirror.

### Flagged for review (values the source does not fully state)

- The SI lists "6 mM copper sulfate" and "0.1% sodium dodecyl sulfate"; the released trait names carry more doses (fine-mapping copper `6.45mM`; SDS `0.05%`, `0.10%`, `0.15%`; manganese `2mM`, `4mM`; neomycin `5 mg/ml`; `YNB`, `YNB_pH8`). The trait name is stored.
- The compound-plate base medium is not stated in this paper: the SI defers the phenotyping protocol to its reference 31 (Bloom 2015, Nat. Commun. 6, 8712), which is not in the mirror. YPD is a documented representative, from "growth at 15C or 30C on YPD". `lactate;` and `trehalose;` are YP plus 2% of that carbon source, the YP base again a representative.
- The plate temperature of the compound traits is 30 C, a representative from the same sentence; `Temperature` carries no provenance field.
- Bare percentages (DMSO, SDS) are stored as `percent`; neomycin mg/ml as ug/mL.
- Which hybrid (YLK3219 or YLK3220) a line derives from is not a released column; `hybrid_background` is the SI's construction sentence for both.
- The six `noplasmid` lines are in the fine-mapping panel and are stored; the full panel has no `noplasmid` line, and every full-panel line matches a `cut_sites.csv` group (5 groups of the 100 have no line).
