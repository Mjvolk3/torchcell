---
id: w47xrghje4kxn5onwed7d34
title: Grossbach2022
desc: ''
updated: 1796057050510
created: 1796057050510
---

## 2026.11.30 - Loader written: five stores, one per trait sheet

Grossbach et al. 2022, Mol Syst Biol 18:e10712, doi 10.15252/msb.202110712, citation key `grossbachImpactGenomicVariation2022` (the only key for this DOI; its raw mirror holds the Expanded View files read from Europe PMC, `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9109056/supplementaryFiles`). Loader `torchcell/datasets/scerevisiae/grossbach2022.py`, tests `tests/torchcell/datasets/scerevisiae/test_grossbach2022.py`, schema-change record `database/schema_changes/2026-11-30-grossbach2022-segregant-multiomics-leaves.json` (issues #1298, #1299).

### Classes and counts (built from the pinned mirror, 2026-11-30)

| class | sheet | released (traits x cultures) | NA cells | records | stored values | stored NA gaps | held out (cultures, measured, NA) |
|---|---|---|---|---|---|---|---|
| `TranscriptomeGrossbach2022Dataset` | transcriptome | 5,429 x 150 = 814,350 | 0 | 150 | 814,350 | 0 | 0, 0, 0 |
| `ProteomeGrossbach2022Dataset` | proteome | 1,862 x 170 = 316,540 | 4,813 | 161 | 295,183 | 4,599 | 9, 16,544, 214 |
| `PhosphoproteomeGrossbach2022Dataset` | phosphopeptides | 2,116 x 169 = 357,604 | 8,531 | 160 | 330,590 | 7,970 | 9, 18,483, 561 |
| `ProteinResidualGrossbach2022Dataset` | protein residuals | 1,857 x 150 = 278,550 | 4,343 | 150 | 274,207 | 4,343 | 0, 0, 0 |
| `PhosphoResidualGrossbach2022Dataset` | phosphoresiduals | 879 x 150 = 131,850 | 4,346 | 150 | 127,504 | 4,346 | 0, 0, 0 |

771 records. Every released cell is either a stored value, a stored per-key `NA` gap, or a cell of a held-out culture; the build writes `preprocess/ledger.json` and refuses when the partition or the pinned counts differ.

Held out (no `fullGenotype` column, so no `SegregantGenotype` can be stated): LG35 7.6.c, LG69 10.4.d, LG137 23.4.d, LG170 2.7.d, LG180 RM11-1b, LG183 BY4724, LG195 RM11-1b, LG196 RM11-1-1, LG203 RM11-1-1, in both the proteome and phosphopeptide sheets. Ten metadata cultures (LG153, LG161, LG205, LG206, LG28, LG32, LG33, LG36, LG48, LG88) appear in no trait sheet and carry no measurement.

### Decisions

- Schema (additive): `RNASeqLogExpressionPhenotype` (rlog log2, no TPM, #1299), `PhosphopeptideAbundancePhenotype` with a typed `Phosphopeptide` per released trait (#1298), `MolecularTraitResidualPhenotype` with typed `MolecularLayer` sides, and four segregant experiment pairs; the proteome reuses `ProteinAbundancePhenotype`. The unions gain the new members, which stales 22 served datasets (rebuild scope `full_kg_rebuild`, as for every earlier union addition).
- Genotype from `fullGenotype` (25,590 polymorphisms), NA calls skipped, round trip asserted. It agrees with `mappingGenotype` at 2,571,236 of 2,571,358 co-called cells (122 differ); 2,624 polymorphisms lie outside every mapping region.
- Residual sheets are per culture in the release, though the Methods say residuals "were averaged per strain"; the release is stored.
- Reference: per-trait mean of the six BY4716 cultures of the sheet (SE and n on the proteome reference).
- Environment: the in-house S.D. recipe (18 components with doses), 30 C; the oxygen regime is a typed gap (the Methods name no vessel or shaking).

### Open for the next stages

- Adapter: graph node classes for the three new leaves and their projection (`test_phenotype_classes_and_node_classes_are_in_bijection` fails until then), the dataset-to-adapter map, and the verification runner (`test_the_registry_and_the_maps_hold_the_same_dataset_classes_but_one` fails until then).
- The schema-change record's `pr` is null until the PR is open.

## 2026.11.30 - Registration

Each of the five classes now declares its own `__init__` with the store's root as the `root` default (the build CLI reads that default; the base class's `None` would have resolved to `$DATA_ROOT/None`). `verify_build(dataset_root, data_root)` dispatches on the root's basename to [[torchcell.verification.segregant_multiomics]] through `runners.verify_segregant_multiomics_dataset`, and refuses a root that is none of the five stores. Served through [[torchcell.adapters.grossbach2022_adapter]].

## Build verification (dev store, 2026-11-30)

Stored records: transcriptome 150, proteome 161, phosphoproteome 160, protein_residual 150, phospho_residual 150.
Proteome and phosphoproteome differ from released cultures (170, 169) by 9 held-out cultures each (strains with no released fullGenotype; listed in the ledger). All gate rules pass.

| Level | Rule | Result (all five stores) |
|---|---|---|
| L0 | structural | all records validate |
| L1 | count, culture_uniqueness, held_out_partition, ledger_balance, provenance_gaps | pass; counts as above |
| L1 | canonical_gene_names | report, no gene perturbations |
| L2 | uncertainty_sanity, value_fidelity, trait_identity, mosaic_round_trip | pass; values equal released exactly |
| L3 | compound/media identity, media_membership, reference_mean, measurement_typed, parent_orientation, sourced_values | pass |
| L4 | parents_pinned, gene_containment_sgd | report; containment 1.0 except proteome 1861/1862 (0.9995, finding only) |
