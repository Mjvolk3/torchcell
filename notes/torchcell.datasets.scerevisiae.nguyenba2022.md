---
id: 4ucrlvtavslc4l16gi554qz
title: Nguyenba2022
desc: ''
updated: 1796697889078
created: 1796697889078
---

## 2026.12.07 - Loader: one record per segregant and environment

`SegregantFitnessNguyenBa2022Dataset` (`torchcell/datasets/scerevisiae/nguyenba2022.py`) stores the Dryad release of Nguyen Ba 2022 (doi:10.7554/eLife.73983, Dryad doi:10.5061/dryad.1rn8pk0vd, fetched from Zenodo record 6565864): the maximum-likelihood relative fitness and its standard error of 99,950 barcoded BY x RM segregants in 18 liquid environments.

### Record accounting

Counted on the 26 pinned files (`experiments/database/results/nguyenba2022_inventory.json`, and again by the loader's readers).

| quantity | count |
| --- | --- |
| phenotype files | 18 |
| rows per file | 99,950 |
| released rows | 1,799,100 |
| rows printed `nan` for fitness and standard error, not stored | 38,627 |
| stored records | 1,760,473 |
| strains with a genotype row (`geno_data_1..5`) | 99,950 of 99,950 |
| posteriors per genotype row | 41,594 |

The 38,627 rows are not withdrawn measurements: the release has no value in them. README: "not infer fitness is coded as 'nan'." Each file's closing line `Individuals with phenotypes: <n>` equals its count of finite rows, and the loader refuses a file where it does not.

### Schema placement

No schema change. `SegregantGrowthExperiment` with `SegregantGenotype` (the Bloom 2019 pair) and `EnvironmentResponsePhenotype` with `MeasurementType.relative_fitness` and `AssayType.pooled_competitive_growth_barcode` (the Hale 2024 pair). The genotype encoding is N'Guessan 2025's, which reads the same Dryad genotype files as its reference panel: runs of constant called parent and constant P(called parent) on a 0.05 grid, same cross label and `segregant_id`, so a strain's mosaic is equal in both datasets.

### Open points for review

- Suloctidil, guanidinium chloride and lithium acetate have no row in `compound_identity_table.json`; their compounds carry the resolver's typed `inchikey` gap (`deferred_pending_source_review`). A curation pass adding the three rows closes it.
- The paper prints no recipe for its SD, for the `ynb` medium beyond its ingredients, or for molasses. Each is a loader-local `Media` stating only what Table 1 and its legend state; molasses stores `is_synthetic` as a typed gap.
- `segregant_info.txt` gives each strain's batch, set, plate, well and two barcodes. No schema field holds them; they stay in the pinned file keyed by `Number`, which is every record's `segregant_id`.
- The BYref and RMref parental reference lineages were phenotyped in every assay and are not in the Dryad files.
- The released decimals carry 19 or more significant digits; the stored value is the nearest float64.

### Store size estimate

A trial store of the first 300 strains of the real release (4,684 records, mean 907 haplotype blocks per strain) takes 32,262,618 bytes of `processed/` (`du -sb`), 6,888 bytes per record, so 1,760,473 records come to about 12.1 GB. Script: scratch `slice_build.py` (a truncated copy of the release; not committed, because it writes files that fail the pins by construction).
