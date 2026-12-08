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

## 2026.12.08 - Dev store build and L0-L4 verification

Slurm job 8827 (`--retire-existing --verify`), COMPLETED. First attempt (job 8826) failed because the release prints float noise in the haplotype posteriors (strain 4833 of `geno_data_1.txt.gz` holds 1.00000000001 at 61 columns); the range check now allows 1e-6 and the value is stored as released. Released rows 1,799,100; stored records 1,760,473; not stored 38,627 rows with a nan fitness (no fitness released). `processed/` is 9.6 GB (estimate 12.1 GB).

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | pass, 1,760,473 records validate as SegregantGrowthExperiment |
| L1 | count | gate | pass, 1,760,473 stored vs 1,760,473 expected (38,627 nan rows not stored) |
| L1 | pair_uniqueness | gate | pass |
| L1 | condition_counts | gate | pass, 18 conditions |
| L1 | strain_membership | gate | pass, 99,704 strains in segregant_info.txt |
| L1 | provenance_gaps | gate | pass |
| L1 | canonical_gene_names | report | no gene perturbations to check |
| L2 | uncertainty_sanity | gate | pass |
| L2 | value_fidelity | gate | pass, 1,760,473 records |
| L2 | mosaic_invariants | gate | pass, 99,704 mosaics over 41,594 SNPs |
| L2 | mosaic_round_trip | gate | pass, 99 of 100 re-read strains stored |
| L3 | compound_identity, media_compound_identity, media_membership | gate | pass |
| L3 | conditions_documented, phenotype_statement, reference_zero, sourced_values | gate | pass, 48/48 quotes |
| L4 | parents_pinned | report | pass |
| L4 | marker_reference | report | finding: 0.6500 of 2000 sampled SNPs carry the S288C base as their BY allele (threshold 0.95); a finding, not a gate |
| L4 | gene_containment_sgd | report | 6326/6326 |

## 2026.12.08 - Independent review

Reviewer recount with `experiments/database/scripts/nguyenba2022_review_recount.py` (plain string parsing of the 18 pinned phenotype files, not the loader's reader), against the dev store of slurm job 8827.

| quantity | count |
| --- | --- |
| released rows (18 files x 99,950) | 1,799,100 |
| rows with a finite fitness and standard error | 1,760,473 |
| rows printing `nan` for both values, not stored | 38,627 |
| rows with exactly one of the two values `nan` | 0 |
| stored records (`counts.json`) | 1,760,473 |
| strains with at least one stored record | 99,704 |
| strains whose 18 rows are all `nan`, so no record carries their genotype | 246 |
| stored records compared with the released decimals (42 strains, seed 0) | 740 of 740 equal |

Each file's closing `Individuals with phenotypes` line equals its finite-row count. The 246 strains have a genotype row in `geno_data_*.txt.gz` and a `segregant_info.txt` row but no phenotype in any environment; their genotypes stay in the pinned files, keyed by `Number` (the record unit is a strain measured in one environment, and the release measured them in none).

The `marker_reference` finding (0.6500 of 2,000 sampled SNPs carry the S288C base as their BY allele) is the same `SNP_list.txt` N'Guessan 2025 reads, where the coordinate audit found the released positions are `BY4742_fixed` coordinates: the BY allele is that reference's base at 41,594 of 41,594 positions and the S288C R64-4-1 base at 0.6544 ([[torchcell.datasets.scerevisiae.nguessan2025]], 2026.10.12 sections). Per the owner's rule recorded there, the blocks keep the released positions and the README's reference name; a lift to S288C is a modeling-time artifact (experiment 036), not loader logic.

Checked and found no violation: no released measurement is filtered, collapsed or deduplicated; the genome is read only by `compute_gene_set`, never to decide a record; three quotes (Table 1 rows `li` and `4NQO`, "All assays were conducted at 30 °C, except when stated otherwise.", "We performed two replicates of each assay and sampled for 49 generations (seven timepoints).") read verbatim in `paper.md` (sha256 `e17faf8d...`), and all 42 paper and 6 README quotes are substrings of the pinned bytes; tests assert exact counts and values.
