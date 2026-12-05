---
id: l4j8f51amzhzsffdtr398ri
title: Bloom2013
desc: ''
updated: 1796484912858
created: 1796484912858
---

## 2026.12.05 - Loader for the 1,008 BYxRM segregants

Loader: `torchcell/datasets/scerevisiae/bloom2013.py`, class
`SegregantGrowthBloom2013Dataset`. Tests:
`tests/torchcell/datasets/scerevisiae/test_bloom2013.py`. Raw mirror:
`$DATA_ROOT/torchcell-raw/bloomFindingSourcesMissing2013/`.

### Release and record counts

Counted from the pinned files by `check_release` on every build, and by
`test_release_holds_87456_replicate_values_behind_43946_means` against the mirror.

| file | what it holds | count |
|---|---|---|
| `data/pheno_raw.Rdata` | replicate slots, 46 traits | 96,745 |
| `data/pheno_raw.Rdata` | slots holding a value (stored, one record each) | 87,456 |
| `data/pheno_raw.Rdata` | `NA` slots (missing data, no measurement) | 9,289 |
| `data/BYxRM_PhenoData.txt` | per-segregant means, 1,008 by 46 | 43,946 values, 2,422 `NA` |
| `data/BYxRM_GenoData.txt` | calls, 11,623 markers by 1,008 segregants | 11,715,984 |

The mean table is not stored as a second set of records. Every mean equals the mean of
that segregant's stored replicates (largest absolute difference 5.3e-14 over 43,946
values) and every `NA` mean is a segregant with no replicate value. The two per-trait
segregant counts of Supplementary Table 1 (at least one, at least two replicate
measurements) match the replicate file on all 46 rows, which is what ties the table's
rows to the data columns.

### Open points for review

- **Trait 22 is named two ways.** `BYxRM_PhenoData.txt`, `pheno_raw.Rdata` and
  Supplementary Table 2 write `Magnesium_Sulfate`; Supplementary Tables 1 and 3 write
  `Manganese_Sulfate` (10 mM) for the same row (1,006 and 919 segregants in both). The
  loader types the compound as manganese sulfate, the name in the only table that
  states a dose, and keeps the released column name in `units`.
- **SDS dose.** The Supplementary Table 1 cell holds 0.1 under a percent number format,
  so it displays 10%. Stored as displayed (10 percent); 0.1% is the likelier bench
  value and the source does not settle it.
- **Carbon-source plates.** Ethanol, galactose, lactate, lactose, maltose, mannose,
  raffinose, trehalose and xylose (each 2%) are typed as YP plus that carbon source. The
  paper states only "media (YPD or YNB)"; the YP base is a documented representative,
  supported by `plateGrowth.R` grouping every non-YNB plate with the YPD controls.
- **YNB plates.** Carbon source, nitrogen source and agar are not stated and are not
  entered.
- **Control medium of a residual.** Not a released column: YNB for `YNB:ph3` and
  `YNB:ph8`, YPD for the other 42 residual traits, from the same code line. The released
  script shows the YPD branch only.
- **Copper.** Supplementary Table 1 names the trait `Copper` (6 mM) with no salt; stored
  as copper.
- **Parents.** Both are "derived from" their named strains. BY is pinned to the SGD
  S288C reference sequence and RM to the RM11-1a assembly of the 1011 collection
  (Peter id AAA), the pins Bloom 2019 uses.

### Store size estimate

A 20-segregant slice of the pinned release (script in the onboarding scratch directory,
`slice_build.py`) wrote 1,836 records in 7,272,922 bytes of `processed/`, 3,961 bytes
per record. For 87,456 records that is about 0.35 GB.

## 2026.12.05 - Dev store build and L0-L4 verification

Slurm job 8528 built `SegregantGrowthBloom2013Dataset` with `--retire-existing --verify`: 87,456 records (46 traits, one record per released replicate value), 322 MB, 6,220 genes, 4 references. Store: `/scratch/projects/torchcell-scratch/data/torchcell/segregant_growth_bloom2013`. Report: `preprocess/verification_report.json`. Verdict PASS.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 87,456 records validated |
| L1 | count | observed 87,456, expected 87,456 |
| L1 | pair_uniqueness | 87,456 unique (segregant, trait, replicate) |
| L1 | trait_counts | 46 traits, one record per released replicate value |
| L1 | segregant_coverage | 1,007 stored segregants; 1,007 of 1,008 genotyped have a released value |
| L1 | provenance_gaps | 97,601 documented gaps; deferred field inchikey |
| L2 | uncertainty_sanity | 0 labeled uncertainties, none zero |
| L2 | value_fidelity | 87,456 values equal released replicate slots |
| L2 | replicate_means | 43,946 released means match stored replicates (max diff 5.68e-14) |
| L2 | mosaic_round_trip | 1,007 mosaics re-expand to released marker rows |
| L2 | block_invariants | n_markers sums to 11,623, cross BYxRM |
| L3 | compound_identity, media_compound_identity, media_membership | ok |
| L3 | measurement_partition | 44 residual + 2 absolute traits (YNB, YPD) |
| L3 | reference_zero, conditions_documented, sourced_values | ok (60 sourced values audited) |
| L4 (finding) | canonical_gene_names | no gene perturbations to check |
| L4 (finding) | parents_pinned | RM parent resolves in 1011 assembly; BY is S288C |
| L4 (finding) | marker_reference | 0.367 of 2,000 sampled markers carry the S288C base as ref (threshold 0.95); reported, not gated |
| L4 (finding) | gene_containment_sgd | 1.000 of 6,220 spanned genes in S288C |

The one genotyped segregant with no released value is not stored (no measurement to record).

## 2026.12.05 - Independent review

Numbers below come from `experiments/database/scripts/bloom2013_review_checks.py`
(raw mirror, the SGD R64-4-1 FASTA and the Bloom 2019 `phenotypes.tsv.gz`), and the
store count from the LMDB itself (`lmdb.stat()["entries"]`).

### Counts

| what | count |
|---|---|
| replicate slots in `pheno_raw.Rdata` (46 traits) | 96,745 |
| slots holding a value (released measurements) | 87,456 |
| `NA` slots (no measurement) | 9,289 |
| records in the dev store LMDB | 87,456 |
| genotyped segregants / segregants with at least one value | 1,008 / 1,007 |

Released measurements equal stored records; no measurement is dropped. The `NA` slots
are values the authors' own processing set to missing (`plateGrowth.R` lines 214 and
230 write `NA` for control-plate colonies below size 11 and for plate edges with a
significant edge effect), so they hold no measurement to store. Segregant `A09_65` is
genotyped but every one of its slots is `NA`, so it has no record.

### Quotes

Every `SOURCED` quote was re-read against its pinned source: the ten `paper.md` quotes
and the two `data/data.shtml` quotes are verbatim substrings; the two R code quotes are
`plate_growth/plateGrowth.R` line 240 and `plate_growth/plateGrowthFx.R` line 588 of
`code/R_code.zip`. `paper.md` sha256 matches `PAPER_MD_SHA256`.

### Finding: marker coordinates are not R64 coordinates

The L4 `marker_reference` finding (0.367 of 2,000 sampled markers) holds on all 11,623
markers: the released ref allele is the R64 base at the released position for 0.3626
of them (0.3277 and 0.3478 at a one-base shift either way). The genome-wide position in
each marker name gives each chromosome's start offset, and these trail the R64
cumulative lengths by 0 (chr01), 10 (chr02), 57 (chr11) and 425 bp (chr16); the implied
chr01 length is 230,208 bp against R64's 230,218. The release positions are therefore
on an earlier S288C assembly than R64, which the paper does not name ("Reads were
aligned to the S288C reference genome"). The blocks store the released positions
verbatim; the offset matters only downstream (gene-set spans, any join of a block to
R64 features) and is a follow-up for that layer, not a loader change. Bloom 2019's
markers, by contrast, match R64 at 0.9924.

### Finding: 912 segregants are shared with Bloom 2019

912 of the 1,008 segregant ids (`A01_01` ...) are also in Bloom 2019's
`phenotypes.tsv.gz`. The phenotypes are independent measurements: no cell is equal
across any of the 40 x 46 trait-column pairs (0 of 1,596,200 compared cells), so G4's
pass by content stands and nothing here duplicates a served record. The two stores
carry separate `SegregantGenotype` mosaics for the same physical segregant (different
marker sets), which a downstream join by `segregant_id` can link.

The same overlap supports typing trait 22 as manganese sulfate: Bloom 2019's
`Manganese_Sulfate;;1` correlates at r = 0.725 with this release's `Magnesium_Sulfate`
column, while Bloom 2019's `Magnesium_Chloride;;1` correlates at r = -0.13 with it.
The released column name stays verbatim in `units`.

### Rules checked

No record is filtered, collapsed or deduplicated; no annotation or synonym table is
read in `process()` (the genome is read only by `compute_gene_set`, after the records
exist); every non-column schema value is a `SourcedValue` or a `ProvenanceGap`; tests
assert exact counts and named values (mirror test pins 87,456 values, 43,946 means,
A01_01's YPD slot 2 = 25.611686734784236). Tests: 233 passed, 2 skipped (need
`--data`); strict mypy clean on the 13 changed files; line coverage 100% on the loader
and adapter, 98% on the verifier.
