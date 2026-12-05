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
