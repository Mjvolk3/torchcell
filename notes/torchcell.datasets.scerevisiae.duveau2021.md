---
id: vxhs6pzx7zvi5qhuo9p8okg
title: Duveau2021
desc: ''
updated: 1796605206918
created: 1796605206918
---

## 2026.12.06 - Dev store build and verification (L0-L4)

Built under slurm (jobs 8613, 8614, `--retire-existing --verify`); family runner `run_promoter_activity` run as job 8615. No withdrawals. Single-site: records stored equal records released (41 / 41). EMS: 93 of 97 released strains stored; 4 held out (see the review section below; this line originally read "nothing held out", which was wrong).

| Level | Check | Single-site (41 records) | EMS (93 records) |
| --- | --- | --- | --- |
| L0 | structural: records validate | pass | pass |
| L1 | count: observed vs expected | 41 / 41 | 93 / 93 |
| L1 | reading_uniqueness | pass | pass |
| L2 | value_fidelity (finite, non-negative) | pass | pass |
| L3 | units_declared | pass | pass |
| L3 | reference_is_the_control_reading | pass | pass |
| L3 | provenance_audit (verbatim quote in paper.md) | pass | pass |
| L3 | promoter_gene_is_a_locus (genome-reference, finding only) | 0 genes; 41 records carry no gene | 0 genes; 93 records carry no gene |
| L4 | genome-reference rules | findings, never gates | findings, never gates |

Reports: `$DATA_ROOT/data/torchcell/promoter_activity_{single_site,ems}_duveau2021/preprocess/verification_report.json`.

## 2026.12.06 - Independent review: a third store and the count accounting

### What the review found

- **Supplementary File 6 (`si/si11.xls`) carries a second EMS measurement that was not stored.** Its `EMS Mutants` block (columns 28-34: `Strain`, `Collection`, `Selection`, `Median Expr.`, `CV Expr.`, `SD Median Expr.`, `N rep`) reads the EMS mutants in the same flow experiment as the single-site mutants. The Data archiving paragraph deposits "FR-FCM-Z3JY for the quantifications of fluorescence in single site mutants and in the corresponding EMS mutants (Figure 2E–G)". Of the 41 rows, 39 carry a `Median Expr.` that differs from the strain's Supplementary File 2 `MEDIAN.EXPR.MEAN.EMS`; the two `YPW54` rows equal it to every released digit. Fixed: new store `PromoterActivityEmsRetestDuveau2021Dataset`.
- **The previous note said "nothing held out"; 4 EMS strains are held out.** Corrected above.
- The intergenic flanking-gene filter was a systematic-name regex; it now keeps every released name except the release's `NA`. Output is unchanged on this release (the 17 filtered cells were all `NA`).
- The File 6 header check covered 28 of the 37 released columns; it now covers all 37.

### Checked and found sound

- Registry files equal what `python -m torchcell.onboarding register` writes for the classes.
- Progenitor reading `MUT.RUN == "EXP0"` -> YPW1 agrees with File 6's released `Collection` for all 40 File 6 EMS strains (asserted in the slow retest test).
- `AA.POSITION` is a 1-based codon number: it equals `ceil(ORF.POSITION / 3)` for 1,321 of 1,325 exonic rows; stored verbatim as `codon_number`.
- No duplicate (strain, mutation) row in File 2; every strain's rows carry one expression triple.
- Quotes re-read in `paper.md` (sha256 `ac8a9b98...`): the YPD medium, 30 C culture, relative-expression, YPW1 locus and single-site host quotes are each present verbatim exactly once.

### Counts, measured from the pinned files

| Store | Released | Stored | Difference |
| --- | --- | --- | --- |
| Single-site (`si11.xls`, Supplementary File 6) | 41 rows, 41 strains | 41 | 0 |
| EMS (`si7.xls`, Supplementary File 2) | 1,844 mutation rows over 97 strains | 93 strains (1,761 mutation rows) | 4 strains, 83 rows: `YPW2109`, `YPW2197`, `YPW2223` (one `ANEUPLOIDY` row each), `YPW2100` (one `MULTIGENIC` row) |
| EMS retest (`si11.xls` EMS block + `si7.xls` genotype) | 41 rows, 40 strains (`YPW54` heads 2 rows with one reading) | 39 | 1 strain: `YPW2100` (same `MULTIGENIC` rule) |

The held-out rule is a schema gap, not an author withdrawal: no served perturbation leaf expresses a whole-chromosome duplication on a lab strain's genotype, and `VariantSiteKind` has no member for a site the release calls `MULTIGENIC`. It waits on an owner decision about an additive leaf.

### L0-L4 after the rebuild

Rebuilt under slurm with `--retire-existing --verify` at commit `a548cad83` (jobs 8617, 8618, 8619); family runner `run_promoter_activity` as job 8620.

| Level | Check | Single-site | EMS | EMS retest |
| --- | --- | --- | --- | --- |
| L0 | structural: records validate | 41 | 93 | 39 |
| L1 | count: observed vs expected | 41 / 41 | 93 / 93 | 39 / 39 |
| L1 | reading_uniqueness | pass | pass | pass |
| L2 | value_fidelity (finite, non-negative) | pass | pass | pass |
| L3 | units_declared | pass | pass | pass |
| L3 | reference_is_the_control_reading | pass | pass | pass |
| L3 | provenance_audit (15 verbatim quotes in paper.md) | pass | pass | pass |
| L3 | promoter_gene_is_a_locus (genome-reference, finding only) | 41 records carry no gene | 93 records carry no gene | 39 records carry no gene |
| L4 | genome-reference rules | findings, never gates | findings, never gates | findings, never gates |

Store sizes (`processed/`): 231,898 B, 960,986 B and 403,930 B.
