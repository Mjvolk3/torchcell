---
id: rbrfkbmx56tpnmnu0ertyc5
title: Vanbrempt2022
desc: ''
updated: 1796786690070
created: 1796786690070
---

## 2026.12.08 - What the release is and what the two stores hold

Van Brempt et al. 2022 (`10.1186/s12934-022-01775-8`, PMC8962593) release
Additional file 1: Table S1: 35 library strains of a combinatorial naringenin pathway
in *E. coli* MG1655 (genomic *Bacillus subtilis* sigma B) carrying the pSynSens1.100
biosensor, each with four promoters (`P_B1`..`P_B10`), four isozyme coding sequences,
a UPLC naringenin titer in mg/L and a biosensor `Fluo/OD600` in arbitrary units, `n = 1`.

| | released rows | stored records | difference |
| --- | --- | --- | --- |
| `NaringeninTiterVanBrempt2022Dataset` | 35 | 34 | 1 held out |
| `NaringeninBiosensorVanBrempt2022Dataset` | 35 | 34 | 1 held out |

The one held-out row is strain 232, whose chalcone-synthase coding sequence reads `NA`
("NA: not applicable, failed sequencing"; "For one out of the 35 observations,
sequencing was unsuccessful."). One of the four perturbations of that record has no
stated identity, and a typed gap never stands in for the identity of a perturbation
(constitution principle 2), so the row is counted and quoted in each store's
`preprocess/build_accounting.json` and stored nowhere. The authors themselves modeled
34 observations.

## 2026.12.08 - What the source measures that no record holds (review stage)

Counted against the pinned mirror, with the reason for each:

| what | count | why no record holds it |
| --- | --- | --- |
| screened colonies with no released number | 155 of 190 | "190 colonies was screened on a microtiter plate (MTP)- scale"; only the 35 selected strains are printed in Table S1, the rest are the sorted curve of Fig. 3A, an image |
| Fig. 7 re-characterization (strains 135, 220, 133, NarRef, Top10.1 to Top10.6, two media) | 1 panel, 3 numbers in prose | a second experiment at another scale whose per-strain values are figure bars; the Results print only strain 135 (16.12 +- 1.76 mg/L, n = 5), Top10.4 (24.24 +- 1.45) and Top10.5 (26.18 +- 0.96), so a store of it would hold three strains and guess the rest |
| 1.5 L batch fermentation | 1 run | one titer in prose (286 mg/L in 26 h) for one strain in a third culture format, no released time series |
| Additional file 1: Fig. S1 biosensor dose-response | 1 curve, n = 5 | figure image, no per-point numbers |
| Fig. 6 predicted titers, Table S3 ANN frequencies | 12 rows, 11 rows | model output, not measurements |
| Table S1 titer footnote "a" on strain 135 | 1 cell | kept in `preprocess/released_rows.csv` as the verbatim cell `27.0 a`; a suspicion is not a withdrawal, so the value is stored |

Each line is also a note in both stores' `preprocess/build_accounting.json`, and the two
prose sentences are pinned as `_Q_RECHARACTERIZATION` and `_Q_TOP10_TITERS`, checked
verbatim against `paper.md` on every build.

## 2026.12.08 - Decisions worth remembering

- The two columns are two physical measurements of ONE culture, so they are two stores:
  `ProductTiterExperiment` (stored in `ug/mL`, since 1 mg/L IS 1 ug/mL) and
  `BiosensorFluorescenceExperiment` (arbitrary units, no calibration is published).
- The reference of both stores is the platform strain of the same screen, for which the
  release prints no number in either column, so both reference phenotypes carry a typed
  absence: `titer=None` (the #788 contract) and `biosensor_signal=None` (the same
  contract, added to `BiosensorFluorescencePhenotype` on this branch).
- The library strain label travels on the gene-addition leaves as
  `HeterologousPathwayPerturbation.strain_id`, added on this branch so a combinatorial
  library keeps the released identity the paper argues about by name (strains 135, 220,
  133 of Fig. 7).
- The Results state a titer range of "1.52 to 27.03 mg/L" while Table S1 prints one
  decimal and a lowest value of `1.4`. Table S1's numbers are the per-strain release and
  are what is stored; the prose range is recorded in the accounting and stored nowhere.
- Strain 135's titer carries the footnote "a Suspected biological outlier based on
  further characterization". A suspicion is not a withdrawal: the value is stored.
- No antibiotic is a medium component; the Methods name the three stocks without saying
  which were in the screening medium.
- The Additional file prints every Table S1 fragment twice, in the `mc:Choice` and
  `mc:Fallback` branches of one text box. `read_si_tables` asserts the two copies are
  identical and reads one; the duplication is a Word rendering artifact.

## Dev build verification (L0-L4)

Stores: `naringenin_titer_vanbrempt2022` and `naringenin_biosensor_vanbrempt2022`, 34 records each (35 released rows; strain 232 held out, failed sequencing, 'NA' coding sequence). Reports written by `runners.run_pathway_library`.

| Level | Rule | Titer | Biosensor | Kind |
|---|---|---|---|---|
| L0 | structural | 34 validated | 34 validated | gate |
| L1 | count | 34 of 34 | 34 of 34 | gate |
| L2 | value_fidelity | 34 checked | 34 checked | gate |
| L3 | units as released (ug/mL; Fluo/OD600 a.u.) | pass | pass | gate |
| L3 | single culture carries typed gaps, no zero SD | pass | pass | gate |
| L3 | platform reference is a typed gap | pass | pass | gate |
| L4 | every value rejoins its Table S1 row | 34 agree within 1e-06 | 34 agree within 1e-06 | gate |
| L4 | genome-reference containment | not applicable (pathway cassettes only, no host gene) | not applicable | finding only |

## 2026.12.08 - Independent review

Re-read Table S1 from `si/si1.docx` with a separate stdlib parser (70 Promoter rows,
35 distinct strains, three fragments) and compared it cell by cell with both rebuilt
stores: 35 released rows, 34 stored records per store, one held-out row (strain 232),
every stored titer and Fluo/OD600 equal to its printed cell (sums 310.3 mg/L and
57661 a.u. over the 34 stored strains), every (CDS, promoter) pair in its released
pairing, every record exactly four cassettes. The test fixture's `RELEASED_ROWS` was
checked against the docx row for row and agrees. Three quotes were re-opened in the
pinned bytes (`_Q_TITER_RANGE`, `_Q_MEDIUM_853`, `_Q_UPLC`) and `verify_quotes()`
re-reads all 23 paper quotes and 3 Additional file quotes from the pinned sha256s.

Fixed in review: the module docstring and the two `runners.py` provenance pages each
carried a different, unsourced journal article number ("21:46" and "21:65"); the
volume and article number are not in `paper.md`, so both now cite the journal and the
DOI only. Added the accounting of what the source measures and no record holds (the
table above), with two new pinned quotes, and rebuilt both stores under slurm (jobs
8911 and 8912, `--retire-existing --verify`) so `build_accounting.json` carries it.
