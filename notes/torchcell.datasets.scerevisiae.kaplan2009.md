---
id: qgbn3eny55g8h5jin4f4df0
title: Kaplan2009
desc: ''
updated: 1796997663473
created: 1796997663473
---

## 2026.12.11 - Loader for the Kaplan 2009 MNase nucleosome maps

Kaplan et al. 2009 (doi 10.1038/nature07667, GEO GSE13622), citation key `kaplanDNAencodedNucleosomeOrganization2009`. Loader: `torchcell/datasets/scerevisiae/kaplan2009.py`. Tests: `tests/torchcell/datasets/scerevisiae/test_kaplan2009.py`.

### Released against stored

| store | released tables | released rows | stored records | stored rows | withheld |
|---|---|---|---|---|---|
| `MnaseNucleosomeOccupancyKaplan2009Dataset` | 4 normalized tracks | 43,199,162 | 4 | 43,199,162 | 0 |
| `MnaseMappedFragmentKaplan2009Dataset` | 15 replicate mapped-read tables | 32,950,627 | 15 | 32,950,627 | 0 |
| total | 19 | 76,149,789 | 19 | 76,149,789 | 0 |

One record is one released table (the Brogaard 2012 precedent). Counted by the `data`-marked tests, which parse all 19 tables out of the raw mirror against their pinned row counts.

Not stored: the four `GSM35149x_SRA_README.txt.gz` files (15 lines in all, replicate label to SRA run accession, no measurement).

### Schema

Two additive sibling leaves of the nucleosome-position family, issue #1630, record `database/schema_changes/2026-12-11-mnase-nucleosome-occupancy-and-mapped-fragment-phenotypes.json`:

- `MnaseNucleosomeOccupancyPhenotype` holds a track as `OccupancyRun` (a `ReleasedLocus` with one value per consecutive position). The four tracks are 823, 772, 783 and 780 runs.
- `MnaseMappedFragmentPhenotype` holds a replicate table as one `MappedFragmentBlock` per chromosome, three verbatim columns.
- `ChromatinPreparation` (`native`, `formaldehyde_crosslinked`, `reconstituted`) states how the digested chromatin came to be.

### Decisions to review

- **In vitro sample.** Stored, not held out. Its genome is the YLC8 genomic DNA (genotype string on S288C, no typed allele, since the paper prints markers with no allele numbers); its medium is a typed gap because the medium the YLC8 cells grew in before DNA purification is not stated; the reconstitution with chicken erythrocyte histone octamer is `ChromatinPreparation.reconstituted`. The histone source and the dialysis have no typed field and stay in the quotes.
- **YLC8 ploidy.** Stored as haploid on the single printed mating type (MATa); the paper does not use the word.
- **Coordinate order.** Every mapped-read row has `End - Start` of 146 or -146, about half each. The release prints no strand and does not define the order, so both columns are stored as printed and no strand is derived.
- **Fragment length.** GEO states an extension to "the average fragment length in the experiment (140-170 bp)"; the tables print one length for all fifteen replicates.
- **Growth phase.** `exponential` for YPD only ("log-phase cells grown in rich medium (YPD"); the sentence does not attach it to the galactose and ethanol cultures.
- **In vivo strain.** BY4741 comes from the GEO sample records; the paper names no in vivo strain.
- **Carbon-source percent.** 2% galactose and 2.8% ethanol are printed with no w/v or v/v basis and stored as a basis-free percent.

### Store size estimate

`experiments/database/scripts/kaplan2009_store_size_estimate.py --rows 200000` builds slice stores from the first 200,000 rows of each table and scales bytes per row (`du -sb` of the processed directory) to the release:

| store | slice bytes | bytes per row | estimate |
|---|---|---|---|
| `MnaseNucleosomeOccupancyKaplan2009Dataset` | 7,322,074 | 9.15 | 0.40 GB |
| `MnaseMappedFragmentKaplan2009Dataset` | 34,626,010 | 11.54 | 0.38 GB |

## 2026.12.11 - Registration: graph classes, adapters, verifier family

### Graph

Two node classes in `biocypher/config/torchcell_schema_config.yaml`, both under `phenotypic feature` and both sources of `phenotype member of`:

- `mnase nucleosome occupancy phenotype`: `genome_build`, `chromatin_preparations`, `track_ref`, `n_samples`.
- `mnase mapped fragment phenotype`: `genome_build`, `chromatin_preparation`, `replicate_id`, `fragment_ref`.

The rows are not node properties. A track is about 10.8 million values and a replicate table 2 to 3 million rows; the full typed phenotype is already in the Experiment blob, so the node carries the `ArtifactRef` of the released file and the fields a query filters on. This differs from `nucleosome position phenotype` (Brogaard 2012), which carries its calls as a JSON string: a call list is at most 351,264 rows.

Adapters: `MnaseNucleosomeOccupancyKaplan2009Adapter` and `MnaseMappedFragmentKaplan2009Adapter` in `torchcell/adapters/kaplan2009_adapter.py`, 14 node and 12 edge methods each (no perturbation node, no environment perturbation).

### Verification

New family `MNASE_NUCLEOSOME_DATASETS` in `torchcell/verification/runners.py`, verifier `torchcell/verification/mnase_nucleosome.py`. The nucleosome-position family did not fit: its rules are about called centers and their two scores. The verifier streams the records (one record and one released table in memory at a time) and re-reads every released table with its own line reader.

| level | rule | tracks | replicates |
|---|---|---|---|
| L0 | `structural` | yes | yes |
| L1 | `count` (4, 15) | yes | yes |
| L1 | `one_record_per_released_table` | yes | yes |
| L1 | `row_count` against the pinned released rows | yes | yes |
| L1 | `provenance_gaps` census | yes | yes |
| L2 | `value_fidelity` | finite | count at least 1, no negative coordinate |
| L2 | `released_rows`, every row and column in release order | yes | yes |
| L3 | `table_is_described` | yes | yes |
| L3 | `reference_is_gapped` | yes | yes |
| L3 | `runs_are_maximal_and_ascending` | yes | no |
| L4 | `track_is_centered_on_zero`, bound 0.01 | yes | no |
| L4 | `fragment_span_is_constant`, 146 bp inside the stated 140 to 170 bp | no | yes |

No rule consults a genome. The two L4 bounds were measured on the 19 released files in the raw mirror before they were pinned: track means -0.0021 (in vitro), -0.0044 (YPD), -0.0038 (YPGal), -0.0043 (YPEtOH); `End - Start` is 146 or -146 on every one of the 32,950,627 replicate rows. The track positions ascend strictly within each of 16 chromosomes in all four tracks. The stores are not built yet, so this table is the rule set and not a verdict.

## 2026.12.11 - Dev store build and verification

Built under slurm with `--retire-existing --verify` (jobs 9253 tracks, 9254 replicates); both ended `VERIFY OUTCOME: passed`. Every rule below is gate class and passed; no genome-reference rule is involved.

| level | rule | tracks (4 records) | replicates (15 records) |
|---|---|---|---|
| L0 | `structural` | 4 validated | 15 validated |
| L1 | `count` | 4 of 4 | 15 of 15 |
| L1 | `one_record_per_released_table` | pass | pass |
| L1 | `row_count` | 43,199,162 rows, as released | 32,950,627 rows, as released |
| L1 | `provenance_gaps` | none | none |
| L2 | `value_fidelity` | pass | pass |
| L2 | `released_rows` | all rows equal, in order | all rows equal, in order |
| L3 | `table_is_described`, `reference_is_gapped` | pass | pass |
| L3 | `runs_are_maximal_and_ascending` | 3158 runs | not applicable |
| L3 | `provenance_audit` | all quotes found | all quotes found |
| L4 | `track_is_centered_on_zero` | largest absolute mean 0.00442 (bound 0.01) | not applicable |
| L4 | `fragment_span_is_constant` | not applicable | every row 146 bp |

Reports: `$DATA_ROOT/data/torchcell/mnase_nucleosome_occupancy_kaplan2009/preprocess/verification_report.json` and `$DATA_ROOT/data/torchcell/mnase_mapped_fragment_kaplan2009/preprocess/verification_report.json`.

## 2026.12.11 - Independent review

- Recount from the raw mirror (`zcat | awk`, header excluded): the 4 normalized tracks hold 43,199,162 rows and the 15 replicate tables 32,950,627, every row with the header's column count and no blank line. Both equal the pins and the stored rows; no released row is held out. The 4 `SRA_README` files (no measurement) are the only released files not stored.
- Every value in the tracks parses as a number; 223 are printed in scientific notation (`-4.999e-05`) and are stored as the same float. Positions ascend strictly within each of 16 chromosomes in all four tracks.
- All 22 `SOURCED_VALUES` quotes read back verbatim, each once, from their sha256-pinned file (paper OCR and the four GEO records).
- Fixed: the in vivo cultures are "prepared ... as described previously<sup>5</sup>" (Segal et al. 2006, Nature 442:772-778; GSM351492 defers the same way), which is not in the mirror. Temperature and aerobicity on the YPD, YPGal and YPEtOH records are now `deferred_pending_source_review` with `resolve_with` Segal 2006 (doi 10.1038/nature04979) instead of `not_reported_by_primary`. The in vitro sample's DNA came from cells grown by uncited "standard methods", so its two gaps stay `not_reported_by_primary`.
- Rebuilt under slurm with `--retire-existing --verify` (jobs 9255 tracks, 9256 replicates): both `VERIFY OUTCOME: passed`, row counts unchanged.
- `python -m torchcell.onboarding register --check` with both dataset classes changes nothing.
