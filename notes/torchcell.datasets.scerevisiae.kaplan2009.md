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
