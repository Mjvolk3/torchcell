---
id: sjmjj89q5zstcxcwp2lo4f4
title: Rossi2021
desc: ''
updated: 1796472849151
created: 1796472849151
---

## 2026.12.05 - Loader: per-sample ChExMix binding locations

Loader `torchcell/datasets/scerevisiae/rossi2021.py`, class
`ProteinDnaBindingRossi2021Dataset`, tests
`tests/torchcell/datasets/scerevisiae/test_rossi2021.py`. Issue #1452.

### Record unit

One record per GEO GSE147927 sample that has a ChExMix peak file. The paper's
Supplementary Data 4 (`data/si7.xlsx`) lists 1,251 samples and points at GEO for the
per-sample data. The peak file is the physical release with a stated antibody per
sample; the Supplementary Data 2 "bound" matrices (384 targets by 11,112 features) are
an analysis of replicate-merged peaks against interval definitions the paper chose,
state no strain or sample set per column, and are recomputable from the peaks.

### Counts (counted from the files)

| quantity | count |
|---|---|
| samples in Supplementary Data 4 and in the GEO family SOFT file | 1,251 |
| samples with a `*_peaks.bed.gz` member in `GSE147927_RAW.tar` (stored) | 1,162 |
| samples with only a bigWig track (held out, `preprocess/held_out_samples.json`) | 89 |
| called locations stored | 390,836 |

The 89 held-out samples are the 15 untagged BY4741 negative controls and 74 others.
By GEO antibody line the 89 are 81 TAP-tag, 5 HA-tag, 2 Abcam ab2621 (MNase ChIP-seq)
and 1 with no antibody. A coverage
track is a per-base tag pile-up, a different quantity from a called location, and no
bigWig reader is a declared dependency. Storing them needs an owner decision on a
coverage-track leaf.

### Strain per sample (stored records)

| basis | samples | genotype |
|---|---|---|
| `TAP-tag: Sigma i5006` | 1,060 | BY4741, target as released, `affinity_tag` |
| `HA-tag: Santa Cruz sc-7392` | 40 | Y800 diploid, target as released, `affinity_tag` |
| specific antibody the Methods name | 27 | BY4741, no perturbation |
| antibody the Methods do not name (Weil Lab, Abcam ab56, Abcam 18181, Abcam ab61411) | 35 | target as released, `released_kind` a typed gap |

### Follow-ups

- Paper prints the H3 antibody as `ab1971`; GEO prints `Abcam ab1791`. Stored as GEO
  prints it.
- GEO sample GSM4449651 has title `19997_Abf1_rep3_ChIP-exo` and source name
  `19997_Mot1_rep2_ChIP-exo`. Supplementary Data 4 agrees with the title, which is
  what is stored.
- The 22 heat-shock samples are stored with the shock as the treatment (37 C, 0.1 h
  for the 6-minute shock; a typed temperature gap for the two 3-minute samples) and
  the YPD growth to OD600 0.8 as the pre-culture. `PreCulture` has no temperature
  field, so the 25 C of the pre-culture is carried only by the sourced quote.
- Schema: `ProteinDnaBindingPhenotype`, `BindingPeak`, `ProteinDnaBindingAssay` and
  the experiment pair, record
  `database/schema_changes/2026-12-05-protein-dna-binding-phenotype.json`. The graph
  node class and the adapter are the register stage's.
- Dev store size estimate: 0.03 GB (a 62-record slice of the real release, every 20th
  sample, is 952,794 bytes with 12,351 locations: 77 bytes per location times 390,836).
