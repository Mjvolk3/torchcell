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

## 2026.12.05 - Registration: adapter, graph class and verification family

- Graph class `protein dna binding phenotype` in
  `biocypher/config/torchcell_schema_config.yaml` (additive, one more source on
  `phenotype member of`). `peaks` is one JSON string of the release's BED rows in
  release order; `genome_build`, `target`, `assay`, `antibody`, `peak_caller`,
  `sample_id`, `sample_accession` and `replicate_id` are scalar properties.
- `CellAdapter` node methods `protein dna binding phenotype (chunked)` and
  `protein dna binding phenotype reference`; adapter
  `torchcell/adapters/rossi2021_adapter.py` with
  `conf/protein_dna_binding_rossi2021_adapter.yaml` (15 node and 13 edge methods,
  perturbation nodes on, no environment perturbation: the heat shock is the culture
  treatment on the environment).
- Verification family `PROTEIN_DNA_BINDING_DATASETS` in
  `torchcell/verification/runners.py`, verifier
  `torchcell/verification/protein_dna_binding.py`, entry point
  `rossi2021.run_verification`. Rules: L0 `structural`; L1 `count` (1,162),
  `sample_uniqueness`, `released_samples_accounted` (the stored accessions are the
  archive's peak-file members; the members that are not peak files are counted and
  named), `location_count` (390,836); L2 `released_peaks` (stored rows equal the
  released BED rows, parsed independently of the loader's reader); L3
  `labels_declared`, `reference_is_the_empty_control`, `tag_kind_is_stated_or_gapped`,
  `released_metadata_quotes_are_verbatim` (the SOFT-sourced quotes against the pinned
  gzipped file); L4 `assembly_pin_chromosome_names`, a genome-reference rule that is
  reported and never fails the store.
- The verifier's release reader over the mirrored `GSE147927_RAW.tar` counts 1,162
  peak files, 89 other members and 390,836 rows on 16 chromosome names, all sacCer3
  names. The L0-L4 table of the built store is the build stage's.

## 2026.12.05 - Dev store build and L0-L4 table

Built under slurm job 8515 (`--retire-existing --verify`), store
`$DATA_ROOT/data/torchcell/protein_dna_binding_rossi2021`, 1,162 records, 390,836
peak locations, gene_set 716, references 767. Verification PASSED.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 1,162 records validated |
| L1 | count | observed 1,162, expected 1,162 |
| L1 | sample_uniqueness | 1,162 records, 1,162 distinct accessions |
| L1 | released_samples_accounted | 1,162 peak files stored; 89 released members are not peak files and are not stored |
| L1 | location_count | 390,836 stored, expected 390,836 |
| L2 | released_peaks | all locations equal released rows, 0 samples without a location |
| L3 | labels_declared, reference_is_the_empty_control | all 1,162 pass |
| L3 | tag_kind_is_stated_or_gapped | 1,100 state kind, 35 typed gap, 27 records no perturbation |
| L3 | released_metadata_quotes_are_verbatim | 4 quotes verbatim in the SOFT file |
| L3 | provenance_audit | all values backed by verbatim paper quotes |
| L4 (finding, not gate) | assembly_pin_chromosome_names | 390,836 locations on 16 sacCer3 chromosome names |

Released rows: 1,251 archive members; stored 1,162; difference 89 non-peak-file members.

## 2026.12.05 - Independent review

Recount from the mirror (`GSE147927_RAW.tar`, `GSE147927_family.soft.gz`), read with
a script independent of the loader: 1,251 archive members and 1,251 `^SAMPLE` blocks;
1,162 `*_peaks.bed.gz` members holding 390,836 rows, every row 5 columns with name
`ChExMix`, no empty file, no repeated row within a file; 89 `.bw` members (74 target
samples, 15 `NoTag` controls). The LMDB read back holds 1,162 records and 390,836
locations. Released 1,251; stored 1,162; difference 89, all bigWig-only samples,
listed in `preprocess/held_out_samples.json`.

All 33 `SourcedValue` quotes are verbatim in `paper.md` (sha256 `6458a5c5...`) or in
the gunzipped SOFT file.

Fix (loader and tests, store rebuilt under slurm job 8516, `--retire-existing
--verify`, PASS): the strain gap was one `not_reported_by_primary` gap for all 35
unnamed-antibody samples. The Methods defer 11 of them: "Additional previously
published ChIP–exo datasets23,36 for Hsf1, Msn2, Spt15, Spt16, Ifh1 and Fhl1 were
included in data processing and analysis for our study." Those 11 samples (Abcam ab56,
Abcam 18181 and Abcam ab61411; Fhl1, Ifh1, Hsf1, Msn2, Spt15) now carry
`deferred_pending_source_review` with `resolve_with` naming Reja 2015
(10.1101/gad.268896.115) and Vinayachandran 2018 (10.1101/gr.226761.117), neither of
them mirrored. The 24 Weil Lab samples belong to this study (sample IDs 19993-20024)
and keep `not_reported_by_primary`. The 3-minute heat-shock temperature gap now defers
to ref 36, which the Methods cite for the heat-shock protocol ("as described36").

| basis | records |
|---|---|
| TAP-tagged collection | 1,060 |
| HA-tagged collection | 40 |
| specific antibody in BY4741 | 27 |
| strain not stated (Weil Lab) | 24 |
| strain deferred to refs 23 and 36 | 11 |

Open for the owner, unchanged: the 35 unnamed-antibody records carry
`ReferenceGenome(strain="S288C", ploidy="haploid")`. Every strain the Methods name
derives from S288C, but neither the strain nor the ploidy of these samples is stated,
and `ReferenceGenome.strain` and `ploidy` are required fields with no gap route.
