---
id: x36wfmab2tmx19e4wfqrb9o
title: Renganaath2020
desc: ''
updated: 1796467796140
created: 1796467796140
---

## 2026.12.05 - Dev store build and verification (L0-L4)

Class `PooledBarcodeMpraRenganaath2020Dataset`, built under slurm job 8500 with `--retire-existing --verify`. Store: `/scratch/projects/torchcell-scratch/data/torchcell/pooled_barcode_mpra_renganaath2020` (processed 1.2 GB). Released rows 148034, stored records 148034, difference 0. Report: `preprocess/verification_report.json`. Verification outcome: passed; 0 genome-reference findings.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | pass: 148034 records validated, 0 failures |
| L1 | count | gate | pass: observed 148034, expected 148034 |
| L1 | sample_key_uniqueness | gate | pass: 148034 distinct (library, sequence, sample) keys |
| L2 | released_counts | gate | pass: 148034 records match the release's 148034 cell pairs (32110 empty cells agree) |
| L2 | value_fidelity | gate | pass: 263958 values checked, 0 bad |
| L3 | units_declared | gate | pass: all records name count units and reporter (yEGFP) |
| L3 | sequence_is_the_genotype | gate | pass: all 148034 records carry their own sequence |
| L3 | count_is_stated_or_gapped | gate | pass: rna_count stated on 148034; dna_count stated on 115924, gapped on 32110 |
| L3 | provenance_audit (9 values) | gate | pass: each backed by a verbatim quote in paper.md |
| L4 | sample_coverage | gate | pass: 2 libraries, 20 samples, 4 samples state no DNA count |
