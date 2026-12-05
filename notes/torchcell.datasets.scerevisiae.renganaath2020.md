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

## 2026.12.05 - Independent review

Recount from the mirror bytes (`si/si9.xls`, sha256 `14204570...aa9e4e`), read with a separate script: TSS 6,463 oligos x 14 samples = 90,482 cell pairs, Upstream 9,592 x 6 = 57,552, total 148,034; 0 empty RNA cells; 32,110 empty DNA cells, all in the four columns Table 1 Source Data 1 marks `DNA_OK = False` (`TSS_2018_A`, `TSS_2018_B`, `UpStream_November2016_upstream_2018_2`, `UpStream_November2016_upstream_2018_4`); RNA sum 354,368,094, DNA sum 271,907,717. The dev LMDB holds 148,034 entries, so released minus stored is 0.

What the release carries that is not a record:

| Item | Count | Reason |
|---|---|---|
| Design oligos with no count row | 1,038 (748 TSS, 290 Upstream) | no count in the release; the paper reports barcodes tagged 6,565 TSS and 9,646 Upstream oligos, and the count file lists 6,463 and 9,592, so 102 TSS and 54 Upstream tagged oligos also lack a row, for a reason the release does not give |
| limma allelic contrasts (Figure 2, 3, 6 source data; Supplementary files 3 and 4) | 3,035 + 4,469 + 5,832 + 342 + 6,362 | contrasts of two oligos fitted to the stored counts; no served leaf for an allelic contrast |
| Variant VCF (Supplementary file 6) | 45,592 lines | parent genotypes, a genome-tier input, not a measurement |

Fixed in review: the runner provenance named `si9.xls` Supplementary file 5 (it is file 2); the loader's account of the 1,038 uncounted oligos is now the paper's sentence plus the unexplained remainder; the temperature note's Protocol 2 quote is verbatim. None of these changes a stored value, so the store was not rebuilt; the verification report was regenerated under slurm.
