---
id: jsctn8bw71lii1yqqeiyuyh
title: Pelechano2013
desc: ''
updated: 1796593108436
created: 1796593108436
---

## 2026.12.06 - Loader for the TIF-Seq isoform tables

Loader: `torchcell/datasets/scerevisiae/pelechano2013.py`, class `TranscriptIsoformPelechano2013Dataset`. Tests: `tests/torchcell/datasets/scerevisiae/test_pelechano2013.py`. Tracking issue #1481. Citation key `pelechanoExtensiveTranscriptionalHeterogeneity2013`, doi 10.1038/nature12121.

### What is stored

One record is one released table in one culture condition, carrying every row of the table as a `TranscriptIsoformCall` with that condition's read count.

| record | table | file | medium | released rows | stored calls | calls with reads | total reads |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Supplementary Data 1 (TIFs) | `si/si6.zip` | YPD | 1,881,560 | 1,881,560 | 1,009,350 | 9,036,666 |
| 1 | Supplementary Data 1 (TIFs) | `si/si6.zip` | YPGal | 1,881,560 | 1,881,560 | 1,249,713 | 9,984,883 |
| 2 | Supplementary Data 2 (mTIFs) | `si/si7.zip` | YPD | 371,087 | 371,087 | 249,399 | 8,563,005 |
| 3 | Supplementary Data 2 (mTIFs) | `si/si7.zip` | YPGal | 371,087 | 371,087 | 287,551 | 9,353,858 |

Released rows: 2,252,647 in two tables. Each row prints two counts (`ypd`, `gal`), so the release holds 4,505,294 values, and the store holds 4,505,294 calls in 4 records. Nothing is withheld. A count printed as 0 is stored as 0. The numbers above are asserted by the `data`-marked tests against the mirror files.

Two checks against the paper's own prose, both measured on the mirror file: 776,874 rows of Supplementary Data 1 have `ypd + gal >= 2` (the paper: "776,874 supported by at least two sequencing reads"), and the two columns sum to 19,021,549 reads (the paper: "more than 19 million individual RNA molecules").

### What the release carries that is not stored

Supplementary Data 3 to 10 (`si/si8.txt`, `si/si9.txt`, `si/si10.txt`, `si/si11.txt`, `si/si2.txt`, `si/si3.txt`, `si/si4.txt`, `si/si5.txt`; 5,211 + 382 + 1,191 + 192 + 153 + 1,095 + 2,747 + 279 = 11,250 rows) are analyses computed from the two isoform tables: per-ORF summaries, test statistics, and lists of gene pairs and uORFs. They are not measurements of a sample and are not records. The loader lists them with their row counts in `DERIVED_SI_TABLES` and writes the counts into `preprocess/release_ledger.json`.

GEO GSE39128 holds a wider table, `GSE39128_tsedall.txt.gz` (2,502,656 rows; columns `ypd`, `gal`, `lypd`, `lgal`, `nypd`, `ngal`), which keeps the long-molecule libraries and the non-capped libraries in their own columns. It is not in the raw mirror and the loader does not read it. Checked once from a scratch copy (sha256 `e54b10f3c4c786fdf400c5e7e7373a442a26b1223ae8db3de0e2c6629ed43fbb`): on all 1,881,560 rows of Supplementary Data 1, `ypd` equals GEO `ypd + lypd` and `gal` equals GEO `gal + lgal`, and the Supplementary Data 1 rows are exactly the GEO rows with `ypd + gal + lypd + lgal > 0`. The 621,096 remaining GEO rows have reads only in the non-capped libraries. Follow-up for the owner: whether the GEO table, which separates the library groups, should be mirrored and stored as well.

### Schema

Additive leaf (record `database/schema_changes/2026-12-06-transcript-isoform-phenotype.json`): `TranscriptIsoformPhenotype`, `TranscriptIsoformCall`, `TranscriptIsoformSetKind` and the experiment pair, type tag `transcript_isoform`. No served phenotype holds a coordinate pair with a count; the expression families are one number per gene.

### Sourced values and gaps

- Strain SLS045, diploid, S288c background, `GAL2/GAL2`, no perturbation (Methods, "Biological samples"). The OCR prints the mating type as `MATa/a`, which reads as a/a or as a/alpha with the Greek letter lost, so `mating_type` is a typed gap that names the article PDF as its resolver. No allele entry is written for GAL2: the paper names the allele and does not say how its sequence differs from the reference.
- Media: YPD and YPGal with the percentages the Methods print; harvest in mid-log phase.
- `n_samples`: 2 biological replicates (YPD) and 4 (YPGal), from Supplementary Table S1. `n_libraries`: 8 per medium, the six standard libraries plus the two long-molecule libraries, established by the GEO comparison above.
- Temperature and oxygen regime are not stated anywhere in the article or the SI: typed gaps.
- Coordinates are on "SGD R64" as the Methods name it, stored as printed. On the minus strand `t5 > t3`.
- `name` is empty on 845,991 rows of Supplementary Data 1 (stored as `None`) and `NA` on 34,129 rows of Supplementary Data 2 (stored as `"NA"`).

### Store size estimate

`experiments/database/scripts/pelechano2013_store_size_estimate.py` builds a slice store and scales bytes per stored call: 45.86 bytes per call on a 100,000-call slice (processed directory 4,585,946 bytes by `du -sb`), which gives 0.21 GB for 4,505,294 calls. A 10,000-call slice gives 53.91 bytes per call (0.24 GB).

## 2026.12.06 - Registration: verification family, adapter and graph class

No served verification family or graph node class holds a coordinate pair with a count, so registration adds one of each.

- Verification: family `TRANSCRIPT_ISOFORM_DATASETS` in `torchcell/verification/runners.py` (`expected_count` 4) and the gate `torchcell/verification/transcript_isoform.py`. Rules: L0 `structural`, L1 `count`, L1 `one_record_per_list_and_medium`, L2 `calls_match_release` (every stored call against the two zips re-read from the store's `raw/`), L3 `lists_agree_across_samples`, L3 `one_genome_build`, L4 `isoforms_with_min_reads` (unique isoforms with `ypd + gal >= 2` against the paper's 776,874), then the sourced-quote audits. No rule reads a genome annotation. The records are read as a stream, one at a time, because one record holds up to 1,881,560 calls. `pelechano2013.run_verification` is what `build_dataset_lmdb --verify` calls.
- Graph: node class `transcript isoform phenotype` in `biocypher/config/torchcell_schema_config.yaml`, written by `CellAdapter._transcript_isoform_phenotype_node`. `isoforms` is one JSON string laid out by column (one equal-length list per `TranscriptIsoformCall` field, in release order); a gapped reference list is the JSON `null`. Every node property is a field of `TranscriptIsoformPhenotype`.
- Adapter: `TranscriptIsoformPelechano2013Adapter` (`torchcell/adapters/pelechano2013_adapter.py`, conf `torchcell/adapters/conf/transcript_isoform_pelechano2013_adapter.yaml`): 14 node and 12 edge methods, no `perturbation` node since the genotype is empty.

Open point for the build stage, not measured here: the `experiment` node's `serialized_data` and the phenotype node's `isoforms` are each one CSV field holding a whole list. For the 1,881,560-call records that is a single row of hundreds of MB; the import call sizes `--read-buffer-size` from the longest row (`torchcell/knowledge_graphs/generation_array.py`), and whether neo4j accepts a string property of that size has not been tried.

## 2026.12.06 - Dev store build and L0-L4 verification

Slurm job 8609, `TranscriptIsoformPelechano2013Dataset`, 4 records carrying 4,505,294 calls (4 released tables, 4 stored). Verification passed; genome-reference findings reported: 0.

| Level | Rule | Result |
| --- | --- | --- |
| L0 | structural | 4 records validated |
| L1 | count | observed 4, expected 4 |
| L1 | one_record_per_list_and_medium | 4 pairs, 0 repeated |
| L2 | calls_match_release | 4,505,294 calls, 0 records differ |
| L3 | lists_agree_across_samples | 2 list kinds, 0 differ |
| L3 | one_genome_build | SGD R64 |
| L3 | provenance_audit | 17 values backed by verbatim quotes (paper.md, si1.md) |
| L4 | isoforms_with_min_reads | 776,874 unique isoforms with at least 2 reads; the paper prints 776,874 |
