---
id: bss2ded3o30hvjwamk0yy6x
title: Nagalakshmi2008
desc: ''
updated: 1796816376930
created: 1796816376930
---

## 2026.12.09 - Loader, schema leaves and count accounting

Loader: `torchcell/datasets/scerevisiae/nagalakshmi2008.py`, classes `RnaSeqLogExpressionNagalakshmi2008Dataset` and `TranscriptBoundaryNagalakshmi2008Dataset`. Tests: `tests/torchcell/datasets/scerevisiae/test_nagalakshmi2008.py`. Citation key `nagalakshmiTranscriptionalLandscapeYeast2008`, doi 10.1126/science.1158441, tracking issue #1512.

### What is stored

Source file: `si/si2.zip` in the raw mirror (sha256 `3f4fbe1db9fd`, a manual browser deposit of the Science Supporting Online Material), member `TableS4.xls` (sha256 `6b059f833e99`), "Table S4: All ORF annotations by RNA SEQ", 6,604 ORF rows. Every row shares the strain (BY4741), the culture (YPAD, 30 C, mid exponential phase) and the pooled reads, so each class is one record and the rows are features of it.

| class | phenotype | column | released rows with a value | stored |
|---|---|---|---|---|
| `RnaSeqLogExpressionNagalakshmi2008Dataset` | `RNASeqLogExpressionPhenotype` | `Transcription_level(log2)` | 5,099 | 5,099 values in 1 record |
| `TranscriptBoundaryNagalakshmi2008Dataset` | `TranscriptBoundaryPhenotype` | `5'-UTR_Start`, `3'-UTR_End` and the two lengths | 5,238 rows with at least one end | 5,238 calls in 1 record |

Row accounting of Table S4 (asserted against the mirror by the `data`-marked tests, written by every build to `preprocess/release_ledger.json`):

| rows | count |
|---|---|
| released | 6,604 |
| with a transcription level | 5,099 |
| without a transcription level (empty cell, no key) | 1,505 |
| with a 5' end | 4,560 |
| with a 3' end | 5,212 |
| with both ends / 5' only / 3' only | 4,534 / 26 / 678 |
| with at least one end | 5,238 |
| with no end (empty cells, no call) | 1,366 |
| with a flag in place of the 5' UTR length | 141 |
| with neither a level nor an end (SGD coordinates only) | 740 |

An empty cell is a key the record does not have, never a zero. The level is the log2 of the median tag count over the last 30 bp of the ORF: 2**value is a half-integer on every row, the smallest value is -1 (13 rows), 303 rows print 0, and the largest is 13.2227949028681 (YLR167W).

### What is not stored, with counts

| file | title | rows | reason |
|---|---|---|---|
| `TableS3.xls` | 5' untranslated regions defined by 5'-RACE | 1,414 (1,184 genes) | transcript 5' ends by another technology (RACE products, Sanger sequencing), several products per gene; needs its own leaf. Follow-up |
| `TableS5.xls` | Quantitative RT-PCR validation of novel transcribed regions | 22 | qPCR fold enrichment of (+)RT over (-)RT on RNA that was not poly(A) enriched, for regions named by the authors' own ids; needs its own leaf. Follow-up |
| `TableS6.xls` | genes with upstream open reading frames | 321 | a sequence scan of the called 5' UTRs, not a measurement of the culture |
| `TableS2.xls` | GO analysis of genes expressed at different levels | 697 term rows on four sheets | an enrichment analysis, not a measurement |

`TableS3.xls` and `TableS5.xls` are measurements the release carries that this branch does not store. They are counted in the ledger (`HELD_OUT_TABLES`) and are the open work of this dataset. The reads (GEO GSE11209) are not a per-gene release.

### Findings recorded, not reconciled

- The paper says the 5' boundaries of 4,835 genes were defined by combining 5' RACE with RNA-seq, and 4,665 by RNA-seq alone. Table S4 carries 4,560 5' ends and does not say which rows drew on RACE. Stored as released (`SOURCED_VALUES["five_prime_combined"]`).
- The paper's table numbers are shifted against the files: the text cites "Supplementary Table S4" for the RACE ends (file `TableS3.xls`), and the SOM cites "Table S3" for the validation primers (`TableS5.xls`). The loader pins each file by its own title.
- The SOM gives the level window as "the last 30 bp of each ORF" and the paper as "a 30 bp window located immediately upstream of the 3' ends of the annotated stop codon". The legend of fig. S2 uses 100 bp for the replicate comparison.
- 141 rows print `Potential_AUG_annotation_error` in the `5'-UTR_length` column; in all of them the called 5' end lies inside the annotated ORF. The token is stored verbatim in `five_prime_utr_flag`.
- Table S4 prints no strand column. It prints the start codon's coordinate first, and for every ORF whose name carries W or C that order agrees with the name. A call stores the ORF interval lower coordinate first with the strand, which recovers the printed pair.
- Every printed UTR length equals the distance between the called end and the ORF's own end (asserted by the tests on all 6,604 rows, not relied on by the loader).
- The SOM states the four auxotrophic deletions of BY4741 and not its mating type.

### Typed gaps

- `Environment.aerobicity`: the culture vessel and aeration are not described.
- `phenotype_reference.boundaries` of the boundary class: the release is one map of the unperturbed strain, so no separate reference map exists. The expression record is its own reference, since its leaf has no gapped label.
- No replicate id, uncertainty or read count: Table S4 prints one value per ORF and the paper does not say which libraries it pools.

### Schema

Record: `database/schema_changes/2026-12-09-nagalakshmi2008-rnaseq-log-expression-pair-and-transcript-boundary.json` (additive; `rebuild_scope: full_kg_rebuild` because the unions and type maps move). Its `pr` field is unset until the pull request is open; the statement is rewritten with `--refresh` then.

- `RNASeqLogExpressionPhenotype`: the leaf pull request #1303 adds, carried with the identical body. Depends on #1303.
- `RNASeqLogExpressionExperiment`, `RNASeqLogExpressionExperimentReference`: the pair for a strain with a gene-keyed genotype; #1303's pair narrows the genotype to a segregant.
- `TranscriptBoundaryCall` (a `ReleasedLocus`), `TranscriptBoundaryPhenotype`, `TranscriptBoundaryExperiment`, `TranscriptBoundaryExperimentReference`.

The register stage added the two phenotype node classes to the graph schema, so `tests/torchcell/datamodels/test_ontology_coherence.py::test_phenotype_classes_and_node_classes_are_in_bijection` maps both new phenotypes.

### Registration

- Graph: `rnaseq log expression phenotype` (the node class pull request #1303 also adds, with the same properties and method names) and `transcript boundary phenotype`, each with a chunked and a reference `CellAdapter` method. The boundary node carries the calls as a JSON string of `[gene, chromosome, start, end, strand, five_prime_end, three_prime_end, five_prime_utr_length, three_prime_utr_length, five_prime_utr_flag]` rows in release order, beside the JSON of the released genome build and of the pinned table.
- Adapters: `RnaSeqLogExpressionNagalakshmi2008Adapter` (`torchcell/adapters/nagalakshmi2008_adapter.py`) and `TranscriptBoundaryNagalakshmi2008Adapter` (`torchcell/adapters/nagalakshmi2008_boundary_adapter.py`), one module each. Neither conf enables a perturbation or an environment-perturbation method: the one genotype is the unperturbed strain in one medium.
- Verification, levels: `rnaseq_log_expression_nagalakshmi2008` is an `RNASEQ_DATASETS` entry (`replicate_aware`, since the record has no strain id). `torchcell/verification/rnaseq.py` reads `expression_log2` as its own `log2` kind: finite values of any sign, no count rule.
- Verification, ends: no existing family holds a coordinate call set keyed by gene, so `TRANSCRIPT_BOUNDARY_DATASETS` and `torchcell/verification/transcript_boundary.py` are new. The gate re-reads Table S4 from the store's own raw zip and compares every stored call with its released row on all ten columns. It also reads the release against itself: every printed untranslated-region length is the distance from the ORF coordinate to the called end on the call's strand (4,419 5' lengths and 5,212 3' lengths, none differing), and all 141 flagged 5' ends lie inside the ORF the table prints. The L4 rule is the paper's own count of 5,212 genes with a 3' boundary. No rule consults a genome.
- `verify_build` picks the gate by the store root's basename and refuses any other root.
- Both gates pass on stores built in full into the scratch directory; the L0-L4 table is appended when the dev stores are built.

### Store size

Both stores were built in full from the mirror into the scratch directory (not a slice, since each is one record) and measured with `du -sb` on the whole `processed/` directory:

| class | records | bytes on disk | GB |
|---|---|---|---|
| `RnaSeqLogExpressionNagalakshmi2008Dataset` | 1 | 260,570 | 0.00026 |
| `TranscriptBoundaryNagalakshmi2008Dataset` | 1 | 412,122 | 0.00041 |

## Build verification (2026-12-09)

| Level | RnaSeqLogExpressionNagalakshmi2008Dataset | TranscriptBoundaryNagalakshmi2008Dataset |
|---|---|---|
| L0 structural | pass, 1 record | pass, 1 record |
| L1 count | 1 observed, 1 expected (one record holds the whole Table S4 profile, 5099 measured genes) | 1 observed, 1 expected; 5238 calls = expected 5238 |
| L2 | pass | pass |
| L3 provenance | value backed by verbatim quote in si1.md | value backed by verbatim quote in si1.md |
| L4 (finding, not gate) | gene_containment_sgd 1.000 of 5099 | 5212 calls with a 3' end = paper's 5212 |
