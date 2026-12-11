---
id: e3q5iml6r7jel3w0up90ulz
title: Derived_annotation
desc: ''
updated: 1796791228271
created: 1796791228271
---

## 2026.12.08 - Derived annotation: a lifted GFF that cannot pass for a released one

`torchcell/sequence/genome/derived_annotation.py` holds everything a derived annotation needs: the record a genome manifest carries for it, the labeled GFF writer, the Liftoff runner, and the measurements. A derived annotation is the SGD S288C R64-4-1 gene models placed on another assembly by a liftover tool. No author and no database released those gene models for that assembly, and the module exists to keep that fact attached to the file.

### Where the label lives

| Place | What it says |
|---|---|
| File role in the manifest | `derived_annotation` (`ROLE_DERIVED_ANNOTATION`), never `annotation` |
| `GenomeManifest.derived_annotations` | one `DerivedAnnotationRecord` per derived GFF: `released_by_source = False`, the warning, tool and aligner versions, the argument vector, the environment, the source set and annotation with its sha256, the target FASTA with its sha256, the output sha256, the slurm job id and the measured `LiftoverStats` |
| `GenomeManifest.annotation_origin` | `released`, `derived` or `none`, read from the file roles |
| The GFF itself | line 2 is `#!derived-annotation true`, then the warning and one `#!derived-annotation-<key>` line per provenance item; column 2 of every row is `Liftoff_derived` |
| The file name | `<stem>_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz` |

A `GenomeManifest` validator refuses a manifest whose `derived_annotation` files and derivation records do not match one to one, by path, role and sha256, so a derived GFF cannot be deposited without its record or relabeled as `annotation` while the record stays.

### What is lifted

`SGD_GENE_LEVEL_TYPES`: `gene`, `pseudogene`, `blocked_reading_frame`, `tRNA_gene`, `ncRNA_gene`, `snoRNA_gene`, `snRNA_gene`, `rRNA_gene`, `telomerase_RNA_gene`, each with its children. `transposable_element_gene` is left out: 89 of the 91 in R64-4-1 are children of an `LTR_retrotransposon` (counted in the SGD GFF), a Ty insertion specific to S288C. A gene-level feature is a row of one of those types with no `Parent`; SGD writes each blocked reading frame as a parent row and a child row of the same type.

The reference sequence and the reference coordinates come from one file: the SGD GFF embeds its sequence after `##FASTA`, and `split_gff_with_fasta` separates the two halves.

### Measurements

- `liftover_stats`: features placed and unplaced by type, Liftoff's `partial_mapping` and `low_identity` flags, and per stratum of ORFs (nuclear Verified, Uncharacterized, Dubious, all nuclear, mitochondrial under translation table 3) the number lifted, the number intact, and the protein identity to S288C. The denominator is the reference ORFs that are intact on the reference under the same checks.
- An ORF is intact when its length is a multiple of 3, it starts with ATG (the table's own start codons for the mitochondrion), it ends in a stop codon and it holds no internal stop.
- Protein identity is identical columns over all columns of a global BLOSUM62 alignment (gap open -10, extend -0.5).
- `coordinate_agreement`: for a target with its own annotation, every gene both hold under one S288C name is classed as exact CDS, same span, same stop only, other overlap or different locus.

### Reproducibility

Liftoff's choice among identical paralogs follows Python's string hashing. With the hash seed left random, six lifts of SK1 gave three different outputs (slurm job 8925); with `PYTHONHASHSEED=0`, six lifts were byte-identical (job 8926). `run_liftoff` therefore always sets the seed (`LIFTOFF_HASH_SEED`), and the record stores it in `environment`.

Results and the method's measured error rate: [[experiments.database.scripts.derived_annotation_liftover]]. Deposits: [[scripts.provision_yeast_derived_annotation]]. Tests: `tests/torchcell/sequence/genome/test_derived_annotation.py`.

## 2026.12.10 - The method's validation as a literal, and the mitochondrial caveat

- `MethodValidation` and `method_validation(study, arm)` read the tracked study (`VALIDATION_RECORD`, job 8927) for one arm, the S288C self-lift excluded. `LIFTOFF_VALIDATION` is the default arm as a literal: exact CDS agreement 5,110 / 5,369 (SK1) to 5,417 / 5,454 (YJM981), mitochondrial ORFs 13 to 15 intact of 26 to 28 lifted. `test_derived_annotation.py` re-reads the study and requires equality.
- `mitochondrial_caveats(record)` returns two sentences, never omitted: the method's measurement (the lifted mitochondrial models are not usable as they stand) and this assembly's own count, or "no mitochondrial ORF was placed" for YPS606, BC187 and L1374. The host gate puts both into every G2 record of a host on a derived set ([[torchcell.candidates.gates]]). The deposited manifests are unchanged: the count is already in each record's `stats.orfs["mitochondrial"]`.
