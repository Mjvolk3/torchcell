---
id: llsr9bh0wkfdz2s9x0ptg08
title: Derived
desc: ''
updated: 1796970294567
created: 1796970294567
---

## 2026.12.11 - Genome classes for the fourteen derived-annotation sets

One general class, `DerivedAnnotationGenome`, a subclass of `Gff3FastaGenome`, bound to each of the fourteen sets of `SCEREVISIAE_DERIVED_ANNOTATION_SETS` by `derived_annotation_classes` (classes `<stem>DerivedGenome`, listed in `DERIVED_ANNOTATION_GENOMES`). Sequence comes from the set's NCBI FASTA, gene models from its DERIVED GFF (Liftoff v1.6.3 of SGD R64-4-1, job 8928), read with the product keying `gff_cds_spliced` of [[torchcell.sequence.genome.scerevisiae.gff3_fasta]].

- Derived on the object: `ANNOTATION_ORIGIN = "derived"` on the genome and gene classes, `ANNOTATION_NAME` begins "DERIVED annotation", and every instance carries the set's `DerivedAnnotationRecord` as `derived_annotation`. Construction refuses a manifest whose only annotation is not derived, a record that is not Liftoff v1.6.3 of the SGD set onto this FASTA with this GFF and these locus types, and a GFF without the `#!derived-annotation true` pragma.
- Gene ids are the S288C systematic names Liftoff carried over (pattern `S288C_ORF_ID_PATTERN`, measured on all fourteen GFFs; every id is a `gene` row of the SGD R64-4-1 GFF). `gene_set` is the `gene` rows; the RNA genes, pseudogenes and blocked reading frames are loci for name resolution.
- CDS: the lifted CDS rows spliced from the target FASTA. Proteins: none are read (`fasta_protein == {}`), since the set holds no protein FASTA and a translated lifted model is not a released protein. GO: empty, a stated absence; the lifted `Ontology_term` values are S288C's evidence.
- Keys follow [[torchcell.sequence.genome.scerevisiae.ncbi]]: an assembled molecule takes its chromosome key (mitochondrion 0, 2-micron 17), every scaffold `SCAFFOLD_KEY_OFFSET` plus its WGS ordinal. `assigned_molecules` gives where the report places each sequence (None when unplaced), which is how a mitochondrial scaffold is found in YPH499 ASM76637v2 (64), FL100 (71) and YS9 (27).

Measured 2026-12-11 by building all fourteen from the tier (`test_derived.py`, `--data`): gene counts equal each record's lifted `gene` count (W303 ASM216351v1 6,574 down to DBVPG1373 6,348); mitochondrial `Q` genes lie on the mitochondrion only where the assembly holds one, and on unplaced contigs otherwise (EthanolRed 26 of 26, UWOPS05-217.3 27 of 27).
