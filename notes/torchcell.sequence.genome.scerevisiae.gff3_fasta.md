---
id: oree9d4z3nlzi2da7gagi8j
title: Gff3_fasta
desc: ''
updated: 1796789438443
created: 1796789438443
---

## 2026.12.08 - GFF3 + FASTA yeast genome reader: Y55 and Yue 2017

The second ingest route of the sequence standards stance (GenBank first, then GFF3 + FASTA). One general class, `Gff3FastaGenome`, is bound to a pydantic `Gff3FastaAssembly` by `gff3_fasta_classes(assembly, stem)`. The spec states the set, its four members, the seqid to chromosome-key table, the gene-id pattern, the locus row types and how products are keyed:

- `pipe_header_gene_id` (Yue 2017): protein and CDS FASTA records are `<gene id>|<transcript id>|<name>` and are re-keyed by gene id.
- `gff_cds_protein_id` (an NCBI GFF3): the protein FASTA is keyed by protein accession and there is no CDS FASTA, so a gene's protein is the record its CDS rows name in `protein_id` and its CDS is those rows spliced from the sequence FASTA in transcript order.

Every file is read through the tier's sha256-verified `resolve`. `GFF3_FASTA_GENOMES` maps each assembly-set id to the classes that read it.

### Y55 is read here because its flat file is refused

`read_genbank` refuses `GCA_903819135.2_Y55_Assembly_v2_genomic.gbff.gz` with "locus tag PACBIOSEQ_LOCUS2 is repeated". Measured on the GFF3: 6,376 gene rows carry 6,330 distinct `locus_tag` values, and 46 tags each name two genes, because the mitochondrion's loci are numbered from `PACBIOSEQ_LOCUS2` again. That is a property of the source. The file is not patched and no tag is renamed. NCBI's GFF3 of the same record gives every gene row a unique `ID` (`gene-PACBIOSEQ_LOCUS2` on chromosome I, `gene-PACBIOSEQ_LOCUS2-2` on the mitochondrion), so the gene id of `Y55Genome` is that released row id without `gene-`, and the released `locus_tag` stays on each gene, repeated where the source repeats it.

### Yue 2017: two releases per strain

Yue 2017 ships the nuclear genome (chrI to chrXVI) and the mitochondrial genome (chrMT) as separate FASTA, GFF3, CDS and protein files. `data.db` is built from one pinned GFF, so each strain is two specs of the same class: `Dbvpg6765Yue2017Genome` and `Dbvpg6765Yue2017MitoGenome`, `Y12Yue2017Genome` and `Y12Yue2017MitoGenome`, `Sk1Yue2017Genome` and `Sk1Yue2017MitoGenome`. Nuclear gene ids are `<strain>_<chr>G<number>`, with a `ps` suffix on the one annotated pseudogene of DBVPG6765 and of SK1 (the release ships no CDS or protein for it). Mitochondrial gene ids are the eight gene symbols. The S288C name the annotation matched is the GFF `Name` and is exposed as a label.

### Measured on the deposited sets, 2026-12-08

`tests/torchcell/sequence/genome/scerevisiae/test_gff3_fasta.py --data`:

| class | genes (`gene_set`) | sequences | proteins = CDS | note |
|---|---|---|---|---|
| `Y55Genome` | 6,376 | 17 | 5,758 | 5,748 spliced CDS translate to the released protein, 10 do not |
| `Dbvpg6765Yue2017Genome` | 5,539 | 16 | 5,538 | one `ps` pseudogene without products |
| `Dbvpg6765Yue2017MitoGenome` | 8 | 1 | 8 | |
| `Y12Yue2017Genome` | 5,547 | 16 | 5,547 | |
| `Y12Yue2017MitoGenome` | 8 | 1 | 8 | |
| `Sk1Yue2017Genome` | 5,543 | 16 | 5,542 | one `ps` pseudogene without products |
| `Sk1Yue2017MitoGenome` | 8 | 1 | 8 | |

Nuclear plus mitochondrial gene rows are the per-set counts of the deposit read-back: DBVPG6765 5,547, Y12 5,555, SK1 5,551. Every shipped Yue 2017 CDS translates to its shipped protein (mitochondrial code 3 on chrMT). The 10 Y55 CDS that do not translate to their protein were counted and not investigated; they are left as the source gives them.

`go_annotations` is empty for every set and `go_source` states the absence. `schema.py` is untouched.

SK1: the class reads the Yue 2017 SK1 set, and no host token points at it, because `SK1` is also a Peter 2018 isolate name and which material a row's "SK1" means is the owner's open decision.

## 2026.12.11 - A third keying for derived sets

`ProductKeying` gains `gff_cds_spliced`: no protein FASTA and no CDS FASTA (the spec's `protein_fasta_member` is None only for it), each gene's CDS spliced from its CDS rows by `spliced_cds_from_gff`, and `fasta_protein` empty. The splicer follows every held parent of a CDS row (SGD lists each transcript a CDS serves, and Liftoff lifts one), leaves a pseudogene's or blocked reading frame's CDS out of the genes, and refuses a CDS whose parents lead to no held feature or to two. `gff3_fasta_classes` takes `gene_base`, `genome_base` and `module`, so [[torchcell.sequence.genome.scerevisiae.derived]] binds its own subclasses.
