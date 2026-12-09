---
id: b6iq8jrafjv75cbnxa738h6
title: Ncbi
desc: ''
updated: 1796789446899
created: 1796789446899
---

## 2026.12.08 - One general class bound to seven more deposited sets

`NcbiYeastGenome` already read CEN.PK113-7D GenBank first. `ncbi_yeast_classes(assembly, stem)` now binds it to any `NcbiYeastAssembly`, returning the gene class (with the assembly's replicon table) and the genome class (set, accession as annotation release, NCBI assembly name as genome version, default cache root). A new deposited GenBank assembly is a spec and one assignment. The seven sets deposited by [[scripts.provision_yeast_genomes]] that `read_genbank` parses are bound this way: `YJM320Genome`, `YJM326Genome`, `YJM428Genome`, `YJM470Genome`, `YJM981Genome`, `YJM1133Genome`, `YJM789Genome`. `NCBI_YEAST_GENOMES` maps each assembly-set id to its class. `CenPk1137DGenome` is unchanged.

What did not fit before, and what changed:

- `read_assembly_report` knew `p2uM` and Roman numerals only. The Duke reports write `2 micron`; Y55 writes arabic numbers and `MIT`. The molecule table now holds every spelling read off a deposited report. A row that is not an assembled molecule is refused.
- YJM789 is scaffold level: 258 unlocalized scaffolds, each assigned to a chromosome and none placed on it. `read_scaffold_report` reads that assignment (several scaffolds share a chromosome, so it is not a key), and `scaffold_keys` gives each scaffold its own key, `SCAFFOLD_KEY_OFFSET` (1000) plus its WGS ordinal, so a scaffold key is never read as chromosome 1 to 16, the mitochondrion (0) or the plasmid (17).
- Each replicon table is the literal of the set's deposited report, and each locus-tag pattern was measured on the set's GFF. The tier test re-reads both.

Measured on the deposited sets on 2026-12-08 (`tests/torchcell/sequence/genome/scerevisiae/test_ncbi_deposits.py --data`):

| strain | accession | genes (`gene_set`) | GenBank loci | pseudogenes | sequences | CDS = proteins |
|---|---|---|---|---|---|---|
| YJM320 | GCA_000975885.2 | 8,006 | 8,021 | 15 | 18 | 5,381 |
| YJM326 | GCA_000975915.3 | 6,642 | 6,656 | 14 | 18 | 5,400 |
| YJM428 | GCA_000975945.2 | 6,518 | 6,532 | 14 | 18 | 5,399 |
| YJM470 | GCA_000976095.2 | 6,910 | 6,925 | 15 | 17 | 5,381 |
| YJM981 | GCA_000976515.2 | 7,445 | 7,457 | 12 | 18 | 5,464 |
| YJM1133 | GCA_000976695.3 | 6,592 | 6,604 | 12 | 18 | 5,325 |
| YJM789 | GCA_000181435.1 | 5,902 | 5,903 | 1 | 258 | 5,902 |

YJM470 has 17 sequences because its assembly has no 2-micron plasmid. The gene counts equal the GFF gene-row counts of the deposit read-back. The large spread in gene count across the Duke strains is rRNA gene rows (2,235 in YJM320, 728 in YJM428), counted on the GFFs.

Identifiers are each assembly's own (`H754_YJM320A00001`, `SCY_0001`), never S288C systematic names, and `go_annotations` is empty. `schema.py` is untouched.
