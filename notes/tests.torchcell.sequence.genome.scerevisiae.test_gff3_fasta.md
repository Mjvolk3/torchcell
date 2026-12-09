---
id: va1po4wjt5mqppimwao8bc2
title: Test_gff3_fasta
desc: ''
updated: 1796789463986
created: 1796789463986
---

## 2026.12.08 - GFF3 + FASTA reader tests

The hermetic cases build a two-sequence fixture set in a temporary genomes tier (a real manifest, read through the unmodified `resolve`) and cover both product keyings, a repeated locus tag kept as released, the spliced CDS on both strands, the refusals, and the specs of the deposited sets. Seven tier cases (`--data`, each skipped when its set is absent) load Y55 and the six Yue 2017 releases and pin the counts in [[torchcell.sequence.genome.scerevisiae.gff3_fasta]]; the Y55 case also asserts that `read_genbank` refuses the flat file by name.
