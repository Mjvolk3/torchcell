---
id: 6pujxo2oa2gat9skkav2eqm
title: Bl21de3
desc: ''
updated: 1796789429931
created: 1796789429931
---

## 2026.12.08 - E. coli B BL21(DE3) genome class

`EcoliBBL21DE3Genome` reads the set `ecoli_B_BL21-DE3_ASM2266v1` (GCA_000022665.2, the Jeong 2009 assembly deposited in [[scripts.provision_bacterial_genomes]]) GenBank first. It is a binding of `BacterialGenome` and adds no reader of its own, the same shape as [[torchcell.sequence.genome.ecoli.rel606]]: one replicon (CP001509.3, chromosome key 1), the `ECD_` locus-tag namespace (`ECD_[nrt]?\d{5}`), and GO from the RefSeq GFF's inline `Ontology_term` rows mapped to GenBank tags through `old_locus_tag`.

Measured on the deposited set on 2026-12-08 (`tests/torchcell/sequence/genome/ecoli/test_bl21de3.py --data`):

| quantity | value |
|---|---|
| GenBank loci | 4,439 (4,266 numbered, 85 tRNA, 22 rRNA, 66 other ncRNA) |
| genes (`gene_set`) | 4,369 |
| pseudogenes | 70 |
| joined loci | 0 |
| replicon length | 4,558,953 bp |
| CDS, proteins | 4,196, 4,196 |
| GO rows, loci reached, terms | 2,302 rows (41 on RefSeq-only genes), 2,226 loci (2,204 genes, 22 pseudogenes), 1,635 terms |

One locus has the product `T7 DNA-directed RNA polymerase`, which is the DE3 prophage.

The class reads the reference only. A BL21-family name a paper writes (`BL21star(DE3)`, `BL21(DE3)pLysS`) is this reference plus edits the loader states ([[torchcell.candidates.gates]]).

`schema.py` is untouched. The set is readable through its registry id in `READABLE_ASSEMBLY_SETS`; a `BacterialAssemblySet` member (with `BacterialReferenceStrain`, the accession pair and a gene-id namespace) is owed by the first loader that writes records against the set, Fang 2021 or Jones 2015.
