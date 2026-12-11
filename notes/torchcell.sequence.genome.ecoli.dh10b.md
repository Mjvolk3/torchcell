---
id: 15ibsto4smfm9dm4x7q219x
title: Dh10b
desc: ''
updated: 1796958474103
created: 1796958474103
---

## 2026.12.10 - E. coli K-12 DH10B genome class

`EcoliK12DH10BGenome` reads the `ecoli_K12_DH10B_ASM1942v1` set GenBank first: GCA_000019425.1 (ASM1942v1, University of Wisconsin-Madison), the Durfee et al. 2008 assembly (J. Bacteriol. 190:2597, PMID 18245285, REFERENCE 1 of the flat file). One replicon, CP000948.1 / NC_010473.1, 4,686,137 bp. Deposited for the Jervis 2019 row (#1623), whose paper writes the host as "DH10β".

Measured on the deposit (`tests/torchcell/sequence/genome/ecoli/test_dh10b.py`, `--data`):

| Quantity | Value |
|---|---|
| GenBank loci | 4,357 (every tag `ECDH10B_\d{4}`) |
| genes / pseudogenes | 4,283 / 74, none joined |
| CDS with proteins | 4,126 |
| RefSeq GFF `Ontology_term` rows | 2,330 (101 on RefSeq-only genes) |
| GO identifiers / not in the GenBank annotation | 2,212 / `ECDH10B_p1`, `ECDH10B_p2` |
| genes / pseudogenes reached by GO | 2,176 / 34 |
| GO terms | 1,596 |

GO route: the RefSeq GFF's inline terms through `old_locus_tag`, as for BL21(DE3) and REL606. MG1655's `ECOLI-uniprot.gaf.gz` is not mapped onto DH10B loci.
