---
id: i142a2k4e8thvnqu1n8vthn
title: Test_ncbi_deposits
desc: ''
updated: 1796789472584
created: 1796789472584
---

## 2026.12.08 - NCBI yeast deposit tests

Hermetic cases cover the report spellings the new sets brought (`2 micron`, arabic numbers, `MIT`), the scaffold-level report reader and scaffold keys, and that each of the seven bound classes is `NcbiYeastGenome` with its assembly's own table and pickles by name. Seven tier cases (`--data`, each skipped when its set is absent) compare the replicon literal with the deposited report, load the genome, and pin the counts in [[torchcell.sequence.genome.scerevisiae.ncbi]].
