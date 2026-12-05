---
id: lno36kpi7mn9gk4ofunc0ab
title: Mcmanus2014
desc: ''
updated: 1796444355613
created: 1796444355613
---

## 2026.12.04 - Dev build verification (job 8411)

Store: `/scratch/projects/torchcell-scratch/data/torchcell/ribosome_profiling_mcmanus2014`. Released: 4864 gene rows, 77824 count cells, 6 sample records. Stored: 2 records (S. cerevisiae parental RPF and mRNA, Rep A and Rep B), 19456 count cells. Held out: 4 sample records (S. paradoxus parental, 2; F1 hybrid, 2), 58368 count cells, by the rule stated in the loader docstring (host GSY82 and GSY88 have no assembly in the genomes tier).

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 2 records validated |
| L1 | count | observed 2, expected 2 |
| L1 | one_record_per_sample | 0 stored more than once |
| L1 | reference_gene_keys_match | 0 with other reference genes |
| L2 | counts_are_integers | 19456 counts, 0 not an integer |
| L2 | released_counts | 19456 cells compared, 0 differ |
| L3 | measurement_type_consistent | single type |
| L3 | provenance_audit | 9 values backed by verbatim quote |
| L4 | genome-reference rules | 0 findings (report-class, never gating) |

## 2026.12.04 - Independent review and rebuild (job 8413)

Recount from `TableS5.xlsx` (sha256 `1024c86d...0ed3`): 4864 gene rows, all identifiers unique, 16 integer count columns (77824 count cells, one released 0, in the held-out F1 hybrid mRNA S. cerevisiae Rep B column) and 24 derived columns (116736 cells, every one filled). Both stored records were compared cell for cell with the S. cerevisiae parental RPF and mRNA columns, Rep A and Rep B: 4864 genes each, 0 differ.

What the release carries that the store does not, each with its count:

- S. paradoxus parental RPF and mRNA, Rep A and Rep B: 2 sample records, 19456 count cells. Host GSY82 (CBS432) has no assembly set in the genomes tier.
- F1 hybrid GSY88 RPF and mRNA, both alleles, Rep A and Rep B: 2 sample records, 38912 count cells. Half of the hybrid genome is CBS432.
- Derived columns R to AO (species and allele ratios, percent cis, adjusted p-values, tAI): 116736 cells, no sample record.

Owner follow-ups: if a CBS432 assembly enters the genomes tier, the S. paradoxus parental records become storable under the same leaf; the hybrid needs a decision on how a two-species hybrid host is stated before its allele counts can be records.

Fix made in review: the reader now refuses a gene identifier printed on two rows, since the gene-keyed phenotype dict would otherwise keep only the second row. The released table has no such row, so the stored records are unchanged.
