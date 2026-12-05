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
