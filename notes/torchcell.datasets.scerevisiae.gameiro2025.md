---
id: un24hlb97c5km69rqxv2mqg
title: Gameiro2025
desc: ''
updated: 1796491462597
created: 1796491462597
---

## 2026.12.05 - Dev store build and L0-L4 verification

Store: `$DATA_ROOT/data/torchcell/degron_cgi_gameiro2025` (slurm job 8539, `--retire-existing --verify`). Released rows: 5620 ORFs x 3 agents = 16860; stored records: 16860; dropped: 0 (`preprocess/dropped_records.json`). One HU p-value released as `#NUM!` (YDR141C) is a typed gap.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural, reference_structural | gate | pass, 16860 each |
| L1 | count, pair_uniqueness, interaction_order, provenance_gaps | gate | pass |
| L2 | score_finite, p_value_in_unit_interval, released_values, uncertainty_sanity | gate | pass |
| L3 | reference_zero, reference_environment, signed_unclamped, provenance_audit (7), compound_identity, media_compound_identity, media_membership | gate | pass |
| L4 | gene_containment_sgd (1.000 of 5620), current_genome_genes (all 5620) | report | finding only |
| L1 | canonical_gene_names | report | 0 conflicts |

Report: `$DATA_ROOT/data/torchcell/degron_cgi_gameiro2025/preprocess/verification_report.json`
