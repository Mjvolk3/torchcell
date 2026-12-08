---
id: 07pgnkuku7jjx6vu9wm9j4c
title: Farasat2014
desc: ''
updated: 1796699711722
created: 1796699711722
---

## 2026.12.07 - Dev store verification (NeurosporeneProductivityFarasat2014Dataset)

Store: `/scratch/projects/torchcell-scratch/data/torchcell/neurosporene_productivity_farasat2014`, built under slurm job 8828 (`--retire-existing --verify`), outcome passed. Released rows 120 (S7 73, S9 19, S11 28), stored records 120, difference 0.

| Level | Rule | Class | Result |
| --- | --- | --- | --- |
| L0 | structural | gate | pass, 120 records validated |
| L1 | count | gate | pass, observed 120, expected 120 |
| L2 | value_fidelity | gate | pass, 120 values |
| L2 | uncertainty_nonnegative | gate | pass, 120 values |
| L2 | se_is_the_uncertainty_over_sqrt_n | gate | pass, 120 pairs |
| L3 | unit_is_the_pinned_unit | gate | pass, ug/gDCW/h |
| L3 | uncertainty_is_typed_or_gapped | gate | pass |
| L3 | replicate_design_is_sourced_or_gapped | gate | pass |
| L3 | heterologous_pathway_gene_counts | gate | pass, [3] |
| L3 | replicate_id_names_one_replicate | gate | pass, 0 of 120 carry a replicate_id |
| L3 | product_is_the_declared_one | gate | pass, neurosporene |
| L4 | perturbed_gene_containment_assembly | report | finding only: no measured genes, nothing to check |
