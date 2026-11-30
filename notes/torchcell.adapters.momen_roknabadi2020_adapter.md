---
id: xew2aook8u0lsjjit20s6sg
title: Momen_roknabadi2020_adapter
desc: ''
updated: 1796057868091
created: 1796057868091
---

## 2026.11.30 - Registration

- `MomenRoknabadi2020Adapter` serves `CrispriDepletionMomenRoknabadi2020Dataset` (81,452 per-replicate CRISPRi depletion z scores) through `conf/crispri_depletion_momen_roknabadi2020_adapter.yaml`, the same environment-response shape as [[torchcell.adapters.smith2016_adapter]]: CRISPR construct nodes, the ATc environment perturbation, and the environment-response phenotype.
- Verified under `ENVIRONMENT_RESPONSE_DATASETS["crispri_depletion_momen_roknabadi2020"]`: all levels pass on the dev store (L1 count 81,452; reference zero on every record; L4 containment 0.999 of 6,668 genes; 5 released ORFs absent from the current genome, reported and not gated).
