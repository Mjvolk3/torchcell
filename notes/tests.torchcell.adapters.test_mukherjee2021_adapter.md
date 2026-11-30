---
id: w34z00ai0ozbf85qtm3ac3q
title: Test_mukherjee2021_adapter
desc: ''
updated: 1796063957356
created: 1796063957356
---

## 2026.11.30 - Conf and constructor checks

One `AdapterCase` per store, all with `Shape("environment response phenotype", crispr=True, env_perturbation=True)`. Checks: every conf method exists in `CellAdapter`'s tables, the construct and environment-perturbation pairs are enabled, `dataset_adapter_map` pairs each store with its own adapter, and the shared harness's constructor and missing-conf checks ([[torchcell.adapters.mukherjee2021_adapter]]).
