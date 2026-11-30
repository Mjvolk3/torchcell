---
id: nl9yq31dnu2ljbe2vn3cmuf
title: Grossbach2022_adapter
desc: ''
updated: 1796058519770
created: 1796058519770
---

## 2026.11.30 - Grossbach 2022 adapters

Five adapters, one per trait-sheet store of [[torchcell.datasets.scerevisiae.grossbach2022]], each loading its own conf (`torchcell/adapters/conf/grossbach2022_<sheet>_adapter.yaml`): `TranscriptomeGrossbach2022Adapter` (`rnaseq log expression phenotype`), `ProteomeGrossbach2022Adapter` (`protein abundance phenotype`), `PhosphoproteomeGrossbach2022Adapter` (`phosphopeptide abundance phenotype`), `ProteinResidualGrossbach2022Adapter` and `PhosphoResidualGrossbach2022Adapter` (`molecular trait residual phenotype`). Every conf serves a `segregant genotype` node and no `perturbation (chunked)` or environment-perturbation methods: a segregant carries no gene-keyed perturbation and no culture carries an environment perturbation (S.D. medium, 30 C).

The three new phenotype node classes are in `biocypher/config/torchcell_schema_config.yaml` (and as sources of `phenotype member of`), with `CellAdapter` node and reference methods that project every field but `provenance_gaps` (dicts as JSON strings, the two `MolecularLayer` values as strings). Registered in `dataset_adapter_map` and in `segregant_adapters`. Tests: `tests/torchcell/adapters/test_grossbach2022_adapter.py`.
