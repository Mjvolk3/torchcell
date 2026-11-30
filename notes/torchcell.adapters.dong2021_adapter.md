---
id: 5tm1637li9gny1skoqv0219
title: Dong2021_adapter
desc: ''
updated: 1796061674221
created: 1796061674221
---
## 2026.11.30 - Adapter for the Dong 2021 RNA-seq loader

`RnaseqDong2021Adapter` serves `RnaseqDong2021Dataset` (12 libraries) through
`conf/rnaseq_dong2021_adapter.yaml`: 16 node and 14 edge methods. The accumulated CRISPRa
cassettes are `perturbation` nodes, each with its MAGIC activation `crispr construct`;
the three wild-type libraries carry none. The phenotype lane is
`rnaseq expression phenotype`, and there is no environment-perturbation lane because the
SAM screening medium is the whole condition. Verification family: `RNASEQ_DATASETS`
(`rnaseq_dong2021`, replicate-aware, one `replicate_id` per library).
