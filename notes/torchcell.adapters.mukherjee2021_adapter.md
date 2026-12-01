---
id: osescoeg23lzo0fzrnzs3mn
title: Mukherjee2021_adapter
desc: ''
updated: 1796063949072
created: 1796063949072
---

## 2026.11.30 - Five adapters, one module

`GenerationTimeMukherjee2021Adapter`, `CellYieldMukherjee2021Adapter`, `LscGenerationTimeMukherjee2021Adapter`, `LscCellYieldMukherjee2021Adapter` and `BioscreenGenerationTimeMukherjee2021Adapter` serve the five Mukherjee 2021 stores ([[torchcell.datasets.scerevisiae.mukherjee2021]]). Each class names its own conf (`conf_name`), the De Chiara 2022 pattern for a multi-class module.

All five confs have the Smith 2016 CRISPRi shape: perturbation nodes plus the `crispr construct` node and edge (effector dCas9-Mxi1 and the released spacer), `environment response phenotype`, and the `environment perturbation` pair for anhydrotetracycline, the pH 4.5 adjustment and acetic acid. Verification is the `environment_response` family (`ENVIRONMENT_RESPONSE_DATASETS` in `torchcell/verification/runners.py`); the two absolute Scan-o-matic stores and the Bioscreen store declare `reference_centered=False` and every reference a typed gap (`expected_gapped_reference`).
