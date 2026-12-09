---
id: j9rvk7lym08akmkfcgpylup
title: Strain_identity_loader_backgrounds
desc: ''
updated: 1796790792533
created: 1796790792533
---

## 2026.12.08 - Strain identities of the backgrounds the loaders declare

`experiments/database/scripts/strain_identity_loader_backgrounds.py` imports every module under `torchcell.datasets`, calls each zero-argument function annotated to return a `StrainBackground`, and hashes it with `strain_identity`. It reads no store. It is the prototype of the cross-loader collision test described in [[torchcell.datamodels.strain_identity]].

Run of 2026-12-08 (shell, seconds), output `experiments/database/results/strain_identity_loader_backgrounds.json`: 41 backgrounds hashed, 9 functions needing arguments listed and not called, 30 distinct names, 31 distinct identities, 17 fully described, 2 collisions (`BY4741`: Gasch 2017 gaps the mating type; `BY4743`: Hoepfner 2014 states it, three loaders gap it), 0 alias groups, 1 indistinguishable group (`NCM3722` and the `Hfr Cavalli x Keio` eSGA conjugant, both a gapped genotype on the MG1655 set), 2 edit-free backgrounds named other than their reference (`brunk2016.host_background`, `jackson2020.fy_background`).
