---
id: gkq6ki40swfvr3t9xu9vkui
title: Causton2001_adapter
desc: ''
updated: 1796811090026
created: 1796811090026
---

## 2026.12.09 - The Causton 2001 adapter (#1608)

`SingleChannelMicroarrayCauston2001Adapter` +
`conf/single_channel_microarray_causton2001_adapter.yaml`: 45 records, one per released
sample column (one Affymetrix GeneChip). The conf enables the `perturbation` lane (the
released deletions and the integrated `HSP82` copy of the two W303 strains; the S288c
series writes none), the `environment perturbation` lane (the added agent and the
resulting pH of a culture) and the `single channel microarray expression phenotype`
with its reference, the series' own time-0 profile.

The graph class is new with this dataset. `CellAdapter` projects
`expression_intensity` and `detection_call` as sorted JSON strings and keeps
`measurement_type`, `array_platform`, `intensity_floor` and `replicate_id` typed. A
two-array time-0 reference has no call and no array label, so both project `None`.

Verification: the store is an entry of `ENVIRONMENT_EXPRESSION_DATASETS` and is checked
by the loader's own `verify_build` (count 45, 275,419 stored signals and calls, each
record equal to its released column, each reference equal to its series' time 0, the
32 sourced quotes, and S288C name containment as a finding).
