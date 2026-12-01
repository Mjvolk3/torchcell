---
id: n5tednrqwm4c85bo0024nca
title: Test_momen_roknabadi2020
desc: ''
updated: 1796056032482
created: 1796056032482
---

## 2026.11.30 - Tests for the Momen-Roknabadi 2020 loader

37 tests. Pure encoding tests (the two semisolid SC drop-out media and their agarose
component, the BY4741 pending-review background, each sheet's treatment / control arm,
the released replicate-label parsing, the ATc dose on induced arms only, the typed gaps
for temperature / aerobicity / vessel / agitation / starting OD / drop-out duration, the
n = 1 phenotype and its three dispersion gaps, the as-released CRISPRi target) plus a
mirror audit of every module-level `SourcedValue`.

Real-data tests read the pinned `si8.xls` and `si7.csv` from the raw mirror and pin:
per-sheet released rows (6,618 / 6,650 / 6,423), text-`nan` cells (308 / 1,339 / 2,120),
stored records (19,546 / 31,911 / 29,995 = 81,452), no repeated ORF, the Stouffer
re-derivation of each released average, the released values of YLR075W (RPL10),
YGL234W (ADE5,7) and YOL058W (ARG1), the 1,705-row hit list and the per-arm replicate
counts read off Supplementary Data 4's column labels.
