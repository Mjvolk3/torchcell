---
id: koy3v4od4q5pfzmjhbs3lsx
title: Estimated_data_after_onboarding
desc: ''
updated: 1796838558725
created: 1796838558725
---

## 2026.12.09 - Estimated holdings after the onboarding in flight

Script: `experiments/database/scripts/estimated_data_after_onboarding.py`. Results:
`experiments/database/results/estimated_data_after_onboarding.json` and `.md`. SPELL
and LASER are excluded by name. Each cell is datasets / experiment records.

| Stage | S. cerevisiae | E. coli | P. putida | Datasets | Records | No count |
|---|---|---|---|---|---|---|
| Served now (KG 2026.10.17) | 70 / 65,889,107 | 68 / 4,561,865 | 32 / 2,695,603 | 170 | 73,146,575 | 0 |
| On main, not served | 95 / 9,778,111 | 11 / 70,278 | 9 / 3,146 | 115 | 9,851,535 | 6 |
| Finished, pull request open | 10 / 1,416,132 | 0 / 0 | 0 / 0 | 10 | 1,416,132 | 0 |
| Carried by the pipeline | 16 / 4,613,834 | 3 / 68 | 0 / 0 | 19 | 4,613,902 | 4 |
| Held by a manual action | 33 / 41,626,529 | 8 / 3,887 | 3 / 10,700 | 44 | 41,641,116 | 18 |

Cumulative: 170 datasets and 73.1 M records served; 285 and 83.0 M after a rebuild of
main; 295 and 84.4 M after the open pull requests land; 314 and 89.0 M after the rows
the pipeline carries; 358 and 130.7 M if every manual item were resolved.

Caveats, each measured: de Boer 2020 alone is 31,328,941 of the 41.6 M held records,
and that is its RELEASED count (its dev store holds 222,988 so far). The last two rows
use released counts where no store exists, and a released count can exceed what a
loader stores. Stages 1 and 2 count dataset classes; stages 3 to 5 count pipeline rows.
