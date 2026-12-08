---
id: r68zchz9m9t0x85msocy64n
title: Deutschbauer2005
desc: ''
updated: 1796689348250
created: 1796689348250
---

## 2026.12.07 - Dev store build and L0-L4 verification

Builds: slurm jobs 8771 (FitnessDeutschbauer2005Dataset) and 8772 (TagFitnessDeutschbauer2005Dataset), `--retire-existing --verify`. Reports written by the environment-response family runner (`verify_environment_response_entry`).

| Level | Rule | OrfGeneData store (fitness_deutschbauer2005) | TagData store (tag_fitness_deutschbauer2005) |
|---|---|---|---|
| L0 | structural | 41665 records validated | 105832 records validated |
| L1 | count | observed 41665, expected 41665 | observed 105832, expected 105832 |
| L1 | pair_uniqueness | 41665 unique | 105832 unique |
| L1 | provenance_gaps | typed gaps on 41665/41665 records | typed gaps on 105832/105832 records |
| L2 | value_fidelity | 41665 checked | 105832 checked |
| L2 | uncertainty_sanity | no labeled uncertainty; n_samples >= 2 reported without one | same |
| L3 | measurement_type, reference_zero | relative_growth_rate, reference == 1 | same |
| L3 | media_membership | 2 distinct media | 2 distinct media |
| L4 | gene_containment_sgd (finding) | 0.989 of 5878 genes in S288C | 0.989 of 5878 genes in S288C |
| L4 | current_genome_genes (finding, not gated) | 67 names absent, 497 records | 67 names absent, 1189 records |
| L1 | canonical_gene_names (finding, not gated) | 67 not current, 64 resolve to another gene | same |

Released rows: OrfGeneData.txt 5922 rows with 5711 ND cells; TagData.txt 23578 rows with 35636 ND cells. ND cells hold no measurement and store no record.

Reports: `$DATA_ROOT/data/torchcell/fitness_deutschbauer2005/preprocess/verification_report.json` and `$DATA_ROOT/data/torchcell/tag_fitness_deutschbauer2005/preprocess/verification_report.json`.
