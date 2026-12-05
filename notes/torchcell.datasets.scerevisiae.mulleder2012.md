---
id: 6y72lsxmaavo71rmqqg49m5
title: Mulleder2012
desc: ''
updated: 1796431381898
created: 1796431381898
---

## 2026.12.04 - Dev store build and L0-L4 verification

Store: `AuxotrophyGrowthRateMulleder2012Dataset`, slurm job 8387, 32 records stored of 32 released growth rates (16 marker strains x 2 media). Supplementary Table 2 (hit list, no per-record value) is counted as released and not stored. Report: `$DATA_ROOT/data/torchcell/auxotrophy_growth_rate_mulleder2012/preprocess/verification_report.json`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 32 records validated |
| L1 | count | observed 32, expected 32 |
| L1 | pair_uniqueness | 32 unique (study, strain, condition) |
| L1 | provenance_gaps | 80 documented gaps over 32/32 records |
| L2 | value_fidelity, se_nonnegative | 32 values checked |
| L2 | interval_orientation, uncertainty_sanity | pass, no zero dispersion |
| L3 | measurement_type, reference_zero, environment_perturbed | pass (16 unedited base-condition records, as declared) |
| L3 | compound_identity, media_compound_identity, media_membership | pass |
| L1 | canonical_gene_names (finding) | 4 systematic names not current; reported, not gated |
| L4 | gene_containment_sgd (finding) | 0 of 4 markers are S288C reference genes (his3, leu2, met15, ura3 are marker alleles); reported, not gated |
| L4 | current_genome_genes (finding) | 4 names absent over 30 records; reported, not gated |
