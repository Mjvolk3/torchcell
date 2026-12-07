---
id: hjpijkl3z1xl7c0z5o8nzg6
title: Smith2008
desc: ''
updated: 1796687980781
created: 1796687980781
---

## 2026.12.07 - Dev store build and verification

Build job 8755 (`MicroarrayRatioSmith2008Dataset`, `--retire-existing --verify`): 24 records stored of 24 released Dataset S1 parental columns; 218 segregant arrays are held out (not released as per-record parental profiles). Store 12 MB; gene set 4738; 1 reference. Verdict: PASS.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 24 records validated |
| L1 | count | 24 observed, 24 released |
| L1 | strain_and_condition_placed | every record BY or RM in glucose or ethanol |
| L1 | arrays_per_strain_and_condition | 6 each for BY/RM x glucose/ethanol, matches release |
| L1 | provenance_gaps | 24 documented gaps over 24/24 records |
| L1 | isolate_genotype_identity | 1 isolate, one genotype |
| L2 | released_value_fidelity | every profile equals one released column (24 x 4342) |
| L2 | uncertainty_sanity | 0 labeled uncertainties, none zero |
| L2 | isolate_genotype_round_trip | equals re-derivation from Peter 2018 |
| L3 | measurement_type_consistent | 1 triple |
| L3 | reference_is_the_pooled_rna_at_zero | log2 ratio 0 for 4342 transcripts |
| L3 | sourced_quotes_are_verbatim | 18 quotes, 0 failed |
| L3 | compound_identity / media_compound_identity / media_membership | ok |
| L4 | isolate_descriptor_matches_table_s1 | ok |
| L4 | loss_of_function_calls_match_release | ok (nonsense_or_sift 199, homozygous_frameshift 140) |
| Finding (reported, not gated) | canonical_gene_names | ok |
| Finding (reported, not gated) | feature_containment | 0.9968 of 4342 transcript names are SGD R64 systematic names; stored as released |
