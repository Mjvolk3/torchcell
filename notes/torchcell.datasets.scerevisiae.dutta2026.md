---
id: xk06ufznv1s2gys5lof5xfv
title: Dutta2026
desc: ''
updated: 1796264879754
created: 1796264879754
---

## 2026.12.02 - Dev build and L0-L4 verification

Slurm job 8334, `--retire-existing --verify`: 62062 records stored (gene_set 7620). Outcome: passed. Report: `/scratch/projects/torchcell-scratch/data/torchcell/isolate_barseq_dutta2026/preprocess/verification_report.json`.

Rule results (ok = pass, rp = genome-reference finding, reported and never gated):

- [ok] L0 structural: 62062 records validated (443 genotypes validated once each)
- [ok] L1 count: observed 62062, expected 62062 released rows the hold-out rules admit (201574 released, 139512 held out)
- [ok] L1 release_accounting: per-sheet rows re-measured on the workbook: {'benchmark_rows_released': 19432, 'screen_rows_released': 182142, 'benchmark_rows_stored': 424, 'screen_rows_stored': 61638}
- [ok] L1 isolates_in_peter_panel: every record's genotype names one isolate of Peter's 1011-isolate panel (443 isolates)
- [ok] L1 provenance_gaps: 250271 documented provenance gaps over 62062/62062 records; 1 deferred field(s): ['inchikey']; 1865020 undeclared None values over 25 carrier fields (top: Compound.chebi_id x246594, Compound.inchi x18944
- [ok] L1 isolate_genotype_identity: 443 isolates, one genotype each, every strain-carrying perturbation names its isolate
- [ok] L2 released_value_fidelity: the 62062 stored rows are the admitted released rows, value for value
- [ok] L2 finite_values: 62062 of 62062 values finite
- [ok] L2 ho_cassette_matches_supplementary_data_1: 443 genotypes each hold exactly the HO cassette their Supplementary data 1 rows state
- [ok] L2 uncertainty_sanity: 0 labeled uncertainties, none a zero dispersion; 0 records report n_samples >= 2 with no uncertainty
- [ok] L2 isolate_genotype_round_trip: 443 stored genotypes equal their re-derivation from the pinned Peter 2018 releases
- [ok] L3 measurement_type_consistent: measurement types ['log2_ratio']
- [ok] L3 reference_zero: every reference is the matched 0 h pool at log2 ratio 0
- [ok] L3 sourced_quotes_are_verbatim: 21 quotes re-read against their sha256-pinned mirror files; 0 failed
- [ok] L3 compound_identity: environment edits: 59609 compound references carry a structure identifier; 2029 declare a typed gap (5 distinct compounds, unencodable)
- [ok] L3 media_compound_identity: medium components: 62062 compound references carry a structure identifier; 0 declare a typed gap (0 distinct compounds, unencodable)
- [ok] L3 media_membership: 0 records on a shared MEDIA_LIBRARY medium, 62062 on a medium deriving from one (1 distinct media)
- [ok] L4 isolate_descriptor_matches_table_s1: 443 descriptors and 27 HO deletions equal Supplementary Table 1 re-read from si3.xls
- [ok] L4 loss_of_function_calls_match_release: stored loss-of-function calls are the release's 1s, row for row by the matrix's own key, over 443 isolates: {'nonsense_or_sift': 101970, 'homozygous_frameshift': 62450}
- [rp] L1 canonical_gene_names: 1 genes carry conflicting common-name spellings (954 records; 0 case-only); 0 systematic names are not the genome's current name; 0 common names resolve to another gene
- [ok] L4 s288c_gene_containment: 1.000 of 5973 sequence-variant genes are SGD R64-4-1 genes (>= 0.9); a finding, never a gate
