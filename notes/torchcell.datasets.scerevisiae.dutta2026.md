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

## 2026.12.02 - Independent review

Recount from `si3.xlsx` (sha256 `850e398d...`), read without the loader:

| sheet | released rows | stored | held out (rule: rows) |
|---|---|---|---|
| Supplementary data 2 | 19432 | 424 | dose_unit_not_stated: 18986; strain_has_no_panel_genome: 19; strain_not_in_supplementary_data_1: 3 |
| Supplementary data 6A | 182142 | 61638 | compound_identity_not_released: 120504 (302 of 455 compound labels) |
| total | 201574 | 62062 | 139512 |

- The processed LMDB holds 62062 entries; every admitted compound's stored rows equal its released rows; Supplementary data 6A has no repeated (strain, compound) pair, so nothing is collapsed.
- The 446 `ypd` benchmark rows are 424 stored plus 22 held out, one row for each of the 22 held-out strains; none of those strains appears in Supplementary data 6A.
- Quotes re-read verbatim in `paper.md` (sha256 `4c0241db...`): line 89 (100 uM dose), line 181 (30 C, 24 h), line 195 (fitness definition), line 45 (replicates).
- The compound-code hold-out follows the owner's ruling of 2026-10-15 ("Representability precedes storage", [[database.constitution]]).

Follow-ups for the owner, not violations:

- `strain_has_no_panel_genome` (19 rows) includes FY4, CEN.PK, RM-11 and SIGMA, which have assemblies outside the Peter 2018 panel. Caudal 2024 holds FY4-6 out the same way.
- `dose_unit_not_stated` includes seven carbon-source conditions (`GLU10`, `glu_0.01`, `gal_0.01`, `gal_2`, `gal_10`, `gly_2`, `gly_10`). The `cond` column writes the stored `ypd` condition as `Glu_2`, which matches the Methods' "dextrose 2%", so these levels read as percent, but no source states the unit.
- Supplementary data 6A column `bc_id` (one value per strain, e.g. `BKH` -> `BC100`) is not kept in `strains.json`. It does not match the Supplementary data 1 `###` column (`AEA` is `###` 2 and `BC75`), so it does not resolve which of the two transformants of `BSL` or `CML` was pooled.
- The Fig. 2 legend's "n = 3 for each condition" (paper.md line 77) is ambiguous between replicates and levels per compound; `n_samples` stays a typed gap, and the `BENCHMARK_REPLICATES` note now says so.
