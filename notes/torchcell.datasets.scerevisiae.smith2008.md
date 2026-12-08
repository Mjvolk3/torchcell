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

## 2026.12.07 - Independent review

- Recount off the raw mirror (`si1.xls`, `si2.xls`, sha256 pinned): Dataset S1 has 5 header rows (Name, Strain, Cond, Replicate, Dye), 4,342 distinct transcript rows by 24 arrays, 104,208 numeric cells and no blanks; 6 arrays per strain and condition, 3 per dye. Dataset S2 has 218 arrays (109 segregants in each condition) by 4,482 probes, 973,116 numeric and 3,960 blank cells.
- Released 242 arrays; stored 24 records (the dev store's LMDB holds 24 entries; record 0 is BY1E and record 23 is RM11g, value for value). Held out 218 segregant arrays, reason `genotype_not_in_release`: "Genotypes have been previously characterized [21]" (paper.md, sha256 `954ce0b5...`); the Brem and Kruglyak 2005 marker matrix is not mirrored.
- Quotes re-read against `paper.md`: media, reference RNA, genotype deferral, harvest, retained transcripts, Dataset S1 legend, processing and array platform each occur verbatim exactly once.
- Fixed: `experiments/database/scripts/smith2008_release_inventory.py` read Dataset S1 with 3 header rows, so it reported 4,344 probe rows, 104,232 numeric cells (the Replicate row counted as data) and 24 blanks (the Dye row). It now reads 5 header rows and reports 4,342 rows, 104,208 numeric cells and 0 blanks, agreeing with the loader.
