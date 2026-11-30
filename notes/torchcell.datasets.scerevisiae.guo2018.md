---
id: 4jwt1pg9lv5g59uovau1rng
title: Guo2018
desc: ''
updated: 1796070749803
created: 1796070749803
---

## 2026.11.30 - Three guide+donor libraries, 3,181 records

Guo 2018 (Nat Biotechnol 36:540, doi:10.1038/nbt.4147) releases three supplementary
tables of pooled guide+donor screens, loaded as three dataset classes:

| table | class | released cells | stored | held out |
| --- | --- | --- | --- | --- |
| Supplementary Data 1 (`si/si4.xlsx`) | `CrisprSgs1TilingGuo2018Dataset` | 381 | 237 | 144 |
| Supplementary Data 2 (`si/si5.xlsx`) | `CrisprSgs1SubstitutionGuo2018Dataset` | 528 (132 x 4 HU doses) | 456 | 72 |
| Supplementary Data 3 (`si/si6.xlsx`) | `CrisprOrfSmorfDeletionGuo2018Dataset` | 2,640 (660 x 4 screens) | 2,488 | 152 |

The held-out cells are the non-targeting controls (`control_junkguide+junkdonor_N`,
`control_junkguideA/B+donor_<residue>`, `notarget_N`): a guide+donor that edits no locus
has no identified perturbation for a record to state, so each is listed with its values
in `preprocess/dropped_records.json`.

Decisions worth re-reading before the next build:

- The record is the released average log2 FC with its two-tailed Z-test p-value. The
  per-replicate READ COUNTS are released but no per-replicate log2 FC and no dispersion,
  so the uncertainty fields are typed `not_reported_by_primary` gaps and nothing is
  recomputed.
- The Bonferroni TRUE/False column is exactly `p < alpha` for all 3,549 released cells
  (`audit_significance_calls` raises on a disagreement), so it is not a second stored
  value.
- The 235 nt `guide+donor sequence` splits into head(18) + N20(20) + sgtail(99) +
  donor(80) + tail(18); the three constant blocks are the Methods' own strings and are
  checked on every contig.
- Supplementary Data 3's systematic names go on `CrisprDeletionPerturbation` with the
  spacer and donor; Supplementary Data 1 and 2 release only the allele label against the
  symbol `SGS1`, so they go on `ReleasedIdentifierPerturbation`
  (`released_kind=sequence_allele`), which carries no construct field -- their contigs
  are therefore not on the record. An additive construct carrier for an in-gene CRISPR
  allele is the change that would store them.
- The essentiality screen's control arm is a strain lacking Cas9 in the same medium, so
  its 622 records carry no environmental edit; `UNPERTURBED_RECORDS` declares the count
  for the L3 `environment_perturbed` rule.

## Build verification (L0-L4)

Built under slurm (jobs 8236, 8237, 8238), verified with `run_environment_response` entries.

| Store | Released rows | Stored | Held out (non-targeting controls) | L0 | L1 | L2 | L3 | L4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| crispr_sgs1_tiling_guo2018 | 381 | 237 | 144 | ok (237 valid) | ok (count, pair uniqueness, gaps) | ok (237 values) | ok | finding only: SGS1 not in current genome (x237) |
| crispr_sgs1_substitution_guo2018 | see dropped_records.json | 456 | see dropped_records.json | ok (456 valid) | ok | ok (456 values) | ok | finding only: SGS1 not in current genome (x456) |
| crispr_orf_smorf_guo2018 | 2640 | 2488 | 152 | ok (2488 valid) | ok | ok (2488 values) | ok | ok (622/622 genes in S288C) |

Reports: `preprocess/verification_report.json` in each store.
