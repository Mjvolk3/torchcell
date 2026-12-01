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
| crispr_sgs1_substitution_guo2018 | 528 | 456 | 72 | ok (456 valid) | ok | ok (456 values) | ok | finding only: SGS1 not in current genome (x456) |
| crispr_orf_smorf_guo2018 | 2640 | 2488 | 152 | ok (2488 valid) | ok | ok (2488 values) | ok | ok (622/622 genes in S288C) |

Reports: `preprocess/verification_report.json` in each store.

## 2026.11.30 - Review pass, three fixes and a rebuild

Independent recount off the mirror agreed with the build: `si4.xlsx` 381 data rows
(237 targeting, 144 controls, no duplicate member names), `si5.xlsx` 132 rows x 4 dose
blocks = 528 cells (114 x 4 targeting; the 19 trailing sheet rows are empty in every
column), `si6.xlsx` 660 rows x 4 screen blocks = 2,640 cells (622 x 4 targeting; the
four blocks name the same 622 targets, only the control label differs, `notarget_N` in
the essentiality block and `no-target_N` in the other three). Released 3,549 cells,
stored 3,181, held out 368. The `p < alpha` identity was re-derived outside the loader
and holds for all 3,549. Three quotes (`_STRAIN_QUOTE`, `_SC_URA_QUOTE`,
`_SMORF_DRUG_QUOTE`) and in fact all 22 `SourcedValue` quotes are verbatim substrings
of the pinned `paper.md`.

Fixed:

- **The reference genome named the wrong strain.** It was `YAC2563`, which IS the
  parent plus the Cas9 cassette, while the genotype also adds that cassette, so every
  record stated it twice and the essentiality screen's no-Cas9 control arm was stated
  as a Cas9 strain. It is now the parent `YAC2370` (`PARENT_STRAIN`).
- **`duration_hours` was a bare `48.0`.** Now `DURATION_HOURS`, quoting the Methods'
  2 d liquid outgrowth, with the smORF sentence quoted in its note.
- **`TRUE**` was normalized away.** Supplementary Data 1 writes 77 of its Bonferroni
  calls as the TEXT `TRUE**`, 7 as a boolean TRUE and 297 as boolean False (both other
  tables are booleans only: 65/463 and 203/2,437). Nothing in the article, in
  `si1.docx` (figure legends only) or in the table headers defines the asterisks, and
  starred and unstarred rows obey the same `p < alpha` identity.
  `parse_significance_call` now keeps the cell verbatim over a closed vocabulary and
  the counts are written to `preprocess/released_significance_calls.json`.

Rebuilt under slurm (jobs 8240, 8241, 8242) with `--retire-existing --verify`: 237,
456 and 2,488 records, each store's `run_environment_response` entry re-run and
passing.
