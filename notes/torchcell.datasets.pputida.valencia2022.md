---
id: u86hm8bz9kjnnveodyrdp58
title: Valencia2022
desc: ''
updated: 1796691215306
created: 1796691215306
---

## 2026.12.07 - Dev store build and L0-L4 verification

Built under slurm (jobs 8798, 8799) with `--retire-existing --verify`.

| Store | Stored | L0 | L1 | L2 | L3 | L4 | Genome-reference findings |
|---|---|---|---|---|---|---|---|
| free_fatty_acid_titer_valencia2022 | 2373 | pass | 2373 = 2373 | 2373 values | pass | 2373 agree with mirror workbook | containment 1.000 of 3 genes (reported, not gated) |
| free_fatty_acid_degradation_valencia2022 | 108 | pass | 108 = 108 | 108 values | pass | 108 agree with mirror workbook | containment 1.000 of 3 genes (reported, not gated) |

Reports: `/scratch/projects/torchcell-scratch/data/torchcell/<store>/preprocess/verification_report.json`.

## 2026.12.17 - The 56 content-id collisions are cross-panel cultures, not reprints

The 2026-12-17 full KG build (job 10299) was refused by the rebuild preflight
`mapped_store_collisions`: `free_fatty_acid_titer_valencia2022` measured 56 groups of
records sharing one `Experiment` content id, 67 records beyond the first of each group
(45 pairs, 11 triples), so those 67 released measurements would be in the LMDB and absent
from the graph. `free_fatty_acid_degradation_valencia2022` measured 0.

**Verdict: all 56 groups are case (b), distinct measurements.** None is one measurement
printed twice, so nothing is declared in `EXPECTED_CONTENT_ID_COLLISIONS`.

Measured over the pinned workbook `data/42003_2022_4336_MOESM4_ESM.xlsx`:

| Fact | Value |
|---|---|
| Collision groups / extra records (before the fix) | 56 / 67 |
| Groups with two members in ONE sheet | 0 |
| Released columns that differ inside a group | none; `Thioester` is printed by Figs. 3a, 3b and Suppl. Fig. 3a and not by 4a, 4b, 5a, 5c (17 groups) |
| Titers of every collision member | 0.0 g/L |
| Panel pairs: shared (strain, plasmid, medium, product, A/B/C) keys | 882 |
| of which agree in titer / agree at a nonzero titer | 137 / **0** |
| Stored rows reading exactly 0.0 g/L | 741 of 2373 |
| Per-panel `Blank Media` control rows | Figs. 3a, 3b, 4a, 4b: 27 each; Suppl. Fig. 3a, 3b: 3 each |

The sheets are figure panels, and the panels that repeat an arm (3b+4b 21, 3a+4a 16,
3a+5a 7, 3a+4a+5a 6, 3b+4b+5c 5, 4b+5c 1) are each their own production run: panels never
agree on a nonzero titer, each run carries its own blank controls ("every production run
had blank media controls (n = 3)"), the Methods state every quantification used "three
biologically independent samples (n = 3) where each replicate was started from a different
colony", and the Results compare panels as a reproducibility statement ("aside from the
3KO strains which performed similarly to what was reported in Fig. 3").

**Fix.** `replicate_id` is now the released culture label `"<sheet name> <Triplicate>"`
(`"Figure 3b A"`), both halves verbatim from the release, which is the schema field's
documented use (the Nichols 2011 `"Table S2 row <n>"` precedent) and what makes
(strain, condition, `replicate_id`) name one culture. No schema change, no synthetic
discriminator, no record dropped or merged. The titer loader's verifier now joins on
deletions, plasmid genes, medium, product and that label, and adds
`every_record_is_a_distinct_culture`. The degradation family is unchanged: Figure 2 is a
single sheet, so its A/B/C labels already name one culture each.

Rebuilt into a throwaway root (`/scratch/tmp/collisions-valencia2022/`) against the real
mirror: 2373 records, `content_id_collisions` `{n_records: 2373, n_distinct: 2373,
n_groups: 0, n_records_lost: 0}`, L0-L4 all pass. The record count is unchanged, but every
record's `replicate_id` changed, so the served store must be rebuilt.
