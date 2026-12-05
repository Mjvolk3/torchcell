---
id: un24hlb97c5km69rqxv2mqg
title: Gameiro2025
desc: ''
updated: 1796491462597
created: 1796491462597
---

## 2026.12.05 - Dev store build and L0-L4 verification

Store: `$DATA_ROOT/data/torchcell/degron_cgi_gameiro2025` (slurm job 8539, `--retire-existing --verify`). Released rows: 5620 ORFs x 3 agents = 16860; stored records: 16860; dropped: 0 (`preprocess/dropped_records.json`). One HU p-value released as `#NUM!` (YDR141C) is a typed gap.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural, reference_structural | gate | pass, 16860 each |
| L1 | count, pair_uniqueness, interaction_order, provenance_gaps | gate | pass |
| L2 | score_finite, p_value_in_unit_interval, released_values, uncertainty_sanity | gate | pass |
| L3 | reference_zero, reference_environment, signed_unclamped, provenance_audit (7), compound_identity, media_compound_identity, media_membership | gate | pass |
| L4 | gene_containment_sgd (1.000 of 5620), current_genome_genes (all 5620) | report | finding only |
| L1 | canonical_gene_names | report | 0 conflicts |

Report: `$DATA_ROOT/data/torchcell/degron_cgi_gameiro2025/preprocess/verification_report.json`

## 2026.12.05 - Independent review and rebuild

Recount from the raw mirror `si/si5.xlsx` (sha256 `c664ceaa...`): 5,620 data rows below the header at row 13, 0 blank rows, 5,620 distinct systematic names (all already upper case), 884 rows with no standard name. Stored CGI records: 5,620 x 3 = 16,860 (slurm job 8540, `--retire-existing --verify`, verification passed, commit `7902497b8`). Difference between released CGI cells and stored records: 0. The one HU p-value released as `#NUM!` (YDR141C) is a typed gap.

Fixed in review:

- ORFs are stored verbatim; the loader no longer upper-cases them (a no-op on this release, but still a transform of the released identity).
- `Environment.duration_hours` carries a typed `ProvenanceGap`: "Colony arrays were grown at 30°C and photographed after 24 and 48 h with a colony imager (Phenobooth; Singer Instruments)." Nothing states which time point feeds Table S4.
- The tests used made-up cells for YDR141C, YBL033C and a lower-case `YAL016C-b`; they now copy the real cells, and a data-gated test reads the real Table S4.

What Table S4 carries that this store does not, with counts:

| Columns | Cells | Why |
|---|---|---|
| eight normalized colony sizes (control, IAA, MMS, IAA+MMS, HU, IAA+HU, CPT, IAA+CPT) | 44,960 | follow-up colony-size loader; no measurement-type member for a median-centered relative colony size |
| control vs IAA `p.value` | 5,620 | goes with the colony sizes it tests |
| `class.fitness` | 5,620 | the authors' call; not exactly reproducible from the stated rule (YGR245C is 'Not affected' although its released values meet the rule) |
| three `class.CGI` | 16,860 | thresholded calls; all 16,860 reproduce from size, CGI score and p-value |
| `description` | 5,620 | SGD free text, not a measurement |

Tables S1 (competition, si2.xlsx) and S3 (AID-v1, si4.xlsx) are separate measurement families for follow-up loaders.
