---
id: g4x3m1ohn4dzhiexxscb0b9
title: Spellman1998
desc: ''
updated: 1796997099731
created: 1796997099731
---

## 2026.12.11 - Dev store build and verification (slurm job 9247)

Store: `/scratch/projects/torchcell-scratch/data/torchcell/microarray_ratio_spellman1998`, class `MicroarrayRatioSpellman1998Dataset`. 60 arrays released, 57 stored, 3 held out (DBY8725 host, see the gate commit). Estimated size 0.02 GB.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | pass, 57 records validated |
| L1 | count | gate | pass, observed 57, expected 57 |
| L2 | ratio_finite | gate | pass, 418539 values |
| L2 | reference_keys_match_experiment | gate | pass, 57 of 57 |
| L2 | released_ratio_fidelity | gate | pass, 57 arrays, 418539 values stored exactly once |
| L3 | reference_ratio_zero | gate | pass, 418539 values |
| L3 | sourced_value_audit | gate | pass, 30 sourced values quoted |
| L4 | genome-reference rules | report | 0 findings, none gate |

## 2026.12.11 - Independent review and rebuild (slurm job 9252)

Recount from the four family SOFT files with a parser written apart from the loader: 60 arrays, 489,792 spot rows, 440,650 non-empty `VALUE` cells (GSE22 129,376; GSE23 185,096; GSE24 104,067; GSE25 22,111), no `ID_REF` released twice in any table. Stored: 57 records, 418,539 values; the difference is the three GSE25 arrays (22,111 values) held out with their reasons in `release_accounting.json` (GSM899 and GSM1111, strain #31 with no stated background; GSM1110, reference channel not stated). Three stored arrays (GSM852, GSM898, GSM973) were compared with the raw `VALUE` column directly and match exactly. Spot rows with an empty `VALUE` are not keys: 5,788 of them carry an `UNF_VALUE` (the submitter's flagged spots, the paper's "Spots of poor quality ... were removed from further consideration"), the rest carry no ratio at all.

Fixes: the shaking-speed quote now contains the rpm it backs; the alpha-factor `duration_hours` gap is `deferred_pending_source_review`, because the paper's online data set ("A complete data set for this article is available at www.molbiolcell.org.") is not mirrored and is where the sample-number-to-minutes mapping would be read. Follow-up: download that data set from https://doi.org/10.1091/mbc.9.12.3273 into the library's `si/` and close the gap.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | pass, 57 records validated |
| L1 | count | gate | pass, observed 57, expected 57 |
| L2 | ratio_finite | gate | pass, 418539 values |
| L2 | reference_keys_match_experiment | gate | pass, 57 of 57 |
| L2 | released_ratio_fidelity | gate | pass, 57 arrays, 418539 values stored exactly once |
| L3 | reference_ratio_zero | gate | pass, 418539 values |
| L3 | sourced_value_audit | gate | pass, 31 sourced values quoted |
| L4 | genome-reference rules | report | 0 findings, none gate |
