---
id: 622ot8f0s1thwmmqak8bl9c
title: Build_splits
desc: ''
updated: 1795561802556
created: 1795561802556
---

## 2026.11.24 - Pinned splits

Writes `torchcell/tasks/data/<task>.splits.csv.gz` and `results/splits_summary.csv`. Single-gene tasks get 14 splits (random x5, identity 30 % x3, identity 50 % x3, position x3); the pair task gets 17 (random x5, four gene-holdout families x3).

## 2026.12.29 - `--tasks` builds a subset and merges the summary

The dev stores of the original four tasks have been rebuilt since their splits were
pinned (`ecoli_growth_rate_campos2018` now holds 4,024 records and its label moved from
`fitness` to `environment_response`), so a full rerun would change four pinned sha256 and
silently regress the benchmark. `--tasks <name> ...` (default all) now builds only the
named tasks and merges their rows into the existing `results/splits_summary.csv` and
`results/splits_sha256.json`, keeping the rows of the tasks not rebuilt and re-sorting by
`ECOLI_TASKS` order. The 12 tasks of [[torchcell.tasks.ecoli]] were built that way;
`git diff torchcell/tasks/data/` is empty for the four original split files. `gene_groups`
also reads the protein clusters by `task.genome.ASSEMBLY_SET` rather than
`task.spec.assembly_set`, because those differ for the Baba 2006 growth-yield tasks.
