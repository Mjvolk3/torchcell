---
id: fdwuumyculso1te5xi51w9u
title: __init__
desc: ''
updated: 1795561749148
created: 1795561749148
---

## 2026.11.24 - Benchmark tasks package

Exports `load_task`, the one import a benchmark script needs, with the task and split objects. Overview and usage: `docs/source/benchmark/ecoli/index.md`. Built by experiment 050 ([[experiments.050-ecoli-benchmark.scripts.build_splits]]).

## 2026.12.29 - `classification_metrics` exported

The package now exports `classification_metrics` beside `regression_metrics`, for the one
task whose label is binary. `TASKS` lists 16 names: the original four plus the 12 added
for the datasets experiment 052 trains on ([[torchcell.tasks.ecoli]]).
