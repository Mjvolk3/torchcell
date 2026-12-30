---
id: alnruwlxipbml8fvge96mff
title: Website_pages
desc: ''
updated: 1795570050758
created: 1795570050758
---

## 2026.11.24 - Website pages

Rewrites the Sphinx benchmark pages as Docusaurus MDX under `experiments/050-ecoli-benchmark/website/benchmark/ecoli/` and adds the examples page. The website branch (`website-benchmark-scaffold`) copies that directory into `website/docs/benchmark/ecoli/`.

## 2026.11.24 - Pages moved to the benchmark website only

The Sphinx benchmark pages were removed (owner: the pages belong on the benchmark website, not Read the Docs). This script now writes the website pages directly: an overview and one page per task under `experiments/050-ecoli-benchmark/website/benchmark/datasets/ecoli/`, with one web-sized figure per task (horizontal bars, one panel per split family; the lighter shade is the summed pair representation) and the best mean of each table row in bold. It replaces `results_page.py`.

## 2026.12.29 - Sixteen pages, two metric families, and the knockdown wording

One page per task for all 16, with a written description of what each dataset measured.
Three changes let the new tasks share the generator:

- `metrics_for(task)` returns `CLASSIFICATION_METRICS` (AUROC, average precision, Brier
  score) for a task whose label is binary and `METRICS` otherwise, so the figures, the
  tables and the axis labels of `ecoli-gene-essentiality-baba2006` name its own
  statistics. `best_table` builds the overview's best-representation table per metric
  pair, so the regression tasks and the binary one are two tables and every column header
  names its statistic.
- The example-script section is conditional: the 12 new tasks have no example of their
  own and point at `load_ecoli_tasks.py` and the four worked examples instead.
- `perturbed(task)` says `deleted` or `knocked-down` per task, because the Rapp 2026 and
  Wang 2018 libraries are CRISPRi knockdowns, not deletions, and a page about the
  essential genes of a knockdown library has to say which.

`BOARDLESS` now holds 12 of the 16 tasks with the reason each has no board: too many
targets for one upload (Fuhrer 7,534, Rapp 1,321, Rapp targeted 339), a binary label the
service does not grade, or the board export not having been run
([[experiments.050-ecoli-benchmark.scripts.export_boards]]). The four original pages
changed only in prose; their numbers are untouched, because their probe runs were not
rerun.
