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

## 2026.12.10 - Ridge with the validation-selected penalty, OLS as a reference

The pages and figures now present ridge with the penalty selected on validation (rows of `linear_probes.csv` with `selected` true) as the baseline, and ordinary least squares (`lambda` 0) as a labeled reference: a black tick across each bar in the figures, and an `OLS reference (λ = 0)` row below each split family in the tables. Every representation column header names the metric. A new table per task lists the selected penalty of each seed. The grid is read from the run table, not repeated in the script. See [[experiments.050-ecoli-benchmark.campaign.ridge-sweep]].
