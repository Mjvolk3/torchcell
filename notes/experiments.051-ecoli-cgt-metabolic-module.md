---
id: g92zw3e3tm4s3fynra8as40
title: 051 Ecoli Cgt Metabolic Module
desc: ''
updated: 1796832303105
created: 1796832303105
---

## 2026.12.09 - E. coli CGT with the metabolic module, first build

Goal: hand a colleague the Cell Graph Transformer with STRING graphs and the metabolic module on the four E. coli benchmark tasks of [[experiments.050-ecoli-benchmark.scripts.build_splits]] (Campos 2018 growth rate and morphology, Babu 2014 gene interaction, Fuhrer 2017 metabolome), on the pinned splits and scored with `task.score`.

### What is built

| piece | source | measured on 2026-12-09 |
|---|---|---|
| gene tokens | protein-coding loci of `ecoli_K12_MG1655_ASM584v2` with an embedding | 4,290 |
| gene features | CaLM (768) and ProtT5 (1,024), written by experiment 050 `embed_genes.py` | width 1,792 |
| gene graphs | STRING v12.5, taxon 511145, six evidence channels, [[torchcell.graph.ecoli_graph]] | 4,139 of the 4,290 tokens are in the slice |
| metabolism | iML1515 from BiGG, [[torchcell.metabolism.ecoli_gem]] | 2,712 reactions, 1,877 metabolites, 1,513 of 1,516 gene ids are tokens |

Counts come from `results/cell_graph_and_tasks.json` ([[experiments.051-ecoli-cgt-metabolic-module.scripts.ecoli_cgt_data]]) and `results/string_mirror_511145_v12.5.json` ([[experiments.051-ecoli-cgt-metabolic-module.scripts.provision_ecoli_string]]).

Everything is in MG1655 names because STRING and iML1515 both use them. Three tasks are written against BW25113; their genes are renamed through the one-to-one ECK crosswalk. Samples kept of benchmark samples: growth rate 3,567 of 3,573, morphology 3,567 of 3,573, gene interaction 40,658 of 40,658, metabolome 3,619 of 3,624.

### Where metabolism enters the prediction

With `--flux` the head reads the iML1515 flux vector. That head emits one value, so it covers growth rate and gene interaction. Morphology (15 targets) and the metabolome (7,534 ions) use the pooled vector head, where the reaction and metabolite stores are in the cell graph and not on the forward path. A flux read-out with more than one output is not written yet.

### State

The trainer ([[experiments.051-ecoli-cgt-metabolic-module.scripts.train_ecoli_cgt]]) ran two-epoch smoke runs on every task and option. No training result exists yet. Nothing is queued; a dated campaign note comes before the first `sbatch`.

### Open

- Evo 2 embeddings are not added. The `evo2` package is not installed in the torchcell environment on GilaHyper.
- A data-lake copy of the STRING and GEM tiers is not served, so a failed or changed source fetch raises and does not fall back.
- The core modules [[torchcell.graph.string_db]], [[torchcell.metabolism.bigg_gem]] and [[torchcell.metabolism.bipartite]] are taken unchanged from the experiment 048 branch (PR #1179), which has not landed.
