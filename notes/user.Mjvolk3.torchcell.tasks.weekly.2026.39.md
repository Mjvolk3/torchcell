---
id: fvevd1vilz1zh43vcg33q8e
title: '39'
desc: ''
updated: 1790204613104
created: 1790204613104
---

## 2026.09.21

- [x] Superset admission: an already-served dataset whose loader only adds records is re-admitted incrementally once every served id is proven still produced, so the Kuzmin 2018/2020 dmf fix reached the graph without a full rebuild [[torchcell.knowledge_graphs.kg_manifest]] [[torchcell.knowledge_graphs.incremental-admission]]
- [x] KG slurm fixes found by those increments: build-tree conf/biocypher dirs chowned back after a rebuild, and a batch passed through the caller's env because `--export` splits on commas [[database.slurm.scripts.gilahyper_increment_kg-slurm_docker]] [[database.slurm.scripts.gilahyper_live_rebuild-slurm_docker]]
- [x] `dataset-label-names` worktree: every supported-dataset name is `Author Year (descriptor)` [[user.Mjvolk3.torchcell.tasks.weekly.2026.39.dataset-label-names]]
- [x] `datasets-figure-labels` worktree: scatter labels beside their own markers via a deterministic slot placer [[user.Mjvolk3.torchcell.tasks.weekly.2026.39.datasets-figure-labels]]

## 2026.09.23

- [x] `wt-cleanup-sweep` worktree: a sweep that removes worktrees whose work already landed, run after every `/enqueue-merge`, because 28 had piled up beside the primary checkout [[user.Mjvolk3.torchcell.tasks.weekly.2026.39.wt-cleanup-sweep]] [[scripts.wt_cleanup]]
- [x] SM media sourced from the papers (liquid, agar, and Zelezniak's recipe-deferred variant with no grams copied in) replace a zero-component stub, so two papers' synthetic minimal media no longer join on the string "SM" alone (#143) [[torchcell.datamodels.media-components#20260923---sm-media-formulations-issue-143]]
- [x] Caudal 2024: `SACE_` kept as part of the isolate code, since stripping it would silently lose 78 of 943 isolates, and isolate accounting now fails loudly (#73) [[torchcell.datasets.scerevisiae.caudal2024#20260923---sace_-header-prefix-and-loud-isolate-accounting-issue-73]]
- [x] Cachera 2023: the varying deletion stores its common name through the shared genome helper, so one gene keeps one spelling across datasets (#195) [[torchcell.datasets.scerevisiae.cachera2023]]
- [x] Issue 92 closed: the 11 datasets that failed L0 all pass L0-L4 after the 09.14 rebuilds, with a regenerable table from `scripts/verify_datasets.py` [[torchcell.verification.runners#20260923---issue-92-closed-by-rebuilds-all-11-datasets-pass-l0-again]]
- [x] Lint gate green again: two gated-experiment scripts landed unlinted (025 graph regularization, 029 closure), fixed, and pre-commit now lints experiments 016 and up locally, as CI does [[experiments.025-solid-growth.scripts.graph_regularization_how_not_what]]

## 2026.09.24

- [x] README shows panels a to c of the paper's Fig. 1, cropped by a script from the manuscript's own export so the image tracks the figure [[paper.nature-biotech.scripts.crop_fig1_readme]]
- [x] WS15 plan, status and handoff docs moved from the repo root into Dendron notes, so the July environmental/chemogenomic ingestion record sits in the plan hierarchy [[plan.ws15-env-chemogenomic-ingestion.2026.07.09]]
- [x] `database-expansion-bacteria` worktree: 50 E. coli and P. putida candidate datasets plus a 25-row reserve, ranked by measurements (instances times phenotype dimensionality), with the two schema blockers a bacterial loader must clear first [[user.Mjvolk3.torchcell.tasks.weekly.2026.39.database-expansion-bacteria]] [[experiments.database.expansion-bacteria]]

## 2026.09.25

## 2026.09.26

- [x] `test-suite-buildout` worktree: a hermetic pytest contract with opt-in flags and boundary guards, then phases 1 to 5 of contract, live-model, kg/graph/data, script and synthetic-raw-file loader tests, with yeastmine and the CPU benchmark monitor deprecated, so the suite exercises behavior rather than only imports [[user.Mjvolk3.torchcell.tasks.weekly.2026.39.test-suite-buildout]] [[test-campaign.2026.09.25]]
- [x] 008 epistasis document: Methods now says the released workbook fixes only the deletions a genotype names, so overexpression cannot be confirmed or excluded, and that the ten factors are not model genes (`notes-tex/008-xue-ffa-epistasis`)
- [x] `make ops-fast` and `OPS_HOSTS` so the ops panel stops paying for a 10.5 s eager `torchcell.knowledge_graphs` import and the radiant probes' timeouts; the package now resolves its public names lazily [[scripts.ops]]

## 2026.09.27

- [x] Test-suite phases 6 to 8 (item pipeline, remaining loaders, graph and release code, adapters, training stack, GEM, literature), each audited, and the exact tests exposed real defects fixed the same day [[user.Mjvolk3.torchcell.tasks.weekly.2026.39.test-suite-buildout]] [[test-campaign.2026.09.25]]
- [x] Loss fixes found by those tests: the soft-sort backward returned the negated gradient, and DistLoss paired a descending sort with ascending targets, plus SupCR ties and combined weights [[torchcell.losses.mle_dist_supcr]] [[torchcell.losses.mle_wasserstein]] [[torchcell.losses.multi_dim_nan_tolerant]]
- [x] `neo4j_query_raw`: the phenotype label index read a field the schema does not have and the parallel reference index read the wrong key, so both raised or missed; fixed [[torchcell.data.neo4j_query_raw]]
- [x] 008 Fig 1b draws the positive case a campaign is after, and Fig 3e and f recast each null model as the hypothesis that makes it natural [[experiments.008-xue-ffa.scripts.epistasis_model_intuition_drawio]]
