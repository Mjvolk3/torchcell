---
id: 84jh1hr5p7hmd87v07phg62
title: '40'
desc: ''
updated: 1790573860742
created: 1790573860742
---

## 2026.09.28

- [x] Test-suite phase 9 (SGA, verification runners, viz, scheduler, KG build scripts, adapters), audited; the SGA boxplot is fixed for matplotlib 3.11's `tick_labels` rename [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p9]] [[test-campaign.2026.09.25]] [[torchcell.sga.viz]]

## 2026.09.29

- [x] Data release program planned: versioned source and KG releases, docs, dataset showcase, download API and a supported-query drift gate, tracked as issue #464 [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.data-release-program]] [[plan.data-release-program.2026.09.29]]
- [x] KG releases record the `torchcell_version` they were built with, and version bumps became deliberate (`REL` minor, `DB` patch, `API` major), so a release number now means something [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.kg-release-versioning]] [[versioning]]
- [x] `tc-data` download API, LMDB artifact packager and client, so a user can fetch a built dataset instead of rebuilding it from raw files [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.tc-data-download-api]] [[database.tc-data-endpoint]]
- [x] Supported-query registry with a Cypher dependency extraction and drift check (pre-commit hook and CI job), so a schema change that breaks a published query is caught [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.supported-queries]] [[database.supported-queries]]
- [x] Sphinx docs build-out with API pages for every package and a zero-warning build, then showcase, downloads and compatibility pages wired in [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.docs-build-out]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.docs-wire-pages]]
- [x] Two dataset showcase pages generated from served-graph queries: essentiality with single-mutant fitness, and amino acids with betaxanthin [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.showcase-essentiality-smf]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.showcase-amino-acid-betaxanthin]] [[experiments.034-showcase-datasets]]
- [x] Independent re-verification of five showcase datasets against papers, SI and GEO: of 51 claims, 28 confirmed, 4 refuted, 18 partly confirmed [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.showcase-verification]] [[datasets.showcase-verification.2026.09.29]]
- [x] Test-suite phase 10: `neo4j_cell` process pipeline, DCell and the Dango bipartite GI model, audited [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p10]] [[test-campaign.2026.09.25]]

## 2026.09.30

- [x] Test-suite phases 11 to 18 in one day, each audited, covering trainers, transforms, most remaining loaders, verification rules, schema and graph code, embeddings and the GNN layers [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p11]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p12]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p13]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p14]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p15]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p16]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p17]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.test-suite-buildout-p18]] [[test-campaign.2026.09.25]]
- [x] `tc-data` endpoint deployed on the Radiant VM with five dataset archives packaged and round-tripped through the client, so the served datasets are downloadable [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.tc-data-download-api]] [[database.tc-data-endpoint]]
- [x] Provided-dataset docs pages under `datasets/scerevisiae` with a page standard, numbered paper-style figures, and a collection-size table generated from the newest release snapshot [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.docs-wire-pages]] [[experiments.034-showcase-datasets.scripts.served_dataset_counts]]
- [x] Model, loss and trainer fixes from the test campaign's findings: DCell auxiliary losses summed as in Ma et al. 2018 and trainers calling the loss in its current order, Dango GI reading its own loss keys, CGT batch size from `num_graphs`, the incidence cache tied to its graph, and the flux layer keeping no-GPR boxes [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-dcell-loss-sum]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-dcell-trainers-loss-order]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-dango-gi-loss-key]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-equivariant-cgt-sizes]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-graph-processor-cache]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-flux-gem-int-trainer]]
- [x] Data-path fixes: every pinned loader verifies its raw sha256 at build time, deduplication pools uncertainty by its statistic, datamodule splits keep their integrity and honor a custom collate, and sequence and genome code refuses bad inputs by name [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-loader-sha256-on-build]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-sha256-sweep-followups]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-dedup-variance-pool]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-cell-datamodule-splits]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-perturbation-subset-collate]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-sequence-genome-quirks]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-sequence-followups]]
- [x] Embedding datasets build, store and look up correctly again, and the literature backfill, server and MinerU role rules were tightened [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-embedding-datasets]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-embedding-followups]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-literature-backfill-server]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-literature-roles-and-raw-keys]]
- [x] COO binning given one edge convention and validated options; the dead `regression_to_classification_coo` copy and the unconstructable `GraphConvolution`/`GraphAttention` retired to the graveyard [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-coo-reg-to-cls]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.drop-reg-to-cls-coo]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.drop-graph-conv-att]]
- [x] PyPI publishing rejoins the semantic release, building the distribution and publishing it with the GitHub release [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.pypi-release]]

## 2026.10.01

- [x] Follow-ups to the fix wave: the two datamodules share one loader-kwargs helper and refuse a dense collate, `s288c_gb` retired, and Dango GI refuses a non-null `aggregation_norm` instead of silently ignoring it [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-perturbation-subset-loader-kwargs]] [[user.Mjvolk3.torchcell.tasks.weekly.2026.40.fix-dango-aggregation-norm]]
- [ ] The table note and the SI caption still say "pre-build ... not yet a versioned Neo4j DB build"; all 51 have been served as release 1.0 since 2026.09.17, so that framing needs the author's call [[torchcell.knowledge_graphs.releases]]
- [ ] Radiant VM: request a ~2 T block volume from NCSA; the NFS-backed store faults on every read (system database included) and Neo4j does not support NFS [[plan.kg-releases.2026.09.19]]
- [ ] Delete `/bulk/deprecated/2026.09.19/kg-releases-partial-backup-workdir` (373 G, the killed first backup) and `/db/deprecated/2026.09.19/kg-releases` if still present
- [ ] Decide fix PRs for the Phase 9 live-path findings: `sga/image.py` rotation sign (`_rotate(cents, -theta)` doubles the tilt; a 6-degree plate keeps 16 of 35 colonies), the watershed NaN marker, the unreachable S flag and the dropped bottom-corner colonies; `viz/transformer_diagnostics.py` with `residual_ratios=None` (what the trainer passes when its accumulator is empty) writes a 4.5-gigapixel PNG; the scheduler's explicit-epoch path and `get_last_lr`; the verification runners' backwards L4 label; `create_kg`'s recorded script path; `embedding.__add__` mutating its left operand
- [ ] Register the trusted publisher on pypi.org: project `torchcell`, owner `Mjvolk3`, repository `torchcell`, workflow `semantic-release.yaml`, environment `pypi`. User-only.
