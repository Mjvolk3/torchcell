---
id: 84jh1hr5p7hmd87v07phg62
title: '40'
desc: ''
updated: 1790573860742
created: 1790573860742
---

## 2026.09.28

- [x] Test-suite phase 9 (SGA, verification runners, viz, scheduler, KG build scripts, adapters), audited; the SGA boxplot is fixed for matplotlib 3.11's `tick_labels` rename [[test-campaign.2026.09.25]] [[torchcell.sga.viz]]

## 2026.09.29

- [ ] The table note and the SI caption still say "pre-build ... not yet a versioned Neo4j DB build"; all 51 have been served as release 1.0 since 2026.09.17, so that framing needs the author's call [[torchcell.knowledge_graphs.releases]]
- [ ] Radiant VM: request a ~2 T block volume from NCSA; the NFS-backed store faults on every read (system database included) and Neo4j does not support NFS [[plan.kg-releases.2026.09.19]]
- [ ] Delete `/bulk/deprecated/2026.09.19/kg-releases-partial-backup-workdir` (373 G, the killed first backup) and `/db/deprecated/2026.09.19/kg-releases` if still present
