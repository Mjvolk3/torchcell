---
id: xfh7djqjeigfyap5m2pgsd8
title: Strain_identity_census
desc: ''
updated: 1796790570087
created: 1796790570087
---

## 2026.12.08 - Census of strain names against name-free identities

`experiments/database/scripts/strain_identity_census.py` streams every record of every dev store read-only and writes, per store, the distinct strain statements of its reference genomes with their `StrainIdentity` hash, then joins the stores into alias groups, indistinguishable groups, collisions and review candidates. Design and findings: [[torchcell.datamodels.strain_identity]].

Run of 2026-12-08, CPU only, `experiments/database/scripts/strain_identity_census.slurm`:

| job | stores | elapsed | MaxRSS |
|---|---|---|---|
| 8922 | 302 stores under 4 GB, 8 workers | 3 min 43 s | 27.7 GB |
| 8923 | 14 stores of 4 to 40 GB, 8 workers | 4 min 31 s | 51.2 GB |
| 8924 | `dmf_costanzo2016`, `dmi_costanzo2016` (20,705,612 records each), 2 workers | 10 min 11 s | 24.7 GB |

MaxRSS includes the LMDB pages the kernel maps for the cursor, which are file-backed. Four `_verify_*` stores (under 20 MB each) were rescanned in the shell after the scanner learned the oldest reference format (`species` and `strain` only); every other store's shard is from the three jobs.

Outputs, tracked because they are reproducible only against the dev stores of that day:

- `experiments/database/results/strain_identity_census.json`: 316 stores, 788 strain statements, the name-bearing genotype keys of each store.
- `experiments/database/results/strain_identity_alias_table.json`: the global groups and the summary counts.

Two failures fixed on the way, both recorded here because they change how a stale store must be read:

- Jobs 8914 and 8915 failed with `ValueError: 'growth_selection' is not a valid ReporterReadout`. A store built on another branch pickles an enum member this checkout lacks, so `pickle.loads` cannot read it. The scanner now maps every pickled torchcell class to its plain value.
- Job 8919 was cancelled at 39 GB: `random_utr_growth_cuperus2017` stores its reference inline and different on every record, and the scanner was keeping each one. An inline reference is now reduced to the strain statements it carries before it is keyed.
