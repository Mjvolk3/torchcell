---
id: 7n5cn39f1gsluboifx0in0h
title: 2026 12 17 Full Kg Rebuild
desc: ''
updated: 1797499466002
created: 1797499466002
---

## 2026.12.17 - Why

Owner, 2026-12-16 and 2026-12-17: land every pull request that touches the database build, clean the repository, and run a full knowledge-graph rebuild on GilaHyper ("ok try to get as far as possible to get db build launch on ghyper"). The rebuild is full, not incremental, because the schema closure of every served store changed (enum and namespace additions from the bacterial and segregant waves), so incremental admission cannot apply.

## 2026.12.17 - What is in this build

Main at `1bc7a3d261`. Landed for this build on 2026-12-16 and 2026-12-17:

- Schema-carrying dataset pull requests: #1293 Nadal-Ribelles 2019, #1300 Albert 2018, #1607 Brettner 2024, #1610 Causton 2001, #1611 Nagalakshmi 2008, #1631 Gasch 2001, #1634 Kaplan 2009, #1635 Sadhu 2016, and Handfield 2013 before them. Every schema-change record is additive; `python -m torchcell.provenance.schema_change check` reads "61 record(s) carry every change" on the stacked tip.
- E. coli pull requests from the 2026-12-16 deposits: #1646 Opgenorth 2019, #1648 Taniguchi 2010, #1645 Jervis 2019, #1649 Fong 2005, plus the deposit record #1643 and the article-table gate route #1641.
- 307 public and 1 private mapped datasets (`dataset_adapter_map`, `PRIVATE_DATASET_ADAPTER_MAP`).

Left out, with the reason:

- #1458 Cuperus 2017: conflicts with main, three failing checks, and a possible duplicate of `ProteinFragmentComplementationPhenotype` not yet reviewed.
- #1303, #1344, #1388, #1389, #1411, #1455, #1471, #1515: the schema-grounding review of 2026-12-08 returned `reuse_existing`, `expand_existing` or `needs_owner` for a new class and the branch has not applied it.
- #1410 Decourty 2021, #1580 Si 2017, #1612 Chica 2026: a pipeline stage is blocked. #1597 Van Brempt 2022: never ran CI.
- Czajka 2022: the independent review blocked the loader, because three wrapped table cells are read from the PDF text layer with `pdftotext` on an operator instruction and not on a written owner ruling. It waits for the owner.
- #1155 and #1325 do not change what the build produces.

## 2026.12.17 - Preflight, measured

- `python -m torchcell.database.build_dataset_lmdb --list-stale --include-private --organisms scerevisiae,ecoli,pputida` at `1bc7a3d261`: 306 of 308 mapped stores stale. `python -m torchcell.provenance.build_manifest` names the changed symbols, for example `smf_costanzo2016`: `ASSEMBLY_SET_ACCESSIONS, AssemblySet, BACTERIAL_ASSEMBLY_SETS, BacterialGeneNamespace, FitnessPhenotype, GENE_ID_NAMESPACE_PATTERNS, GeneIdNamespace, GeneInteractionPhenotype, GenePerturbationType, ReferenceStrain`.
- Space: `/db` 3.7 T free (need 1.5 T), `/scratch` 878 G free, `/bulk` 20 T free. Dev stores outside `experiments/` total about 0.9 T, so retiring them in place would fill `/scratch`; the retired copies are moved to `/bulk/torchcell-superseded/2026-12-17/` while the sweep runs.
- Containers: `tc-neo4j-readonly` up, no `tc-neo4j-gen` or `tc-neo4j-build` left over.
- Node: 128 CPUs, 513 G. The owner's 031 training jobs hold 16 CPUs, 72 G and two cards, and are not touched.
- Store sizing from past sweep jobs (`sacct` MaxRSS joined with each task's log, 151 of the 306 stores): peak 73 G for `NadalRibellesPerturbSeq2025Dataset`, at most 38 G for every other known store; longest `RbTnseqBorchert2024Dataset` 5.5 h, the two Costanzo 2016 interaction stores 4.6 h and 4.4 h. 155 stores have only been built in process by the onboarding pipeline and have no slurm measurement.

## 2026.12.17 - How the store sweep is queued

Code: the detached worktree `torchcell.worktrees/build/kg-2026-12-17` at `1bc7a3d261`, so a later landing cannot change the code under a running task.

```bash
BW=$HOME/Documents/projects/torchcell.worktrees/build/kg-2026-12-17
L=/scratch/projects/torchcell/database/slurm
# 305 stores, longest known first, 64 G and 8 CPUs each, six at a time
sbatch --array=1-305%6 --cpus-per-task=8 --mem=64G \
    --export=ALL,CLASSES_FILE=$L/stale_classes_2026-12-17.txt,TORCHCELL_SRC=$BW \
    $BW/database/slurm/scripts/gilahyper_build_dataset_lmdbs_array.slurm
# the one store above 64 G
sbatch --array=1-1 --cpus-per-task=8 --mem=128G \
    --export=ALL,CLASSES_FILE=$L/stale_classes_2026-12-17_large.txt,TORCHCELL_SRC=$BW \
    $BW/database/slurm/scripts/gilahyper_build_dataset_lmdbs_array.slurm
# retired copies leave /scratch while the sweep runs
sbatch --export=ALL,WATCH_JOBS=<array id>:<large id> \
    database/slurm/scripts/gilahyper_move_superseded_stores_to_bulk.slurm
```

Each task runs `build_dataset_lmdb --retire-existing --verify`. A store whose verification fails loses its build manifest and reads stale again.

## 2026.12.17 - Decision rules, fixed before results

- A task that fails is read from its log and rebuilt after the cause is fixed; the graph build is not submitted while `--list-stale` prints anything.
- `python scripts/served_count_drift.py` after the sweep: a served count that decreased stops the build.
- The graph build runs from a worktree at the release tag's commit (`git rev-parse 'vX.Y.Z^{commit}'`), with `KG_ORGANISMS=scerevisiae,ecoli,pputida INCLUDE_PRIVATE=1` in the environment.
- Nothing here touches the owner's training jobs or `/db/experiments`.

## 2026.12.17 - Job ids and pick-up

Submitted 2026-12-17 03:26 CST from the detached worktree at `1bc7a3d261`.

| job | what | shape |
|---|---|---|
| 9881 | store sweep, 305 tasks, class list `/scratch/projects/torchcell/database/slurm/stale_classes_2026-12-17.txt` | 64 G, six at a time |
| 9882 | `NadalRibellesPerturbSeq2025Dataset`, list `stale_classes_2026-12-17_large.txt` | 128 G |
| 9883 | moves retired copies to `/bulk/torchcell-superseded/2026-12-17/` | 4 G, ends after 9881 and 9882 leave the queue |

Slurm granted 16 CPUs per task (two per requested core), so six tasks hold 96 CPUs and 384 G beside the training jobs' 16 CPUs and 72 G.

Pick-up, in order:

1. `sacct -j 9881,9882 -X -n -o JobID,State | awk '{print $2}' | sort | uniq -c`; read each failed task's log with `grep`, never `tail` (the logs are progress bars).
2. `build_dataset_lmdb --list-stale --include-private --organisms scerevisiae,ecoli,pputida` from the build worktree must print nothing.
3. `python scripts/served_count_drift.py`.
4. `DB(kg)` entry in `notes/versioning.md` through the merge queue, wait for the semantic-release tag, check out a worktree at the tag's commit.
5. `KG_ORGANISMS=scerevisiae,ecoli,pputida INCLUDE_PRIVATE=1 sbatch --export=ALL,TORCHCELL_SRC=<worktree>,BUILD_COMMIT=<sha> database/slurm/scripts/gilahyper_live_rebuild-slurm_docker.slurm`, then follow the `torchcell-db-build` skill.

The onboarding batch that still held the HamediRad 2018 and Melamed 2013 rows was stopped before submission so nothing else writes dev stores during the sweep; both rows wait at their gate for the next build.

## 2026.12.17 - Sweep result and the graph build

Sweep, measured: job 9881 ran 305 tasks from 03:26 to 18:20 CST, 302 completed; job 9882 (Nadal-Ribelles) completed in 9 min 42 s. Three stores needed a second look:

- `ProteomeMessner2021Dataset` failed its cross-check against the Messner 2023 store while that store was mid-rebuild; rerun 10274_1 passed.
- `ProteomeMuenzner2024Dataset` failed with `Caudal record 485 is BKK, not BLI`. The verifier located a Caudal 2024 isolate by row number, which the one-record-per-culture Caudal store (943 isolates, 971 records since `96c1a6e3fb`) no longer supports. Fixed in PR #1653 (`3626837b1a`); rebuilt from the tag commit in job 10287, `VERIFY OUTCOME: passed`, 795 records.
- `ObjectFeaturesHandfield2013Dataset` built 1,815,851 records in 17 min and holds a fresh build manifest, but its verification had not finished when the 12 h limit ended task 9881_99. Job 10298 runs the verification alone with a 36 h limit. The build's fence digests every build manifest, so a failed verification retires the manifest and the build refuses before the import.

`python scripts/served_count_drift.py`: 118 of 170 served datasets unchanged, the rest increased, two lower from landed restructurings of 2026-11-25 (`ProteomeMori2021Dataset` 7 to 3, `e0036f6f65`; `IsoprenolToleranceLim2025Dataset` 3 to 1, `2b81cd8f1a`).

Release pair: `DB(kg)` commit `bff4cdb04e` (PR #1654), bump commit and tag `v1.8.10` at `5d22fb38344c0d6d7dce55eb0adfea5660613706`. Build worktree `torchcell.worktrees/build/kg-v1.8.10`, detached at the tag. `--list-stale` from it prints nothing. Generation image `tc-neo4j-gen:5d22fb38344c` prebuilt by job 10297 (4 min 16 s).

Generation mode: per-adapter array, the mode the KG 4.0 release of 2026-10-17 was built in (the serial mode ran 17 h 38 min on 170 datasets without finishing; this build maps 308).

```bash
BW=$HOME/Documents/projects/torchcell.worktrees/build/kg-v1.8.10
cd $BW
KG_ORGANISMS=scerevisiae,ecoli,pputida INCLUDE_PRIVATE=1 GENERATION_MODE=array \
    sbatch --export=ALL,TORCHCELL_SRC=$BW,BUILD_COMMIT=5d22fb38344c0d6d7dce55eb0adfea5660613706 \
    database/slurm/scripts/gilahyper_live_rebuild-slurm_docker.slurm
```

Pick-up: the first job preflights, fences, starts the tier arrays and chains a follow-up that merges, imports, validates and swaps. A task without a `DONE` marker is re-run with `RESUME_JOB=<first job> RESUME_FROM=array`. Watch with `squeue --name=gen_adapter_standard,gen_adapter_large,gen_adapter_hoepfner` and `ls /db/database/biocypher-out/<ts>/adapters/*/DONE | wc -l`. After the swap: `scripts/kg_release.sh` backup, archive, ship, then the `DB(kg)` snapshot commit, per the `torchcell-db-build` skill.

Submitted 2026-12-17 19:18 CST as job 10299. Its `config` line reads `organisms scerevisiae,ecoli,pputida`, `include private 1`, commit `5d22fb38344c0d6d7dce55eb0adfea5660613706`.

## 2026.12.17 - Job 10299 refused, fixes, and the build that is running

Job 10299 was refused by the preflight after 2 min 38 s: five stores held byte-identical records that share one `Experiment` content id, 114 records in all. Measured by hashing every pickled record: Sharifpoor 2012 36, Mira 2010 7, Pereira 2014 2, Sousa 2013b 2, Valencia 2022 free fatty acid titer 67.

- Mira 2010, Pereira 2014, Sousa 2013b and Sharifpoor 2012 print one measurement twice (a gene under two functional headings, or one cross under each of its two kinases). Evidence is in each loader module, PRs #1656 to #1659, and the counts are declared in `EXPECTED_CONTENT_ID_COLLISIONS` (`df1ddeb629`). No stored record changed.
- Valencia 2022 was a loader defect: the 67 records are distinct cultures from separate figure panels that coincide at 0.0 g/L. `replicate_id` now carries the released sheet name and replicate letter (PR #1660). 2,373 records before and after; job 10312 rebuilt the store from the tag commit, `VERIFY OUTCOME: passed`, 0 collisions.

Release pair moved: `DB(kg)` commit `44427c3563` (PR #1661), tag `v1.8.11` at `1a3a6445949d8cd75a80827bd343a157bde6ed69`. Build worktree `torchcell.worktrees/build/kg-v1.8.11`. Image `tc-neo4j-gen:1a3a6445949d` (job 10313). All three preflight gates run by hand at the tag: 0 stale, 0 lane gaps, 0 undeclared collisions.

Adapter tests against the real stores (job 10301, at `v1.8.10`): 1,817 passed, 1 failed, `test_mohamed2020_tale_growth_rate_adapter.py::test_dev_store_emits_a_closed_declared_graph`. The failing line is the test's expectation of which labels the first sampled records carry (`("perturbation" in labels) is shape.perturbation`); the closed-graph, declared-property and dangling-edge assertions before it pass. Not fixed yet.

Submitted 2026-12-17 20:06 CST, same command as above with `BW=.../build/kg-v1.8.11` and `BUILD_COMMIT=1a3a6445949d8cd75a80827bd343a157bde6ed69`:

| job | what |
|---|---|
| 10314 | preflight, fence (308 build manifests), conductor; completed in 3 min 12 s |
| 10315 | generation, standard tier, 289 adapters |
| 10316 | generation, large tier, 19 adapters |
| 10318 | follow-up after both arrays: merge, endpoint gate, import, validate, swap, record |
| 10298 | Handfield 2013 verification alone, 36 h limit |

Output directory `/db/database/biocypher-out/2026-12-17_20-09-54`. Progress: `ls /db/database/biocypher-out/2026-12-17_20-09-54/adapters/*/DONE | wc -l` against 308.

## 2026.12.17 - Generation cancelled for the deduplication; the build running on v1.8.12

Owner, 2026-12-17: "yes we shouldn't be too literal and store duplicates. but we also shoulnd't be storing data that is just republished / repurposed from previous studies. I would rather make the c orrection now..." Jobs 10315, 10316 and 10318 were cancelled at 21:33 CST with 25 of 308 adapters generated; the leftover container `tc-neo4j-gen-27` was removed. That output directory (`/db/database/biocypher-out/2026-12-17_20-09-54`) is not reused.

Five loaders now store a row the source prints twice once, with the other printed row in the store's dropped-records ledger (PRs #1663 to #1667, through `fad70d24db`). `EXPECTED_CONTENT_ID_COLLISIONS` is empty. Store counts after job 10345, all built from the tag commit:

| store | before | after | ledger rows |
|---|---|---|---|
| `env_chemgen_mira2010` | 636 | 629 | 7 |
| `env_chemgen_sousa2013b` | 2,589 | 2,587 | 2 |
| `env_chemgen_pereira2014` | 515 | 467 | 48 |
| `dmi_sharifpoor2012` | 7,427 | 7,391 | 36 |
| `env_chemgen_mota2024` | 1,289 | 1,287 | 2 |

Pereira 2014's 48 are 2 sheet rows and 46 Table 1 cells that reprint a Table S1 or S2 row of the same paper; one of them (`RPL13B` against `RPL13b`) is matched ignoring letter case by the owner's ruling of the same day ("i think we do need to match and leave comment on dataset with this assumption."), and it is the only case-only match in the tables. Job 10345 printed `VERIFY OUTCOME: no_per_dataset_verifier` for all five (their family runner covers them); each family verification was run and passed on a scratch build of the same code before landing, and was not rerun on the dev stores.

Open, not acted on: Sharifpoor 2012's Table S7 carries Costanzo 2010 measurements. 1,715 records are identifiable from the sheet layout (kinase-as-array blocks with a non-kinase query); the 45 reused kinase queries cannot be separated from the 30 new ones from the release. torchcell serves no Costanzo 2010 dataset. They stay stored until the owner rules.

Release pair: `DB(kg)` commit `461f1f432b` (PR #1668), tag `v1.8.12` at `3003c63e10147f56ed7a788c0d73e2c933a34ac1`. Build worktree `torchcell.worktrees/build/kg-v1.8.12`. Image `tc-neo4j-gen:3003c63e1014` (job 10346, 6 min 31 s). Gates by hand at the tag: 0 stale, 0 lane gaps, 0 collisions.

Submitted 2026-12-17 22:50 CST, same command with the new worktree and `BUILD_COMMIT=3003c63e10147f56ed7a788c0d73e2c933a34ac1`:

| job | what |
|---|---|
| 10351 | preflight ("308 mapped datasets (scerevisiae,ecoli,pputida)"), fence, conductor; 3 min 12 s |
| 10352 | generation, standard tier, 289 adapters; `ArrayTaskThrottle` raised from 1 to 6 by `scontrol` on the owner's word ("i would rather run multiple at a time if it is possible given current mem constraints with 3 gpus training") |
| 10353 | generation, large tier, 19 adapters |
| 10355 | follow-up after both arrays: merge, endpoint gate, import, validate, swap, record |
| 10298 | Handfield 2013 verification alone, still running at submission (3 h 42 min) |

Output directory `/db/database/biocypher-out/2026-12-17_22-53-37`. At 22:55 slurm ran one large and two standard adapters beside the three training jobs and the Handfield job (104 CPUs, 460 G allocated).

## 2026.12.18 - Result: KG 5.0, release 2026.12.18-b3a3745c, serving on GilaHyper

Served from `/db/database/data` since 07:18 CST: 308 datasets (scerevisiae, ecoli, pputida), 178,461,339 nodes (served before: 143,075,581 nodes, 170 datasets). Version 5.0, paired with `v1.8.13`. The previous store is `/db/database/data.superseded.2026-12-18_07-16-26`.

Measured, the run that produced it:

| stage | job | start (CST) | duration | note |
|---|---|---|---|---|
| generation, 308 adapters | 10352, 10353 | 2026-12-17 22:54 | 5 h 52 min | standard tier cap 6, large tier 2, beside three training jobs |
| merge, first attempt | 10355 | 04:46 | 51 s | refused, below |
| merge and endpoint gate | 10687 | 05:37 | 49 min | resumed from the array output at `v1.8.13` |
| import | 10687 | 06:27 | 27 min 30 s | `neo4j-admin` itself 23 min 4 s |
| validate | 10687 | 06:54 | 22 min | 308 dataset nodes; live count equals CSV count for all 308 |
| swap | 10687 | 07:16 | under 2 min | `SERVING 178461339 nodes` at 07:18:03 |
| record, serial walk | 10687 | 07:18 | cancelled at about 2 h | one process, about a day at this size |
| record, parallel walk | 10709, 10728 | 11:05 | 1 h 44 min and 1 h 19 min of walking | below |
| stamp, release node, snapshot, CSV archive | 10728 | 14:18 | 31 min | CSVs at `/bulk/biocypher-out/2026-12-17_22-53-37` |

The merge refusals (job 10355, then dry run 10681) were rows equal in every stated value: three `Environment` ids where one adapter dumps `CultureEnvironment`'s optional slots as null and another has no such keys, and one `Media` id where Yunus 2026 and Werner 2023 list the same M9 salts in a different order. PR #1670 fixed the comparison; dry run 10683 passed in 18 min 21 s. The CSVs are `v1.8.12`'s (`3003c63e`); the merge onward ran from `v1.8.13` (`b3a3745c`), whose only difference under `torchcell/` or `biocypher/` is that comparison ([[versioning]], 2026.12.18).

Handfield 2013's verification, run alone as job 10298, passed after 11 h 50 min (1,815,851 records), so every store in the build is verified.

The record stage's artifact-reference walk (89,860,544 records) took four submissions, and the lessons are in `database/scripts/kg_artifact_refs_parallel.py` (PR #1672):

- 10708: 36 workers, 200,000-record chunks, 256 G. Out of memory at 400 of 1,860 chunks, nothing kept.
- 10709: 36 workers, 50,000-record chunks (5,000 for segregant panels, 100 for isolate datasets), checkpointed, 360 G. Out of memory after about 4,580 of 6,306 chunks, all kept. MaxRSS 324.7 G.
- 10727: 12 workers on the remainder. Cancelled after measuring: an isolate-dataset worker peaks near 25 G whatever the chunk size, about 8 chunks a minute.
- 10728: 10 workers, isolate datasets in 1,000-record chunks. 627 chunks in 4,761 s, MaxRSS 234.4 G, completed.

Next time: run the ordinary datasets wide and the isolate datasets (Caudal, De Chiara, Muenzner, Peter 2018, Teyssonniere) with at most a tenth of the job's memory in G as workers, both under one checkpoint directory.

Release steps after the record stage: snapshot commit `ea74171750` (PR #1673, five supported queries acknowledged as `composite_changed` and still to be re-validated: `amino_acid_betaxanthin`, `essentiality_smf`, `expression_proteome_morphology`, `expression_proteome_morphology_043`, `solid_growth_025`); `scripts/kg_release.sh backup` started 14:56 CST into `/bulk/kg-releases/2026.12.18-b3a3745c`. Archive, ship, and the Radiant restore follow and are recorded below when they have run.

Open for the owner: the 1,715 Costanzo 2010 records inside Sharifpoor 2012; Czajka 2022's three text-layer cells. Follow-ups: `test_mohamed2020_tale_growth_rate_adapter.py::test_dev_store_emits_a_closed_declared_graph` (label expectation); the retired store copies under `/bulk/torchcell-superseded/2026-12-17/`; the old generation output `/db/database/biocypher-out/2026-12-17_20-09-54` (25 adapters, unused).

## 2026.12.18 - Released and serving on Radiant

Owner, 2026-12-18: "ok can you take everything all the way to serving on radiant when done?"

| step | when (CST) | measured |
|---|---|---|
| `kg_release.sh backup` | 14:56 to 16:03 | 1 h 7 min; `torchcell-2026-12-18T21-26-04.backup`, 27,960,386,566 bytes |
| `kg_release.sh archive` | 16:05 | `kg_manifest.json`, `release.json`, `SHA256SUMS` beside the backup |
| `kg_release.sh ship 2026.12.18-b3a3745c` | 16:11 | three files verified on Taiga |
| `kg_release.sh keep` | 16:11 | tagged so purge never removes it |
| `deploy --from-archive-mount --dry-run` | 16:12 | passed, 24,094 G free on the mount |
| `deploy --from-archive-mount` | 16:13 to 16:37 | restore 1,267 s; check passed: 308 datasets with `release.json`'s experiment counts, 178,461,340 nodes |

Radiant now serves `torchcelldb-2026-12-18-b3a3745c` as the default database, read-only, with the aliases `latest` and `torchcell`. `pinned` was left where it was, on `kg-2026-10-06-4b293d34` (KG 3.0); KG 4.0 (`kg-2026-10-17-4295f7ca`) stays online with no alias. No container was restarted on Radiant. `ops.sh sync` reads "in sync (2026.12.18-b3a3745c)". The ops view counts 178,461,340 nodes on both hosts, one more than the 178,461,339 the swap validated: the `KgRelease` node the record stage writes.

Rollback on Radiant is alias level: `bash scripts/kg_release.sh serve-point --latest 2026.10.17-4295f7ca`.
