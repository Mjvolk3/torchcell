---
id: 5ac34okurohy768numsxgop
title: Campaigns
desc: ''
updated: 1797659365680
created: 1797659365680
---

Every queued round of experiment 048, one dated note each, written BEFORE the
first `sbatch` of the round and kept current as jobs are submitted. A note is the
pick-up point for its round: the request it answers, what is built and where, the
submit commands, the job ids, where results and W&B runs land, and the decisions
taken that the owner did not make.

| campaign | what it ran |
|---|---|
| [[experiments.048-pputida-isoprenol-cgt.campaigns.2026-12-18-kg5-task-splits]] | The KG 5.0 per-culture rebuild, the 43 pinned splits of the benchmark task, the OLS floor on all of them, and the CGT queue over the splits on one GilaHyper card |
| [[experiments.048-pputida-isoprenol-cgt.campaigns.2026-12-21-proteome-cohead]] | The proteome co-head arm: the paired store, the 1,016-protein column set, the flag-off equivalence, and the overnight queue over the splits that already have a without-co-head row |

The two goal notes that precede the campaigns:
[[experiments.048-pputida-isoprenol-cgt.p-putida-cgt-mvp-goal]] and
[[experiments.048-pputida-isoprenol-cgt.low-data-feasibility-goal]].

## 2026.12.22 - Shipping the Carruthers stores as a tc-data download

Measured by `experiments/048-pputida-isoprenol-cgt/scripts/dataset_archive_state.py`,
whose output is `experiments/048-pputida-isoprenol-cgt/results/task_dataset_archive_state.json`.
**Nothing was packaged, nothing was uploaded, nothing was released.** Packaging is
blocked on two measurements, and both of them need the owner.

### What the four E. coli stores did in November, which is the bar

Per [[ecoli-tc-data-archives-and-1-8-5-release]]: each store was packaged with
`scripts/package_dataset_lmdb.py` at the current version, its packaged
`content_sha256` was compared against the release snapshot's and found EQUAL, the
archives were rsynced into `/bulk/tc-data` and the Radiant store (archives first,
`index.json` last, because the server reads the index per request), a PATCH release
was cut so a clean `pip install torchcell` could import the loader, and a download
page was generated. The equality of the two content hashes is the whole claim of a
download: it says the archive holds exactly the records the graph serves.

### What is true of the Carruthers stores today

| store | records | release records | manifest | content hash vs release |
|---|--:|--:|---|---|
| `isoprenol_titer_carruthers2025` | 1,561 | 1,561 | STALE (`CrisprConstruct`) | differs |
| `campaign_proteome_carruthers2025` | 1,407 | 1,407 | STALE (`CrisprConstruct`) | differs |
| `proteome_carruthers2025` | 99 | 99 | STALE (`CrisprConstruct`) | differs |
| `proteome_fold_change_carruthers2025` | 16 | 16 | STALE (`CrisprConstruct`) | differs |

Release compared against: `2026.12.18-b3a3745c`, built at torchcell 1.8.13 from
commit `b3a3745c`. Record counts agree with it exactly for all four.

Two separate blockers, not one.

1. **Every manifest is stale**, and the packager refuses a stale build with no
   override. Verbatim, from a probe run into a scratch store:
   `refused: isoprenol_titer_carruthers2025 is STALE against the local schema (changed: CrisprConstruct); rebuild before packaging`
2. **Every content hash differs from the served one.** The dev stores were rebuilt
   on 2026-12-19 and 2026-12-21, after the 2026-12-18 release, from DIRTY trees
   (commits `e7e383a0` and `3ef956a6`), so the records the dev tree holds now
   serialize to different experiment ids than the ones the graph serves. Packaging
   them as they stand would publish archives whose content hash is not the served
   store's, which is precisely the claim the E. coli downloads make and this one
   could not.

### The steps, in order, and where each one stops

1. **Land the schema state the stores were built from.** The four manifests name
   dirty trees, so no commit describes the bytes on disk. Until `CrisprConstruct`
   is settled on `main`, a rebuild has no fixed target. Owner decision.
2. **Rebuild the four dev stores at that commit**, one per store:

   ```bash
   python -m torchcell.database.build_dataset_lmdb --dataset IsoprenolTiterCarruthers2025Dataset --retire-existing
   python -m torchcell.database.build_dataset_lmdb --dataset CampaignProteomeCarruthers2025Dataset --retire-existing
   python -m torchcell.database.build_dataset_lmdb --dataset ProteomeCarruthers2025Dataset --retire-existing
   python -m torchcell.database.build_dataset_lmdb --dataset ProteomeFoldChangeCarruthers2025Dataset --retire-existing
   ```

   **This cannot be done while the training campaign is running.** The dev stores
   are shared across worktrees and the CGT queue reads them, and `--retire-existing`
   moves the current `processed/` aside. Owner decision on timing.
3. **Re-serve the graph from the rebuilt stores**, so the released content hash is
   the one the archive will carry. Check admissibility first:

   ```bash
   python -m torchcell.knowledge_graphs.kg_manifest --manifest $BUILD_ROOT/database/kg_manifest.json \
       admit --dataset IsoprenolTiterCarruthers2025Dataset --data-root $DATA_ROOT
   ```

   These four are already served, so this is the superset-admission case only if the
   rebuilt stores still produce every served experiment id plus more. They do not:
   the ids CHANGED, which is the changed-record case, so the honest answer is the
   full rebuild, `database/slurm/scripts/gilahyper_live_rebuild-slurm_docker.slurm`.
   Owner decision, and it takes the node.
4. **Re-run the measurement**, which has to come back `packageable: true`:

   ```bash
   python experiments/048-pputida-isoprenol-cgt/scripts/dataset_archive_state.py --release <new release>
   ```

5. **Package, one store at a time**, into the local tc-data store:

   ```bash
   python scripts/package_dataset_lmdb.py \
       --dataset-dir $DATA_ROOT/data/torchcell/isoprenol_titer_carruthers2025 \
       --store /bulk/tc-data --kg-release <new release> --kg-version <kg version>
   ```

   Then compare each printed `content_sha256` against
   `database/releases/<new release>.json` before going on.
6. **Cut a release.** `torchcell.tasks.pputida` is not on PyPI: the newest release
   is 1.8.14 locally and the task module has to be installable for anyone to run
   `load_task("pputida-isoprenol-titer-carruthers2025")`. Archives are selected by
   `major.minor`, so a PATCH keeps the 1.8 line and every existing archive, while a
   REL minor bump orphans every archive until all of them are repackaged. Owner
   decision on which, and on the tag.
7. **Deploy.** rsync `/bulk/tc-data` to the Radiant store with the archives first
   and `index.json` last, regenerate the compatibility page with
   `scripts/kg_compat_page.py` or `query-drift` on main stays red, and only then is
   the page's download section true. Owner action: it is an outward deployment.

Once an archive for `isoprenol_titer_carruthers2025` is in `/bulk/tc-data/index.json`,
re-running `dataset_archive_state.py` and then `task_card.py` turns the page's
"Getting the data" section from the build-it-yourself paragraph into the download
recipe by itself; neither script needs editing for that.

### What was produced tonight, and is ready

- `experiments/048-pputida-isoprenol-cgt/results/task_board_metrics.csv` and `.json`:
  43 splits by 3 linear floors plus the 61 CGT runs, six metrics at three levels.
- `experiments/048-pputida-isoprenol-cgt/results/task_boards_index.json`: the 43
  board payload directories written under
  `$DATA_ROOT/data/torchcell/experiments/048-pputida-isoprenol-cgt/boards/`, with a
  sha256 per file. Nothing was submitted.
- `experiments/048-pputida-isoprenol-cgt/results/task_dataset_archive_state.json`:
  the measurement above.
- The task page, regenerated: `experiments/048-pputida-isoprenol-cgt/website/benchmark/datasets/pputida/isoprenol-titer-carruthers2025.mdx`.

A CGT run cannot be posted as a board submission yet. `train_isoprenol_cgt.py`
records `test_indices` as rows of its own query-ordered build and stores no culture
key beside them, so its per-record predictions cannot be addressed by the
`record_index` a board grades on. Recording the culture key
(`<replicate_id>@<cycle>`) next to `test_predicted` is the one change that fixes it.
