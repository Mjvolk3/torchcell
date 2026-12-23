# experiments/048-pputida-isoprenol-cgt/scripts/dataset_archive_state.py
# [[experiments.048-pputida-isoprenol-cgt.scripts.dataset_archive_state]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/048-pputida-isoprenol-cgt/scripts/dataset_archive_state
"""Whether the four Carruthers 2025 stores can be packaged for ``tc-data`` today.

The four stores of the campaign are served by the knowledge graph, and the task
page tells a reader how to download the one the benchmark task reads. Before that
sentence can be true, a store has to pass what the four *E. coli* stores passed
in November: a FRESH build manifest, because ``scripts/package_dataset_lmdb.py``
refuses a stale one and that refusal cannot be overridden, and a ``content_sha256``
EQUAL to the release snapshot's, because that equality is the whole claim of the
download, which is that the archive holds exactly the records the graph serves.

This script measures both, per store, and writes
``results/task_dataset_archive_state.json``. It changes nothing: it reads the
build manifest, the records LMDB and the release snapshot, and it reads the
``tc-data`` store's index to see whether the slug is already served. The task
page reads its verdict, so the page states the truth about the download rather
than a plan for it.

    python experiments/048-pputida-isoprenol-cgt/scripts/dataset_archive_state.py
        [--release 2026.12.18-b3a3745c] [--store /bulk/tc-data]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from torchcell.datasets.artifact import content_sha256
from torchcell.provenance.build_manifest import (
    MANIFEST_FILENAME,
    BuildManifest,
    check_manifest,
)
from torchcell.provenance.schema_deps import load_default_surface

load_dotenv()

#: The checkout this experiment belongs to, which holds the release snapshots and
#: the packager. Taken from ``EXPERIMENT_ROOT`` so a worktree reads its own.
REPO = osp.dirname(osp.normpath(os.environ["EXPERIMENT_ROOT"]))
RESULTS = osp.join(
    os.environ["EXPERIMENT_ROOT"], "048-pputida-isoprenol-cgt", "results"
)

#: The release the served store was built from, which the packaged archive's
#: content hash has to equal.
DEFAULT_RELEASE = "2026.12.18-b3a3745c"

#: Where the archives that Radiant serves are kept on this machine.
DEFAULT_STORE = "/bulk/tc-data"

#: The four stores of the campaign: the directory slug, the loader class the
#: release snapshot keys on, and what the store holds.
STORES: tuple[tuple[str, str, str], ...] = (
    (
        "isoprenol_titer_carruthers2025",
        "IsoprenolTiterCarruthers2025Dataset",
        "the isoprenol titer of every released culture, which the benchmark task reads",
    ),
    (
        "campaign_proteome_carruthers2025",
        "CampaignProteomeCarruthers2025Dataset",
        "the targeted proteome measured alongside the campaign's cultures",
    ),
    (
        "proteome_carruthers2025",
        "ProteomeCarruthers2025Dataset",
        "the shotgun proteome of the strains measured that way",
    ),
    (
        "proteome_fold_change_carruthers2025",
        "ProteomeFoldChangeCarruthers2025Dataset",
        "the released protein fold changes against the control",
    ),
)


def packager() -> Any:
    """``scripts/package_dataset_lmdb.py`` loaded from its file.

    Its ``experiment_ids`` is what turns an LMDB into the ids the content hash is
    taken over, and reusing it is what makes the hash computed here the hash the
    packager would write.
    """
    path = osp.join(REPO, "scripts", "package_dataset_lmdb.py")
    spec = importlib.util.spec_from_file_location("package_dataset_lmdb", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{path} cannot be loaded; it is the packager")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def served_slugs(store: str) -> dict[str, list[str]]:
    """Archive names already in the ``tc-data`` store, by slug."""
    index = osp.join(store, "index.json")
    if not osp.exists(index):
        raise SystemExit(f"{index} is missing; --store has to name a tc-data store")
    with open(index, encoding="utf-8") as handle:
        rows = json.load(handle)["artifacts"]
    out: dict[str, list[str]] = {}
    for row in rows:
        out.setdefault(str(row["slug"]), []).append(str(row["archive"]))
    return out


def main() -> None:
    """Measure each store and write the packaging verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", default=DEFAULT_RELEASE)
    parser.add_argument("--store", default=DEFAULT_STORE)
    parser.add_argument("--data-root", default=os.environ["DATA_ROOT"])
    args = parser.parse_args()

    with open(
        osp.join(REPO, "database", "releases", f"{args.release}.json"), encoding="utf-8"
    ) as handle:
        release = json.load(handle)
    surface = load_default_surface()
    ids_of = packager().experiment_ids
    served = served_slugs(args.store)

    rows: list[dict[str, Any]] = []
    for slug, dataset_class, holds in STORES:
        directory = Path(args.data_root) / "data" / "torchcell" / slug
        preprocess = directory / "preprocess"
        manifest = BuildManifest.model_validate_json(
            (preprocess / MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        stale = check_manifest(manifest, surface, str(preprocess))
        ids = ids_of(directory / "processed")
        here = content_sha256(ids)
        entry = release["datasets"][dataset_class]
        rows.append(
            {
                "slug": slug,
                "dataset_class": dataset_class,
                "holds": holds,
                "directory": str(directory),
                "built_at": manifest.built_at,
                "built_from_commit": manifest.torchcell_commit,
                "built_from_dirty_tree": manifest.torchcell_dirty,
                "records": len(ids),
                "release_records": int(entry["n_experiments"]),
                "records_match_release": len(ids) == int(entry["n_experiments"]),
                "content_sha256": here,
                "release_content_sha256": entry["content_sha256"],
                "content_matches_release": here == entry["content_sha256"],
                "manifest_fresh": not stale.is_stale,
                "changed_symbols": [drift.symbol for drift in stale.drift],
                "served_archives": served.get(slug, []),
                "packageable": (not stale.is_stale) and here == entry["content_sha256"],
            }
        )
        print(
            f"{slug}: {len(ids):,} records, manifest "
            f"{'fresh' if not stale.is_stale else 'STALE'}, content hash "
            f"{'matches' if rows[-1]['content_matches_release'] else 'DIFFERS FROM'} "
            f"release {args.release}"
        )

    state = {
        "release": args.release,
        "release_torchcell_version": release["torchcell_version"],
        "release_built_at": release["built_at"],
        "tc_data_store": args.store,
        "packageable": all(row["packageable"] for row in rows),
        "blocked_on": sorted(
            {
                reason
                for row in rows
                for reason in (
                    ([] if row["manifest_fresh"] else ["a stale build manifest"])
                    + (
                        []
                        if row["content_matches_release"]
                        else ["a content hash that is not the served one"]
                    )
                )
            }
        ),
        "stores": rows,
    }
    path = osp.join(RESULTS, "task_dataset_archive_state.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
        handle.write("\n")
    print(f"packageable: {state['packageable']}")
    print(f"state -> {path}")


if __name__ == "__main__":
    main()
