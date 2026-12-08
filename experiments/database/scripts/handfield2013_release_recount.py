# experiments/database/scripts/handfield2013_release_recount.py
# [[experiments.database.scripts.handfield2013_release_recount]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/handfield2013_release_recount.py
"""Recount the Handfield 2013 release and its dev store without the loader's code.

Reads the sha256-pinned ``HOwtdata.tar.gz`` and ``Table_Summary.txt`` in the raw mirror
and, with ``--store``, the built LMDB, and writes the counts to
``experiments/database/results/handfield2013_release_recount.json``. The parsing here is
independent of ``torchcell.datasets.scerevisiae.handfield2013`` (the review of #1570),
so a loader bug cannot make both agree.

What it measures: summary wells and the wells whose ``ORF`` is ``-------``; archive
members, data files and the rows of every data file (103 columns, blank lines, empty
cells); the rows of the unnamed wells; ``nan`` and ``inf`` cells; and, in the store, the
entries and the distinct ``replicate_id`` values.

Usage::

    PYTHONPATH=$WT python experiments/database/scripts/handfield2013_release_recount.py \
        --store $DATA_ROOT/data/torchcell/object_features_handfield2013/processed/lmdb
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import tarfile
from collections import Counter
from pathlib import Path

import lmdb
from dotenv import load_dotenv

KEY = "handfieldUnsupervisedClusteringSubcellular2013"
ARCHIVE = "HOwtdata.tar.gz"
SUMMARY = "Table_Summary.txt"
UNNAMED = "-------"
OUT = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "handfield2013_release_recount.json"
)


def sha256(path: Path) -> str:
    """The sha256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def recount(raw: Path) -> dict[str, object]:
    """Counts of the summary and the archive."""
    lines = (raw / SUMMARY).read_text().split("\n")
    rows = [line.split("\t") for line in lines[1:] if line]
    unnamed = sorted(row[0] for row in rows if row[1] == UNNAMED)
    orfs = Counter(row[1] for row in rows if row[1] != UNNAMED)
    members = data_files = rows_total = rows_unnamed = 0
    blank = empty = nan = inf = 0
    widths: Counter[int] = Counter()
    classes: Counter[str] = Counter()
    with tarfile.open(raw / ARCHIVE, "r:gz") as tar:
        for member in tar:
            members += 1
            if not member.isfile() or "/._" in member.name:
                continue
            data_files += 1
            well = member.name.split("plate", 1)[1].split("_feat", 1)[0]
            handle = tar.extractfile(member)
            assert handle is not None
            text = handle.read().decode()
            header, *body = text.split("\n")
            class_at = header.split("\t").index("Cell_type")
            blank += sum(1 for line in body[:-1] if line == "")
            body = [line for line in body if line]
            rows_total += len(body)
            if well in unnamed:
                rows_unnamed += len(body)
            for line in body:
                cells = line.split("\t")
                widths[len(cells)] += 1
                classes[cells[class_at]] += 1
                for cell in cells:
                    lowered = cell.strip().lower()
                    nan += lowered == "nan"
                    inf += lowered in ("inf", "-inf")
                    empty += cell.strip() == ""
    return {
        "sha256": {ARCHIVE: sha256(raw / ARCHIVE), SUMMARY: sha256(raw / SUMMARY)},
        "summary_wells": len(rows),
        "unnamed_wells": unnamed,
        "orfs_in_two_or_more_wells": {k: v for k, v in orfs.items() if v > 1},
        "archive_members": members,
        "data_files": data_files,
        "rows_released": rows_total,
        "rows_in_unnamed_wells": rows_unnamed,
        "rows_expected_stored": rows_total - rows_unnamed,
        "row_widths": dict(widths),
        "blank_interior_lines": blank,
        "empty_cells": empty,
        "rows_by_cell_type": dict(sorted(classes.items())),
        "nan_cells": nan,
        "inf_cells": inf,
    }


def count_store(path: Path) -> dict[str, int]:
    """Entries and distinct object labels of the built LMDB."""
    env = lmdb.open(str(path), readonly=True, lock=False)
    labels: set[str] = set()
    with env.begin() as txn:
        entries = txn.stat()["entries"]
        for _, value in txn.cursor():
            labels.add(pickle.loads(value)["experiment"]["phenotype"]["replicate_id"])
    env.close()
    return {"store_entries": entries, "store_distinct_replicate_ids": len(labels)}


def main() -> None:
    """Write the recount JSON."""
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=None)
    args = parser.parse_args()
    raw = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY / "data"
    result = recount(raw)
    if args.store is not None:
        result.update(count_store(args.store))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
