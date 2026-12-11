# experiments/database/scripts/kaplan2009_store_size_estimate
# [[experiments.database.scripts.kaplan2009_store_size_estimate]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/kaplan2009_store_size_estimate
"""Estimate the dev store sizes of the two Kaplan 2009 MNase stores before a build.

Builds slice stores from the first rows of the 19 released tables (4 normalized
tracks, 15 replicate mapped-read tables) in a scratch data root, measures the bytes
on disk of each whole processed directory (``du -sb``) and scales the bytes per
stored row to the release's row counts. One record is one released table, so the
per-record size scales with the rows it carries.

Run from the repository root:

    python experiments/database/scripts/kaplan2009_store_size_estimate.py \
        --scratch <scratch dir> --rows 200000
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import subprocess
from pathlib import Path


def main() -> None:
    """Build the two slice stores and print the measured and the scaled sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=200_000)
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv()
    real_mirror = Path(os.environ["DATA_ROOT"])
    slice_root = args.scratch / f"slice_{args.rows}"
    os.environ["DATA_ROOT"] = str(slice_root)

    from torchcell.datasets.scerevisiae import kaplan2009 as k
    from torchcell.literature.manifest import ArtifactRecord, Manifest

    source = real_mirror / k.RAW_DIR_REL
    mirror = slice_root / k.RAW_DIR_REL
    records: list[ArtifactRecord] = []

    def stage(tables: tuple[k.ReleasedTable, ...]) -> tuple[k.ReleasedTable, ...]:
        staged: list[k.ReleasedTable] = []
        for table in tables:
            with gzip.open(source / table.relpath, "rt") as handle:
                lines = [line for _, line in zip(range(args.rows + 1), handle)]
            data = gzip.compress("".join(lines).encode(), mtime=0)
            dest = mirror / table.relpath
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            staged.append(
                table.model_copy(
                    update={
                        "sha256": digest,
                        "n_rows": len(lines) - 1,
                        "n_bytes": len(data),
                    }
                )
            )
            records.append(
                ArtifactRecord(
                    path=table.relpath,
                    role="raw_data",
                    bytes=len(data),
                    sha256=digest,
                    source=f"first {args.rows} rows of {table.relpath}",
                )
            )
        return tuple(staged)

    released_rows = {"tracks": k.N_TRACK_ROWS, "replicates": k.N_FRAGMENT_ROWS}
    k.RELEASED_TRACKS = stage(k.RELEASED_TRACKS)
    k.RELEASED_REPLICATES = stage(k.RELEASED_REPLICATES)
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=k.CITATION_KEY,
            doi=k.PAPER_DOI,
            title=k.PAPER_TITLE,
            files=records,
        ).model_dump_json()
    )
    stores = {
        "tracks": (
            k.MnaseNucleosomeOccupancyKaplan2009Dataset(
                root=str(
                    slice_root / "data/torchcell/mnase_nucleosome_occupancy_kaplan2009"
                )
            ),
            k.RELEASED_TRACKS,
        ),
        "replicates": (
            k.MnaseMappedFragmentKaplan2009Dataset(
                root=str(slice_root / "data/torchcell/mnase_mapped_fragment_kaplan2009")
            ),
            k.RELEASED_REPLICATES,
        ),
    }
    for name, (dataset, tables) in stores.items():
        du = subprocess.run(
            ["du", "-sb", dataset.processed_dir],
            capture_output=True,
            text=True,
            check=True,
        )
        processed_bytes = int(du.stdout.split()[0])
        slice_rows = sum(table.n_rows for table in tables)
        bytes_per_row = processed_bytes / slice_rows
        estimate_bytes = bytes_per_row * released_rows[name]
        print(f"{type(dataset).__name__}")
        print(f"  slice records: {len(dataset)}, slice rows: {slice_rows}")
        print(f"  processed bytes (du -sb): {processed_bytes}")
        print(f"  bytes per row: {bytes_per_row:.2f}")
        print(f"  bytes per slice record: {processed_bytes / len(dataset):.0f}")
        print(f"  release: {len(tables)} records, {released_rows[name]} rows")
        print(f"  estimated store: {estimate_bytes / 1e9:.4f} GB")


if __name__ == "__main__":
    main()
