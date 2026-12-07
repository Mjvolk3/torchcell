# experiments/database/scripts/brogaard2012_store_size_estimate
# [[experiments.database.scripts.brogaard2012_store_size_estimate]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/brogaard2012_store_size_estimate
"""Estimate the dev store size of the Brogaard 2012 nucleosome maps before a build.

Builds a slice store from the first rows of the four released tables (the unique
and redundant maps of the PMC author manuscript and of the Nature version of record)
in a scratch data root, measures the bytes on disk of its whole processed directory
(``du -sb``) and scales the bytes per stored call to the release's 831,075 calls. One
record is one released table, so the per-record size scales with the calls it carries.

Run from the repository root:

    python experiments/database/scripts/brogaard2012_store_size_estimate.py \
        --scratch <scratch dir> --unique-rows 4000 --redundant-rows 20000
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
from pathlib import Path


def main() -> None:
    """Build the slice store and print the measured and the scaled sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--unique-rows", type=int, default=4000)
    parser.add_argument("--redundant-rows", type=int, default=20000)
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv()
    real_mirror = Path(os.environ["DATA_ROOT"])
    slice_root = args.scratch / f"slice_{args.unique_rows}_{args.redundant_rows}"
    os.environ["DATA_ROOT"] = str(slice_root)

    from torchcell.datasets.scerevisiae import brogaard2012 as b
    from torchcell.literature.manifest import ArtifactRecord, Manifest

    source = real_mirror / b.RAW_DIR_REL
    mirror = slice_root / b.RAW_DIR_REL
    maps: list[b.ReleasedMap] = []
    records: list[ArtifactRecord] = []
    rows_by_kind = {
        b.NucleosomeMapKind.unique: args.unique_rows,
        b.NucleosomeMapKind.redundant: args.redundant_rows,
    }
    for released in b.RELEASED_MAPS:
        n_rows = rows_by_kind[released.map_kind]
        lines = (source / released.relpath).read_text().splitlines(keepends=True)
        text = "".join(lines[:n_rows])
        dest = mirror / released.relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        maps.append(
            released.model_copy(update={"sha256": digest, "n_rows": text.count("\n")})
        )
        records.append(
            ArtifactRecord(
                path=released.relpath,
                role="si_data",
                bytes=len(text),
                sha256=digest,
                source=f"first {n_rows} rows of {released.relpath}",
            )
        )
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=b.CITATION_KEY,
            doi=b.PAPER_DOI,
            title=b.PAPER_TITLE,
            files=records,
        ).model_dump_json()
    )
    b.RELEASED_MAPS = tuple(maps)
    dataset = b.NucleosomePositionBrogaard2012Dataset(
        root=str(slice_root / "data/torchcell/nucleosome_position_brogaard2012")
    )
    du = subprocess.run(
        ["du", "-sb", dataset.processed_dir], capture_output=True, text=True, check=True
    )
    processed_bytes = int(du.stdout.split()[0])
    slice_calls = sum(released.n_rows for released in maps)
    bytes_per_call = processed_bytes / slice_calls
    bytes_per_record = processed_bytes / len(dataset)
    scale = (b.N_RELEASED_ROWS / b.N_RECORDS) / (slice_calls / len(dataset))
    estimate_bytes = bytes_per_record * scale * b.N_RECORDS
    print(f"slice records: {len(dataset)}, slice calls: {slice_calls}")
    print(f"processed bytes (du -sb): {processed_bytes}")
    print(f"bytes per call: {bytes_per_call:.2f}")
    print(f"bytes per slice record: {bytes_per_record:.0f}")
    print(f"calls per record, release over slice: {scale:.3f}")
    print(f"release: {b.N_RECORDS} records, {b.N_RELEASED_ROWS} calls")
    print(
        f"estimated store: {estimate_bytes:.0f} bytes = {estimate_bytes / 1e9:.4f} GB"
    )


if __name__ == "__main__":
    main()
