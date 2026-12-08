# experiments/database/scripts/pelechano2013_store_size_estimate
# [[experiments.database.scripts.pelechano2013_store_size_estimate]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/pelechano2013_store_size_estimate
"""Estimate the dev store size of the Pelechano 2013 isoform tables before a build.

Builds a slice store from the first rows of the two released tables in a scratch
data root, measures the bytes on disk of its whole processed directory (``du -sb``)
and scales the bytes per stored call to the release's 4,505,294 calls. One record is
one table in one condition, so the per-record size scales with the calls it carries.

Run from the repository root:

    python experiments/database/scripts/pelechano2013_store_size_estimate.py \
        --scratch <scratch dir> --tif-rows 40000 --mtif-rows 10000
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import subprocess
import zipfile
from pathlib import Path


def main() -> None:
    """Build the slice store and print the measured and the scaled sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--tif-rows", type=int, default=40000)
    parser.add_argument("--mtif-rows", type=int, default=10000)
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv()
    real_mirror = Path(os.environ["DATA_ROOT"])
    slice_root = args.scratch / f"slice_{args.tif_rows}_{args.mtif_rows}"
    os.environ["DATA_ROOT"] = str(slice_root)

    from torchcell.datasets.scerevisiae import pelechano2013 as p
    from torchcell.literature.manifest import ArtifactRecord, Manifest

    source = real_mirror / p.RAW_DIR_REL
    mirror = slice_root / p.RAW_DIR_REL
    tables: list[p.ReleasedTable] = []
    records: list[ArtifactRecord] = []
    for table, n_rows in ((p.TIF_TABLE, args.tif_rows), (p.MTIF_TABLE, args.mtif_rows)):
        with zipfile.ZipFile(source / table.relpath) as archive:
            lines = archive.read(table.member).decode("ascii").splitlines(keepends=True)
        text = "".join(lines[: n_rows + 1])
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(table.member, text)
        data = buffer.getvalue()
        dest = mirror / table.relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        tables.append(
            table.model_copy(
                update={
                    "sha256": digest,
                    "member_bytes": len(text),
                    "n_rows": text.count("\n") - 1,
                }
            )
        )
        records.append(
            ArtifactRecord(
                path=table.relpath,
                role="si_data",
                bytes=len(data),
                sha256=digest,
                source=f"first {n_rows} rows of {table.relpath}",
            )
        )
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=p.CITATION_KEY,
            doi=p.PAPER_DOI,
            title=p.PAPER_TITLE,
            files=records,
        ).model_dump_json()
    )
    p.RELEASED_TABLES = tuple(tables)
    dataset = p.TranscriptIsoformPelechano2013Dataset(
        root=str(slice_root / "data/torchcell/transcript_isoform_pelechano2013")
    )
    du = subprocess.run(
        ["du", "-sb", dataset.processed_dir], capture_output=True, text=True, check=True
    )
    processed_bytes = int(du.stdout.split()[0])
    slice_calls = sum(table.n_rows for table in tables) * len(p.CONDITIONS)
    bytes_per_call = processed_bytes / slice_calls
    bytes_per_record = processed_bytes / len(dataset)
    scale = (p.N_STORED_CALLS / p.N_RECORDS) / (slice_calls / len(dataset))
    estimate_bytes = bytes_per_record * scale * p.N_RECORDS
    print(f"slice records: {len(dataset)}, slice calls: {slice_calls}")
    print(f"processed bytes (du -sb): {processed_bytes}")
    print(f"bytes per call: {bytes_per_call:.2f}")
    print(f"bytes per slice record: {bytes_per_record:.0f}")
    print(f"calls per record, release over slice: {scale:.3f}")
    print(f"release: {p.N_RECORDS} records, {p.N_STORED_CALLS} calls")
    print(
        f"estimated store: {estimate_bytes:.0f} bytes = {estimate_bytes / 1e9:.4f} GB"
    )


if __name__ == "__main__":
    main()
