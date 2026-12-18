# database/scripts/kg_artifact_refs_parallel.py
# [[database.scripts.kg_artifact_refs_parallel]]
# https://github.com/Mjvolk3/torchcell/tree/main/database/scripts/kg_artifact_refs_parallel.py

"""Record every served dataset's artifact pointers in the build manifest, in parallel.

``python -m torchcell.knowledge_graphs.kg_manifest artifact-refs`` walks every record of
every dataset whose closure names ``ArtifactRef`` in ONE process: about 840 records per
second, a day for the 73 M experiments of KG 4.0 and longer for the 90 M of the
2026-12-18 store. The walk is a union of ``distinct_refs`` over records, so it splits:
each dataset's index range is cut into chunks, each chunk is walked in its own process,
and the chunks are joined in index order with the first ref met per key kept, which is
what the serial walk keeps.

Every chunk runs in a fresh process (``max_tasks_per_child=1``). A dataset's per-process
cache of validated interned constants holds every constant a record touched, so the
pan-genome isolate datasets (5 MB genotypes) grew past 12 G in one long-lived worker on
2026-10-17; ``HEAVY_CHUNK`` keeps those chunks small.

    python database/scripts/kg_artifact_refs_parallel.py \
        --manifest /scratch/projects/torchcell/database/kg_manifest.json \
        --data-root /scratch/projects/torchcell-scratch --workers 32

``--check <Dataset>`` walks that dataset both ways and compares, writing nothing.
"""

from __future__ import annotations

import argparse
import multiprocessing
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from torchcell.artifacts.walk import distinct_refs
from torchcell.knowledge_graphs import kg_manifest as km

#: Records per chunk for an ordinary dataset.
CHUNK = 200_000
#: Records per chunk for a dataset whose genotypes are whole-isolate variant sets.
HEAVY_CHUNK = 100
#: The pan-genome isolate families (Peter 2018 genotypes, about 5 MB each).
HEAVY = re.compile(r"Caudal|DeChiara|Muenzner|Peter2018|Teyssonniere")


class Chunk(BaseModel):
    """One contiguous index range of one dataset."""

    dataset: str
    start: int
    stop: int


def plan(manifest: km.KgBuildManifest, chunk: int = CHUNK) -> list[Chunk]:
    """The chunks of every dataset whose closure can carry a pointer, largest first."""
    chunks: list[Chunk] = []
    for name, entry in manifest.datasets.items():
        if km.ARTIFACT_REF_SYMBOL not in entry.closure:
            continue
        size = min(HEAVY_CHUNK, chunk) if HEAVY.search(name) else chunk
        for start in range(0, entry.n_experiments, size):
            chunks.append(
                Chunk(
                    dataset=name,
                    start=start,
                    stop=min(start + size, entry.n_experiments),
                )
            )
    return sorted(chunks, key=lambda c: c.start - c.stop)


def walk_chunk(chunk: Chunk, data_root: str) -> tuple[Chunk, dict[Any, Any], int]:
    """``distinct_refs`` over one index range, and the dataset's own record count."""
    dataset_class = km._dataset_class(chunk.dataset)
    root = Path(data_root) / km._dataset_default_root(dataset_class)
    dataset = dataset_class(root=str(root))
    found: dict[Any, Any] = {}
    for i in range(chunk.start, chunk.stop):
        item = dataset.transform_item(dataset[i])
        models = [value for value in item.values() if isinstance(value, BaseModel)]
        for key, ref in distinct_refs(models).items():
            found.setdefault(key, ref)
    n_records = len(dataset)
    dataset.close_lmdb()
    return chunk, found, n_records


def walk_parallel(
    chunks: list[Chunk], data_root: str, workers: int
) -> dict[str, list[km.ArtifactPointer]]:
    """Walk ``chunks`` and join each dataset's chunks in index order."""
    per_dataset: dict[str, dict[int, dict[Any, Any]]] = {}
    started = time.time()
    with ProcessPoolExecutor(
        max_workers=workers,
        max_tasks_per_child=1,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = [pool.submit(walk_chunk, chunk, data_root) for chunk in chunks]
        for done, future in enumerate(as_completed(futures), start=1):
            chunk, found, n_records = future.result()
            if chunk.stop > n_records:
                raise ValueError(
                    f"{chunk.dataset}: the manifest counts more experiments than the "
                    f"dev store's {n_records} records"
                )
            per_dataset.setdefault(chunk.dataset, {})[chunk.start] = found
            if done % 50 == 0 or done == len(futures):
                print(
                    f"{done}/{len(futures)} chunks in {time.time() - started:.0f} s",
                    flush=True,
                )
    refs: dict[str, list[km.ArtifactPointer]] = {}
    for name, by_start in per_dataset.items():
        joined: dict[Any, Any] = {}
        for start in sorted(by_start):
            for key, ref in by_start[start].items():
                joined.setdefault(key, ref)
        refs[name] = km.file_level_refs(joined.values())
    return refs


def main() -> int:
    """Record the pointers in the manifest, or check one dataset against the serial walk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk", type=int, default=CHUNK, help="records per chunk")
    parser.add_argument("--check", default=None, help="compare one dataset, write nothing")
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    manifest = km.load_manifest(manifest_path)
    chunks = plan(manifest, args.chunk)
    if args.check:
        chunks = [chunk for chunk in chunks if chunk.dataset == args.check]
        parallel = walk_parallel(chunks, args.data_root, args.workers)[args.check]
        serial = km.dataset_artifact_refs(
            km._dataset_class(args.check), Path(args.data_root)
        )
        print(f"{args.check}: {len(chunks)} chunk(s), parallel {len(parallel)} pointer(s), "
              f"serial {len(serial)}; equal {parallel == serial}")
        return 0 if parallel == serial else 1
    print(f"{len(chunks)} chunks over "
          f"{len({chunk.dataset for chunk in chunks})} datasets, {args.workers} workers")
    refs = walk_parallel(chunks, args.data_root, args.workers)
    for name, entry in sorted(manifest.datasets.items()):
        entry.artifact_refs = refs.get(name, [])
        if km.ARTIFACT_REF_SYMBOL in entry.closure:
            print(f"{name}: {len(entry.artifact_refs)} pointer(s)")
        else:
            print(f"{name}: no ref-bearing class in its closure")
    km.save_manifest(manifest, manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
