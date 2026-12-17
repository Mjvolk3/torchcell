# experiments/043-expression-proteome-morphology/scripts/genotype_census_043.py
# [[experiments.043-expression-proteome-morphology.scripts.genotype_census_043]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/043-expression-proteome-morphology/scripts/genotype_census_043
r"""Distinct genotypes and environments per dataset, on the store the census counted.

The dissertation's data-size table (``table_data_size_043.py``) gives each expression and
protein abundance dataset as genotypes, environments, and records, the parts of an
experiment: a record is one genotype in one environment with its labels. The records are
the census of ``build_043_store.py``. This script reads the same raw store (the
``dataset_root`` of ``results/build_043_store_census_v2.json``) and counts, per dataset, the
distinct genotypes and environments of its records, each the record's own object
serialized with sorted keys.

Every record of every dataset in the table is read. A cold random read costs about 37 ms on
GilaHyper, so the readers run in parallel (``--workers``). A genotype here is one strain: the
store's genotype object carries the strain's construction, so the six barcoded strains of
each deletion in Jackson 2020 are six genotypes (72 strains, 12 deleted genes), and each de
novo cell of Boocock 2025 is its own segregant. The store's morphology and turnover datasets,
which the table leaves out, are not read.

    python experiments/043-expression-proteome-morphology/scripts/genotype_census_043.py [--workers 8]

Writes ``results/genotype_census_043.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os.path as osp
import time
from multiprocessing import Pool

import lmdb

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
RESULTS = osp.join(ROOT, "results")
CENSUS = osp.join(RESULTS, "build_043_store_census_v2.json")
OUT = osp.join(RESULTS, "genotype_census_043.json")
RAW_INDEX_NAME = "raw_dataset_name_index.json"
HEAD = 65536

#: datasets the table leaves out (table_data_size_043.EXCLUDED); not read
SKIP = {"ProteinTurnoverMuenzner2024Dataset", "ScmdOhya2005Dataset"}

_env = None
_decoder = json.JSONDecoder()


def _init(lmdb_path: str) -> None:
    global _env
    _env = lmdb.open(
        lmdb_path, readonly=True, lock=False, readahead=True, max_readers=256
    )


def _object_after(buf: bytes, key: bytes, start: int) -> tuple[dict, int] | None:
    """The JSON object that follows ``key`` at or after ``start``, and where it ends;
    None when ``buf`` ends inside it.
    """
    k = buf.find(key, start)
    if k < 0:
        return None
    text = buf[k + len(key) :].decode("utf-8", "ignore")
    try:
        obj, end = _decoder.raw_decode(text.lstrip())
    except json.JSONDecodeError:
        return None
    return obj, k + len(key) + end


def _key(obj: dict) -> str:
    return hashlib.sha1(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _read(i: int) -> tuple[str, str]:
    """(genotype key, environment key) of raw record ``data_<i>``."""
    assert _env is not None
    with _env.begin(buffers=True) as txn:
        v = txn.get(f"data_{i}".encode())
        if v is None:
            raise KeyError(f"data_{i}")
        for buf in (bytes(v[:HEAD]), bytes(v)):
            g = _object_after(buf, b'"genotype": ', 0)
            if g is None:
                continue
            e = _object_after(buf, b'"environment": ', g[1])
            if e is None:
                continue
            return _key(g[0]), _key(e[0])
    raise ValueError(f"data_{i}: no genotype and environment objects")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    census = json.load(open(CENSUS))
    raw = osp.join(census["dataset_root"], "raw")
    index = json.load(open(osp.join(raw, RAW_INDEX_NAME)))["index"]
    records = census["n_records_by_dataset_raw"]
    out: dict[str, dict] = {}
    all_g: set[str] = set()
    all_e: set[str] = set()
    t0 = time.time()
    with Pool(
        args.workers, initializer=_init, initargs=(osp.join(raw, "lmdb"),)
    ) as pool:
        for name in sorted(index):
            if name in SKIP:
                continue
            t = time.time()
            keys = pool.map(_read, index[name], chunksize=16)
            all_g.update(g for g, _ in keys)
            all_e.update(e for _, e in keys)
            out[name] = {
                "records": records[name],
                "records_read": len(keys),
                "genotypes": len({g for g, _ in keys}),
                "environments": len({e for _, e in keys}),
                "counted": "read",
                "seconds": round(time.time() - t, 1),
            }
            print(f"{name}: {out[name]}", flush=True)
            assert len(keys) == records[name], (name, len(keys), records[name])
    summary = {
        "generated_by": "experiments/043-expression-proteome-morphology/scripts/genotype_census_043.py",
        "store": census["dataset_root"],
        "store_version": census["store_version"],
        "seconds": round(time.time() - t0, 1),
        "datasets": out,
        # distinct across the datasets: one strain or one medium shared by several counts once
        "all": {
            "records": sum(d["records"] for d in out.values()),
            "genotypes": len(all_g),
            "environments": len(all_e),
        },
    }
    with open(OUT, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {OUT} in {summary['seconds']} s")


if __name__ == "__main__":
    main()
