# experiments/database/scripts/causton2001_g3_inventory.py
"""G3 inventory of the Causton 2001 per-gene table (Young-lab environ.txt, si/si1.txt).

Counts rows, samples, values and detection calls straight from the file, and compares
the ExpressDB copy (si/si2.txt) value by value. Reads $DATA_ROOT/torchcell-library.
Run: python experiments/database/scripts/causton2001_g3_inventory.py
"""

import csv
import hashlib
import json
import os
import os.path as osp

from dotenv import load_dotenv

load_dotenv()
KEY = "caustonRemodelingYeastGenome2001"
SI = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "si")


def read(name: str) -> list[list[str]]:
    """The tab-separated rows of one mirror copy, header first."""
    with open(osp.join(SI, name), newline="", encoding="latin-1") as fh:
        return list(csv.reader(fh, delimiter="\t"))


def main() -> None:
    """Print the G3 inventory of si1.txt and its agreement with si2.txt as JSON."""
    a, b = read("si1.txt"), read("si2.txt")
    head, rows = a[0], a[1:]
    samples = head[2::2]
    n_vals = n_empty = n_calls = n_present = 0
    for r in rows:
        for v in r[2::2]:
            n_empty += v.strip() == ""
            n_vals += v.strip() != ""
        for c in r[3::2]:
            if c.strip() != "":
                n_calls += 1
                n_present += c.strip() == "1"
    orfs = [r[0] for r in rows]
    # ExpressDB layout: value, call alternating after ORF, Gene (header differs)
    vals_equal = all(x[2::2] == y[2::2] for x, y in zip(rows, b[1:])) and len(
        rows
    ) == len(b[1:])
    genes_diff = sum(x[1] != y[1] for x, y in zip(rows, b[1:]))
    out = {
        "file": "si/si1.txt",
        "sha256": hashlib.sha256(
            open(osp.join(SI, "si1.txt"), "rb").read()
        ).hexdigest(),
        "rows": len(rows),
        "distinct_orf_cells": len(set(orfs)),
        "samples": len(samples),
        "sample_names": samples,
        "numeric_values": n_vals,
        "empty_values": n_empty,
        "calls": n_calls,
        "calls_present": n_present,
        "si2_rows": len(b) - 1,
        "si2_values_equal": vals_equal,
        "si2_gene_symbol_differences": genes_diff,
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
