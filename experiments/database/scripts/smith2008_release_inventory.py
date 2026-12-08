# experiments/database/scripts/smith2008_release_inventory.py
# [[experiments.database.scripts.smith2008_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/smith2008_release_inventory.py
"""Count the Smith and Kruglyak 2008 release (Datasets S1 and S2) off the mirrored bytes.

Dataset S1 (si1.xls) is the parental log2-ratio matrix, Dataset S2 (si2.xls) the
segregant matrix; both are legacy ``.xls`` workbooks, so the G3 worksheet counter (xlsx
only) does not measure them. Every number is counted from the sha256-pinned files and
written to ``experiments/database/results/smith2008_release_inventory.json``.

Usage::

    DATA_ROOT=... PYTHONPATH=$WT python -I experiments/database/scripts/smith2008_release_inventory.py
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
from collections import Counter

import xlrd

KEY = "smithGeneEnvironmentInteraction2008"
OUT = "experiments/database/results/smith2008_release_inventory.json"
#: Dataset S1 opens with five label rows (Name, Strain, Cond, Replicate, Dye).
S1_HEADER_ROWS = 5


def numeric(v: object) -> bool:
    return isinstance(v, float)


def main() -> None:
    root = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "si")
    out: dict[str, object] = {"citation_key": KEY}

    p1 = osp.join(root, "si1.xls")
    s1 = xlrd.open_workbook(p1).sheet_by_index(0)
    # Five header rows: Name (array id), Strain, Cond, Replicate, Dye.
    header_labels = [s1.row_values(r)[0] for r in range(S1_HEADER_ROWS)]
    hdr = s1.row_values(0)[1:]
    strain = s1.row_values(1)[1:]
    cond = s1.row_values(2)[1:]
    dye = s1.row_values(4)[1:]
    probes = [s1.row_values(r) for r in range(S1_HEADER_ROWS, s1.nrows)]
    cells = sum(numeric(v) for row in probes for v in row[1:])
    out["dataset_S1_parental"] = {
        "sha256": hashlib.sha256(open(p1, "rb").read()).hexdigest(),
        "sheet": s1.name,
        "rows_total": s1.nrows,
        "header_rows": S1_HEADER_ROWS,
        "header_labels": header_labels,
        "probe_rows": len(probes),
        "distinct_names": len({r[0] for r in probes}),
        "arrays": len(hdr),
        "strain_x_condition_arrays": {f"{s}|{c}": n for (s, c), n in Counter(zip(strain, cond)).items()},
        "strain_x_condition_x_dye_arrays": {
            f"{s}|{c}|{d}": n for (s, c, d), n in Counter(zip(strain, cond, dye)).items()
        },
        "numeric_cells": cells,
        "blank_cells": len(probes) * len(hdr) - cells,
    }

    p2 = osp.join(root, "si2.xls")
    s2 = xlrd.open_workbook(p2).sheet_by_index(0)
    hdr2 = s2.row_values(0)[2:]
    rows2 = [s2.row_values(r) for r in range(1, s2.nrows)]
    cells2 = sum(numeric(v) for row in rows2 for v in row[2:])
    cond2 = Counter("ethanol" if "ethanol" in h.lower() else "glucose" if "gluc" in h.lower() else "other" for h in hdr2)
    out["dataset_S2_segregant"] = {
        "sha256": hashlib.sha256(open(p2, "rb").read()).hexdigest(),
        "sheet": s2.name,
        "rows_total": s2.nrows,
        "probe_rows": len(rows2),
        "arrays": len(hdr2),
        "arrays_by_header_condition": dict(cond2),
        "distinct_probe_ids": len({r[0] for r in rows2}),
        "distinct_names": len({r[1] for r in rows2}),
        "numeric_cells": cells2,
        "blank_cells": len(rows2) * len(hdr2) - cells2,
        "first_headers": hdr2[:3],
    }
    os.makedirs(osp.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
