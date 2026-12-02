"""G3 inventory of the Martin-Perez and Villen 2017 data files (Data S1-S6).

Counts, per sheet, the data rows and the numeric half-life values in every
half-life column, from the raw mirror xlsx files. Writes a JSON next to the
candidate verdict inputs.
"""

import json
import os
import os.path as osp

import openpyxl
from dotenv import load_dotenv

load_dotenv()
KEY = "martin-perezDeterminantsRegulationProtein2017"
FILES = ["data/mmc2.xlsx", "data/mmc3.xlsx", "data/mmc4.xlsx", "data/mmc5.xlsx", "data/mmc6.xlsx", "data/mmc7.xlsx"]


def numeric(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main() -> None:
    root = osp.join(os.environ["DATA_ROOT"], "torchcell-raw", KEY)
    out = {}
    for f in FILES:
        wb = openpyxl.load_workbook(osp.join(root, f), read_only=True)
        for ws in wb.worksheets:
            rows = list(ws.iter_rows(values_only=True))
            # header: first row whose first cell is 'Protein IDs'
            h = next(i for i, r in enumerate(rows) if r[0] == "Protein IDs")
            data = [r for r in rows[h + 1 :] if r[0] is not None and r[0] != "Protein IDs"]
            heads = rows[h]
            sub = rows[h + 1] if rows[h + 1][0] is None else [None] * len(heads)
            cols = {}
            for j, name in enumerate(heads):
                label = " ".join(str(x) for x in (name, sub[j] if j < len(sub) else None) if x)
                if "half-life" in label.lower():
                    cols[label] = sum(numeric(r[j]) for r in data if j < len(r))
            out[f"{f}:{ws.title}"] = {
                "data_rows": len(data),
                "unique_ids": len({r[0] for r in data}),
                "half_life_numeric_by_column": cols,
            }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
