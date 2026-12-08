# experiments/database/scripts/diss2018_release_accounting
# [[experiments.database.scripts.diss2018_release_accounting]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/diss2018_release_accounting
"""Release accounting for Diss and Lehner 2018: what the three tables carry.

Counts, on the pinned raw-mirror workbooks, the per-replicate PPI scores each table
releases (double mutants plus distinct single mutants), checks that the released means
are the mean of the three replicate scores, and measures how Supplementary file 3 (the
restricted trans library) relates to Supplementary file 1 (the full trans library).
The loader's docstring and the dataset note quote this script's output.
"""

import os
import os.path as osp

import pandas as pd
from dotenv import load_dotenv

from torchcell.datasets.scerevisiae import diss2018 as d

TABLES = {
    "si1.xlsx": ("table1.txt", d.FOS, d.JUN),
    "si3.xlsx": ("Table3.txt", d.FOS, d.JUN),
    "si4.xlsx": ("Table4.txt", d.FOS, d.FOS),
}
N_MODELS = 2


def _singles(table: pd.DataFrame, gene1: str, gene2: str) -> int:
    pairs = {(gene1, i) for i in table.id1} | {(gene2, i) for i in table.id2}
    return len(pairs)


def main() -> None:
    """Print the per-table counts and the Supplementary file 3 overlap."""
    load_dotenv()
    si = osp.join(os.environ["DATA_ROOT"], "torchcell-raw", d.CITATION_KEY, "si")
    tables = {}
    total = 0
    epistasis = 0
    for name, (sheet, gene1, gene2) in TABLES.items():
        table = pd.read_excel(
            osp.join(si, name), sheet_name=sheet, keep_default_na=False, na_values=[]
        )
        tables[name] = table
        singles = _singles(table, gene1, gene2)
        scores = len(d.REPLICATES) * (len(table) + singles)
        total += scores
        epistasis += len(table) * N_MODELS * len(d.REPLICATES)
        drift = max(
            float(
                (
                    table[[f"{r}_ppi{k}" for k in d.REPLICATES]].mean(axis=1)
                    - table[f"{r}_mppi"]
                )
                .abs()
                .max()
            )
            for r in ("s1", "s2", "do")
        )
        print(
            f"{name}: rows {len(table)}, single mutants {singles}, per-replicate PPI "
            f"scores {scores}, max |mean of replicates - released mean| {drift:.1e}"
        )
    print(f"per-replicate PPI scores over the three tables: {total}")
    print(f"per-replicate epistasis scores over the three tables: {epistasis}")
    merged = tables["si3.xlsx"][d.LEADING_COLUMNS].merge(
        tables["si1.xlsx"][d.LEADING_COLUMNS],
        on=["id1", "id2"],
        how="left",
        suffixes=("", "_full"),
        indicator=True,
    )
    in_full = int((merged["_merge"] == "both").sum())
    values = [c for c in d.LEADING_COLUMNS if c not in ("id1", "id2")]
    identical = int(
        pd.concat([merged[c] == merged[f"{c}_full"] for c in values], axis=1)
        .all(axis=1)
        .sum()
    )
    print(
        f"si3.xlsx rows that are rows of si1.xlsx: {in_full} of {len(merged)}; with "
        f"all {len(values)} leading value columns identical: {identical}"
    )


if __name__ == "__main__":
    main()
