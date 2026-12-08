# experiments/database/scripts/nguyenba2022_review_recount.py
# [[experiments.database.scripts.nguyenba2022_review_recount]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/nguyenba2022_review_recount.py
"""Independent recount of the Nguyen Ba 2022 release against the dev store.

Reads the 18 pinned ``pheno_data_<env>.txt.gz`` files with plain string parsing (not
the loader's reader), counts finite and ``nan`` rows per file, counts the strains
whose 18 rows are all ``nan``, and compares a random sample of stored records with
the released decimals.

Run from the repo root: ``python experiments/database/scripts/nguyenba2022_review_recount.py``.
"""

from __future__ import annotations

import gzip
import math
import os
import os.path as osp
import random

import pandas as pd
from dotenv import load_dotenv

from torchcell.datasets.scerevisiae import nguyenba2022 as m


def main() -> None:
    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    raw = osp.join(data_root, m.RAW_DIR_REL, m.DRYAD_DIR)
    finite: dict[str, dict[int, tuple[float, float]]] = {}
    total = n_nan = 0
    for condition in m.CONDITION_NAMES:
        with gzip.open(osp.join(raw, m.pheno_name(condition)), "rt") as handle:
            lines = handle.read().splitlines()
        body = lines[1:-1]
        rows: dict[int, tuple[float, float]] = {}
        for line in body:
            number, fit, err = line.split("\t")
            if fit == "nan" and err == "nan":
                n_nan += 1
                continue
            value, se = float(fit), float(err)
            if not (math.isfinite(value) and math.isfinite(se)):
                raise ValueError(f"{condition}: {line!r}")
            rows[int(number)] = (value, se)
        total += len(body)
        finite[condition] = rows
        print(f"{condition}\trows {len(body)}\tfinite {len(rows)}\t{lines[-1]!r}")
    stored = sum(len(rows) for rows in finite.values())
    measured = set().union(*(set(rows) for rows in finite.values()))
    print(f"released rows {total}; finite {stored}; nan {n_nan}")
    print(f"strains with at least one finite row {len(measured)}")

    root = osp.join(data_root, "data/torchcell/nguyenba2022")
    counts = pd.read_json(osp.join(root, "preprocess/counts.json"), typ="series")
    print(f"store counts.json stored_records {counts['stored_records']}")
    index = pd.read_csv(osp.join(root, "preprocess/data.csv"))
    print(f"store strains with zero records {int((index['n_records'] == 0).sum())}")

    dataset = m.SegregantFitnessNguyenBa2022Dataset(root=root, genome=None)
    starts = index["n_records"].cumsum().shift(fill_value=0).tolist()
    random.seed(0)
    picks = [*random.sample(range(len(index)), 40), 0, len(index) - 1]
    checked = 0
    for pick in picks:
        number = int(index["segregant_id"][pick])
        conditions = [c for c in m.CONDITION_NAMES if number in finite[c]]
        if len(conditions) != int(index["n_records"][pick]):
            raise ValueError(f"strain {number}: record count differs")
        for k, condition in enumerate(conditions):
            record = dataset[starts[pick] + k]["experiment"]
            phenotype = record["phenotype"]
            expected = finite[condition][number]
            got = (
                phenotype["environment_response"],
                phenotype["environment_response_uncertainty"],
            )
            if record["genotype"]["segregant_id"] != str(number) or got != expected:
                raise ValueError(f"strain {number} {condition}: {got} != {expected}")
            checked += 1
    print(f"stored records equal to the released decimals: {checked} of {checked}")


if __name__ == "__main__":
    main()
