# experiments/database/scripts/mavor2016_g3_inventory.py
"""G3 inventory for Mavor 2016 (eLife 10.7554/eLife.15802).

Counts released rows per fitness matrix of github.com/fraser-lab/PUBS2014 (the
repository the paper's Materials and methods names). Usage:
    python experiments/database/scripts/mavor2016_g3_inventory.py <dir with the CSVs>
A row is released-with-value when its second field is not the placeholder '--'.
"""
import csv
import sys
from pathlib import Path

NAMES = [
    "DMSO_floored", "DMSO_mean_stdev", "Caffeine_floored", "Caffeine_stdev",
    "DTT_floored", "DTT_stdev", "HU_floored", "HU_stdev", "MG132_floored", "MG132_stdev",
]

root = Path(sys.argv[1])
for name in NAMES:
    path = root / f"{name}.csv"
    if not path.exists():
        print(f"{name}: not fetched")
        continue
    rows = list(csv.reader(path.open()))
    valued = [r for r in rows if r[1].strip() not in ("--", "")]
    print(f"{name}: rows={len(rows)} with_value={len(valued)}")
