# experiments/database/scripts/nagalakshmi2008_inventory.py
"""G3 inventory of the Nagalakshmi 2008 SI tables: row counts per released table.

Usage: python nagalakshmi2008_inventory.py <si2.zip> <scratch_dir>
"""

import sys
import zipfile
from pathlib import Path

import pandas as pd

zpath, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zpath) as z:
    z.extractall(out)
spec = {"TableS3.xls": 2, "TableS4.xls": 2, "TableS5.xls": 3, "TableS6.xls": 1}
for name, header in spec.items():
    df = pd.read_excel(out / name, header=header if name != "TableS5.xls" else None)
    n = len(df) - (3 if name == "TableS5.xls" else 0)
    extra = ""
    if name == "TableS4.xls":
        extra = f", with transcription level {int(df.iloc[:, 8].notna().sum())}"
    print(f"{name}: {n} rows{extra}")
