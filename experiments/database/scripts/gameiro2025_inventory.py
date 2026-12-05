"""G3 inventory for Gameiro 2025: count data rows in Tables S1, S3, S4.

Usage: python -I experiments/database/scripts/gameiro2025_inventory.py <si_dir>
"""
import sys

import openpyxl

TABLES = {"si2.xlsx": "S1", "si4.xlsx": "S3", "si5.xlsx": "S4"}

for fname, label in TABLES.items():
    ws = openpyxl.load_workbook(f"{sys.argv[1]}/{fname}", read_only=True).worksheets[0]
    rows = [r for r in ws.iter_rows(values_only=True) if any(c is not None for c in r)]
    for i, r in enumerate(rows):
        if sum(c is not None for c in r) >= 5:
            hdr = i
            break
    print(label, "header:", [str(c)[:30] for c in rows[hdr] if c is not None])
    print(label, "data rows:", len(rows) - hdr - 1)
