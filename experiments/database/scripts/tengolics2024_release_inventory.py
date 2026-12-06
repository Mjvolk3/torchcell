"""Count the per-record rows of the Tengolics 2024 SI workbooks (Datasets S1-S3, S6)."""

import sys

import openpyxl

SI = sys.argv[1]
for f in ["si2.xlsx", "si3.xlsx", "si4.xlsx", "si7.xlsx"]:
    wb = openpyxl.load_workbook(f"{SI}/{f}", read_only=True)
    for ws in wb:
        rows = [r for r in ws.iter_rows(values_only=True) if any(c is not None for c in r)]
        print(f, ws.title, len(rows) - 1, "data rows")
