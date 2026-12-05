"""G3 inventory for Keren 2013: count Table S3 promoter x condition cells (read-only)."""
import os
import sys

import openpyxl

path = os.path.join(sys.argv[1], "si", "si2.xlsx")
ws = openpyxl.load_workbook(path, read_only=True)["Table S3"]
rows = [r for r in list(ws.iter_rows(values_only=True))[2:] if r[1]]
cells = [c for r in rows for c in r[2:12]]
numeric = sum(isinstance(c, (int, float)) for c in cells)
print(f"promoters={len(rows)} conditions=10 cells={len(cells)} numeric={numeric} nan={len(cells) - numeric}")
