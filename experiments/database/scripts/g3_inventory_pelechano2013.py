"""G3 inventory for Pelechano 2013 (TIF-Seq): count released rows per SI data file.

Usage: python experiments/database/scripts/g3_inventory_pelechano2013.py <si_dir>
Reads si6.zip (Supplementary Data 1, all TIFs) and si7.zip (Supplementary Data 2, mTIFs)
plus the text tables; prints data-row counts (header excluded).
"""

import sys
import zipfile
from pathlib import Path


def zip_rows(path: Path) -> int:
    with zipfile.ZipFile(path) as z:
        (name,) = z.namelist()
        with z.open(name) as f:
            return sum(1 for _ in f) - 1


def txt_rows(path: Path) -> int:
    return sum(1 for _ in path.open()) - 1


si = Path(sys.argv[1])
print("si6.zip S1_TIFs (unique TIFs, ypd/gal read counts):", zip_rows(si / "si6.zip"))
print("si7.zip S2_tcd_mTIFAnno (mTIFs):", zip_rows(si / "si7.zip"))
for n in ("si3", "si8", "si9", "si10", "si11"):
    print(f"{n}.txt rows:", txt_rows(si / f"{n}.txt"))
