"""G3 inventory for Spellman 1998: count samples and probe rows in GEO GSE22-GSE25.

Run: python experiments/database/scripts/spellman1998_inventory.py <scratch_dir>
Downloads each series family SOFT file from the NCBI GEO FTP into scratch_dir and
counts samples and sample-table rows (header excluded).
"""

import gzip
import os.path as osp
import sys
import urllib.request

SERIES = {22: "Alpha-factor", 23: "cdc15", 24: "Elutriation", 25: "Cyclin overexpression"}


def main(scratch: str) -> None:
    total_s = total_r = 0
    for n, label in SERIES.items():
        path = osp.join(scratch, f"GSE{n}_family.soft.gz")
        if not osp.exists(path):
            url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE{str(n // 1000) if n >= 1000 else ''}nnn/GSE{n}/soft/GSE{n}_family.soft.gz"
            urllib.request.urlretrieve(url, path)
        samples = rows = 0
        in_table = False
        with gzip.open(path, "rt", errors="replace") as f:
            for line in f:
                if line.startswith("^SAMPLE"):
                    samples += 1
                elif line.startswith("!sample_table_begin"):
                    in_table = True
                    next(f)  # header row
                elif line.startswith("!sample_table_end"):
                    in_table = False
                elif in_table:
                    rows += 1
        print(f"GSE{n} {label}: {samples} samples, {rows} rows")
        total_s += samples
        total_r += rows
    print(f"total: {total_s} samples, {total_r} rows")


if __name__ == "__main__":
    main(sys.argv[1])
