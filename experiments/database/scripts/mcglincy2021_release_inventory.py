# experiments/database/scripts/mcglincy2021_release_inventory.py
# [[experiments.database.scripts.mcglincy2021_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/mcglincy2021_release_inventory.py
"""G3 inventory of the McGlincy 2021 CRISPRi release: row counts of the SI tables.

Reads the mirrored SI (``si1.txt`` Table S1, ``si3.txt`` S2, ``si4.txt`` S3, ``si5.txt``
S4) and prints each table's row count, the S4 guide-level breakdown, and the paper's
stated 35,223 / 123,506 for comparison. Run with ``python -I`` semantics not needed:
the files are read as text only.
"""

import csv
import os
import os.path as osp
from collections import Counter

from dotenv import load_dotenv

load_dotenv()
KEY = "mcglincyGenomescaleCRISPRInterference2021"
SI = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "si")


def rows(name: str, delim: str) -> list[dict[str, str]]:
    with open(osp.join(SI, name), newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delim))


def main() -> None:
    s1 = rows("si1.txt", "\t")
    s2 = rows("si3.txt", "\t")
    s3 = rows("si4.txt", "\t")
    s4 = rows("si5.txt", ",")
    print(f"S1 designed guides: {len(s1)}")
    print(f"S2 barcode->guide: {len(s2)}; distinct guides {len({r['guide'] for r in s2})}")
    print(f"S3 barcodes with counts: {len(s3)}; count columns {len(s3[0]) - 1}")
    label = [k for k in s4[0] if k == ""][0]
    names = [r[label] for r in s4]
    aggregate = [n for n in names if n in ("bad", "Empty")]
    print(f"S4 rows: {len(s4)}; aggregate rows {Counter(aggregate)}; distinct ids {len(set(names))}")
    print(f"S4 rows with Yorf1: {sum(r['Yorf1'] != 'NA' for r in s4)}")
    print(f"S4 rows with NA lfcMean: {sum(r['lfcMean'] == 'NA' for r in s4)}")
    print(f"S4 nbc total (barcodes behind guide estimates): {sum(int(r['nbc']) for r in s4)}")
    print("paper: 35,223 guides; 123,506 barcodes >= 64 pre-induction reads")


if __name__ == "__main__":
    main()
