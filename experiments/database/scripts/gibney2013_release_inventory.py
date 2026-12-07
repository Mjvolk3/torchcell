# experiments/database/scripts/gibney2013_release_inventory.py
"""G3 inventory for Gibney 2013 (PNAS, heat-shock survival of the prototrophic deletion pool).

Counts the per-record rows of Datasets S1 (30-50 C, si2.txt) and S2 (37-50 C, si3.txt).
The files are tab separated with a carriage return as the row separator.
"""
import hashlib
import os
import os.path as osp
import sys

from dotenv import load_dotenv

load_dotenv()
KEY = "gibneyYeastMetabolicSignaling2013"


def inventory(path: str) -> dict[str, object]:
    raw = open(path, "rb").read()
    rows = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    rows = [r for r in rows if r.strip()]
    header, body = rows[0].split("\t"), [r.split("\t") for r in rows[1:]]
    sig = sum(1 for r in body if r[3] == "YES")
    na_dr = sum(1 for r in body if r[12] == "n/a")
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "columns": len(header),
        "records": len(body),
        "significant_YES": sig,
        "death_rate_na": na_dr,
        "unique_orfs": len({r[0] for r in body}),
    }


if __name__ == "__main__":
    si = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "si")
    for name in ("si2.txt", "si3.txt"):
        print(name, inventory(osp.join(si, name)))
    sys.exit(0)
