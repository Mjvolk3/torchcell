# experiments/database/scripts/crook2016_mirror_si.py
"""Mirror the Crook 2016 Springer ESM (one PDF: Figs S1-S5, Tables S1-S11) into the raw mirror.

Usage: python experiments/database/scripts/crook2016_mirror_si.py <data_root>
The ESM holds strain, plasmid and cassette tables and selection figures; no numeric
per-record table. Writes si/ESM1.pdf and manifest.json under torchcell-raw/<key>/.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

KEY = "crookIdentificationGeneKnockdown2016"
DOI = "10.1007/s00253-016-7791-2"
URL = (
    "https://static-content.springer.com/esm/art%3A10.1007%2Fs00253-016-7791-2/"
    "MediaObjects/253_2016_7791_MOESM1_ESM.pdf"
)
SHA = "99975d61696b6ee0c33e49c12c13a8fe51347996f60986112fd63bba8815f396"

root = Path(sys.argv[1]) / "torchcell-raw" / KEY
(root / "si").mkdir(parents=True, exist_ok=True)
dest = root / "si" / "ESM1.pdf"
data = urllib.request.urlopen(URL, timeout=120).read()
assert hashlib.sha256(data).hexdigest() == SHA, "sha256 drift"
dest.write_bytes(data)
retrieval = {
    "method": "springer_esm",
    "source_url": URL,
    "retriever": "torchcell.literature.retrieve.springer_esm",
    "params": {"url": URL},
    "sha256": SHA,
    "retrieved_at": "2026-11-30",
    "last_check": None,
}
manifest = {
    "version": 1,
    "citation_key": KEY,
    "doi": DOI,
    "title": "Identification of gene knockdown targets conferring enhanced isobutanol and 1-butanol tolerance to Saccharomyces cerevisiae using a tunable RNAi screening approach",
    "library_id": None,
    "zotero_item_key": None,
    "collections": [],
    "si_data_sources": [],
    "si_expected": [],
    "provenance_complete": True,
    "created_at": None,
    "files": [
        {
            "path": "si/ESM1.pdf",
            "role": "si",
            "bytes": len(data),
            "sha256": SHA,
            "source": URL,
            "zotero_md5": None,
            "retrieval": retrieval,
            "processing": None,
        }
    ],
}
(root / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(dest, len(data))
