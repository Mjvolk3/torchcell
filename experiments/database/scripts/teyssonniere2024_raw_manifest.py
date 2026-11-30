# experiments/database/scripts/teyssonniere2024_raw_manifest.py
# [[experiments.database.scripts.teyssonniere2024_raw_manifest]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/teyssonniere2024_raw_manifest
"""Write the raw-mirror manifest for Teyssonniere 2024 (Zenodo 10567083) and count the matrix.

Reads the two files already fetched into the raw mirror, hashes them, and records the
retrieval (direct_url) the way the other raw manifests do. Also counts the proteome
matrix the loader will consume, straight from the zip member (never extracted to the tree).
"""

import csv
import hashlib
import io
import json
import os.path as osp
import zipfile

CK = "teyssonniereSpecieswideQuantitativeTranscriptomes2024"
ROOT = f"/scratch/projects/torchcell-scratch/torchcell-raw/{CK}"
BASE = "https://zenodo.org/api/records/10567083/files"
MEMBER = (
    "data_upload/DIA-NN_1.8/SCmedia_MBR_CommonPeptide_Approach/"
    "211025_ProteomicsData_SCmediaMBR_DIA-NN-1.8_genes_ORF.tsv"
)
FILES = ["data_upload.zip", "analysis_and_figure.R"]


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


entries = []
for name in FILES:
    p = osp.join(ROOT, "data", name)
    s = sha(p)
    url = f"{BASE}/{name}/content"
    entries.append(
        {
            "path": f"data/{name}",
            "role": "raw_data",
            "bytes": osp.getsize(p),
            "sha256": s,
            "source": url,
            "zotero_md5": None,
            "retrieval": {
                "method": "direct_url",
                "source_url": url,
                "retriever": "torchcell.literature.retrieve.direct_url",
                "params": {"url": url},
                "sha256": s,
                "retrieved_at": "2026-11-30",
                "last_check": None,
            },
            "processing": None,
        }
    )
manifest = {
    "version": 1,
    "citation_key": CK,
    "doi": "10.1073/pnas.2319211121",
    "title": "Species-wide quantitative transcriptomes and proteomes reveal distinct genetic control of gene expression variation in yeast",
    "library_id": None,
    "zotero_item_key": None,
    "collections": [],
    "files": entries,
}
with open(osp.join(ROOT, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)

with zipfile.ZipFile(osp.join(ROOT, "data", "data_upload.zip")) as z:
    rows = list(csv.reader(io.TextIOWrapper(z.open(MEMBER)), delimiter="\t"))
cells = sum(1 for r in rows[1:] for v in r[1:] if v not in ("", "NA", "NaN"))
print(f"proteins={len(rows) - 1} strains={len(rows[0]) - 1} nonNA_cells={cells}")
