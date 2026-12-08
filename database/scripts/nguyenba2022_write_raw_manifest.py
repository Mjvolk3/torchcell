import hashlib, json, re, sys
from datetime import UTC, datetime
from pathlib import Path

from torchcell.literature.manifest import ArtifactRecord, Manifest, RetrievalRecord

R = Path("/scratch/projects/torchcell-scratch/torchcell-raw/nguyenbaBarcodedBulkQTL2022")
recs = {}
for log in ("fetch.log", "fetch_geno.log"):
    text = (R / log).read_text()
    for m in re.finditer(r"^\{\n.*?^\}", text, re.S | re.M):
        d = json.loads(m.group(0))
        recs[d["path"]] = d


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


files = []
for name in sorted(recs):
    d = recs[name]
    p = R / "dryad" / name
    got = sha(p)
    assert got == d["sha256"] == d["dryad_digest"], name
    assert p.stat().st_size == d["bytes"], name
    role = "raw_data"
    files.append(
        ArtifactRecord(
            path=f"dryad/{name}",
            role=role,
            bytes=d["bytes"],
            sha256=got,
            source=d["source_url"],
            original_filename=name,
            retrieval=RetrievalRecord(
                method="zenodo" if False else d["method"],
                source_url=d["source_url"],
                retriever=d["retriever"],
                params={
                    "dryad_doi": d["dryad_doi"],
                    "record_id": d["zenodo_record"],
                    "path": name,
                },
                sha256=got,
                retrieved_at=d["retrieved_at"],
            ),
        )
    )
man = Manifest(
    citation_key="nguyenbaBarcodedBulkQTL2022",
    doi="10.7554/elife.73983",
    title="Barcoded bulk QTL mapping reveals highly polygenic and epistatic architecture of complex traits in yeast",
    files=files,
    si_data_sources=["https://doi.org/10.5061/dryad.1rn8pk0vd", "https://zenodo.org/records/6565864"],
    provenance_complete=True,
    created_at=datetime.now(UTC).isoformat(),
)
(R / "manifest.json").write_text(man.model_dump_json(indent=2))
print(len(files), sum(f.bytes for f in files))
