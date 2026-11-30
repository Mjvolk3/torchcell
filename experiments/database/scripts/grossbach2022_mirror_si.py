# experiments/database/scripts/grossbach2022_mirror_si.py
"""Mirror the Grossbach 2022 Expanded View files (Dataset EV1-EV8 etc.) into the raw mirror.

Source: Europe PMC supplementaryFiles for PMC9109056 (scriptable; container hash varies per
request, so each member's own sha256 is the anchor). Usage:
  python grossbach2022_mirror_si.py <raw_mirror_dir>
"""

import hashlib
import io
import sys
import zipfile
from datetime import date
from pathlib import Path

from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
from torchcell.literature.retrieve import _get

KEY = "grossbachImpactGenomicVariation2022"
URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9109056/supplementaryFiles"


def main(dest: Path) -> None:
    container = _get(URL, timeout=1800.0)
    files = []
    with zipfile.ZipFile(io.BytesIO(container)) as archive:
        for name in sorted(archive.namelist()):
            if "-s0" not in name:
                continue
            data = archive.read(name)
            out = dest / "data" / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            sha = hashlib.sha256(data).hexdigest()
            files.append(
                ArtifactRecord(
                    path=f"data/{name}",
                    role="raw_data",
                    bytes=len(data),
                    sha256=sha,
                    source=URL,
                    retrieval=RetrievalRecord(
                        method=RetrievalMethod.direct_url,
                        source_url=URL,
                        retriever="torchcell.literature.retrieve.zip_member",
                        params={"url": URL, "member": name, "container_sha256": None},
                        sha256=sha,
                        retrieved_at=date.today().isoformat(),
                    ),
                )
            )
    manifest = Manifest(
        citation_key=KEY,
        doi="10.15252/msb.202110712",
        title="The impact of genomic variation on protein phosphorylation states and regulatory networks",
        files=files,
    )
    (dest / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    for f in files:
        print(f.path, f.bytes, f.sha256)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
