# tests/torchcell/knowledge_index/_toy_corpus.py
# [[tests.torchcell.knowledge_index._toy_corpus]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/knowledge_index/_toy_corpus.py
"""A tiny synthetic repo + raw mirror holding one file of every corpus kind."""

import json
import subprocess
from pathlib import Path

KEY = "toyAlphaBeta2020"
OTHER_KEY = "otherGammaDelta2019"

SCHEMA = """\
class FitnessPhenotype(Phenotype):
    pass


class GeneInteractionPhenotype(Phenotype):
    pass
"""

LOADER = '''\
"""Toy 2020 deletion fitness from GEO series GSE12345.

The supplementary tar is pinned by sha256 in the raw mirror.
"""

import json

CITATION_KEY = "toyAlphaBeta2020"
RAW_SHA256 = "abc123"
LIMIT = 3


def download_raw() -> str:
    return "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE12nnn/GSE12345/suppl/x.tar"


class ToyDataset:
    """Stores FitnessPhenotype records."""

    organism = "scerevisiae"


def helper() -> int:
    return LIMIT
'''

NOTE = """\
---
id: abc
title: Toy2020
---

# Toy 2020

Intro mentions otherGammaDelta2019.

## 2026.01.01 - Retrieval

```bash
# not a heading
curl https://zenodo.org/records/1
```

### Pinning

GeneInteractionPhenotype pinned.
"""

VERDICT = {
    "citation_key": KEY,
    "row_name": "Toy 2020",
    "table": "yeast",
    "gates": [
        {
            "gate": "G1",
            "outcome": "pass",
            "reason": "primary",
            "evidence": [],
            "issue": None,
            "blocked_kind": None,
        },
        {
            "gate": "G3",
            "outcome": "blocked",
            "reason": "supplement behind nature.com 403",
            "evidence": ["si.xlsx"],
            "issue": 12,
            "blocked_kind": "manual_deposit",
        },
    ],
    "source_kind": "primary",
    "aggregation": None,
    "g2": {"branch": "assembly_set"},
    "g3": None,
    "decided_at": "2026-01-01",
}

MANIFEST = {
    "citation_key": KEY,
    "doi": "10.1/toy",
    "title": "Toy paper",
    "note": "Deposited by hand.",
    "files": [
        {
            "path": "data/table.xlsx",
            "role": "raw_data",
            "bytes": 10,
            "sha256": "f" * 64,
            "source": "https://zenodo.org/records/1/files/table.xlsx",
            "retrieval": {
                "method": "zenodo",
                "retriever": "curl",
                "params": {"command": "curl -L -o data/table.xlsx URL", "ids": [1, 2]},
            },
            "processing": None,
            "original_filename": "Table S1.xlsx",
        },
        {"path": "ocr/p1.jpg", "role": "ocr_image", "bytes": 1, "retrieval": None},
        {"path": "ocr/p2.jpg", "role": "ocr_image", "bytes": 1, "retrieval": None},
    ],
}

RETRIEVE = '''\
"""Retrievers."""


def retrieve_zenodo(record: int) -> str:
    return f"https://zenodo.org/records/{record}"
'''

RELEASE_CHECK = '''\
"""Release checks for Toy 2020."""

COUNT = 7
'''

NETWORK_SCRIPT = """\
import urllib.request

URL = "https://example.org/data.csv"
"""

PLOT_SCRIPT = """\
X = 1
"""

POLICY = """\
# Policy

## The data is the data

Store every released record.
"""


def write(path: Path, text: str) -> None:
    """Write ``text`` to ``path``, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def build_toy(tmp: Path) -> tuple[Path, Path]:
    """Create the toy repo (a git repo with one commit) and raw mirror under ``tmp``."""
    repo, raw = tmp / "repo", tmp / "raw"
    write(repo / "torchcell/datamodels/schema.py", SCHEMA)
    write(repo / "torchcell/datasets/__init__.py", "")
    write(repo / "torchcell/datasets/scerevisiae/toy2020.py", LOADER)
    write(repo / "notes/torchcell.datasets.scerevisiae.toy2020.md", NOTE)
    write(repo / f"database/candidates/{KEY}.json", json.dumps(VERDICT))
    write(raw / KEY / "manifest.json", json.dumps(MANIFEST))
    write(raw / OTHER_KEY / "README.txt", "no manifest here")
    write(repo / "torchcell/literature/retrieve.py", RETRIEVE)
    write(
        repo / "experiments/database/scripts/toy2020_release_checks.py", RELEASE_CHECK
    )
    write(repo / "experiments/database/scripts/fetch_table.py", NETWORK_SCRIPT)
    write(repo / "experiments/database/scripts/plot_signal.py", PLOT_SCRIPT)
    for rel in (
        ".claude/skills/add-dataset/SKILL.md",
        ".claude/skills/db-constitution/SKILL.md",
        "notes/database.constitution.md",
    ):
        write(repo / rel, POLICY)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "toy"], check=True)
    return repo, raw
