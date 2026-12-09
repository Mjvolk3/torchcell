# experiments/database/scripts/publications_on_hand
# [[experiments.database.scripts.publications_on_hand]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/publications_on_hand

"""
Which publications of the SPELL and LASER lists are already on hand.

A publication is on hand in two ways, recorded separately:

    loader   its DOI is written in a dataset loader under torchcell/datasets/, so
             the data is already collected
    mirror   its DOI is the `doi` of a paper manifest under
             $DATA_ROOT/torchcell-library/, so the paper PDF is already retrieved

The match is by DOI, lowercased. A loader that names its paper by another DOI, or
by none, is not found.

Reads experiments/015-spell/results/spell_publications.csv and
experiments/database/results/laser/laser_publications.csv, and writes
experiments/database/results/publications_on_hand.csv with one row per list row
that is on hand. Both table generators read that file to shade the rows red.

Usage:
    python experiments/database/scripts/publications_on_hand.py
"""

import glob
import json
import os
import os.path as osp
import re

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()
DATA_ROOT = os.environ["DATA_ROOT"]
EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]
REPO_ROOT = osp.dirname(EXPERIMENT_ROOT)

LOADER_DIR = osp.join(REPO_ROOT, "torchcell", "datasets")
MIRROR_DIR = osp.join(DATA_ROOT, "torchcell-library")
LISTS = {
    "spell": (
        osp.join(EXPERIMENT_ROOT, "015-spell", "results", "spell_publications.csv"),
        "study_name",
    ),
    "laser": (
        osp.join(
            EXPERIMENT_ROOT, "database", "results", "laser", "laser_publications.csv"
        ),
        "laser_file",
    ),
}
OUT_PATH = osp.join(EXPERIMENT_ROOT, "database", "results", "publications_on_hand.csv")
DOI_PATTERN = re.compile(r"10\.[0-9]{4,9}/[^\"' )>,;\\\]}]+")


class OnHand(BaseModel):
    """One list row whose publication is already on hand."""

    source_list: str
    row_key: str
    doi: str
    loader_files: str
    mirror_citation_key: str


def normalize(doi: str) -> str:
    return doi.strip().lower().rstrip(".")


def loader_dois() -> dict[str, list[str]]:
    """DOI -> the loader files, relative to the repo, that write it."""
    found: dict[str, set[str]] = {}
    for path in sorted(glob.glob(osp.join(LOADER_DIR, "**", "*.py"), recursive=True)):
        with open(path) as f:
            text = f.read()
        for doi in DOI_PATTERN.findall(text):
            found.setdefault(normalize(doi), set()).add(osp.relpath(path, REPO_ROOT))
    return {doi: sorted(files) for doi, files in found.items()}


def mirror_dois() -> dict[str, str]:
    """DOI -> citation key, for every mirror manifest that records a DOI."""
    found = {}
    for path in sorted(glob.glob(osp.join(MIRROR_DIR, "*", "manifest.json"))):
        with open(path) as f:
            manifest = json.load(f)
        if manifest.get("doi"):
            found[normalize(manifest["doi"])] = manifest["citation_key"]
    return found


def main() -> None:
    loaders = loader_dois()
    mirror = mirror_dois()
    print(f"loader DOIs: {len(loaders)}   mirror DOIs: {len(mirror)}")
    records = []
    for source_list, (path, key) in LISTS.items():
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        on_hand = [
            OnHand(
                source_list=source_list,
                row_key=row[key],
                doi=normalize(row["doi"]),
                loader_files="|".join(loaders.get(normalize(row["doi"]), [])),
                mirror_citation_key=mirror.get(normalize(row["doi"]), ""),
            )
            for _, row in df.iterrows()
            if normalize(row["doi"]) in loaders or normalize(row["doi"]) in mirror
        ]
        n_loader = sum(1 for r in on_hand if r.loader_files)
        n_mirror = sum(1 for r in on_hand if r.mirror_citation_key)
        print(
            f"{source_list}: {len(df)} rows, {len(on_hand)} on hand "
            f"({n_loader} with a loader, {n_mirror} in the mirror)"
        )
        records.extend(on_hand)
    pd.DataFrame([r.model_dump() for r in records]).to_csv(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
