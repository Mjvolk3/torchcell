# experiments/044-organism-similarity/scripts/10_host_genome_census.py
# [[experiments.044-organism-similarity.scripts.10_host_genome_census]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/044-organism-similarity/scripts/10_host_genome_census.py

"""How many public genomes exist for each host species, and along the bacterial anchor path.

Two questions the Saccharomycotina snapshot of ``09_genome_census.py`` cannot answer:

1. For every organism of the 044 manifest, how many assemblies of its SPECIES does NCBI
   hold (the strains that could be captured around that host).
2. For the two bacterial anchors, *E. coli* and *P. putida*, how many assemblies exist
   at each node of both lineages up to their common ancestor. *E. coli* alone has
   several hundred thousand assemblies, so the full reports are not downloaded.

Both are answered with count-only queries, ``datasets summary genome taxon <taxid>
--assembly-source genbank --limit 0``, which return ``{"total_count": N}``:

- FASTA: every GenBank assembly under the taxon. A RefSeq assembly is a copy of a
  GenBank one, so counting GenBank alone counts each assembly once.
- FASTA + GFF: the same with ``--annotated``. An assembly annotated only in its RefSeq
  copy is missed, so this is a lower bound; ``check_against_snapshot`` compares the rule
  with the pair-joined counts of 09 for *S. cerevisiae*, *P. kudriavzevii* and
  Saccharomycotina and stores the differences.
- chromosome level + GFF: ``--annotated --assembly-level chromosome,complete``.

The rule holds for microbes, whose annotations are deposited with the GenBank record.
Vertebrate annotations are made on the RefSeq copy, so the mammals and the chicken are
given the role ``comparison`` and their annotated counts are not used; the host table is
microbial hosts only.

A count query returns no file, so each response is stored verbatim with its command and
time in ``results/host_genome_census.json``; ``--retrieve`` re-queries, and without it
the script rebuilds the CSVs from the stored responses. Species tax ids and lineages
come from one ``datasets summary taxonomy`` call per manifest tax id.

Outputs, under ``results/``: ``host_genome_census.json``, ``host_genome_census.csv``
(one row per species) and ``bacterial_path_census.csv``.

Run from the repo root:
``PYTHONPATH=. ~/miniconda3/envs/torchcell/bin/python
experiments/044-organism-similarity/scripts/10_host_genome_census.py [--retrieve]``.
"""

from __future__ import annotations

import argparse
import json
import os.path as osp
import subprocess
import sys
from datetime import UTC, datetime

import pandas as pd
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from orgsim_manifest import DATASETS_BIN, MANIFEST_PATH, RESULTS_DIR  # noqa: E402

OUT_JSON = osp.join(RESULTS_DIR, "host_genome_census.json")
SNAPSHOT_JSON = osp.join(RESULTS_DIR, "genome_census.json")
#: Manifest keys of the four organisms whose genomes are in the torchcell genomes tier.
ANCHORS = ("scer_s288c", "ecoli_mg1655", "pput_kt2440", "pkud_sd108")
#: Groups that make an organism a production host (the others are comparisons).
HOST_GROUPS = {"reference", "established", "emerging", "cabbi"}
BACTERIAL_ANCHORS = ("ecoli_mg1655", "pput_kt2440")
PATH_RANKS = ("species", "genus", "family", "order", "class")
FILTERS: dict[str, list[str]] = {
    "fasta": [],
    "gff": ["--annotated"],
    "chromosome_gff": ["--annotated", "--assembly-level", "chromosome,complete"],
}


class CountQuery(BaseModel):
    """One count-only query and its verbatim response."""

    model_config = ConfigDict(extra="forbid")

    tax_id: int
    kind: str
    retrieval_method: str
    retrieval_command: str
    response: str
    total_count: int
    retrieved_at: str


class TaxonRecord(BaseModel):
    """The species and lineage NCBI gives one manifest tax id."""

    model_config = ConfigDict(extra="forbid")

    manifest_tax_id: int
    species_tax_id: int
    species_name: str
    lineage: dict[str, tuple[int, str]]


class HostCensus(BaseModel):
    """``results/host_genome_census.json``."""

    model_config = ConfigDict(extra="forbid")

    datasets_version: str
    taxa: dict[str, TaxonRecord]
    queries: list[CountQuery]
    rule_check: dict[str, dict[str, int]]


def taxon_record(tax_id: int) -> TaxonRecord:
    """Species and ranked lineage of a manifest tax id, from NCBI taxonomy."""
    out = subprocess.run(
        [DATASETS_BIN, "summary", "taxonomy", "taxon", str(tax_id)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    cls = json.loads(out)["reports"][0]["taxonomy"]["classification"]
    return TaxonRecord(
        manifest_tax_id=tax_id,
        species_tax_id=cls["species"]["id"],
        species_name=cls["species"]["name"],
        lineage={r: (cls[r]["id"], cls[r]["name"]) for r in PATH_RANKS if r in cls},
    )


def count_query(tax_id: int, kind: str) -> CountQuery:
    """Run one count-only query."""
    cmd = [
        DATASETS_BIN,
        "summary",
        "genome",
        "taxon",
        str(tax_id),
        "--assembly-source",
        "genbank",
        *FILTERS[kind],
        "--limit",
        "0",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return CountQuery(
        tax_id=tax_id,
        kind=kind,
        retrieval_method="ncbi_datasets_cli_count",
        retrieval_command=" ".join(cmd),
        response=out,
        total_count=json.loads(out)["total_count"],
        retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def retrieve(orgs: list[dict]) -> HostCensus:
    """Resolve every manifest tax id and run every count query."""
    version = subprocess.run(
        [DATASETS_BIN, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    taxa = {o["key"]: taxon_record(o["taxid"]) for o in orgs}
    tax_ids = {t.species_tax_id for t in taxa.values()}
    for key in BACTERIAL_ANCHORS:
        tax_ids.update(tid for tid, _ in taxa[key].lineage.values())
    snap = json.load(open(SNAPSHOT_JSON))
    tax_ids.add(snap["root_taxon"])
    queries = [count_query(t, k) for t in sorted(tax_ids) for k in FILTERS]
    return HostCensus(
        datasets_version=version,
        taxa=taxa,
        queries=queries,
        rule_check=check_against_snapshot(queries, snap),
    )


def check_against_snapshot(queries: list[CountQuery], snap: dict) -> dict:
    """Count rule minus the pair-joined counts of 09, where both exist."""
    q = {(x.tax_id, x.kind): x.total_count for x in queries}
    exact = {4932: snap["nodes"][0], 4909: snap["pkudriavzevii"]}
    exact[snap["root_taxon"]] = snap["nodes"][-1]
    cols = {
        "fasta": "assemblies",
        "gff": "assemblies_annotated",
        "chromosome_gff": "assemblies_chromosome_annotated",
    }
    return {
        str(tid): {k: q[(tid, k)] - node[c] for k, c in cols.items()}
        for tid, node in exact.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--retrieve", action="store_true", help="re-run every NCBI query")
    args = ap.parse_args()
    orgs = json.load(open(MANIFEST_PATH))["organisms"]
    if args.retrieve:
        census = retrieve(orgs)
        with open(OUT_JSON, "w") as fh:
            fh.write(census.model_dump_json(indent=2) + "\n")
    census = HostCensus.model_validate_json(open(OUT_JSON).read())
    q = {(x.tax_id, x.kind): x.total_count for x in census.queries}

    rows = []
    for o in orgs:
        t = census.taxa[o["key"]]
        if o["key"] in ANCHORS:
            role = "anchor"
        elif HOST_GROUPS & set(o["groups"]) and "mammal" not in o["groups"]:
            role = "host"
        else:
            role = "comparison"
        rows.append(
            {
                "key": o["key"],
                "display": o["display"],
                "role": role,
                "groups": ";".join(o["groups"]),
                "species": t.species_name,
                "species_tax_id": t.species_tax_id,
                **{f"assemblies_{k}": q[(t.species_tax_id, k)] for k in FILTERS},
            }
        )
    # one row per species; an anchor strain outranks a second strain of its species
    order = {"anchor": 0, "host": 1, "comparison": 2}
    hosts = (
        pd.DataFrame(rows)
        .assign(_o=lambda d: d["role"].map(order))
        .sort_values("_o", kind="stable")
        .drop_duplicates("species_tax_id")
        .drop(columns="_o")
    )
    hosts.to_csv(osp.join(RESULTS_DIR, "host_genome_census.csv"), index=False)

    path_rows = []
    for key in BACTERIAL_ANCHORS:
        for rank in PATH_RANKS:
            tid, name = census.taxa[key].lineage[rank]
            path_rows.append(
                {
                    "anchor": key,
                    "rank": rank,
                    "node": name,
                    "tax_id": tid,
                    **{f"assemblies_{k}": q[(tid, k)] for k in FILTERS},
                }
            )
    path = pd.DataFrame(path_rows).drop_duplicates("tax_id", keep="last")
    path.to_csv(osp.join(RESULTS_DIR, "bacterial_path_census.csv"), index=False)

    print(f"{len(census.queries)} count queries; rule check {census.rule_check}")
    for role in ("anchor", "host"):
        sub = hosts[hosts["role"] == role]
        print(
            f"{role:<7}{len(sub):>3} species "
            f"{sub['assemblies_fasta'].sum():>8,} fasta "
            f"{sub['assemblies_gff'].sum():>8,} gff "
            f"{sub['assemblies_chromosome_gff'].sum():>7,} chr+gff"
        )
    print(path.to_string(index=False))


if __name__ == "__main__":
    main()
