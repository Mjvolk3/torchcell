# experiments/044-organism-similarity/scripts/09_genome_census.py
# [[experiments.044-organism-similarity.scripts.09_genome_census]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/044-organism-similarity/scripts/09_genome_census.py

"""Census of public Saccharomycotina genomes on the path from S. cerevisiae to P. kudriavzevii.

Question: walking up the NCBI lineage of *S. cerevisiae* to its common ancestor with
*P. kudriavzevii*, how many public genomes exist at each node as sequence only (FASTA),
with a gene annotation (FASTA + GFF), and at chromosome level.

Retrieval: one ``datasets summary genome taxon 147537`` call (every GenBank and RefSeq
assembly under Saccharomycotina) and one ``datasets summary taxonomy`` call for the
lineage of every organism tax id in it. Both JSON-lines files are stored under
``$DATA_ROOT/data/organism_similarity/genome_census/<date>/`` and sha256 pinned in
``results/genome_census.json``. NCBI changes daily, so the stored files, not the live
service, are what the counts below are computed from; ``--retrieve`` makes a new dated
snapshot, and without it the script recomputes from the snapshot the result file names.

Counting rules:

- A GenBank assembly (GCA) and its RefSeq copy (GCF) are one assembly (joined on
  ``paired_accession``). The pair is annotated when either member carries
  ``annotation_info``, the field NCBI fills when a gene annotation is deposited, which
  is what ``datasets download genome --include gff3`` serves.
- ``chromosome level`` is NCBI assembly level ``Chromosome`` or ``Complete Genome``.
- A species is the NCBI species-rank name of the assembly's organism; unnamed ``sp.``
  entries and hybrids are counted as NCBI names them.
- Nodes are cumulative. NCBI places *P. kudriavzevii* in class Pichiomycetes and
  *S. cerevisiae* in class Saccharomycetes, and the two classes meet only at the
  subphylum, so the NCBI common ancestor is Saccharomycotina. The row
  ``Saccharomycetes + Pichiomycetes`` is the union of the two classes: any clade that
  holds both species holds both classes if each class is monophyletic, so the count at
  the true common ancestor lies between that row and the subphylum row.

The comparison set of Chao et al. (Shorkie) is a literature value: the sentences used
are asserted verbatim against the torchcell mirror's OCR of the preprint and recorded
with its sha256.

Outputs, under ``results/``: ``genome_census.json`` (provenance, node counts, per-species
detail), ``genome_census_nodes.csv``, ``genome_census_orders.csv`` and
``genome_census_assemblies.csv`` (one row per assembly).

Run from the repo root:
``PYTHONPATH=. ~/miniconda3/envs/torchcell/bin/python
experiments/044-organism-similarity/scripts/09_genome_census.py [--retrieve]``.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import subprocess
import sys
from datetime import UTC, datetime

import pandas as pd
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from orgsim_manifest import (  # noqa: E402
    DATA_ROOT,
    DATASETS_BIN,
    RESULTS_DIR,
    WORK_DIR,
    sha256_file,
)

CENSUS_DIR = osp.join(WORK_DIR, "genome_census")
OUT_JSON = osp.join(RESULTS_DIR, "genome_census.json")
ROOT_TAXON = 147537  # Saccharomycotina
SCER, PKUD = 4932, 4909
CLASS_SACCHAROMYCETES, CLASS_PICHIOMYCETES = 4891, 3239874
CHROMOSOME_LEVELS = {"Chromosome", "Complete Genome"}

#: (label, rank, tax ids whose union is the node), from S. cerevisiae upward.
NODES: list[tuple[str, str, tuple[int, ...]]] = [
    ("S. cerevisiae", "species", (SCER,)),
    ("Saccharomyces", "genus", (4930,)),
    ("Saccharomycetaceae", "family", (4893,)),
    ("Saccharomycetales", "order", (4892,)),
    ("Saccharomycetes", "class", (CLASS_SACCHAROMYCETES,)),
    (
        "Saccharomycetes + Pichiomycetes",
        "two classes",
        (CLASS_SACCHAROMYCETES, CLASS_PICHIOMYCETES),
    ),
    ("Saccharomycotina", "subphylum", (ROOT_TAXON,)),
]

MIRROR_KEY = "chaoPredictingDynamicExpression2025"
MIRROR_PAPER = osp.join(DATA_ROOT, "torchcell-library", MIRROR_KEY, "paper.md")
SHORKIE_QUOTES = {
    "sets": (
        "(3) 165_Saccharomycetales: 165 genomes from the Saccharomycetales order; "
        "(4) 1341_Fungus: 1,341 fungal kingdom genomes."
    ),
    "annotation": (
        "For each taxon, we retrieved the unmasked genome FASTA file and its XML "
        "metadata, plus the corresponding GTF annotation file."
    ),
    "order_members": "Five genomes within the Saccharomycetales order: Candida albicans",
    "best_set": "165_Saccharomycetales model achieved the lowest validation loss",
    "assembly_filter": (
        "scaffold-level assemblies, discarding contigs shorter than 32,768 bp."
    ),
    "release": "Ensembl Fungi release 59",
}


class SnapshotFile(BaseModel):
    """One retrieved NCBI file, pinned."""

    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str
    bytes: int
    n_lines: int
    retrieval_method: str
    retrieval_command: str


class NodeCount(BaseModel):
    """Counts at one node of the lineage (cumulative over everything below it)."""

    model_config = ConfigDict(extra="forbid")

    node: str
    rank: str
    tax_ids: list[int]
    assemblies: int
    species: int
    assemblies_annotated: int
    species_annotated: int
    assemblies_chromosome: int
    species_chromosome: int
    assemblies_chromosome_annotated: int
    species_chromosome_annotated: int
    species_refseq_annotated: int


class LiteratureSet(BaseModel):
    """The Shorkie pretraining sets, quoted from the mirror."""

    model_config = ConfigDict(extra="forbid")

    source: str
    doi_preprint: str
    doi_version_of_record: str
    mirror_key: str
    mirror_paper_sha256: str
    quotes: dict[str, str]
    n_saccharomycetales_genomes: int
    n_fungal_genomes: int
    n_scerevisiae_strains: int
    min_contig_bp: int
    ensembl_fungi_release: int
    label: str


class Census(BaseModel):
    """``results/genome_census.json``."""

    model_config = ConfigDict(extra="forbid")

    retrieved_at: str
    datasets_version: str
    root_taxon: int
    genomes: SnapshotFile
    taxonomy: SnapshotFile
    n_reports: int
    n_assemblies: int
    assembly_levels: dict[str, int]
    nodes: list[NodeCount]
    pkudriavzevii: NodeCount
    pkudriavzevii_by_level_and_annotation: dict[str, int]
    shorkie: LiteratureSet


def run(cmd: list[str], out_path: str) -> None:
    """Run a datasets command, stdout to ``out_path``."""
    with open(out_path, "w") as fh:
        subprocess.run(cmd, stdout=fh, check=True)


def retrieve() -> tuple[str, SnapshotFile, SnapshotFile, str]:
    """Fetch a new dated snapshot of the genome and taxonomy summaries."""
    now = datetime.now(UTC)
    snap = osp.join(CENSUS_DIR, now.strftime("%Y-%m-%d"))
    os.makedirs(snap, exist_ok=True)
    version = subprocess.run(
        [DATASETS_BIN, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    g_path = osp.join(snap, "saccharomycotina_genomes.jsonl")
    g_cmd = [
        DATASETS_BIN,
        "summary",
        "genome",
        "taxon",
        str(ROOT_TAXON),
        "--as-json-lines",
    ]
    run(g_cmd, g_path)
    tids = sorted({json.loads(ln)["organism"]["tax_id"] for ln in open(g_path)})
    tid_path = osp.join(snap, "organism_tax_ids.txt")
    with open(tid_path, "w") as fh:
        fh.write("\n".join(map(str, tids)) + "\n")
    t_path = osp.join(snap, "taxonomy.jsonl")
    t_cmd = [
        DATASETS_BIN,
        "summary",
        "taxonomy",
        "taxon",
        "--inputfile",
        tid_path,
        "--as-json-lines",
    ]
    run(t_cmd, t_path)

    def rec(path: str, cmd: list[str]) -> SnapshotFile:
        return SnapshotFile(
            path=path,
            sha256=sha256_file(path),
            bytes=osp.getsize(path),
            n_lines=sum(1 for _ in open(path)),
            retrieval_method="ncbi_datasets_cli",
            retrieval_command=" ".join(cmd) + f" > {path}",
        )

    return (
        now.isoformat(timespec="seconds"),
        rec(g_path, g_cmd),
        rec(t_path, t_cmd),
        version,
    )


def load_assemblies(g_path: str, t_path: str) -> tuple[pd.DataFrame, int]:
    """One row per assembly (GCA/GCF pairs merged), with its lineage."""
    reports = [json.loads(ln) for ln in open(g_path)]
    tax: dict[int, dict] = {}
    for ln in open(t_path):
        t = json.loads(ln)["taxonomy"]
        for tid in [t["tax_id"], *t.get("secondary_tax_ids", [])]:
            tax[tid] = t
    by_acc = {r["accession"]: r for r in reports}
    seen: set[str] = set()
    rows = []
    for r in reports:
        if r["accession"] in seen:
            continue
        pair = r.get("paired_accession")
        group = [r] + ([by_acc[pair]] if pair in by_acc else [])
        seen.update(g["accession"] for g in group)
        t = tax[r["organism"]["tax_id"]]
        cls = t["classification"]
        rows.append(
            {
                "accession": r["accession"],
                "paired_accession": pair if pair in by_acc else "",
                "organism": r["organism"]["organism_name"],
                "tax_id": r["organism"]["tax_id"],
                "species": cls.get("species", {}).get(
                    "name", r["organism"]["organism_name"]
                ),
                "class": cls.get("class", {}).get("name", ""),
                "order": cls.get("order", {}).get("name", ""),
                "family": cls.get("family", {}).get("name", ""),
                "genus": cls.get("genus", {}).get("name", ""),
                "assembly_level": r["assembly_info"]["assembly_level"],
                "annotated": any("annotation_info" in g for g in group),
                "refseq": any(g["accession"].startswith("GCF_") for g in group),
                "release_date": r["assembly_info"]["release_date"],
                "lineage": ";".join(str(i) for i in [*t["parents"], t["tax_id"]]),
            }
        )
    return pd.DataFrame(rows), len(reports)


def count(
    df: pd.DataFrame, node: str, rank: str, tax_ids: tuple[int, ...]
) -> NodeCount:
    """Counts over the assemblies whose lineage holds any of ``tax_ids``."""
    ids = {str(i) for i in tax_ids}
    sub = df[df["lineage"].map(lambda s: bool(ids & set(s.split(";"))))]
    ann = sub["annotated"]
    chrom = sub["assembly_level"].isin(CHROMOSOME_LEVELS)
    return NodeCount(
        node=node,
        rank=rank,
        tax_ids=list(tax_ids),
        assemblies=len(sub),
        species=sub["species"].nunique(),
        assemblies_annotated=int(ann.sum()),
        species_annotated=sub.loc[ann, "species"].nunique(),
        assemblies_chromosome=int(chrom.sum()),
        species_chromosome=sub.loc[chrom, "species"].nunique(),
        assemblies_chromosome_annotated=int((ann & chrom).sum()),
        species_chromosome_annotated=sub.loc[ann & chrom, "species"].nunique(),
        species_refseq_annotated=sub.loc[ann & sub["refseq"], "species"].nunique(),
    )


def shorkie() -> LiteratureSet:
    """The Shorkie sets, each sentence asserted verbatim in the mirror."""
    text = open(MIRROR_PAPER).read()
    for key, quote in SHORKIE_QUOTES.items():
        assert quote in text, f"quote {key!r} not verbatim in {MIRROR_PAPER}"
    assert "80_strains: 80 S. cerevisiae strains" in text
    return LiteratureSet(
        source=(
            "Chao et al., Predicting dynamic expression patterns in budding yeast with "
            "a fungal DNA language model (bioRxiv 2025; eLife 2026)"
        ),
        doi_preprint="10.1101/2025.09.19.677475",
        doi_version_of_record="eLife version in /bulk/zotero-library/"
        "chaoPredictingDynamicExpressionPatternsBudding2026 (quotes pinned to the preprint)",
        mirror_key=MIRROR_KEY,
        mirror_paper_sha256=sha256_file(MIRROR_PAPER),
        quotes=SHORKIE_QUOTES,
        n_saccharomycetales_genomes=165,
        n_fungal_genomes=1341,
        n_scerevisiae_strains=80,
        min_contig_bp=32768,
        ensembl_fungi_release=59,
        label="literature value, not computed here",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--retrieve", action="store_true", help="fetch a new NCBI snapshot")
    args = ap.parse_args()
    if args.retrieve:
        retrieved_at, genomes, taxonomy, version = retrieve()
    else:
        prev = json.load(open(OUT_JSON))
        retrieved_at, version = prev["retrieved_at"], prev["datasets_version"]
        genomes = SnapshotFile.model_validate(prev["genomes"])
        taxonomy = SnapshotFile.model_validate(prev["taxonomy"])
        for f in (genomes, taxonomy):
            assert sha256_file(f.path) == f.sha256, f"snapshot changed: {f.path}"
    df, n_reports = load_assemblies(genomes.path, taxonomy.path)
    nodes = [count(df, *n) for n in NODES]
    for a, b in zip(nodes, nodes[1:], strict=False):
        assert a.assemblies <= b.assemblies and a.species <= b.species
    pk = df[df["lineage"].map(lambda s: str(PKUD) in s.split(";"))]
    pk_levels = (
        pk.assign(a=pk["annotated"].map({True: "annotated", False: "not annotated"}))
        .groupby(["assembly_level", "a"])
        .size()
    )
    census = Census(
        retrieved_at=retrieved_at,
        datasets_version=version,
        root_taxon=ROOT_TAXON,
        genomes=genomes,
        taxonomy=taxonomy,
        n_reports=n_reports,
        n_assemblies=len(df),
        assembly_levels=df["assembly_level"].value_counts().to_dict(),
        nodes=nodes,
        pkudriavzevii=count(df, "P. kudriavzevii", "species", (PKUD,)),
        pkudriavzevii_by_level_and_annotation={
            f"{lvl}, {a}": int(n) for (lvl, a), n in pk_levels.items()
        },
        shorkie=shorkie(),
    )
    with open(OUT_JSON, "w") as fh:
        fh.write(census.model_dump_json(indent=2) + "\n")
    pd.DataFrame([n.model_dump() for n in nodes]).drop(columns="tax_ids").to_csv(
        osp.join(RESULTS_DIR, "genome_census_nodes.csv"), index=False
    )
    orders = [
        count(
            df[(df["class"] == c) & (df["order"] == o)],
            o or "(no order)",
            c,
            (ROOT_TAXON,),
        )
        for (c, o) in sorted(set(zip(df["class"], df["order"], strict=True)))
    ]
    pd.DataFrame([n.model_dump() for n in orders]).drop(columns="tax_ids").rename(
        columns={"node": "order", "rank": "class"}
    ).to_csv(osp.join(RESULTS_DIR, "genome_census_orders.csv"), index=False)
    df.drop(columns="lineage").sort_values("accession").to_csv(
        osp.join(RESULTS_DIR, "genome_census_assemblies.csv"), index=False
    )
    print(f"{n_reports} reports, {len(df)} assemblies, retrieved {retrieved_at}")
    for n in nodes:
        print(
            f"{n.node:<34}{n.assemblies:>6} asm {n.species:>5} spp "
            f"{n.species_annotated:>4} spp+gff {n.species_chromosome:>4} spp chr "
            f"{n.species_chromosome_annotated:>4} spp chr+gff"
        )


if __name__ == "__main__":
    main()
