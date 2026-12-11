# experiments/044-organism-similarity/scripts/11_unique_genome_census.py
# [[experiments.044-organism-similarity.scripts.11_unique_genome_census]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/044-organism-similarity/scripts/11_unique_genome_census.py

"""How many UNIQUE public genomes exist across the industrial host species.

``10_host_genome_census.py`` counts assemblies. One strain can be assembled many times,
so an assembly count overstates how many distinct genomes could be captured. This script
counts distinct genomes for every anchor and host species of the 044 manifest, first by
sequence alone (FASTA) and then by annotation (GFF), so the number of genomes that would
need a new annotation is explicit.

Source: NCBI's two assembly summary tables, one row per current assembly, which carry
the BioSample, the strain name, the assembly level and the annotation of every record:

- ``genomes/genbank/assembly_summary_genbank.txt``
- ``genomes/refseq/assembly_summary_refseq.txt``

Rules:

- An assembly is a GenBank record. A RefSeq record is a copy of its paired GenBank
  record (``gbrs_paired_asm``); a RefSeq record whose pair is not a current GenBank row
  of the same species is counted as its own assembly (``assemblies_refseq_only``).
- ``ncbi_group`` is the table's ``group`` column (``bacteria``, ``fungi``, ...).
- FASTA + GFF: the GenBank record or its RefSeq copy names an annotation
  (``annotation_name`` is not ``na``).
- Chromosome level: ``assembly_level`` is ``Chromosome`` or ``Complete Genome``.
- Unique genome: one BioSample. Several assemblies of one BioSample are one genome, and
  it has a GFF (or is chromosome level) when any of its assemblies does. An assembly
  with no BioSample is its own genome.
- Named strain: the ``strain=`` value of ``infraspecific_name``, or ``isolate`` when no
  strain is given, lower-cased with every non-alphanumeric character removed. Two
  BioSamples that carry the same name within a species are one named strain. Genomes
  with neither field are counted as unnamed.
- Unflagged: ``excluded_from_refseq`` is ``na`` or lists only reasons in
  ``BENIGN_EXCLUSIONS`` (reasons that say nothing about sequence quality).

``--retrieve`` downloads both tables and the column README into
``$DATA_ROOT/data/organism_similarity/assembly_summary/<date>/`` and records each file's
URL, command, sha256 and time in ``results/unique_genome_census.json``. Without it the
script re-reads the stored files and refuses a file whose sha256 changed.

The assembly counts are compared with the count-only queries of script 10
(``results/host_genome_census.csv``); the differences are stored in the JSON.

Outputs, under ``results/``: ``unique_genome_census.json`` and
``unique_genome_census.csv`` (one row per species). The per-assembly extract is written
beside the snapshot as ``host_assemblies.parquet``.

Run from the repo root:
``PYTHONPATH=. ~/miniconda3/envs/torchcell/bin/python
experiments/044-organism-similarity/scripts/11_unique_genome_census.py [--retrieve]``.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import re
import subprocess
import sys
from datetime import UTC, datetime

import pandas as pd
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from orgsim_manifest import RESULTS_DIR, WORK_DIR, sha256_file  # noqa: E402

OUT_JSON = osp.join(RESULTS_DIR, "unique_genome_census.json")
OUT_CSV = osp.join(RESULTS_DIR, "unique_genome_census.csv")
HOST_CSV = osp.join(RESULTS_DIR, "host_genome_census.csv")
SNAPSHOT_ROOT = osp.join(WORK_DIR, "assembly_summary")
BASE_URL = "https://ftp.ncbi.nlm.nih.gov/genomes"
SOURCES = {
    "genbank": f"{BASE_URL}/genbank/assembly_summary_genbank.txt",
    "refseq": f"{BASE_URL}/refseq/assembly_summary_refseq.txt",
    "readme": f"{BASE_URL}/README_assembly_summary.txt",
}
COLUMNS = [
    "assembly_accession",
    "biosample",
    "species_taxid",
    "organism_name",
    "infraspecific_name",
    "isolate",
    "assembly_level",
    "gbrs_paired_asm",
    "excluded_from_refseq",
    "group",
    "annotation_name",
]
CHROMOSOME_LEVELS = {"Chromosome", "Complete Genome"}
#: ``excluded_from_refseq`` reasons that do not describe the sequence itself.
BENIGN_EXCLUSIONS = {
    "from large multi-isolate project",
    "missing strain identifier",
    "untrustworthy as type",
}
ROLES = ("anchor", "host")


class SnapshotFile(BaseModel):
    """One retrieved NCBI file, pinned by sha256."""

    model_config = ConfigDict(extra="forbid")

    name: str
    source_url: str
    retrieval_method: str
    retrieval_command: str
    path: str
    sha256: str
    bytes: int
    retrieved_at: str


class SpeciesCount(BaseModel):
    """Assembly and unique-genome counts of one host species."""

    model_config = ConfigDict(extra="forbid")

    key: str
    display: str
    role: str
    species: str
    species_tax_id: int
    ncbi_group: str
    assemblies: int
    assemblies_refseq_only: int
    assemblies_gff: int
    assemblies_chromosome_gff: int
    genomes: int
    genomes_unflagged: int
    genomes_gff: int
    genomes_no_gff: int
    genomes_chromosome: int
    genomes_chromosome_gff: int
    genomes_chromosome_no_gff: int
    named_strains: int
    named_strains_gff: int
    genomes_unnamed: int


class UniqueCensus(BaseModel):
    """``results/unique_genome_census.json``."""

    model_config = ConfigDict(extra="forbid")

    files: list[SnapshotFile]
    benign_exclusions: list[str]
    species: list[SpeciesCount]
    exclusion_reasons: dict[str, int]
    count_check_vs_script_10: dict[str, dict[str, int]]


def retrieve() -> list[SnapshotFile]:
    """Download the three NCBI files into a dated snapshot directory."""
    now = datetime.now(UTC)
    out_dir = osp.join(SNAPSHOT_ROOT, now.strftime("%Y-%m-%d"))
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for name, url in SOURCES.items():
        path = osp.join(out_dir, osp.basename(url))
        cmd = ["curl", "--fail", "--silent", "--show-error", "-o", path, url]
        subprocess.run(cmd, check=True)
        files.append(
            SnapshotFile(
                name=name,
                source_url=url,
                retrieval_method="direct_url",
                retrieval_command=" ".join(cmd),
                path=path,
                sha256=sha256_file(path),
                bytes=osp.getsize(path),
                retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
        )
    return files


def read_summary(path: str, species: set[int]) -> pd.DataFrame:
    """Rows of one assembly summary table whose species is a host species."""
    parts = []
    reader = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=["#assembly_accession", *COLUMNS[1:]],
        dtype=str,
        quoting=3,
        na_filter=False,
        chunksize=500_000,
    )
    for chunk in reader:
        keep = chunk[chunk["species_taxid"].astype(int).isin(species)]
        parts.append(keep.rename(columns={"#assembly_accession": COLUMNS[0]}))
    return pd.concat(parts, ignore_index=True)


def strain_key(infraspecific: str, isolate: str) -> str:
    """Normalized strain name, or the empty string when the record names none."""
    name = infraspecific.split("=", 1)[1] if "=" in infraspecific else ""
    if not name or name == "na":
        name = "" if isolate == "na" else isolate
    return re.sub(r"[^a-z0-9]", "", name.lower())


def unflagged(reasons: str) -> bool:
    """True when NCBI lists no exclusion reason that describes the sequence."""
    if reasons == "na":
        return True
    return {r.strip() for r in reasons.split(";")} <= BENIGN_EXCLUSIONS


def assemblies_table(gb: pd.DataFrame, rs: pd.DataFrame) -> pd.DataFrame:
    """One row per assembly: GenBank records, plus RefSeq records with no GenBank row."""
    rs_annotated = set(rs.loc[rs["annotation_name"].ne("na"), "assembly_accession"])
    asm = gb.copy()
    asm["gff"] = asm["annotation_name"].ne("na") | asm["gbrs_paired_asm"].isin(
        rs_annotated
    )
    orphans = rs[~rs["gbrs_paired_asm"].isin(set(gb["assembly_accession"]))].copy()
    orphans["gff"] = orphans["annotation_name"].ne("na")
    asm = pd.concat([asm, orphans], ignore_index=True)
    asm["species_taxid"] = asm["species_taxid"].astype(int)
    asm["chromosome"] = asm["assembly_level"].isin(CHROMOSOME_LEVELS)
    asm["unflagged"] = asm["excluded_from_refseq"].map(unflagged)
    asm["genome"] = asm["biosample"].where(
        asm["biosample"].ne("na"), asm["assembly_accession"]
    )
    asm["strain"] = [
        strain_key(a, b)
        for a, b in zip(asm["infraspecific_name"], asm["isolate"], strict=True)
    ]
    return asm


def species_count(host: pd.Series, asm: pd.DataFrame) -> SpeciesCount:
    """Counts of one species from its assembly rows."""
    genomes = asm.groupby("genome").agg(
        gff=("gff", "any"),
        chromosome=("chromosome", "any"),
        chromosome_gff=("chromosome_gff", "any"),
        unflagged=("unflagged", "any"),
        strain=("strain", "first"),
    )
    named = genomes[genomes["strain"].ne("")].groupby("strain")["gff"].any()
    return SpeciesCount(
        key=host["key"],
        display=host["display"],
        role=host["role"],
        species=host["species"],
        species_tax_id=int(host["species_tax_id"]),
        ncbi_group=asm["group"].iloc[0],
        assemblies=len(asm),
        assemblies_refseq_only=int(
            asm["assembly_accession"].str.startswith("GCF").sum()
        ),
        assemblies_gff=int(asm["gff"].sum()),
        assemblies_chromosome_gff=int(asm["chromosome_gff"].sum()),
        genomes=len(genomes),
        genomes_unflagged=int(genomes["unflagged"].sum()),
        genomes_gff=int(genomes["gff"].sum()),
        genomes_no_gff=int((~genomes["gff"]).sum()),
        genomes_chromosome=int(genomes["chromosome"].sum()),
        genomes_chromosome_gff=int(genomes["chromosome_gff"].sum()),
        genomes_chromosome_no_gff=int((genomes["chromosome"] & ~genomes["gff"]).sum()),
        named_strains=len(named),
        named_strains_gff=int(named.sum()),
        genomes_unnamed=int(genomes["strain"].eq("").sum()),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--retrieve", action="store_true", help="download a new snapshot")
    args = ap.parse_args()
    if args.retrieve:
        files = retrieve()
    else:
        # only the snapshot records are reloaded, so a schema change needs no download
        raw = json.load(open(OUT_JSON))["files"]
        files = [SnapshotFile.model_validate(f) for f in raw]
        for f in files:
            assert sha256_file(f.path) == f.sha256, f"sha256 changed: {f.path}"
    by_name = {f.name: f for f in files}

    hosts = pd.read_csv(HOST_CSV)
    hosts = hosts[hosts["role"].isin(ROLES)].reset_index(drop=True)
    species = set(hosts["species_tax_id"].astype(int))
    gb = read_summary(by_name["genbank"].path, species)
    rs = read_summary(by_name["refseq"].path, species)
    asm = assemblies_table(gb, rs)
    asm["chromosome_gff"] = asm["chromosome"] & asm["gff"]
    asm.to_parquet(
        osp.join(osp.dirname(by_name["genbank"].path), "host_assemblies.parquet")
    )

    counts = [
        species_count(h, asm[asm["species_taxid"] == int(h["species_tax_id"])])
        for _, h in hosts.iterrows()
    ]
    reasons = (
        asm.loc[asm["excluded_from_refseq"].ne("na"), "excluded_from_refseq"]
        .str.split(";")
        .explode()
        .str.strip()
        .value_counts()
    )
    check = {
        c.key: {
            "fasta": c.assemblies - int(h["assemblies_fasta"]),
            "gff": c.assemblies_gff - int(h["assemblies_gff"]),
            "chromosome_gff": c.assemblies_chromosome_gff
            - int(h["assemblies_chromosome_gff"]),
        }
        for c, (_, h) in zip(counts, hosts.iterrows(), strict=True)
    }
    census = UniqueCensus(
        files=files,
        benign_exclusions=sorted(BENIGN_EXCLUSIONS),
        species=counts,
        exclusion_reasons={k: int(v) for k, v in reasons.items()},
        count_check_vs_script_10=check,
    )
    with open(OUT_JSON, "w") as fh:
        fh.write(census.model_dump_json(indent=2) + "\n")
    table = pd.DataFrame([c.model_dump() for c in counts])
    table.to_csv(OUT_CSV, index=False)

    cols = [
        "assemblies",
        "genomes",
        "genomes_unflagged",
        "genomes_gff",
        "genomes_no_gff",
        "genomes_chromosome",
        "genomes_chromosome_gff",
        "genomes_chromosome_no_gff",
        "named_strains",
    ]
    print(table[["display", "role", *cols]].to_string(index=False))
    for label, sub in [
        ("all hosts", table),
        ("without E. coli", table[table["species_tax_id"] != 562]),
    ]:
        print(label, {c: int(sub[c].sum()) for c in cols})
    print("check vs script 10:", {k: v for k, v in check.items() if any(v.values())})


if __name__ == "__main__":
    main()
