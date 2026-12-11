# experiments/044-organism-similarity/scripts/12_repository_census.py
# [[experiments.044-organism-similarity.scripts.12_repository_census]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/044-organism-similarity/scripts/12_repository_census.py

"""Where the genomes of the host species are, across the large public repositories.

``11_unique_genome_census.py`` counts assembled genomes at NCBI. Most sequenced strains
are never assembled: they are deposited as raw reads. This script counts, for every
anchor and host species of script 11, what each large public repository holds, and
estimates how many genomes would exist if every adequately sequenced sample were
assembled and annotated.

Sources (each response is stored and pinned by sha256):

- ``ena_reads``: the ENA Portal API, ``result=read_run``, one request per species with
  ``tax_tree(<species taxid>) AND library_strategy="WGS" AND library_source="GENOMIC"``.
  ENA, SRA and DRA mirror each other, so this is the INSDC read record. Every response
  is checked against the count endpoint, because the search endpoint can end a long
  response early without an error.
- ``gsa``: the search page of the Genome Sequence Archive (China, NGDC), one request per
  species name restricted to records deposited at NGDC (``center = NGDC``). The page
  reports the number of matching records and how many are of category ``Genome``.
  The match is on free text, not on a taxonomy id.
- ``gwh``: the directory listings of the Genome Warehouse (China, NGDC), one directory
  per released assembly, named ``<Genus>_<species>_<strain>_<accession>``.
- ``mycocosm``: the JGI MycoCosm fungal catalog (one row per genome portal).
- ``atb``: the AllTheBacteria release 0.2 species calls (one row per bacterial sample
  assembled from INSDC reads, with a high-quality flag).
- ``ncbi_sizes``: the stored NCBI GenBank assembly table of script 11, re-read for the
  ``genome_size`` column.

Rules:

- A read sample is one ENA ``sample_accession`` (a BioSample). Its depth is the summed
  ``base_count`` of its WGS genomic runs divided by the species genome size, where the
  genome size is the median ``genome_size`` of the species' GenBank assemblies.
- Deep sample: depth >= ``MIN_DEPTH``. Long-read sample: any run on ``OXFORD_NANOPORE``
  or ``PACBIO_SMRT``.
- Assembled sample: the BioSample carries an NCBI assembly (script 11's extract).
  Read-only sample: it does not.
- Potential genomes = unique NCBI genomes + deep read-only samples. This is an upper
  bound on distinct strains: a sample can be a pool, an evolved population or a
  re-sequencing of a strain that is already counted, and none of that is recorded in
  the run table.
- AllTheBacteria species are GTDB names. A species matches when the genus (with an
  optional GTDB suffix such as ``_E``) and the epithet (with an optional suffix) equal
  the NCBI name. GTDB splits some NCBI species, so this undercounts them.

``--retrieve`` downloads every source into
``$DATA_ROOT/data/organism_similarity/repository_census/<date>/``. Without it the script
re-reads the stored files and refuses a file whose sha256 changed.

Outputs, under ``results/``: ``repository_census_files.json`` (written as soon as
retrieval ends), ``repository_census.json`` and ``repository_census.csv``.

Run from the repo root:
``PYTHONPATH=. ~/miniconda3/envs/torchcell/bin/python
experiments/044-organism-similarity/scripts/12_repository_census.py [--retrieve]``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import os.path as osp
import re
import subprocess
import sys
import time
from datetime import UTC, datetime

import pandas as pd
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from orgsim_manifest import RESULTS_DIR, WORK_DIR, sha256_file  # noqa: E402

OUT_JSON = osp.join(RESULTS_DIR, "repository_census.json")
OUT_CSV = osp.join(RESULTS_DIR, "repository_census.csv")
FILES_JSON = osp.join(RESULTS_DIR, "repository_census_files.json")
UNIQUE_CSV = osp.join(RESULTS_DIR, "unique_genome_census.csv")
UNIQUE_JSON = osp.join(RESULTS_DIR, "unique_genome_census.json")
SNAPSHOT_ROOT = osp.join(WORK_DIR, "repository_census")
MIN_DEPTH = 30.0
LONG_READ_PLATFORMS = {"OXFORD_NANOPORE", "PACBIO_SMRT"}
ENA_URL = "https://www.ebi.ac.uk/ena/portal/api/search"
ENA_COUNT_URL = "https://www.ebi.ac.uk/ena/portal/api/count"
RETRY = ["--retry", "8", "--retry-all-errors", "--retry-delay", "5"]
ENA_PART_ROWS = 50_000
ENA_FIRST_YEAR = 2005
ENA_FIELDS = (
    "run_accession,sample_accession,tax_id,scientific_name,strain,isolate,"
    "library_selection,library_layout,instrument_platform,base_count,"
    "study_accession,first_public"
)
GSA_URL = "https://ngdc.cncb.ac.cn/gsa/search/"
GWH_URL = "https://download.cncb.ac.cn/gwh"
GWH_KINGDOMS = ("Fungi", "Bacteria", "Protists")
MYCOCOSM_URL = (
    "https://mycocosm.jgi.doe.gov/ext-api/mycocosm/catalog/download-group"
    "?flt=&seq=all&pub=all&grp=fungi&srt=released&ord=desc"
)
ATB_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/AllTheBacteria/Releases/0.2/metadata/"
    "species_calls.tsv.gz"
)


class SourceFile(BaseModel):
    """One retrieved file, pinned by sha256."""

    model_config = ConfigDict(extra="forbid")

    source: str
    name: str
    source_url: str
    retrieval_method: str
    retrieval_command: str
    path: str
    sha256: str
    bytes: int
    retrieved_at: str


class SpeciesRepositories(BaseModel):
    """What each repository holds for one species."""

    model_config = ConfigDict(extra="forbid")

    key: str
    display: str
    role: str
    species: str
    species_tax_id: int
    ncbi_group: str
    genome_size_median: int
    ncbi_genomes: int
    ncbi_genomes_gff: int
    ena_runs: int
    ena_samples: int
    ena_studies: int
    ena_samples_deep: int
    ena_samples_long_read: int
    ena_samples_assembled: int
    ena_samples_read_only: int
    ena_samples_read_only_deep: int
    ena_samples_read_only_deep_long_read: int
    ena_largest_study: str
    ena_largest_study_read_only_deep: int
    potential_genomes: int
    potential_without_gff: int
    gsa_records: int
    gsa_genome_records: int
    gwh_assemblies: int
    mycocosm_portals: int
    atb_samples: int
    atb_samples_hq: int
    atb_samples_hq_not_in_ncbi: int


class RepositoryCensus(BaseModel):
    """``results/repository_census.json``."""

    model_config = ConfigDict(extra="forbid")

    min_depth: float
    files: list[SourceFile]
    species: list[SpeciesRepositories]


def fetch(
    source: str, name: str, url: str, path: str, extra: list[str], method: str
) -> SourceFile:
    """Download one URL with curl and return its provenance record."""
    retry = ["--retry", "8", "--retry-all-errors", "--retry-delay", "5"]
    cmd = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "-L",
        *retry,
        *extra,
        "-o",
        path,
        url,
    ]
    subprocess.run(cmd, check=True)
    return SourceFile(
        source=source,
        name=name,
        source_url=url,
        retrieval_method=method,
        retrieval_command=" ".join(cmd),
        path=path,
        sha256=sha256_file(path),
        bytes=osp.getsize(path),
        retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def ena_args(query: str) -> list[str]:
    """Arguments that select one ENA read_run query."""
    return [
        "-G",
        "--data-urlencode",
        "result=read_run",
        "--data-urlencode",
        f"query={query}",
    ]


def ena_count(query: str) -> int:
    """Number of read runs the ENA count endpoint reports for a query."""
    cmd = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        *RETRY,
        *ena_args(query),
        ENA_COUNT_URL,
    ]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return int(out.split()[-1])


def ena_fetch(name: str, query: str, path: str) -> SourceFile:
    """Download one species' run table and prove it complete against the count endpoint.

    The search endpoint can end a long response early without an error, so a query with
    more than ``ENA_PART_ROWS`` runs is split by year of ``first_public``, and every part
    is re-requested until its row count equals the count endpoint's (five tries). The
    unsplit count is recorded beside the stored row count and is not enforced: the count
    endpoint returned 133,183 and 133,202 for one query within an hour on 2026-12-11.
    """
    total = ena_count(query)
    parts = [query]
    if total > ENA_PART_ROWS:
        years = range(ENA_FIRST_YEAR, datetime.now(UTC).year + 1)
        parts = [
            f"{query} AND first_public>={y}-01-01 AND first_public<{y + 1}-01-01"
            for y in years
        ]
    fields = ["--data-urlencode", f"fields={ENA_FIELDS}", "--data-urlencode", "limit=0"]
    lines: list[str] = []
    for part in parts:
        expected = ena_count(part)
        if expected == 0:
            continue
        cmd = [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            *RETRY,
            *ena_args(part),
            *fields,
            ENA_URL,
        ]
        for _ in range(5):
            got = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
            rows = got.splitlines()
            if len(rows) - 1 == expected:
                break
        else:
            raise ValueError(f"ENA response incomplete five times: {part}")
        lines += rows if not lines else rows[1:]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return SourceFile(
        source="ena_reads",
        name=name,
        source_url=ENA_URL,
        retrieval_method="ena_portal_api",
        retrieval_command=(
            f"curl -G --data-urlencode result=read_run --data-urlencode 'query={query}' "
            f"--data-urlencode fields={ENA_FIELDS} --data-urlencode limit=0 {ENA_URL} "
            f"({len(parts)} request(s); split by year of first_public above "
            f"{ENA_PART_ROWS} runs; each checked against {ENA_COUNT_URL}; "
            f"{len(lines) - 1} runs stored, unsplit count {total})"
        ),
        path=path,
        sha256=sha256_file(path),
        bytes=osp.getsize(path),
        retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def retrieve(species: pd.DataFrame) -> list[SourceFile]:
    """Download every source into a dated snapshot directory."""
    out_dir = osp.join(SNAPSHOT_ROOT, datetime.now(UTC).strftime("%Y-%m-%d"))
    for sub in ("ena", "gsa", "gwh", "mycocosm", "atb"):
        os.makedirs(osp.join(out_dir, sub), exist_ok=True)
    files = []
    for row in species.itertuples():
        query = (
            f'tax_tree({row.species_tax_id}) AND library_strategy="WGS" '
            'AND library_source="GENOMIC"'
        )
        path = osp.join(out_dir, "ena", f"{row.species_tax_id}.tsv")
        files.append(ena_fetch(row.key, query, path))
        extra = [
            "-X",
            "POST",
            "--data-urlencode",
            f"searchTerm={row.species}",
            "-d",
            "centerSelected=true",
            "-d",
            "centerSelectedItem=NGDC",
            "-d",
            "from=1",
            "-d",
            "pageSize=20",
        ]
        path = osp.join(out_dir, "gsa", f"{row.species_tax_id}.html")
        files.append(fetch("gsa", row.key, GSA_URL, path, extra, "gsa_search_page"))
        time.sleep(1)
    for kingdom in GWH_KINGDOMS:
        path = osp.join(out_dir, "gwh", f"{kingdom}.html")
        url = f"{GWH_URL}/{kingdom}/"
        files.append(fetch("gwh", kingdom, url, path, [], "direct_url"))
    path = osp.join(out_dir, "mycocosm", "fungi_catalog.csv")
    files.append(fetch("mycocosm", "fungi", MYCOCOSM_URL, path, [], "direct_url"))
    path = osp.join(out_dir, "atb", "species_calls.tsv.gz")
    files.append(fetch("atb", "species_calls", ATB_URL, path, [], "direct_url"))
    return files


def genome_sizes(tax_ids: set[int]) -> dict[int, int]:
    """Median ``genome_size`` per species from script 11's stored GenBank table."""
    with open(UNIQUE_JSON) as fh:
        stored = {f["name"]: f for f in json.load(fh)["files"]}
    genbank = stored["genbank"]
    if sha256_file(genbank["path"]) != genbank["sha256"]:
        raise ValueError(f"sha256 changed: {genbank['path']}")
    parts = []
    reader = pd.read_csv(
        genbank["path"],
        sep="\t",
        skiprows=1,
        usecols=["species_taxid", "genome_size"],
        dtype=str,
        chunksize=500_000,
        quoting=3,
    )
    for chunk in reader:
        parts.append(chunk[chunk["species_taxid"].astype(int).isin(tax_ids)])
    table = pd.concat(parts)
    table = table[table["genome_size"] != "na"]
    sizes = table.groupby(table["species_taxid"].astype(int))["genome_size"].apply(
        lambda s: int(s.astype(int).median())
    )
    return sizes.to_dict()


def ena_counts(path: str, size: int, assembled: set[str]) -> dict[str, int | str]:
    """Run, sample and depth counts of one species' ENA run table."""
    runs = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    if runs.empty:
        zero = {k: 0 for k in SpeciesRepositories.model_fields if k.startswith("ena_")}
        return {**zero, "ena_largest_study": ""}
    runs["bases"] = pd.to_numeric(runs["base_count"], errors="coerce").fillna(0)
    runs["long"] = runs["instrument_platform"].isin(LONG_READ_PLATFORMS)
    samples = runs.groupby("sample_accession").agg(
        bases=("bases", "sum"), long=("long", "any"), study=("study_accession", "first")
    )
    samples["deep"] = samples["bases"] / size >= MIN_DEPTH
    samples["assembled"] = samples.index.isin(assembled)
    todo = samples[~samples["assembled"] & samples["deep"]]
    by_study = todo["study"].value_counts()
    return {
        "ena_runs": len(runs),
        "ena_samples": len(samples),
        "ena_studies": runs["study_accession"].nunique(),
        "ena_samples_deep": int(samples["deep"].sum()),
        "ena_samples_long_read": int(samples["long"].sum()),
        "ena_samples_assembled": int(samples["assembled"].sum()),
        "ena_samples_read_only": int((~samples["assembled"]).sum()),
        "ena_samples_read_only_deep": len(todo),
        "ena_samples_read_only_deep_long_read": int(todo["long"].sum()),
        "ena_largest_study": by_study.index[0] if len(by_study) else "",
        "ena_largest_study_read_only_deep": int(by_study.iloc[0])
        if len(by_study)
        else 0,
    }


def gsa_counts(path: str) -> tuple[int, int]:
    """Total NGDC records and ``Genome`` records on one stored GSA search page."""
    with open(path, encoding="utf-8") as fh:
        text = re.sub(r"<[^>]*>", " ", fh.read())
    total = re.search(r"Total Items:&nbsp;(\d+)", text)
    genome = re.search(r"\bGenome\s*\((\d+)\)", text)
    return (int(total.group(1)) if total else 0, int(genome.group(1)) if genome else 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieve", action="store_true")
    args = parser.parse_args()

    species = pd.read_csv(UNIQUE_CSV)
    if args.retrieve:
        files = retrieve(species)
        with open(FILES_JSON, "w") as fh:
            json.dump([f.model_dump() for f in files], fh, indent=2)
    else:
        with open(FILES_JSON) as fh:
            files = [SourceFile(**f) for f in json.load(fh)]
        for f in files:
            if sha256_file(f.path) != f.sha256:
                raise ValueError(f"sha256 changed: {f.path}")
    paths = {(f.source, f.name): f.path for f in files}

    sizes = genome_sizes(set(species["species_tax_id"]))
    extract = glob.glob(
        osp.join(WORK_DIR, "assembly_summary", "*", "host_assemblies.parquet")
    )
    if len(extract) != 1:
        raise ValueError(f"expected one host_assemblies.parquet, found {extract}")
    assemblies = pd.read_parquet(extract[0], columns=["biosample", "species_taxid"])
    assemblies["species_taxid"] = assemblies["species_taxid"].astype(int)

    gwh_dirs: list[str] = []
    for kingdom in GWH_KINGDOMS:
        with open(paths[("gwh", kingdom)], encoding="utf-8") as fh:
            gwh_dirs += re.findall(r'href="([^"?/][^"]*)/"', fh.read())
    myco = pd.read_csv(
        paths[("mycocosm", "fungi")],
        dtype=str,
        keep_default_na=False,
        encoding="latin-1",
    )
    myco = myco[myco["is public"] == "Y"]
    atb = pd.read_csv(paths[("atb", "species_calls")], sep="\t", dtype=str)

    rows = []
    for row in species.itertuples():
        tax_id = int(row.species_tax_id)
        assembled = set(
            assemblies.loc[assemblies["species_taxid"] == tax_id, "biosample"]
        )
        ena = ena_counts(paths[("ena_reads", row.key)], sizes[tax_id], assembled)
        gsa_total, gsa_genome = gsa_counts(paths[("gsa", row.key)])
        genus, epithet = row.species.split(" ")
        prefix = f"{genus}_{epithet}_"
        gwh = sum(d.startswith(prefix) for d in gwh_dirs)
        portals = int(myco["name"].str.startswith(f"{row.species} ").sum())
        pattern = rf"^{genus}(_[A-Z]+)? {epithet}(_[A-Z]+)?$"
        calls = atb[atb["Species"].str.match(pattern, na=False)]
        hq = calls[calls["HQ"] == "T"]
        potential = int(row.genomes) + int(ena["ena_samples_read_only_deep"])
        rows.append(
            SpeciesRepositories(
                key=row.key,
                display=row.display,
                role=row.role,
                species=row.species,
                species_tax_id=tax_id,
                ncbi_group=row.ncbi_group,
                genome_size_median=sizes[tax_id],
                ncbi_genomes=int(row.genomes),
                ncbi_genomes_gff=int(row.genomes_gff),
                potential_genomes=potential,
                potential_without_gff=potential - int(row.genomes_gff),
                gsa_records=gsa_total,
                gsa_genome_records=gsa_genome,
                gwh_assemblies=gwh,
                mycocosm_portals=portals,
                atb_samples=len(calls),
                atb_samples_hq=len(hq),
                atb_samples_hq_not_in_ncbi=int((~hq["Sample"].isin(assembled)).sum()),
                **ena,
            )
        )

    census = RepositoryCensus(min_depth=MIN_DEPTH, files=files, species=rows)
    with open(OUT_JSON, "w") as fh:
        fh.write(census.model_dump_json(indent=2) + "\n")
    table = pd.DataFrame([r.model_dump() for r in rows])
    table.to_csv(OUT_CSV, index=False)
    show = [
        "display",
        "ncbi_genomes",
        "ena_samples",
        "ena_samples_read_only_deep",
        "potential_genomes",
        "gsa_genome_records",
        "gwh_assemblies",
        "mycocosm_portals",
        "atb_samples_hq",
    ]
    print(table[show].to_string(index=False))
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
