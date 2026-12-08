# experiments/database/scripts/laser_publication_manifest
# [[experiments.database.scripts.laser_publication_manifest]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/laser_publication_manifest

"""
Manifest of every publication curated in the LASER strain-design database.

LASER (Winkler, Halweg-Edwards and Gill; doi:10.1016/j.meteno.2015.06.003 and
doi:10.1016/j.meteno.2016.07.002) is released as one Bitbucket repository,
https://bitbucket.org/jdwinkler/laser_release, whose `database_store/` holds one
flat key-value text file per curated paper. This script reads the pinned release
archive, parses every record file, and looks each DOI up in Europe PMC for the
author list, the journal citation, the PMID, the PMC id and the open-access flag.

Outputs, all under experiments/database/results/laser/:

    laser_publications.csv    one row per record file
    laser_europepmc.json      the Europe PMC record kept for each DOI

The archive is fetched once to $DATA_ROOT/laser_release/master.zip and its
sha256 is checked against RELEASE_SHA256 on every run. A DOI already present in
laser_europepmc.json is not requested again; delete the file to refetch all.

Usage:
    python experiments/database/scripts/laser_publication_manifest.py
"""

import hashlib
import json
import os
import os.path as osp
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()
DATA_ROOT = os.environ["DATA_ROOT"]
EXPERIMENT_ROOT = os.environ["EXPERIMENT_ROOT"]

RELEASE_URL = "https://bitbucket.org/jdwinkler/laser_release/get/master.zip"
RELEASE_SHA256 = "db709c13c3f34328da73133e16accc82873e03c688add3b02878717c2e5a3918"
RELEASE_ZIP = osp.join(DATA_ROOT, "laser_release", "master.zip")
RESULTS_DIR = osp.join(EXPERIMENT_ROOT, "database", "results", "laser")
CSV_PATH = osp.join(RESULTS_DIR, "laser_publications.csv")
EPMC_PATH = osp.join(RESULTS_DIR, "laser_europepmc.json")
EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_ATTEMPTS = 5

# LASER method tags under which a paper reports the selected winners of a pooled
# population, not a measurement per constructed strain.
POOLED_METHODS = frozenset(
    {
        "random mutagenesis",
        "evolution",
        "selection",
        "facs screening",
        "protein engineering",
        "antimetabolite",
        "metagenomics",
    }
)

DOI_PATTERN = re.compile(r"10\.\d{4,9}/[^\s\"]+")
SPECIES_KEY = re.compile(r"Mutant\d+\.Species")
PRODUCT_KEY = re.compile(r"Mutant\d+\.TargetMolecule")
METHOD_KEY = re.compile(r"Mutant\d+\.Method")
GENE_KEY = re.compile(r"Mutant\d+\.Mutation\d+\.GeneName")


class EuropePmcRecord(BaseModel):
    """The fields kept from the Europe PMC core record of one DOI."""

    doi: str
    found: bool
    pmid: str = ""
    pmcid: str = ""
    open_access: bool = False
    authors: str = ""
    title: str = ""
    journal: str = ""
    year: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""


class LaserPublication(BaseModel):
    """One LASER record file, which is one curated paper."""

    laser_file: str
    organism: str
    doi: str
    laser_doi_field: str
    laser_year: str
    laser_journal: str
    laser_title: str
    research_group: str
    products: str
    strains_built: int
    designs_ecoli: int
    designs_scerevisiae: int
    mutations: int
    project_doe: str
    methods: str
    pooled_method: bool


def release_bytes() -> zipfile.ZipFile:
    if not osp.exists(RELEASE_ZIP):
        os.makedirs(osp.dirname(RELEASE_ZIP), exist_ok=True)
        urllib.request.urlretrieve(RELEASE_URL, RELEASE_ZIP)
    with open(RELEASE_ZIP, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    if digest != RELEASE_SHA256:
        raise ValueError(f"{RELEASE_ZIP} sha256 {digest} != pinned {RELEASE_SHA256}")
    return zipfile.ZipFile(RELEASE_ZIP)


def parse_record(name: str, text: str) -> LaserPublication:
    # The 2014 directory writes `key="value"`, the 2015 directory `key = "value"`.
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key.strip()] = value.strip().strip('"')
    species = [v.strip().lower() for k, v in fields.items() if SPECIES_KEY.fullmatch(k)]
    products: list[str] = []
    methods: set[str] = set()
    for key in sorted(fields):
        if PRODUCT_KEY.fullmatch(key):
            for product in re.split(r"[;,]", fields[key]):
                product = product.strip().lower()
                if product and product not in products:
                    products.append(product)
        if METHOD_KEY.fullmatch(key):
            methods |= {m.strip().lower() for m in fields[key].split(",") if m.strip()}
    doi = DOI_PATTERN.search(fields["DOI"])
    total = fields["total"]
    return LaserPublication(
        laser_file=name.split("database_store/")[1],
        organism="+".join(sorted(set(species))),
        doi=doi.group(0).rstrip(".;,").lower() if doi else "",
        laser_doi_field=fields["DOI"],
        laser_year=fields["Year"].strip(),
        laser_journal=re.sub(r"\s+", " ", fields["Journal"].strip()),
        laser_title=re.sub(r"\s+", " ", fields["Title"].strip()),
        research_group=fields["ResearchGroup"].strip(),
        products="; ".join(products),
        strains_built=int(float(total)) if total else 0,
        designs_ecoli=species.count("escherichia coli"),
        designs_scerevisiae=species.count("saccharomyces cerevisiae"),
        mutations=sum(1 for k in fields if GENE_KEY.fullmatch(k)),
        project_doe=fields["project_doe"],
        methods="; ".join(sorted(methods)),
        pooled_method=bool(methods & POOLED_METHODS),
    )


def europepmc_lookup(doi: str) -> EuropePmcRecord:
    query = urllib.parse.urlencode(
        {"query": f'DOI:"{doi}"', "resultType": "core", "format": "json"}
    )
    request = urllib.request.Request(
        f"{EPMC_SEARCH}?{query}", headers={"User-Agent": "python-urllib"}
    )
    # Europe PMC times out or answers 500 on a fraction of requests; a request is repeated up to
    # EPMC_ATTEMPTS times and the last error is raised.
    for attempt in range(EPMC_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                results = json.load(response)["resultList"]["result"]
            break
        except (TimeoutError, urllib.error.URLError):
            if attempt == EPMC_ATTEMPTS - 1:
                raise
            time.sleep(5 * (attempt + 1))
    matches = [r for r in results if r.get("doi", "").lower() == doi]
    if not matches:
        return EuropePmcRecord(doi=doi, found=False)
    record = matches[0]
    info = record.get("journalInfo", {})
    return EuropePmcRecord(
        doi=doi,
        found=True,
        pmid=record.get("pmid", ""),
        pmcid=record.get("pmcid", ""),
        open_access=record.get("isOpenAccess") == "Y",
        authors=record.get("authorString", ""),
        title=re.sub(r"<[^>]+>", "", record.get("title", "")),
        journal=info.get("journal", {}).get("isoabbreviation", ""),
        year=str(record.get("pubYear", "")),
        volume=info.get("volume", ""),
        issue=info.get("issue", ""),
        pages=record.get("pageInfo", ""),
    )


def write_epmc(epmc: dict[str, EuropePmcRecord]) -> None:
    with open(EPMC_PATH, "w") as fh:
        json.dump(
            {k: epmc[k].model_dump() for k in sorted(epmc)},
            fh,
            indent=1,
            ensure_ascii=False,
        )
        fh.write("\n")


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    archive = release_bytes()
    names = sorted(
        n for n in archive.namelist() if "/database_store/" in n and n.endswith(".txt")
    )
    publications = [parse_record(n, archive.read(n).decode("latin-1")) for n in names]

    epmc: dict[str, EuropePmcRecord] = {}
    if osp.exists(EPMC_PATH):
        with open(EPMC_PATH) as fh:
            epmc = {k: EuropePmcRecord(**v) for k, v in json.load(fh).items()}
    for doi in sorted({p.doi for p in publications if p.doi}):
        if doi not in epmc:
            epmc[doi] = europepmc_lookup(doi)
            write_epmc(epmc)
    write_epmc(epmc)

    rows = []
    for p in publications:
        row = p.model_dump()
        record = epmc[p.doi] if p.doi else EuropePmcRecord(doi="", found=False)
        row.update(
            {f"epmc_{k}": v for k, v in record.model_dump().items() if k != "doi"}
        )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"{len(df)} record files -> {CSV_PATH}")
    print(f"DOI: {(df.doi != '').sum()}  Europe PMC: {df.epmc_found.sum()}")
    print(
        f"PMC id: {(df.epmc_pmcid != '').sum()}  open access: {df.epmc_open_access.sum()}"
    )


if __name__ == "__main__":
    main()
