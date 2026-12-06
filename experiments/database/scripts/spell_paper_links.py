# experiments/database/scripts/spell_paper_links.py
# [[experiments.database.scripts.spell_paper_links]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/spell_paper_links
"""Every paper behind the SPELL yeast expression compendium, as clickable links.

SPELL (Serial Pattern of Expression Levels Locator, Hibbs et al. 2007) is the
multi-study *S. cerevisiae* microarray compendium SGD serves at
https://spell.yeastgenome.org/. SGD publishes the files that populate it under
``expression/microarray/``: one directory per paper, named
``<Author>_<Year>_PMID_<pmid>``, each holding a ``.README`` that gives the citation,
the PMID, the GEO id and one tab-separated row per SPELL dataset (PCL file, short
description, number of conditions, tags, number of channels).

Index source (the README bundle, not the multi-GB PCL archive)
  source_url        https://downloads.yeastgenome.org/expression/microarray/all_spell_readmes.tar.gz
  mirrors           https://s3-us-west-2.amazonaws.com/sgd-archive.yeastgenome.org/expression/microarray/all_spell_readmes.tar.gz
                    http://sgd-archive.yeastgenome.org/expression/microarray/all_spell_readmes.tar.gz
                    (all three served ETag 2cf85fc978280df31004a6ad4bc67694 on 2026-12-06)
  retrieval_command python experiments/database/scripts/spell_paper_links.py --fetch
                    (equivalently: curl -sS -A torchcell-client -o all_spell_readmes.tar.gz <source_url>)
  sha256            758236c6dccd57ff5f1319dbdb486b35d93e127a5f52e09c3507d84986ebc75b
  bytes             364823
  last_modified     Thu, 25 Apr 2024 19:52:59 GMT (S3 header)
  retrieved_at      2026-12-06

The bundle is committed beside the outputs (``results/all_spell_readmes.tar.gz``)
and every run verifies its sha256 before parsing; a mismatch stops the run.

Per paper the script resolves PMID to DOI, title, journal, first author and year with
one NCBI E-utilities ``esummary`` POST per 200 PMIDs (no API key, at most 2 requests
per second, a wait and retry on HTTP 429), then marks whether torchcell already has
the paper by DOI or PMID in three places: a file under ``torchcell/datasets/``, a row
of the ranked yeast candidate table (``build_candidate_datasets_table.CANDIDATES`` with
``candidate_paper_dois.json``) or an ``onboarding_yeast_batch_*.json`` file, and an
issue carrying the ``onboarding`` label (``gh issue list``).

Writes
  - experiments/database/results/spell_papers.csv             (one row per paper)
  - experiments/database/results/spell_paper_links.md         (one bare URL per line)
  - experiments/database/results/spell_index_provenance.json  (index + run provenance)

Run from the repo root:
  python experiments/database/scripts/spell_paper_links.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import subprocess
import tarfile
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import requests
from build_candidate_datasets_table import CANDIDATES, REPO, RESULTS
from build_candidate_papers_needed_table import DOI_RE, DOIS
from pydantic import BaseModel

HERE = Path(__file__).parent

INDEX_URL = (
    "https://downloads.yeastgenome.org/expression/microarray/all_spell_readmes.tar.gz"
)
INDEX_MIRRORS = [
    "https://s3-us-west-2.amazonaws.com/sgd-archive.yeastgenome.org/expression/microarray/all_spell_readmes.tar.gz",
    "http://sgd-archive.yeastgenome.org/expression/microarray/all_spell_readmes.tar.gz",
]
INDEX_SHA256 = "758236c6dccd57ff5f1319dbdb486b35d93e127a5f52e09c3507d84986ebc75b"
INDEX_ETAG = "2cf85fc978280df31004a6ad4bc67694"
INDEX_LAST_MODIFIED = "Thu, 25 Apr 2024 19:52:59 GMT"
INDEX_RETRIEVED_AT = "2026-12-06"
INDEX_PATH = RESULTS / "all_spell_readmes.tar.gz"

SPELL_HOME = "https://spell.yeastgenome.org/"
ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
USER_AGENT = "torchcell-client"
BATCH = 200
MIN_INTERVAL_S = 0.5  # 2 requests per second, under NCBI's 3 without a key
WAIT_429_S = 10.0

CSV_OUT = RESULTS / "spell_papers.csv"
LINKS_OUT = RESULTS / "spell_paper_links.md"
PROVENANCE_OUT = RESULTS / "spell_index_provenance.json"

DIR_RE = re.compile(r"^(?P<author>.+)_(?P<year>\d{4})_PMID_(?P<pmid>\d+)$")
PMID_CONTEXT_RE = re.compile(r"(?i)(?:pmid|pubmed)\D{0,40}?(\d{6,9})(?!\d)")
GSE_RE = re.compile(r"GSE\d+")
TAG_RE = re.compile(r"<[^>]+>")


class SpellDataset(BaseModel):
    """One SPELL dataset: a row of a paper's README table."""

    pcl_file: str
    description: str
    n_conditions: int
    tags: list[str]
    n_channels: int


class SpellPaper(BaseModel):
    """One README of the bundle, as SGD wrote it."""

    spell_dir: str
    pmid: str
    citation: str
    geo_id: str
    datasets: list[SpellDataset]


class PubMedRecord(BaseModel):
    """The esummary fields this table uses."""

    pmid: str
    doi: str
    first_author: str
    year: str
    title: str
    journal: str


class PaperRow(BaseModel):
    """One unique paper behind SPELL, with where torchcell already has it."""

    pmid: str
    doi: str
    link: str
    first_author: str
    year: str
    journal: str
    title: str
    spell_dir: str
    n_datasets: int
    n_conditions: int
    geo_accessions: list[str]
    tags: list[str]
    pcl_files: list[str]
    in_loader: bool
    loader_files: list[str]
    in_candidate_table: bool
    candidate_rows: list[str]
    has_onboarding_issue: bool
    onboarding_issues: list[int]

    @property
    def present(self) -> bool:
        """True when any of the three checks finds the paper."""
        return self.in_loader or self.in_candidate_table or self.has_onboarding_issue


def norm_doi(doi: str) -> str:
    return doi.lower().rstrip(".,;)]'`")


def cited_ids(text: str) -> tuple[set[str], set[str]]:
    """DOIs anywhere in the text, and PMIDs written next to "PMID" or "PubMed"."""
    dois = {norm_doi(d) for d in DOI_RE.findall(text)}
    pmids = set(PMID_CONTEXT_RE.findall(text))
    return dois, pmids


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_index() -> None:
    """Download the README bundle to INDEX_PATH and print its sha256."""
    r = requests.get(INDEX_URL, headers={"User-Agent": USER_AGENT}, timeout=120)
    r.raise_for_status()
    INDEX_PATH.write_bytes(r.content)
    print(f"Wrote {INDEX_PATH.relative_to(REPO)} ({len(r.content)} bytes)")
    print(f"sha256 {sha256_of(INDEX_PATH)} (pinned {INDEX_SHA256})")
    print(
        f"ETag {r.headers.get('ETag')} Last-Modified {r.headers.get('Last-Modified')}"
    )


def parse_readme(spell_dir: str, text: str) -> SpellPaper:
    citation_m = re.search(r"^Citation:\s*(.*?)\n\s*\n", text, re.M | re.S)
    pmid_m = re.search(r"^PMID:\s*(\S+)", text, re.M)
    geo_m = re.search(r"^GEO ID:\s*(.*)$", text, re.M)
    dir_m = DIR_RE.match(spell_dir)
    assert citation_m and pmid_m and geo_m and dir_m, spell_dir
    assert pmid_m.group(1) == dir_m.group("pmid"), spell_dir
    head, table = text.split("PCL filename\t", 1)
    assert table.count("PCL filename\t") == 0, spell_dir
    datasets: list[SpellDataset] = []
    for line in table.splitlines()[1:]:
        if not line.strip() or line.startswith("File last modified"):
            continue
        pcl, desc, n_cond, tags, n_chan = line.split("\t")
        datasets.append(
            SpellDataset(
                pcl_file=pcl.strip(),
                description=desc.strip(),
                n_conditions=int(n_cond),
                tags=[t.strip() for t in tags.split("|") if t.strip()],
                n_channels=int(n_chan),
            )
        )
    assert datasets, spell_dir
    return SpellPaper(
        spell_dir=spell_dir,
        pmid=pmid_m.group(1),
        citation=" ".join(citation_m.group(1).split()),
        geo_id=geo_m.group(1).strip(),
        datasets=datasets,
    )


def read_index() -> list[SpellPaper]:
    got = sha256_of(INDEX_PATH)
    assert got == INDEX_SHA256, f"{INDEX_PATH}: sha256 {got} != pinned {INDEX_SHA256}"
    papers: list[SpellPaper] = []
    with tarfile.open(INDEX_PATH) as tf:
        for m in sorted(tf.getmembers(), key=lambda m: m.name):
            if not m.isfile():
                continue
            assert m.name.endswith(".README"), m.name
            spell_dir = m.name.split("/")[-2]
            f = tf.extractfile(m)
            assert f is not None, m.name
            papers.append(parse_readme(spell_dir, f.read().decode("utf-8")))
    return papers


def esummary(pmids: list[str]) -> dict[str, PubMedRecord]:
    """PMID -> esummary record, batched POSTs with a wait on HTTP 429."""
    out: dict[str, PubMedRecord] = {}
    last = 0.0
    for start in range(0, len(pmids), BATCH):
        chunk = pmids[start : start + BATCH]
        while True:
            time.sleep(max(0.0, MIN_INTERVAL_S - (time.monotonic() - last)))
            last = time.monotonic()
            r = requests.post(
                ESUMMARY,
                data={
                    "db": "pubmed",
                    "id": ",".join(chunk),
                    "retmode": "json",
                    "tool": "torchcell",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=120,
            )
            if r.status_code == 429:
                print(f"esummary HTTP 429, waiting {WAIT_429_S} s")
                time.sleep(WAIT_429_S)
                continue
            r.raise_for_status()
            break
        result: dict[str, Any] = r.json()["result"]
        for pmid in chunk:
            rec = result[pmid]
            assert "error" not in rec, (pmid, rec)
            dois = [a["value"] for a in rec["articleids"] if a["idtype"] == "doi"]
            authors = rec["authors"]
            out[pmid] = PubMedRecord(
                pmid=pmid,
                doi=norm_doi(dois[0]) if dois else "",
                first_author=authors[0]["name"] if authors else "",
                year=rec["pubdate"][:4],
                title=html.unescape(TAG_RE.sub("", rec["title"])).strip(),
                journal=rec["source"],
            )
        print(f"esummary {start + len(chunk)}/{len(pmids)}")
    return out


def loader_hits() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """DOI -> files and PMID -> files over every text file under torchcell/datasets/."""
    by_doi: dict[str, set[str]] = {}
    by_pmid: dict[str, set[str]] = {}
    root = REPO / "torchcell" / "datasets"
    for path in sorted(root.rglob("*")):
        if path.suffix not in {".py", ".json", ".yaml", ".yml", ".md", ".txt"}:
            continue
        rel = str(path.relative_to(REPO))
        dois, pmids = cited_ids(path.read_text())
        for d in dois:
            by_doi.setdefault(d, set()).add(rel)
        for p in pmids:
            by_pmid.setdefault(p, set()).add(rel)
    return by_doi, by_pmid


def candidate_hits() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """DOI -> row names and PMID -> row names over the candidate table and batches."""
    fixed: dict[str, dict[str, str]] = json.loads(Path(DOIS).read_text())
    by_doi: dict[str, set[str]] = {}
    by_pmid: dict[str, set[str]] = {}

    def add(name: str, text: str) -> None:
        dois, pmids = cited_ids(text)
        for d in dois:
            by_doi.setdefault(d, set()).add(name)
        for p in pmids:
            by_pmid.setdefault(p, set()).add(name)

    for c in CANDIDATES:
        extra = fixed.get(c.url, {})
        add(
            f"candidate: {c.name}",
            " ".join([c.url, c.citation, c.accession, json.dumps(extra)]),
        )
    for batch in sorted(HERE.glob("onboarding_yeast_batch_*.json")):
        for row in json.loads(batch.read_text()):
            add(f"{batch.stem}: {row['row_name']}", json.dumps(row))
    return by_doi, by_pmid


def issue_hits() -> tuple[dict[str, set[int]], dict[str, set[int]], int]:
    """DOI -> issue numbers and PMID -> issue numbers over onboarding issues."""
    limit = 500
    out = subprocess.run(
        [
            "gh",
            "issue",
            "list",
            "--label",
            "onboarding",
            "--state",
            "all",
            "--limit",
            str(limit),
            "--json",
            "number,title,body",
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    issues: list[dict[str, Any]] = json.loads(out)
    assert len(issues) < limit, "gh issue list hit its limit; raise it"
    by_doi: dict[str, set[int]] = {}
    by_pmid: dict[str, set[int]] = {}
    for i in issues:
        dois, pmids = cited_ids(f"{i['title']}\n{i['body']}")
        for d in dois:
            by_doi.setdefault(d, set()).add(int(i["number"]))
        for p in pmids:
            by_pmid.setdefault(p, set()).add(int(i["number"]))
    return by_doi, by_pmid, len(issues)


def spell_claim() -> str:
    """The dataset / array / study counts the SPELL front page states today."""
    r = requests.get(SPELL_HOME, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    text = " ".join(html.unescape(TAG_RE.sub(" ", r.text)).split())
    m = re.search(r"This instance of SPELL currently contains[^.]*\.", text)
    assert m, "SPELL front page no longer states its counts"
    return m.group(0)


def build_rows(
    papers: list[SpellPaper], pubmed: dict[str, PubMedRecord]
) -> tuple[list[PaperRow], int]:
    l_doi, l_pmid = loader_hits()
    c_doi, c_pmid = candidate_hits()
    i_doi, i_pmid, n_issues = issue_hits()
    rows: list[PaperRow] = []
    for p in papers:
        rec = pubmed[p.pmid]
        doi = rec.doi
        loaders = l_pmid.get(p.pmid, set()) | (l_doi.get(doi, set()) if doi else set())
        cands = c_pmid.get(p.pmid, set()) | (c_doi.get(doi, set()) if doi else set())
        issues = i_pmid.get(p.pmid, set()) | (i_doi.get(doi, set()) if doi else set())
        geo = sorted(
            set(GSE_RE.findall(p.geo_id))
            | {g for d in p.datasets for g in GSE_RE.findall(d.pcl_file)},
            key=lambda g: int(g[3:]),
        )
        tags = sorted({t for d in p.datasets for t in d.tags})
        rows.append(
            PaperRow(
                pmid=p.pmid,
                doi=doi,
                link=(
                    f"https://doi.org/{doi}"
                    if doi
                    else f"https://pubmed.ncbi.nlm.nih.gov/{p.pmid}/"
                ),
                first_author=rec.first_author,
                year=rec.year,
                journal=rec.journal,
                title=rec.title,
                spell_dir=p.spell_dir,
                n_datasets=len(p.datasets),
                n_conditions=sum(d.n_conditions for d in p.datasets),
                geo_accessions=geo,
                tags=tags,
                pcl_files=[d.pcl_file for d in p.datasets],
                in_loader=bool(loaders),
                loader_files=sorted(loaders),
                in_candidate_table=bool(cands),
                candidate_rows=sorted(cands),
                has_onboarding_issue=bool(issues),
                onboarding_issues=sorted(issues),
            )
        )
    rows.sort(key=lambda r: (-r.n_conditions, r.year, r.first_author))
    return rows, n_issues


def write_csv(rows: list[PaperRow]) -> None:
    fields = list(PaperRow.model_fields)
    with CSV_OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            d = r.model_dump()
            w.writerow(
                {
                    k: ";".join(map(str, v)) if isinstance(v, list) else v
                    for k, v in d.items()
                }
            )


def entry(r: PaperRow) -> list[str]:
    # esummary writes "<Surname> <Initials>"; surnames can hold spaces (van Wageningen).
    author = (
        r.first_author.rsplit(" ", 1)[0]
        if r.first_author
        else DIR_RE.match(r.spell_dir).group("author")  # type: ignore[union-attr]
    )
    n_ds = f"{r.n_datasets} dataset{'s' if r.n_datasets != 1 else ''}"
    text = f"{author} {r.year}, {r.journal}: {r.title} ({n_ds}, {r.n_conditions} conditions)"
    if r.present:
        where = []
        if r.in_loader:
            where.append("loader")
        if r.in_candidate_table:
            where.append("candidate table")
        if r.has_onboarding_issue:
            where.append("issue " + " ".join(f"#{n}" for n in r.onboarding_issues))
        text += f" [present: {', '.join(where)}]"
    return [text, r.link, ""]


def write_links(rows: list[PaperRow], claim: str) -> None:
    new = [r for r in rows if not r.present]
    old = [r for r in rows if r.present]
    lines = [
        "# SPELL paper links",
        "",
        "Generated by experiments/database/scripts/spell_paper_links.py from the SGD",
        f"SPELL README bundle (sha256 {INDEX_SHA256[:12]}, retrieved {INDEX_RETRIEVED_AT}).",
        f"{len(rows)} unique papers, {sum(r.n_datasets for r in rows)} SPELL datasets.",
        f"SPELL front page on {date.today().isoformat()}: {claim}",
        "Each paper is a text line, then its link alone on the next line.",
        "Within a group, papers are ordered by total SPELL conditions, largest first.",
        "",
        f"## Not in torchcell yet ({len(new)} papers)",
        "",
    ]
    for r in new:
        lines += entry(r)
    lines += [f"## Already present ({len(old)} papers)", ""]
    for r in old:
        lines += entry(r)
    LINKS_OUT.write_text("\n".join(lines).rstrip("\n") + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download the README bundle to results/ and print its sha256, then stop",
    )
    if parser.parse_args().fetch:
        fetch_index()
        return

    papers = read_index()
    pmids = [p.pmid for p in papers]
    assert len(set(pmids)) == len(pmids), "a PMID heads two SPELL directories"
    claim = spell_claim()
    pubmed = esummary(pmids)
    rows, n_issues = build_rows(papers, pubmed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(rows)
    write_links(rows, claim)

    n_datasets = sum(len(p.datasets) for p in papers)
    n_conditions = sum(d.n_conditions for p in papers for d in p.datasets)
    counts = {
        "spell_readmes": len(papers),
        "spell_datasets": n_datasets,
        "spell_conditions": n_conditions,
        "unique_papers": len(rows),
        "papers_with_doi": sum(1 for r in rows if r.doi),
        "papers_without_doi": sum(1 for r in rows if not r.doi),
        "in_loader": sum(r.in_loader for r in rows),
        "in_candidate_table_or_batch": sum(r.in_candidate_table for r in rows),
        "with_onboarding_issue": sum(r.has_onboarding_issue for r in rows),
        "onboarding_issues_scanned": n_issues,
        "present_by_any_check": sum(r.present for r in rows),
        "not_in_torchcell": sum(not r.present for r in rows),
        "spell_tags": len({t for r in rows for t in r.tags}),
    }
    provenance = {
        "index": {
            "description": (
                "SGD's bundle of the per-paper SPELL README files, one per "
                "expression/microarray/<Author>_<Year>_PMID_<pmid>/ directory"
            ),
            "source_url": INDEX_URL,
            "mirrors": INDEX_MIRRORS,
            "retrieval_method": "direct_url",
            "retrieval_command": (
                "python experiments/database/scripts/spell_paper_links.py --fetch  "
                f"# or: curl -sS -A {USER_AGENT} -o all_spell_readmes.tar.gz {INDEX_URL}"
            ),
            "sha256": INDEX_SHA256,
            "bytes": INDEX_PATH.stat().st_size,
            "etag": INDEX_ETAG,
            "last_modified": INDEX_LAST_MODIFIED,
            "retrieved_at": INDEX_RETRIEVED_AT,
            "stored_at": str(INDEX_PATH.relative_to(REPO)),
        },
        "pubmed": {
            "endpoint": ESUMMARY,
            "method": f"POST db=pubmed retmode=json, {BATCH} PMIDs per request, no API key",
            "retrieved_at": date.today().isoformat(),
        },
        "spell_front_page": {
            "url": SPELL_HOME,
            "statement": claim,
            "retrieved_at": date.today().isoformat(),
        },
        "presence_checks": {
            "loader": "DOI or PMID (next to 'PMID'/'PubMed') in a text file under torchcell/datasets/",
            "candidate_table": (
                "DOI or PMID in a CANDIDATES row of build_candidate_datasets_table.py "
                "(url, citation, accession, candidate_paper_dois.json entry) or in an "
                "onboarding_yeast_batch_*.json row"
            ),
            "onboarding_issue": "DOI or PMID in the title or body of an issue labeled onboarding (gh issue list --state all)",
        },
        "counts": counts,
    }
    PROVENANCE_OUT.write_text(json.dumps(provenance, indent=1) + "\n")

    tags = Counter(t for p in papers for d in p.datasets for t in d.tags)
    for k, v in counts.items():
        print(f"{k}: {v}")
    print(f"SPELL front page: {claim}")
    print("top tags:", ", ".join(f"{t} {n}" for t, n in tags.most_common(8)))
    for path in (CSV_OUT, LINKS_OUT, PROVENANCE_OUT):
        print(f"Wrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
