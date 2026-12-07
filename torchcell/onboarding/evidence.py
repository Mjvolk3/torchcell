# torchcell/onboarding/evidence.py
# [[torchcell.onboarding.evidence]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/evidence.py
# Test file: tests/torchcell/onboarding/test_evidence.py
"""The evidence sweep: what code can find about a release before the gate session.

A gate session used to be able to end a dataset with the tag ``no-per-record-data``
on its own reading. The re-check of 2026-12-07 found 3 of 20 such verdicts wrong
(Si 2017 had a 6,272-row table in the mirror, Handfield 2013's data sat behind a dead
lab URL that the Internet Archive kept, Liu 2021's screen was in YeastPhenome), so
code now runs a deterministic sweep first and the gate prompt carries it:

1. **Supplement census.** Every file the library manifest lists under ``si/`` and
   ``data/``, and every file the raw-mirror manifest lists: type, bytes, each sheet
   of a table (rows, columns, numeric columns, header row) and the member list of an
   archive. Files are untrusted: spreadsheets are opened read-only through pandas,
   archives are listed and never unpacked, and a file over :data:`MAX_PARSE_BYTES` is
   recorded as skipped for size. A per-file failure is recorded on that file's entry
   with the error type, since one unreadable supplement must not hide the rest.
2. **Accession scan.** ``paper.md`` and every ``si/*.md`` are searched for deposit
   accessions (GEO, ArrayExpress, ENA/SRA/BioProject, CNGB, PRIDE, MetaboLights,
   Zenodo, figshare, Dryad, OSF, GitHub) and every other URL, with file and line.
3. **Liveness.** Each deposit URL and each URL outside a reference list or a
   reference host gets a HEAD (then a one-kilobyte ranged GET when HEAD is refused);
   a URL that is dead or refused is looked up in the Internet Archive.
4. **Deposit sizing.** A GEO series' supplementary listing (the HTTPS view of the
   NCBI FTP tree, since ``acc.cgi`` answers scripted clients with a captcha) and an
   ENA/SRA project's run count and FASTQ bytes from the ENA portal ``filereport``.
5. **Aggregator lookup.** The DOI's PMID, then whether ``Datasets/<pmid>/`` exists in
   ``yeastphenome/yp-data`` at the commit the YeastPhenome loader pins and whether the
   loader's ``SCREENS`` serve it. SPELL is not checked: its README bundle is not on
   ``main``. Both hold S. cerevisiae screens only, so for a bacterial candidate the
   lookup is skipped and the sweep says so (:data:`YEAST_ONLY_AGGREGATORS`) instead
   of reporting an absence it never looked for.
6. **Row check.** The candidate row's first author and year against the mirror's
   citation key, which carries the paper's first author and year.

Every network call goes through one :class:`Fetcher`, which spaces requests, sends
a generic User-Agent and stops at a per-candidate time budget; a URL it did not
reach within the budget is recorded as ``unchecked``, never as dead.

From these the sweep derives its **leads**: the places that can carry per-record
values (a table sheet with at least :data:`LEAD_MIN_ROWS` data rows and a numeric
column, a table code could not read, an archive holding a table, a live or archived
deposit or data URL, an aggregator directory). A gate that returns ``blocked`` with
``no-per-record-data`` must name every lead in its blockers
(:func:`unanswered_leads`).
"""

import csv
import gzip
import hashlib
import json
import math
import re
import tarfile
import time
import unicodedata
import zipfile
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlsplit

import httpx
import pandas as pd
from pydantic import BaseModel, Field

from torchcell.candidates.cli import load_doi_to_pmid
from torchcell.literature.manifest import MANIFEST_FILENAME, Manifest
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageOutcome,
    StatusTag,
    run_dir,
)
from torchcell.onboarding.supplements import key_dir_for_doi

REPO = Path(__file__).parents[2]
EVIDENCE_FILENAME = "evidence.json"
#: A table sheet with at least this many data rows and one numeric or flag column
#: is a lead.
LEAD_MIN_ROWS = 100
#: Cells of a flag column: a per-record call (a hit, a rescue) rather than a number.
FLAG_VALUES = frozenset({"true", "false", "yes", "no", "y", "n", "+", "-"})
#: Tables and tar archives larger than this on disk are not opened.
MAX_PARSE_BYTES = 300 * 2**20
#: Data rows read to judge whether a column is numeric.
NUMERIC_SAMPLE_ROWS = 2000
#: Header cells kept per sheet, and the leading rows searched for the header.
HEADER_CELLS = 12
HEADER_SCAN_ROWS = 10
#: Network time per candidate; a URL not reached within it is ``unchecked``.
BUDGET_S = 150.0
REQUEST_TIMEOUT_S = 15.0
MIN_INTERVAL_S = 0.5
#: Retries of an Internet Archive lookup that answers 503 or 504.
ARCHIVE_RETRIES = 3
ARCHIVE_BACKOFF_S = 2.0
#: A recorded sweep older than this is redone even when the mirror is unchanged.
MAX_AGE_DAYS = 7
USER_AGENT = "Mozilla/5.0 (compatible; evidence-sweep/1.0)"

TABLE_EXTENSIONS = (".xlsx", ".xlsm", ".xls", ".csv", ".tsv", ".txt")
COMPRESSED_TABLE_EXTENSIONS = tuple(f"{e}.gz" for e in (".csv", ".tsv", ".txt"))
ARCHIVE_EXTENSIONS = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2")

YEASTPHENOME_LOADER = REPO / "torchcell/datasets/scerevisiae/yeastphenome.py"
YP_CONTENTS = "https://api.github.com/repos/yeastphenome/yp-data/contents/Datasets"
ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ENA_FILEREPORT = "https://www.ebi.ac.uk/ena/portal/api/filereport"
GEO_FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"
WAYBACK = "https://archive.org/wayback/available"

#: Deposit accessions, by repository. Case-insensitive kinds are listed below.
ACCESSION_PATTERNS: dict[str, str] = {
    "GEO": r"\bG(?:SE|SM|PL|DS)\d{3,7}\b",
    "ArrayExpress": r"\bE-(?:MTAB|GEOD|TABM|MEXP|ERAD|MARS)-\d+\b",
    "ENA/SRA": r"\b(?:PRJ(?:NA|EB|DB)\d+|[SED]R[APRXS]\d{6,9}|SAM(?:N|EA|D)\d+)\b",
    "CNGB": r"\bCN[PX]\d{7}\b",
    "PRIDE": r"\bPXD\d{6}\b",
    "MetaboLights": r"\bMTBLS\d+\b",
    "Zenodo": r"10\.5281/zenodo\.\d+|zenodo\.org/records?/\d+",
    "figshare": r"10\.6084/m9\.figshare\.\d+(?:\.v\d+)?|figshare\.com/[^\s)\]<>\"'`]+",
    "Dryad": r"10\.5061/dryad\.[A-Za-z0-9]+|datadryad\.org/[^\s)\]<>\"'`]+",
    "OSF": r"10\.17605/osf\.io/[A-Za-z0-9]+|osf\.io/[A-Za-z0-9]{5}\b",
    "GitHub": r"github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
    r"|[A-Za-z0-9-]+\.github\.io(?:/[^\s)\]<>\"'`]*)?",
}
CASE_INSENSITIVE_KINDS = frozenset({"Zenodo", "figshare", "Dryad", "OSF", "GitHub"})
URL_PATTERN = re.compile(r"https?://[^\s)\]<>\"'`|]+")
#: A line or section heading that talks about where data are.
DATA_CONTEXT = re.compile(
    r"availab|deposit|download|accession|data ?set|repositor|browse|supplementa",
    re.IGNORECASE,
)
REFERENCE_HEADING = re.compile(
    r"^#+\s*(references|bibliography|literature cited|reference list)\b", re.IGNORECASE
)
#: Hosts whose links are citations, licenses, journal pages or shared public
#: resources and tools, never one paper's data release; their URLs are not checked.
REFERENCE_HOSTS = (
    "doi.org", "creativecommons.org", "orcid.org", "w3.org", "crossref.org",
    "nature.com", "biomedcentral.com", "plos.org", "springer.com",
    "springernature.com", "sciencedirect.com", "elsevier.com", "cell.com",
    "wiley.com", "oup.com", "pnas.org", "science.org", "sciencemag.org",
    "genetics.org", "g3journal.org", "embopress.org", "asm.org", "pubmed.gov",
    "europepmc.org", "scholar.google.com", "ncbi.nlm.nih.gov", "biorxiv.org",
    "geneontology.org", "kegg.jp", "genome.jp", "uniprot.org", "ensembl.org",
    "string-db.org", "thebiogrid.org", "biocyc.org", "benchling.com",
    "addgene.org", "idtdna.com", "imagej.net", "scipy.org", "python.org",
    "r-project.org", "bioconductor.org", "helmholtz-muenchen.de",
)  # fmt: skip

FileKind = Literal["table", "archive", "pdf", "text", "document", "image", "other"]
UrlOutcome = Literal["live", "dead", "refused", "unchecked", "skipped"]
LeadKind = Literal["table", "archive", "deposit", "url", "aggregator"]
UrlContext = Literal["data", "reference", "other"]


class SheetCensus(BaseModel):
    """One sheet of a table (a text table has one, named ``-``)."""

    name: str
    rows: int = Field(description="Non-empty rows, the header row included.")
    columns: int
    numeric_columns: int = Field(
        description="Columns whose non-empty cells below the header are mostly "
        f"numbers, judged on the first {NUMERIC_SAMPLE_ROWS} data rows."
    )
    flag_columns: int = Field(
        default=0,
        description="Columns whose non-empty cells below the header are mostly "
        "true/false, yes/no or +/- calls, judged on the same rows.",
    )
    header: list[str] = Field(
        description="The fullest of the first rows (a title row above the column "
        "names is common), its non-empty cells truncated."
    )

    @property
    def data_rows(self) -> int:
        """Rows below the header."""
        return max(self.rows - 1, 0)


class ArchiveMember(BaseModel):
    """One member of an archive, listed without unpacking it."""

    name: str
    bytes: int


class FileCensus(BaseModel):
    """One supplement or raw file, as code could read it."""

    mirror: Literal["library", "raw"]
    path: str = Field(description="Path relative to the key's mirror folder.")
    kind: FileKind
    bytes: int
    sheets: list[SheetCensus] = Field(default_factory=list)
    members: list[ArchiveMember] = Field(default_factory=list)
    skipped: str | None = Field(default=None, description="Why it was not opened.")
    error: str | None = Field(default=None, description="Error type and message.")


class Mention(BaseModel):
    """Where a string was found: a key-relative text file and a 1-based line."""

    file: str
    line: int


class UrlCheck(BaseModel):
    """Whether a URL answers, and whether the Internet Archive kept it."""

    url: str
    outcome: UrlOutcome
    status: int | None = None
    error: str | None = None
    archived_url: str | None = None
    archived_at: str | None = Field(default=None, description="Wayback timestamp.")

    @property
    def reachable(self) -> bool:
        """Live today, or kept by the archive."""
        return self.outcome == "live" or self.archived_url is not None


class ListedFile(BaseModel):
    """A file in a deposit's listing, with the size the listing prints."""

    name: str
    size: str


class DepositSizing(BaseModel):
    """What a GEO series or an ENA/SRA project holds, from its listing alone."""

    found: bool
    runs: int | None = None
    total_bytes: int | None = None
    strategies: dict[str, int] = Field(default_factory=dict)
    files: list[ListedFile] = Field(default_factory=list)
    status: int | None = None
    error: str | None = None
    unchecked: bool = False


class Accession(BaseModel):
    """One deposit accession, its mentions and what its checks found."""

    kind: str
    id: str
    mentions: list[Mention]
    check: UrlCheck | None = None
    sizing: DepositSizing | None = None


class UrlFinding(BaseModel):
    """A URL that is not a deposit accession, with where it was found."""

    url: str
    mentions: list[Mention]
    context: UrlContext
    check: UrlCheck


class AggregatorCheck(BaseModel):
    """The paper's PMID and what YeastPhenome holds for it."""

    pmid: str | None
    pmid_source: str
    yp_pin: str
    skipped: str | None = Field(
        default=None,
        description="Why no aggregator was looked up (the organism has none); None "
        "when YeastPhenome was checked.",
    )
    yp_dir: bool | None = Field(
        default=None, description="Datasets/<pmid>/ exists at the pin; None unchecked."
    )
    yp_entries: list[str] = Field(default_factory=list)
    yp_error: str | None = None
    in_loader_screens: bool = False
    spell: str = "not checked: the SPELL README bundle is not on main"


class RowCheck(BaseModel):
    """The candidate row's first author and year against the mirror's citation key."""

    row_author: str
    row_year: str | None
    key_author: str
    key_year: str | None
    title: str | None
    matches: bool


class Lead(BaseModel):
    """A place that can carry per-record values, which a no-data verdict must rule out."""

    id: str
    kind: LeadKind
    name: str
    detail: str

    def named_in(self, text: str) -> bool:
        """Whether the text names this lead by its id or its name."""
        return bool(re.search(rf"\b{self.id}\b", text)) or self.name in text


class EvidenceSweep(BaseModel):
    """The sweep of one candidate, saved as ``evidence.json`` in its state folder."""

    slug: str
    row_name: str
    doi: str
    citation_key: str
    swept_at: str
    mirror_fingerprint: str
    files: list[FileCensus]
    accessions: list[Accession]
    urls: list[UrlFinding]
    aggregator: AggregatorCheck
    row_check: RowCheck
    leads: list[Lead]
    budget_s: float
    network_s: float
    wall_s: float


# -- Network -------------------------------------------------------------------


class Fetched(BaseModel):
    """One HTTP exchange: the status and the start of the body, or why it failed."""

    status: int | None = None
    text: str = ""
    final_url: str | None = None
    error: str | None = None
    unchecked: bool = False


class Fetcher:
    """Every request of one sweep: spaced, bounded in time, and never raising.

    The client is injected (tests pass one over ``httpx.MockTransport``). A request
    made after the budget is spent is not sent and comes back ``unchecked``; a
    transport failure (DNS, refused connection, timeout) comes back with its error.
    """

    def __init__(
        self,
        client: httpx.Client,
        *,
        budget_s: float = BUDGET_S,
        min_interval_s: float = MIN_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """Hold the client and start the budget's clock."""
        self.client = client
        self.budget_s = budget_s
        self.min_interval_s = min_interval_s
        self.clock = clock
        self.sleep = sleep
        self.started = clock()
        self._last = -min_interval_s

    def remaining(self) -> float:
        """Seconds left in the budget."""
        return self.budget_s - (self.clock() - self.started)

    def elapsed(self) -> float:
        """Seconds since the sweep's first request could have been sent."""
        return self.clock() - self.started

    def fetch(
        self,
        url: str,
        *,
        method: Literal["GET", "HEAD"] = "GET",
        headers: dict[str, str] | None = None,
        max_bytes: int = 4 * 2**20,
    ) -> Fetched:
        """One request, its body read up to ``max_bytes``."""
        wait = self._last + self.min_interval_s - self.clock()
        if self.remaining() - max(wait, 0.0) <= 1.0:
            return Fetched(unchecked=True)
        if wait > 0:
            self.sleep(wait)
        self._last = self.clock()
        timeout = min(REQUEST_TIMEOUT_S, self.remaining())
        try:
            with self.client.stream(
                method,
                url,
                headers={"User-Agent": USER_AGENT, **(headers or {})},
                timeout=timeout,
                follow_redirects=True,
            ) as response:
                body = b""
                if method == "GET":
                    for chunk in response.iter_bytes():
                        body += chunk
                        if len(body) >= max_bytes:
                            break
                return Fetched(
                    status=response.status_code,
                    text=body[:max_bytes].decode("utf-8", errors="replace"),
                    final_url=str(response.url),
                )
        except httpx.HTTPError as error:
            return Fetched(error=f"{type(error).__name__}: {error}"[:300])


def make_client() -> httpx.Client:
    """The sweep's client; the User-Agent is set per request by :class:`Fetcher`."""
    return httpx.Client()


def check_url(url: str, fetcher: Fetcher) -> UrlCheck:
    """HEAD the URL, then a one-kilobyte GET when HEAD is refused; archive when dead.

    A HEAD that fails in transport (DNS, refused connection, timeout) is not
    repeated as a GET: the host did not answer. Live is a final status below 400. Dead is 404, 410 or a transport failure;
    refused is any other 4xx or 5xx (the host answers but not to a script). A dead
    or refused URL is looked up in the Internet Archive.
    """
    head = fetcher.fetch(url, method="HEAD")
    got = head
    if head.status is not None and head.status >= 400:
        got = fetcher.fetch(url, headers={"Range": "bytes=0-1023"}, max_bytes=1024)
        if got.unchecked:
            got = head
    if got.unchecked:
        return UrlCheck(url=url, outcome="unchecked")
    outcome: UrlOutcome
    if got.status is not None and got.status < 400:
        outcome = "live"
    elif got.status in (None, 404, 410):
        outcome = "dead"
    else:
        outcome = "refused"
    found = UrlCheck(url=url, outcome=outcome, status=got.status, error=got.error)
    if outcome == "live":
        return found
    return archived(found, fetcher)


def archived(found: UrlCheck, fetcher: Fetcher) -> UrlCheck:
    """The check with the Internet Archive's closest snapshot, when one exists.

    The archive answers 503 and 504 under load, so those are retried up to
    :data:`ARCHIVE_RETRIES` times; any other failure leaves the URL unarchived.
    """
    url = f"{WAYBACK}?url={quote(found.url, safe='')}"
    for attempt in range(ARCHIVE_RETRIES):
        got = fetcher.fetch(url)
        if got.status not in (503, 504):
            break
        fetcher.sleep(ARCHIVE_BACKOFF_S * (attempt + 1))
    if got.status != 200:
        return found
    closest = json.loads(got.text).get("archived_snapshots", {}).get("closest")
    if not closest or not closest.get("available"):
        return found
    return found.model_copy(
        update={"archived_url": closest["url"], "archived_at": closest["timestamp"]}
    )


# -- Census --------------------------------------------------------------------


def file_kind(path: str) -> FileKind:
    """A file's kind from its name."""
    name = path.lower()
    if name.endswith(TABLE_EXTENSIONS + COMPRESSED_TABLE_EXTENSIONS):
        return "table"
    if name.endswith(ARCHIVE_EXTENSIONS):
        return "archive"
    if name.endswith(".pdf"):
        return "pdf"
    if name.endswith((".md", ".html", ".htm", ".xml", ".json")):
        return "text"
    if name.endswith((".doc", ".docx", ".ppt", ".pptx", ".rtf", ".odt")):
        return "document"
    if name.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".eps")):
        return "image"
    return "other"


def is_number(cell: str) -> bool:
    """Whether a cell parses as a finite float (``nan`` and ``inf`` do not count)."""
    try:
        value = float(cell.replace(",", ""))
    except ValueError:
        return False
    return math.isfinite(value)


def sheet_census(name: str, rows: list[list[str]], total_rows: int) -> SheetCensus:
    """One sheet's census from its leading non-empty rows and its full row count.

    The header is the first of the leading rows with the most text (non-empty,
    non-numeric) cells, so a title row above the column names and a data row of
    numbers are both passed over.
    """
    lead = rows[:HEADER_SCAN_ROWS]

    def words(row: list[str]) -> int:
        return sum(1 for c in row if c.strip() and not is_number(c.strip()))

    most = max(map(words, lead), default=0)
    header = next((r for r in lead if words(r) == most), [])
    columns = max((len(r) for r in rows), default=0)
    numeric = flags = 0
    for col in range(columns):
        cells = [r[col].strip() for r in rows[1:] if col < len(r) and r[col].strip()]
        if cells and sum(map(is_number, cells)) * 2 > len(cells):
            numeric += 1
        elif cells and sum(c.lower() in FLAG_VALUES for c in cells) * 2 > len(cells):
            flags += 1
    return SheetCensus(
        name=name,
        rows=total_rows,
        columns=columns,
        numeric_columns=numeric,
        flag_columns=flags,
        header=[cell.strip()[:40] for cell in header if cell.strip()][:HEADER_CELLS],
    )


def excel_sheets(path: Path) -> list[SheetCensus]:
    """Every sheet of a workbook, read by pandas (openpyxl read-only, or xlrd)."""
    out = []
    frames = pd.read_excel(path, sheet_name=None, header=None, dtype=str)
    for name, frame in frames.items():
        frame = frame.dropna(how="all").dropna(axis=1, how="all")
        head = frame.head(NUMERIC_SAMPLE_ROWS + 1).fillna("").values.tolist()
        cells = [[str(c) for c in row] for row in head]
        out.append(sheet_census(str(name), cells, len(frame)))
    return out


def text_lines(path: Path) -> Iterator[str]:
    """A text table's lines, decompressed when gzipped, undecodable bytes replaced."""
    if path.name.lower().endswith(".gz"):
        with gzip.open(path, "rt", errors="replace") as handle:
            yield from handle
    else:
        with path.open(errors="replace") as handle:
            yield from handle


def text_sheet(path: Path) -> SheetCensus:
    """A delimited text table: the delimiter sniffed from its start, every row counted.

    A text whose first 50 lines hold none of the delimiters is a one-column table
    (a gene list); one that holds some but no consistent one raises ``csv.Error``.
    """
    head = "".join(line for _, line in zip(range(50), text_lines(path)))
    delimiters = "\t,;|"
    if any(d in head for d in delimiters):
        dialect: type[csv.Dialect] = csv.Sniffer().sniff(head, delimiters=delimiters)
    else:
        dialect = csv.excel_tab
    rows: list[list[str]] = []
    total = 0
    for row in csv.reader(text_lines(path), dialect):
        if not any(cell.strip() for cell in row):
            continue
        total += 1
        if len(rows) <= NUMERIC_SAMPLE_ROWS:
            rows.append(row)
    return sheet_census("-", rows, total)


def archive_members(path: Path) -> list[ArchiveMember]:
    """An archive's member names and sizes; nothing is extracted."""
    if path.name.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            return [
                ArchiveMember(name=i.filename, bytes=i.file_size)
                for i in archive.infolist()
                if not i.is_dir()
            ]
    with tarfile.open(path, "r:*") as archive:
        return [ArchiveMember(name=m.name, bytes=m.size) for m in archive if m.isfile()]


def census_file(path: Path, mirror: Literal["library", "raw"], rel: str) -> FileCensus:
    """One file's census; a file that cannot be read is recorded with its error.

    This is the one place the sweep catches broadly: supplements are untrusted
    files in every format a journal ever accepted, and one that pandas, ``csv`` or
    ``tarfile`` refuses must not hide the others.
    """
    kind = file_kind(rel)
    entry = FileCensus(mirror=mirror, path=rel, kind=kind, bytes=path.stat().st_size)
    if kind not in ("table", "archive"):
        return entry
    if entry.bytes > MAX_PARSE_BYTES and not rel.lower().endswith(".zip"):
        entry.skipped = f"{entry.bytes:,} bytes, over the {MAX_PARSE_BYTES:,} cap"
        return entry
    try:
        if kind == "archive":
            entry.members = archive_members(path)
        elif rel.lower().endswith((".xlsx", ".xlsm", ".xls")):
            entry.sheets = excel_sheets(path)
        else:
            entry.sheets = [text_sheet(path)]
    except Exception as error:  # noqa: BLE001
        entry.error = f"{type(error).__name__}: {error}"[:300]
    return entry


def raw_listed(raw_dir: Path) -> list[str]:
    """Paths the raw-mirror manifest lists (manifests there differ in shape)."""
    manifest = json.loads((raw_dir / MANIFEST_FILENAME).read_text())
    return [str(f["path"]) for f in manifest["files"]]


def census(key_dir: Path, raw_dir: Path) -> list[FileCensus]:
    """Every listed supplement and raw file, library first."""
    manifest = Manifest.model_validate_json((key_dir / MANIFEST_FILENAME).read_text())
    out = [
        census_file(key_dir / f.path, "library", f.path)
        for f in sorted(manifest.files, key=lambda f: f.path)
        if f.path.split("/")[0] in ("si", "data") and not f.role.startswith("ocr")
    ]
    if (raw_dir / MANIFEST_FILENAME).exists():
        out += [
            census_file(raw_dir / rel, "raw", rel)
            for rel in sorted(raw_listed(raw_dir))
            if (raw_dir / rel).is_file()
        ]
    return out


# -- Text scan -----------------------------------------------------------------


def text_files(key_dir: Path) -> list[Path]:
    """``paper.md`` then every ``si/*.md``."""
    return [key_dir / "paper.md", *sorted((key_dir / "si").glob("*.md"))]


def clean_url(url: str) -> str:
    """A URL without markdown escapes and the punctuation OCR leaves on its end."""
    url = url.replace("\\", "").split("</")[0].split("**")[0]
    return url.rstrip(".,;:!?*_'\"")


def normalize_accession(kind: str, found: str) -> str:
    """One spelling per accession: a GitHub repository as ``owner/repo``."""
    found = clean_url(found)
    if kind == "GitHub" and found.lower().startswith("github.com/"):
        owner, repo = found.split("/")[1:3]
        return f"github.com/{owner}/{repo.removesuffix('.git')}"
    return found


Found = dict[tuple[str, str], list[Mention]]
FoundUrls = dict[str, tuple[list[Mention], UrlContext]]


def add_mention(mentions: list[Mention], mention: Mention) -> None:
    """Append a mention unless that file and line are already recorded."""
    if mention not in mentions:
        mentions.append(mention)


def scan(key_dir: Path) -> tuple[Found, FoundUrls]:
    """Accessions and URLs in the paper and SI text, each with every mention.

    Returns ``({(kind, id): mentions}, {url: (mentions, context)})``. A URL that
    holds an accession is the accession's, not a URL of its own. The context is
    ``reference`` under a references heading, ``data`` when the line or its section
    heading talks about data, and ``other`` otherwise; the first mention decides.
    """
    accessions: Found = {}
    urls: FoundUrls = {}
    for path in text_files(key_dir):
        if not path.exists():
            continue
        rel = str(path.relative_to(key_dir))
        heading = ""
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if line.startswith("#"):
                heading = line
            spans: list[tuple[int, int]] = []
            for kind, pattern in ACCESSION_PATTERNS.items():
                flags = re.IGNORECASE if kind in CASE_INSENSITIVE_KINDS else 0
                for m in re.finditer(pattern, line, flags):
                    key = (kind, normalize_accession(kind, m.group(0)))
                    add_mention(
                        accessions.setdefault(key, []), Mention(file=rel, line=number)
                    )
                    spans.append(m.span())
            for m in URL_PATTERN.finditer(line):
                if any(s < m.end() and m.start() < e for s, e in spans):
                    continue
                url = clean_url(m.group(0))
                if "." not in (urlsplit(url).hostname or ""):
                    continue
                context: UrlContext
                if REFERENCE_HEADING.match(heading):
                    context = "reference"
                elif DATA_CONTEXT.search(line) or DATA_CONTEXT.search(heading):
                    context = "data"
                else:
                    context = "other"
                mentions, _ = urls.setdefault(url, ([], context))
                add_mention(mentions, Mention(file=rel, line=number))
    return accessions, urls


def reference_host(url: str) -> bool:
    """Whether the URL's host is a citation, license or journal host."""
    host = (urlsplit(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in REFERENCE_HOSTS)


# -- Deposits ------------------------------------------------------------------


def deposit_url(kind: str, accession: str) -> str | None:
    """The URL whose liveness stands for a DOI-style or GitHub deposit."""
    if accession.startswith("10."):
        return f"https://doi.org/{accession}"
    if kind in ("Zenodo", "figshare", "Dryad", "OSF", "GitHub"):
        return f"https://{accession}"
    return None


def geo_sizing(accession: str, fetcher: Fetcher) -> DepositSizing:
    """A GEO series' supplementary files with the sizes NCBI's FTP listing prints."""
    stub = accession[:-3] + "nnn" if len(accession) > 6 else "GSEnnn"
    series = fetcher.fetch(f"{GEO_FTP}/{stub}/{accession}/")
    if series.unchecked:
        return DepositSizing(found=False, unchecked=True)
    if series.status != 200:
        return DepositSizing(found=False, status=series.status, error=series.error)
    if 'href="suppl/"' not in series.text:
        return DepositSizing(found=True, status=200)
    suppl = fetcher.fetch(f"{GEO_FTP}/{stub}/{accession}/suppl/")
    if suppl.unchecked:
        return DepositSizing(found=True, status=200, unchecked=True)
    files = [
        ListedFile(name=name, size=size)
        for name, size in re.findall(
            r'<a href="([^"/?]+)">[^<]*</a>\s+\S+ \S+\s+(\S+)', suppl.text
        )
    ]
    return DepositSizing(found=True, status=suppl.status, files=files)


def ena_sizing(accession: str, fetcher: Fetcher) -> DepositSizing:
    """An ENA/SRA project's read runs, FASTQ bytes and library strategies."""
    got = fetcher.fetch(
        f"{ENA_FILEREPORT}?accession={accession}&result=read_run"
        "&fields=run_accession,fastq_bytes,library_strategy&format=tsv&limit=0"
    )
    if got.unchecked:
        return DepositSizing(found=False, unchecked=True)
    if got.status not in (200, 204):
        return DepositSizing(found=False, status=got.status, error=got.error)
    rows = [line.split("\t") for line in got.text.splitlines()[1:] if line.strip()]
    strategies: dict[str, int] = {}
    total = 0
    for row in rows:
        total += sum(int(b) for b in row[1].split(";") if b.isdigit())
        strategies[row[2]] = strategies.get(row[2], 0) + 1
    return DepositSizing(
        found=True,
        status=got.status,
        runs=len(rows),
        total_bytes=total,
        strategies=strategies,
    )


def is_project(kind: str, accession: str) -> bool:
    """A series or project that holds many samples, which is what gets sized."""
    if kind == "GEO":
        return accession.startswith("GSE")
    if kind == "ENA/SRA":
        return accession.startswith(("PRJ", "SRP", "ERP", "DRP", "SRA", "ERA", "DRA"))
    return False


def check_accession(kind: str, accession: Accession, fetcher: Fetcher) -> Accession:
    """Size a project or check a DOI-style deposit's URL; leave the rest unchecked."""
    if kind == "GEO" and is_project(kind, accession.id):
        sizing = geo_sizing(accession.id, fetcher)
        return accession.model_copy(update={"sizing": sizing})
    if kind == "ENA/SRA" and is_project(kind, accession.id):
        sizing = ena_sizing(accession.id, fetcher)
        return accession.model_copy(update={"sizing": sizing})
    url = deposit_url(kind, accession.id)
    if url is None:
        return accession
    return accession.model_copy(update={"check": check_url(url, fetcher)})


# -- Aggregators ---------------------------------------------------------------


def yeastphenome_pin(loader: Path = YEASTPHENOME_LOADER) -> tuple[str, set[str]]:
    """The yp-data commit the loader pins and the PMIDs its ``SCREENS`` serve.

    Read from the loader's source as text, like the registrar reads a branch: the
    module imports torch, and only two literals are needed.
    """
    source = loader.read_text()
    pin = re.search(r'^YP_PIN = "([0-9a-f]{40})"', source, re.MULTILINE)
    if pin is None:
        raise ValueError(f"{loader} has no YP_PIN")
    screens = source.split("\nSCREENS", 1)[1].split("\n]\n", 1)[0]
    return pin.group(1), set(re.findall(r'"pmid": "(\d+)"', screens))


def resolve_pmid(doi: str, fetcher: Fetcher) -> tuple[str | None, str]:
    """The DOI's PMID from the offline candidate cache, else NCBI esearch."""
    cache = load_doi_to_pmid()
    if cache is not None and doi.lower() in cache:
        return cache[doi.lower()], "doi2pmid cache"
    got = fetcher.fetch(f"{ESEARCH}?db=pubmed&retmode=json&term={quote(doi)}%5Bdoi%5D")
    if got.unchecked:
        return None, "unchecked"
    if got.status != 200:
        return None, f"esearch HTTP {got.status} {got.error or ''}".strip()
    ids = json.loads(got.text)["esearchresult"]["idlist"]
    if len(ids) != 1:
        return None, f"esearch returned {len(ids)} ids"
    return str(ids[0]), "ncbi esearch"


#: What the sweep records in place of the aggregator lookup for a bacterial candidate.
YEAST_ONLY_AGGREGATORS = (
    "YeastPhenome and SPELL hold S. cerevisiae screens only; not looked up for "
    "{organism}"
)


def aggregator_check(
    doi: str, fetcher: Fetcher, organism: str = "scerevisiae"
) -> AggregatorCheck:
    """YeastPhenome at the loader's pin, by PMID; skipped, and said, for bacteria."""
    pmid, source = resolve_pmid(doi, fetcher)
    if organism != "scerevisiae":
        return AggregatorCheck(
            pmid=pmid,
            pmid_source=source,
            yp_pin="",
            skipped=YEAST_ONLY_AGGREGATORS.format(organism=organism),
        )
    pin, screens = yeastphenome_pin()
    found = AggregatorCheck(
        pmid=pmid, pmid_source=source, yp_pin=pin, in_loader_screens=pmid in screens
    )
    if pmid is None:
        return found
    got = fetcher.fetch(
        f"{YP_CONTENTS}/{pmid}?ref={pin}",
        headers={"Accept": "application/vnd.github+json"},
    )
    if got.unchecked:
        return found
    if got.status == 404:
        return found.model_copy(update={"yp_dir": False})
    if got.status != 200:
        return found.model_copy(
            update={"yp_error": f"HTTP {got.status} {got.error or ''}".strip()}
        )
    entries = [
        f"{e['name']}/" if e["type"] == "dir" else f"{e['name']} ({e['size']:,} B)"
        for e in json.loads(got.text)
    ]
    return found.model_copy(update={"yp_dir": True, "yp_entries": entries})


# -- Row check -----------------------------------------------------------------


def letters(text: str) -> str:
    """Lower-case ASCII letters only, accents folded."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", folded.lower())


def row_check(candidate: Candidate, citation_key: str, title: str | None) -> RowCheck:
    """Whether the row's ``<Author> <year>`` matches the citation key's author and year."""
    head = candidate.row_name.split("(")[0]
    row_author = letters(head.split()[0]) if head.split() else ""
    row_year = re.search(r"\b(?:19|20)\d{2}\b", head)
    key_author = re.match(r"[a-z]+", citation_key)
    key_year = re.search(r"(\d{4})$", citation_key)
    author = key_author.group(0) if key_author else ""
    same_author = bool(row_author) and (
        author.startswith(row_author) or row_author.startswith(author)
    )
    return RowCheck(
        row_author=row_author,
        row_year=row_year.group(0) if row_year else None,
        key_author=author,
        key_year=key_year.group(1) if key_year else None,
        title=title,
        matches=same_author
        and bool(row_year and key_year and row_year.group(0) == key_year.group(1)),
    )


# -- Leads ---------------------------------------------------------------------


def human_bytes(n: int) -> str:
    """Bytes in the nearest binary unit."""
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def table_lead(entry: FileCensus) -> str | None:
    """Why a file is a lead, or None when it is not."""
    if entry.kind == "table" and (entry.skipped or entry.error):
        return f"table code could not read: {entry.skipped or entry.error}"
    if entry.kind == "archive":
        tables = [m for m in entry.members if file_kind(m.name) == "table"]
        if entry.skipped or entry.error:
            return f"archive not listed: {entry.skipped or entry.error}"
        if tables:
            names = ", ".join(f"{m.name} ({human_bytes(m.bytes)})" for m in tables[:5])
            more = f" and {len(tables) - 5} more" if len(tables) > 5 else ""
            return f"archive with {len(tables)} table member(s): {names}{more}"
        return None
    big = [
        s
        for s in entry.sheets
        if s.data_rows >= LEAD_MIN_ROWS and (s.numeric_columns or s.flag_columns)
    ]
    if not big:
        return None
    parts = [
        f'sheet "{s.name}" {s.data_rows:,} data rows x {s.columns} cols, '
        f"{s.numeric_columns} numeric, {s.flag_columns} flag; header: "
        f"{' | '.join(s.header)}"
        for s in big
    ]
    return "; ".join(parts)


def deposit_lead(accession: Accession) -> str | None:
    """Why a deposit is a lead, or None when it is not."""
    sizing, check = accession.sizing, accession.check
    if sizing is not None:
        if not sizing.found:
            return None
        if sizing.runs is not None:
            kinds = ", ".join(f"{k} {n}" for k, n in sorted(sizing.strategies.items()))
            return (
                f"{sizing.runs:,} read runs, {human_bytes(sizing.total_bytes or 0)} "
                f"FASTQ ({kinds or 'no runs'})"
            )
        listed = ", ".join(f"{f.name} ({f.size})" for f in sizing.files[:6])
        return f"series found; supplementary files: {listed or 'none listed'}"
    if check is not None:
        if not check.reachable:
            return None
        return url_state(check)
    if accession.kind in ("ArrayExpress", "PRIDE", "MetaboLights", "CNGB"):
        return "deposit named; not sized by the sweep"
    return None


def url_state(check: UrlCheck) -> str:
    """A URL check in a few words."""
    if check.outcome == "live":
        return f"live (HTTP {check.status})"
    said = f"{check.outcome} (HTTP {check.status})" if check.status else check.outcome
    if check.error:
        said += f" [{check.error[:80]}]"
    if check.archived_url:
        said += f"; archived {check.archived_at}: {check.archived_url}"
    return said


def points_below_host(url: str) -> bool:
    """Whether a URL names something on its host, not only the host or a user.

    A release has a path (``/louis-f/unsupervised/``); a homepage
    (``https://benchling.com``) or a GitHub user page
    (``https://github.com/local-minimum/``) is cited for a tool or a person.
    """
    parts = urlsplit(url)
    segments = [s for s in parts.path.split("/") if s]
    if (parts.hostname or "").lower().endswith("github.com"):
        return len(segments) >= 2
    return bool(segments) or bool(parts.query)


def derive_leads(
    files: list[FileCensus],
    accessions: list[Accession],
    urls: list[UrlFinding],
    aggregator: AggregatorCheck,
) -> list[Lead]:
    """Every place the sweep found that can carry per-record values, numbered."""
    found: list[tuple[LeadKind, str, str]] = []
    for entry in files:
        why = table_lead(entry)
        if why:
            kind: LeadKind = "archive" if entry.kind == "archive" else "table"
            prefix = "raw:" if entry.mirror == "raw" else ""
            found.append((kind, f"{prefix}{entry.path}", why))
    for accession in accessions:
        why = deposit_lead(accession)
        if why:
            found.append(("deposit", accession.id, f"{accession.kind}: {why}"))
    for url in urls:
        if url.context == "data" and url.check.reachable and points_below_host(url.url):
            found.append(("url", url.url, url_state(url.check)))
    if aggregator.yp_dir:
        served = "in" if aggregator.in_loader_screens else "NOT in"
        found.append(
            (
                "aggregator",
                f"yp-data Datasets/{aggregator.pmid}",
                f"YeastPhenome at {aggregator.yp_pin[:8]} ({served} the loader's "
                f"SCREENS): {', '.join(aggregator.yp_entries[:8])}",
            )
        )
    return [
        Lead(id=f"EV{i}", kind=kind, name=name, detail=detail)
        for i, (kind, name, detail) in enumerate(found, 1)
    ]


# -- Sweep ---------------------------------------------------------------------


def mirror_fingerprint(key_dir: Path, raw_dir: Path) -> str:
    """sha256 over the library manifest and, when present, the raw manifest.

    Every file the mirror gains (a capture, a manual deposit, a raw retrieval) is
    recorded in one of the two manifests, so a changed fingerprint means a changed
    mirror.
    """
    digest = hashlib.sha256((key_dir / MANIFEST_FILENAME).read_bytes())
    raw = raw_dir / MANIFEST_FILENAME
    if raw.exists():
        digest.update(raw.read_bytes())
    return digest.hexdigest()


def sweep(
    candidate: Candidate,
    key_dir: Path,
    raw_dir: Path,
    fetcher: Fetcher,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> EvidenceSweep:
    """The full sweep of one candidate; reads the mirrors, writes nothing."""
    start = clock()
    manifest = Manifest.model_validate_json((key_dir / MANIFEST_FILENAME).read_text())
    files = census(key_dir, raw_dir)
    found, url_mentions = scan(key_dir)
    aggregator = aggregator_check(candidate.doi, fetcher, candidate.organism)
    accessions = [
        check_accession(kind, Accession(kind=kind, id=acc, mentions=m), fetcher)
        for (kind, acc), m in sorted(found.items())
    ]
    order = {"data": 0, "other": 1, "reference": 2}
    urls = []
    for url, (mentions, context) in sorted(
        url_mentions.items(), key=lambda item: (order[item[1][1]], item[0])
    ):
        check = (
            UrlCheck(url=url, outcome="skipped")
            if context == "reference" or reference_host(url)
            else check_url(url, fetcher)
        )
        urls.append(
            UrlFinding(url=url, mentions=mentions, context=context, check=check)
        )
    return EvidenceSweep(
        slug=candidate.slug,
        row_name=candidate.row_name,
        doi=candidate.doi,
        citation_key=key_dir.name,
        swept_at=datetime.now(UTC).isoformat(timespec="seconds"),
        mirror_fingerprint=mirror_fingerprint(key_dir, raw_dir),
        files=files,
        accessions=accessions,
        urls=urls,
        aggregator=aggregator,
        row_check=row_check(candidate, key_dir.name, manifest.title),
        leads=derive_leads(files, accessions, urls, aggregator),
        budget_s=fetcher.budget_s,
        network_s=round(fetcher.elapsed(), 1),
        wall_s=round(clock() - start, 1),
    )


def evidence_path(slug: str) -> Path:
    """Where a candidate's sweep is saved, beside its state record."""
    return run_dir(slug) / EVIDENCE_FILENAME


def load_evidence(slug: str) -> EvidenceSweep | None:
    """The candidate's saved sweep, or None when none was run."""
    path = evidence_path(slug)
    if not path.exists():
        return None
    return EvidenceSweep.model_validate_json(path.read_text())


def save_evidence(found: EvidenceSweep, path: Path) -> Path:
    """Write a sweep as JSON; return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(found.model_dump_json(indent=2) + "\n")
    return path


def ensure_evidence(
    run: CandidateRun,
    *,
    library_root: Path,
    raw_root: Path,
    client: Callable[[], httpx.Client] = make_client,
    budget_s: float = BUDGET_S,
) -> str:
    """Sweep the candidate unless its saved sweep matches the mirror; say what was done.

    Does nothing until the paper is mirrored with its OCR text. Sweeps again when
    the mirror's manifests changed (a manual deposit, a raw retrieval) or the saved
    sweep is older than :data:`MAX_AGE_DAYS`, since a URL can die or a deposit
    appear.
    """
    key_dir = key_dir_for_doi(library_root, run.candidate.doi)
    if key_dir is None or not (key_dir / "paper.md").exists():
        return ""
    raw_dir = raw_root / key_dir.name
    saved = load_evidence(run.candidate.slug)
    if saved is not None and saved.mirror_fingerprint == mirror_fingerprint(
        key_dir, raw_dir
    ):
        age = datetime.now(UTC) - datetime.fromisoformat(saved.swept_at)
        if age.days < MAX_AGE_DAYS:
            return f"evidence sweep current ({len(saved.leads)} leads)"
    with client() as http:
        found = sweep(run.candidate, key_dir, raw_dir, Fetcher(http, budget_s=budget_s))
    save_evidence(found, evidence_path(run.candidate.slug))
    return f"evidence sweep: {len(found.leads)} leads in {found.wall_s:g} s"


# -- Prompt and audit ----------------------------------------------------------


def render(found: EvidenceSweep | None) -> str:
    """The sweep as the gate prompt's closing section: counts, then the leads."""
    if found is None:
        return (
            "\n## Evidence sweep\n\nNo evidence sweep is recorded for this candidate.\n"
        )
    tables = [f for f in found.files if f.kind == "table"]
    unread = [f for f in found.files if f.skipped or f.error]
    outcomes: dict[str, int] = {}
    for u in found.urls:
        outcomes[u.check.outcome] = outcomes.get(u.check.outcome, 0) + 1
    archived_n = sum(1 for u in found.urls if u.check.archived_url)
    agg = found.aggregator
    yp = {None: "not checked", True: "present", False: "absent"}[agg.yp_dir]
    if agg.yp_error:
        yp = f"not checked ({agg.yp_error})"
    rc = found.row_check
    row = (
        "matches"
        if rc.matches
        else f"MISMATCH: the row says {rc.row_author} {rc.row_year}, the mirror key "
        f"is {found.citation_key} ({rc.title})"
    )
    lines = [
        "",
        f"## Evidence sweep (code, {found.swept_at}, "
        f"mirror {found.mirror_fingerprint[:12]})",
        "",
        f"- Files: {len(found.files)} listed, {len(tables)} tables, "
        f"{len(unread)} not readable by code.",
        f"- Accessions: {len(found.accessions)} "
        f"({', '.join(sorted({a.kind for a in found.accessions})) or 'none'}).",
        f"- URLs: {len(found.urls)} ("
        + ", ".join(f"{n} {k}" for k, n in sorted(outcomes.items()))
        + f"; {archived_n} archived).",
        f"- PMID {agg.pmid or 'unresolved'} ({agg.pmid_source}); "
        + (
            f"aggregators: {agg.skipped}."
            if agg.skipped
            else f"YeastPhenome Datasets/<pmid> at {agg.yp_pin[:8]}: {yp}; in the "
            f"loader's SCREENS: {'yes' if agg.in_loader_screens else 'no'}; "
            f"SPELL {agg.spell}."
        ),
        f"- Row check: {row}.",
        f"- Network {found.network_s:g} s of a {found.budget_s:g} s budget; a URL "
        "marked unchecked was not reached, which is not evidence it is dead.",
        "",
    ]
    if not found.leads:
        lines.append("Leads: none.")
        return "\n".join(lines) + "\n"
    lines += [
        f"Leads ({len(found.leads)}): places that can carry per-record values. A "
        "`blocked` result tagged `no-per-record-data` must name EVERY lead by its id "
        "in a blocker and say why it holds no per-record values (a design or "
        "summary table, raw reads only, a different phenotype, a duplicate of a "
        "served dataset); otherwise the result is sent back to you.",
        "",
    ]
    lines += [f"- {x.id} [{x.kind}] `{x.name}`: {x.detail}" for x in found.leads]
    return "\n".join(lines) + "\n"


def unanswered_leads(found: EvidenceSweep, outcome: StageOutcome) -> list[Lead]:
    """Leads a ``no-per-record-data`` block does not name in its blockers.

    Empty for any other outcome: the leads bind only the verdict that says the
    release holds nothing to load.
    """
    if (
        outcome.status != "blocked"
        or StatusTag.no_per_record_data not in outcome.blocker_tags
    ):
        return []
    text = "\n".join(outcome.blockers)
    return [lead for lead in found.leads if not lead.named_in(text)]


def unanswered_message(leads: list[Lead]) -> str:
    """What the gate session is told when its no-data block leaves leads open."""
    listed = "\n".join(f"- {x.id} [{x.kind}] `{x.name}`: {x.detail}" for x in leads)
    return (
        "Your result is blocked with `no-per-record-data`, but these evidence-sweep "
        f"leads are not named in any blocker:\n\n{listed}\n\nOpen each one. If it "
        "holds per-record values, inventory it and return the verdict it supports. "
        "If it does not, add a blocker naming its id and why (a design or summary "
        "table, raw reads only, a different phenotype, a duplicate of a served "
        "dataset), then return the result again."
    )


def lead_blockers(leads: list[Lead]) -> list[str]:
    """One blocker line per lead the session left open, for the tracking issue."""
    return [
        f"evidence lead {x.id} not ruled out by the gate session: {x.kind} "
        f"`{x.name}` ({x.detail[:200]})"
        for x in leads
    ]
