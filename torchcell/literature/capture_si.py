# torchcell/literature/capture_si.py
# [[torchcell.literature.capture_si]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/capture_si.py
# Test file: tests/torchcell/literature/test_capture_si.py

r"""Capture publisher supplementary files into already-mirrored literature keys.

The nightly sync (:mod:`torchcell.literature.sync`) captures what Zotero holds, which
for most papers is the article PDF alone. The supplementary files that hold a paper's
data tables live with the publisher. This module resolves them from the key's DOI,
downloads each one into ``<key>/si/si<N>.<ext>`` (``N`` continues after any SI file
the key already has; the publisher's name is kept as ``original_filename``) and
appends an :class:`~torchcell.literature.manifest.ArtifactRecord` per file to the key's
``manifest.json``, carrying the sha256 and a
:class:`~torchcell.literature.manifest.RetrievalRecord` (retriever dotted path,
params, source URL, ``retrieved_at``) that re-runs the retrieval.

Routes, tried in order; the first one that yields files is used:

1. ``pmc_cloud``: the DOI's PMCID (NCBI ID converter, paced by :data:`IDCONV`), then
   the PMC Article Datasets bucket (``pmc-oa-opendata`` on AWS, the successor of the
   retired OA package service). The newest article version's JATS XML lists the
   supplementary files (``<supplementary-material>`` media); those present in the bucket are taken. Author
   manuscripts list their supplements but the bucket holds none of them, so they fall
   through to the publisher, and so does an article whose JATS lists no supplementary
   material at all: PMC4690272 lists none while its Springer page lists four files.
   An author manuscript (NIHMS) does not end the search even when the bucket holds
   all its files: the publisher route still runs, and its files win.
2. The publisher, chosen by DOI prefix and Crossref member id:

   - Springer Nature, BMC, EMBO (member 297, or a ``10.1007``, ``10.1038`` or
     ``10.1186`` DOI whatever member Crossref names now, since a journal that moved
     publisher keeps its Springer page): ESM links on
     ``link.springer.com/article/<doi>``, fetched from ``static-content.springer.com``.
   - PLOS (340): the article JATS XML from ``journals.plos.org``; each file by its
     object DOI.
   - Elsevier and Cell Press (78): the PII from Crossref, then a HEAD probe of
     ``ars.els-cdn.com/.../1-s2.0-<PII>-mmc<N>.<ext>`` over :data:`ELSEVIER_EXTENSIONS`
     until two consecutive numbers have no file. ScienceDirect itself answers 403, so
     the probe is the only scriptable listing; a number with no probed extension
     between two found ones is reported as unretrieved.
   - eLife (4374): ``additionalFiles`` and figure ``sourceData`` from the eLife API.
   - ASM (235), ACS (316), AAAS (221): the Atypon ``/doi/suppl/<doi>`` page; Wiley
     (311): ``downloadSupplement`` links on the article page. All four answered HTTP
     403 to scripted requests when measured (2026-10-07); a block is reported as
     ``manual`` with the page URL, and the parsers run if the page ever loads.
   - OUP (286), Cold Spring Harbor / bioRxiv (246) and any other publisher: no
     scripted route; ``manual`` with the URL to open.
3. ``archive``: when the publisher route is ``manual`` on a page that lists the files
   (Springer, Atypon, Wiley) and PMC has none, the page's newest Wayback capture is
   parsed as the live page would be and each listed file is read from its earliest
   capture (:mod:`torchcell.literature.wayback`, retrieval method
   ``internet_archive``, the capture timestamp in the record's params).
4. ``archive_index``: when that yields nothing and the DOI prefix is a HighWire-style
   journal in :data:`ARCHIVE_INDEX_HOSTS` (Cold Spring Harbor journals and others,
   each verified live), the CDX index lists every capture under
   ``<host>/content/suppl/`` whose URL contains the DOI's token; the files directly in
   the folder the token names (``.../gr.129213.111.DC1/<file>``) are read from their
   earliest capture as in ``archive``. The folder page and any URL that holds the
   token elsewhere in its path are skipped; the detail says how many files the index
   listed and, after a capture, how many were stored.

A listed file whose URL is dead (HTTP 404 or 410, or no connection: DNS failure) is
read from its earliest Wayback capture instead, recorded with method
``internet_archive``, and the result's ``detail`` names the capture; a capture that is
an HTML stub in place of the file is rejected, and the file is named in
``unretrieved``. Downloaded bytes the key already holds under another record (a Zotero
attachment that is the publisher's own file) are not stored twice; they are listed in
``duplicates``.

Outcomes (:class:`SiOutcome`): ``captured``, ``would_capture`` (dry run), ``partial``
(the route listed files it could not deliver, named in ``unretrieved``), ``present``
(every resolved file is already recorded, or its bytes are already held), ``none_listed`` (an enumerating route lists no supplementary
file), ``manual`` (blocked or no route; ``manual_url`` is what a person opens),
``no_mirror_dir`` (the key has no ``manifest.json`` yet) and ``failed``.

SI a key holds from another path (a Zotero attachment: a record without
``original_filename``) no longer ends the pass: the publisher's list is still resolved
and what the key lacks is fetched, never overwriting a file (Breslow 2008: the Zotero
``si/si1.pdf`` is the author manuscript, while six ESM files answer HTTP 200).

Idempotent: a file whose retriever and params are already recorded in the manifest is
never downloaded again, and the manifest is rewritten after every file so an
interrupted run leaves no unrecorded file behind. ``scripts/lit_capture_si.py`` is the
command-line wrapper.

A supplement shipped inside a recorded archive is promoted to a file of its own with
:func:`store_zip_member` (``--zip-member si/si1.zip:Table_S1.pdf``): the member becomes
the next ``si/si<N>`` file with a ``zip_member`` retrieval over the archive's recorded
URL and sha256, so a loader can quote its OCR text.

``--ocr`` OCRs only the SI PDFs captured in the same run. SI that is already recorded
without OCR (an earlier run without ``--ocr``, a manual deposit) is OCR'd with
``--ocr-recorded`` (:func:`ocr_recorded_keys`, issue #709): for each key, every
recorded ``si/si<N>.pdf`` with no recorded ``si/si<N>.md`` is checked against its
sha256, OCR'd and recorded one PDF at a time through the same path a capture uses,
and a PDF whose markdown is recorded is skipped, so a rerun is a no-op. The report
(``si_ocr_<stamp>.json``) lists per key what was OCR'd and what was skipped. Unlike
:mod:`torchcell.literature.reocr_si`, it never re-OCRs a PDF or retires figures.
``ocr_pdf`` needs ``HF_HOME`` or ``DATA_ROOT`` in the calling environment
(``scripts/lit_capture_si.py`` loads ``.env``).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from torchcell.literature import wayback
from torchcell.literature.backfill import library_root
from torchcell.literature.manifest import (
    MANIFEST_FILENAME,
    ROLE_SI_DATA,
    ROLE_SI_PDF,
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
    _role_for,
    build_manifest,
    sha256_file,
    write_manifest,
)
from torchcell.literature.ocr import ocr_pdf
from torchcell.literature.retrieve import (
    PMC_CLOUD_BUCKET,
    RETRIEVERS,
    elsevier_mmc_url,
    plos_supplementary_url,
    pmc_cloud_url,
)
from torchcell.literature.sync import _collection_items
from torchcell.literature.zotero import ZoteroLibrary, _resolve_citation_key

log = logging.getLogger(__name__)

PMC_IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
#: The ID converter answered HTTP 429 to four of fifteen lookups in one run, after ten
#: answered 200 (2026-12-04, ``_sync_reports/si_20261204T222938Z.json``). Lookups are
#: spaced by this interval, and a 429 is retried as :class:`PacedHost` describes.
PMC_IDCONV_INTERVAL_S = 1.0
PMC_IDCONV_RETRIES = 4
PMC_IDCONV_BACKOFF_S = 15.0
PMC_IDCONV_MAX_WAIT_S = 300.0
#: Discovery identifies itself as a script. Measured 2026-10-07: link.springer.com
#: answers a browser-like User-Agent from this client with a JavaScript challenge
#: page (HTTP 200) and serves the article to this one.
SI_UA = "torchcell-literature (+https://github.com/Mjvolk3/torchcell)"
CROSSREF_WORKS = "https://api.crossref.org/works/"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
#: HTTP statuses a publisher uses to refuse a scripted client.
BLOCKED_STATUS = frozenset({401, 403, 429})
REPORTS_SUBDIR = "_sync_reports"

R_PMC_CLOUD = "torchcell.literature.retrieve.pmc_cloud_object"
R_SPRINGER = "torchcell.literature.retrieve.springer_esm"
R_PLOS = "torchcell.literature.retrieve.plos_supplementary"
R_ELSEVIER = "torchcell.literature.retrieve.elsevier_mmc"
R_DIRECT = "torchcell.literature.retrieve.direct_url"
R_ZIP_MEMBER = "torchcell.literature.retrieve.zip_member"
R_ARCHIVE = "torchcell.literature.retrieve.internet_archive"
#: Statuses that say the file is gone from the URL (not that the client is refused).
DEAD_STATUS = frozenset({404, 410})
#: DOI prefixes Springer Nature registers (Springer, Nature, BioMed Central). The
#: Springer route is chosen by these as well as by Crossref member: a journal that moved
#: publisher keeps its DOI and its link.springer.com page, while Crossref then names the
#: new publisher (JIMB, ``10.1007/s10295-014-1519-z``, lists OUP's member 286 and its
#: ESM files still answer HTTP 200 on static-content.springer.com, measured 2026-12-07).
SPRINGER_DOI_PREFIXES: tuple[str, ...] = ("10.1007/", "10.1038/", "10.1186/")

MEMBER_SPRINGER = "297"
MEMBER_PLOS = "340"
MEMBER_ELSEVIER = "78"
MEMBER_ELIFE = "4374"
MEMBER_WILEY = "311"
MEMBER_CSHL = "246"
#: Crossref member -> (publisher label, Atypon host serving ``/doi/suppl/<doi>``).
ATYPON_HOSTS: dict[str, tuple[str, str]] = {
    "235": ("ASM", "https://journals.asm.org"),
    "316": ("ACS", "https://pubs.acs.org"),
    "221": ("AAAS", "https://www.science.org"),
}
#: PLOS DOI journal code (``10.1371/journal.<code>.<n>``) -> journals.plos.org slug.
PLOS_JOURNALS: dict[str, str] = {
    "pone": "plosone",
    "pbio": "plosbiology",
    "pgen": "plosgenetics",
    "pcbi": "ploscompbiol",
    "ppat": "plospathogens",
    "pmed": "plosmedicine",
    "pntd": "plosntds",
}
#: Extensions probed per Elsevier ``mmc<N>``, most frequent first (stop at first hit).
ELSEVIER_EXTENSIONS: tuple[str, ...] = tuple(
    "pdf xlsx docx xls doc csv txt zip pptx ppt mp4 mov avi wmv mpg tif tiff jpg png "
    "gif eps svg gz tar rar 7z fasta fa gb gbk json xml html htm tsv dat py r m mat "
    "sbml mp3 wav".split()
)
#: Consecutive ``mmc<N>`` numbers with no file that end the Elsevier probe.
ELSEVIER_STOP_AFTER_MISSES = 2
_ESM_LINK = re.compile(
    r"https?://(?:media\.springernature\.com/[^\"\s]*?/springer-static"
    r"|static-content\.springer\.com)/esm/(art%3A[^\"/\s]+)/MediaObjects/"
    r"([^\"?#\s]+)"
)
_PII = re.compile(r"S[0-9]{4}[0-9X]{4}[0-9]{2}[0-9]{5}[0-9X]")
_SI_INDEX = re.compile(r"si(\d+)(?:[._].*)?")
_SI_PDF = re.compile(r"si/si\d+\.pdf")


class SiOutcome(StrEnum):
    """Per-key outcome of a supplementary-file capture pass."""

    CAPTURED = "captured"
    WOULD_CAPTURE = "would_capture"
    PARTIAL = "partial"
    PRESENT = "present"
    NONE_LISTED = "none_listed"
    MANUAL = "manual"
    NO_MIRROR_DIR = "no_mirror_dir"
    FAILED = "failed"


class RouteStatus(StrEnum):
    """What one resolution route found for a DOI."""

    FILES = "files"  # one or more retrievable supplementary files
    NONE_LISTED = "none_listed"  # the route lists the article and no SI file
    NOT_FOUND = "not_found"  # the route has no retrievable copy of the article's SI
    MANUAL = "manual"  # blocked, or no scripted route: a person opens manual_url


class SiCandidate(BaseModel):
    """One supplementary file a route resolved, with the recipe that fetches it."""

    model_config = ConfigDict(extra="forbid")

    original_filename: str
    source_url: str
    method: RetrievalMethod
    retriever: str = Field(description="Registry key into retrieve.RETRIEVERS.")
    params: dict[str, Any]


class RouteResult(BaseModel):
    """Outcome of one route for one DOI."""

    route: str
    status: RouteStatus
    candidates: list[SiCandidate] = Field(default_factory=list)
    unretrieved: list[str] = Field(
        default_factory=list,
        description="Files the route lists but cannot deliver here.",
    )
    manual_url: str | None = None
    detail: str | None = None
    author_manuscript: bool = Field(
        default=False,
        description="The PMC version is an author manuscript (NIHMS), not the record.",
    )


class Resolution(BaseModel):
    """Every route tried for a DOI, in order, and the one whose files are used."""

    doi: str
    pmcid: str | None = None
    publisher: str | None = None
    routes: list[RouteResult] = Field(default_factory=list)
    chosen: RouteResult | None = None


class SiFile(BaseModel):
    """A supplementary file captured (or, in a dry run, planned) for a key."""

    path: str
    original_filename: str
    source_url: str
    retriever: str
    bytes: int | None = None
    sha256: str | None = None
    archive_snapshot: str | None = Field(
        default=None,
        description="Wayback capture timestamp (YYYYMMDDhhmmss) when the bytes came "
        "from the Internet Archive.",
    )


class KeySiResult(BaseModel):
    """Per-key outcome written to the JSON report."""

    citation_key: str | None
    doi: str | None
    outcome: SiOutcome
    route: str | None = None
    publisher: str | None = None
    pmcid: str | None = None
    routes_tried: list[str] = Field(
        default_factory=list, description="``<route>:<status>`` in the order tried."
    )
    files: list[SiFile] = Field(default_factory=list)
    already_recorded: int = 0
    duplicates: list[str] = Field(
        default_factory=list,
        description="Listed files whose bytes the key already holds under another "
        "record (``<name> = <path>``), not stored twice.",
    )
    unretrieved: list[str] = Field(default_factory=list)
    manual_url: str | None = None
    detail: str | None = None
    ocr: list[str] = Field(
        default_factory=list, description="Markdown written by --ocr, per SI PDF."
    )
    error: str | None = None


class SiCaptureReport(BaseModel):
    """One capture pass over a set of keys."""

    generated_at: str
    mirror_root: str
    dry_run: bool
    results: list[KeySiResult]

    def tally(self) -> dict[str, int]:
        """``outcome -> count`` over the results, sorted by outcome."""
        counts: dict[str, int] = {}
        for result in self.results:
            counts[result.outcome] = counts.get(result.outcome, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> str:
        """One-line ``outcome=count`` tally for logs."""
        tally = " ".join(f"{k}={v}" for k, v in self.tally().items())
        return f"{len(self.results)} keys | {tally}"


class KeyOcrResult(BaseModel):
    """Per-key outcome of an ``--ocr-recorded`` pass over already-recorded SI PDFs."""

    citation_key: str | None
    doi: str | None = None
    pending: list[str] = Field(
        default_factory=list,
        description="Recorded si/si<N>.pdf with no recorded si/si<N>.md at the start.",
    )
    ocr: list[str] = Field(
        default_factory=list, description="Markdown written and recorded, per PDF."
    )
    skipped: list[str] = Field(
        default_factory=list,
        description="Recorded si/si<N>.pdf whose markdown is already recorded.",
    )
    error: str | None = None


class SiOcrReport(BaseModel):
    """One ``--ocr-recorded`` pass over a set of keys."""

    generated_at: str
    mirror_root: str
    dry_run: bool
    results: list[KeyOcrResult]

    def summary(self) -> str:
        """One-line tally for logs."""
        ocr = sum(len(r.ocr) for r in self.results)
        pending = sum(len(r.pending) for r in self.results)
        skipped = sum(len(r.skipped) for r in self.results)
        errors = sum(r.error is not None for r in self.results)
        return (
            f"{len(self.results)} keys | pending={pending} ocr={ocr} "
            f"skipped={skipped} errors={errors}"
        )


class KeyRequest(BaseModel):
    """A key to process: a citation key, a DOI, or both."""

    citation_key: str | None
    doi: str | None = None


class BlockedError(RuntimeError):
    """A host refused a scripted request (401/403/429, or a challenge page)."""

    def __init__(self, url: str, status: int, detail: str | None = None) -> None:
        """Record the refused URL, the status it answered with and why it stands."""
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"HTTP {status} from {url}{suffix}")
        self.url = url
        self.status = status


def _is_blocked(resp: httpx.Response) -> bool:
    """A refusal of the client rather than an answer about the resource."""
    if resp.status_code in BLOCKED_STATUS:
        return True
    return resp.status_code == 503 and "cf-mitigated" in resp.headers


def _fetch(client: httpx.Client, url: str) -> httpx.Response:
    """GET ``url``; raise :class:`BlockedError` on a block, ``HTTPStatusError`` else."""
    resp = client.get(url)
    if _is_blocked(resp):
        raise BlockedError(url, resp.status_code)
    resp.raise_for_status()
    return resp


class PacedHost:
    """Spaces GET requests to one rate-limited host and waits out its HTTP 429.

    Requests go out one at a time (a lock, so threads sharing the host queue up) and
    at least ``interval_s`` apart. A 429 is retried after the wait the server asks for
    in ``Retry-After`` (seconds or an HTTP date); without that header, after
    ``backoff_s`` doubling per retry. After ``retries`` retries, or when the wait asked
    for exceeds ``max_wait_s``, the 429 is raised as :class:`BlockedError`. This is the
    same request again, later; it never turns to another source.
    """

    def __init__(
        self,
        *,
        interval_s: float,
        retries: int,
        backoff_s: float,
        max_wait_s: float,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """Hold the pacing settings; ``sleep``, ``clock`` and ``now`` for tests."""
        self.interval_s = interval_s
        self.retries = retries
        self.backoff_s = backoff_s
        self.max_wait_s = max_wait_s
        self.sleep = sleep
        self.clock = clock
        self.now = now
        self._lock = threading.Lock()
        self._last: float | None = None

    def wait_s(self, resp: httpx.Response, retry: int) -> float:
        """Seconds to wait before retry number ``retry`` (0-based) of a 429."""
        header = resp.headers.get("retry-after")
        if header is None:
            return self.backoff_s * 2.0**retry
        if header.strip().isdigit():
            return float(header.strip())
        return max(0.0, (parsedate_to_datetime(header) - self.now()).total_seconds())

    def _space(self) -> None:
        """Sleep until ``interval_s`` has passed since the previous request."""
        if self._last is not None:
            delay = self._last + self.interval_s - self.clock()
            if delay > 0:
                self.sleep(delay)
        self._last = self.clock()

    def get(self, client: httpx.Client, url: str) -> httpx.Response:
        """GET ``url`` as :func:`_fetch` does, with the spacing and the 429 retries."""
        with self._lock:
            retry = 0
            while True:
                self._space()
                resp = client.get(url)
                if resp.status_code != 429:
                    break
                wait = self.wait_s(resp, retry)
                if retry == self.retries:
                    raise BlockedError(url, 429, f"after {retry} retries")
                if wait > self.max_wait_s:
                    raise BlockedError(
                        url,
                        429,
                        f"asked to wait {wait:.0f} s, over {self.max_wait_s:.0f}",
                    )
                log.warning(
                    "capture_si: HTTP 429 from %s; retrying in %.0f s", url, wait
                )
                self.sleep(wait)
                retry += 1
        if _is_blocked(resp):
            raise BlockedError(url, resp.status_code)
        resp.raise_for_status()
        return resp


#: The NCBI ID converter, shared by every lookup in the process.
IDCONV = PacedHost(
    interval_s=PMC_IDCONV_INTERVAL_S,
    retries=PMC_IDCONV_RETRIES,
    backoff_s=PMC_IDCONV_BACKOFF_S,
    max_wait_s=PMC_IDCONV_MAX_WAIT_S,
)


def make_client() -> httpx.Client:
    """The discovery client: redirects followed, cookies kept for the run."""
    return httpx.Client(
        follow_redirects=True, timeout=120.0, headers={"User-Agent": SI_UA}
    )


# -- PMC Article Datasets -----------------------------------------------------


def pmcid_for_doi(client: httpx.Client, doi: str) -> str | None:
    """The DOI's PMCID from the NCBI ID converter, or None when PMC has no copy."""
    url = f"{PMC_IDCONV}?ids={quote(doi, safe='')}&format=json&tool=torchcell"
    records = IDCONV.get(client, url).json()["records"]
    pmcid = records[0].get("pmcid") if records else None
    return str(pmcid) if pmcid else None


def bucket_keys(client: httpx.Client, prefix: str) -> list[str]:
    """Every key under ``prefix`` in the PMC bucket, following continuation tokens."""
    keys: list[str] = []
    token: str | None = None
    while True:
        url = f"{PMC_CLOUD_BUCKET}/?list-type=2&prefix={quote(prefix, safe='')}"
        if token is not None:
            url += f"&continuation-token={quote(token, safe='')}"
        root = ET.fromstring(_fetch(client, url).content)
        keys.extend(
            el.text for el in root.iterfind("s3:Contents/s3:Key", _S3_NS) if el.text
        )
        if root.findtext("s3:IsTruncated", namespaces=_S3_NS) != "true":
            return keys
        token = root.findtext("s3:NextContinuationToken", namespaces=_S3_NS)


def _version_number(version: str) -> int:
    """``PMC123.4`` -> 4."""
    return int(version.rsplit(".", 1)[1])


def jats_supplementary_hrefs(xml_bytes: bytes) -> list[str]:
    """File names a JATS article lists as supplementary material, in document order.

    Taken from each ``<supplementary-material>`` (its own ``xlink:href`` and those of
    its ``<media>`` / ``<inline-supplementary-material>`` descendants) and from
    ``<media>`` inside a ``<sec sec-type="supplementary-material">``. Other links in
    the block (``<ext-link>`` to a license or a GEO accession) are not files.
    """
    root = ET.fromstring(xml_bytes)
    hrefs: list[str] = []

    def add(href: str | None) -> None:
        if href and href not in hrefs:
            hrefs.append(href)

    for block in root.iter("supplementary-material"):
        add(block.get(XLINK_HREF))
        for el in block.iter():
            if el is not block and el.tag in ("media", "inline-supplementary-material"):
                add(el.get(XLINK_HREF))
    for sec in root.iter("sec"):
        if sec.get("sec-type") == "supplementary-material":
            for el in sec.iter("media"):
                add(el.get(XLINK_HREF))
    return hrefs


def jats_is_author_manuscript(xml_bytes: bytes) -> bool:
    """Whether a PMC JATS article is an author manuscript (NIHMS), not the record.

    PMC marks one with ``<article-id pub-id-type="manuscript-id">NIHMS...``
    (PMC11146634, Brettner 2024, measured 2026-12-07).
    """
    root = ET.fromstring(xml_bytes)
    return any(
        el.get("pub-id-type") == "manuscript-id" for el in root.iter("article-id")
    )


def route_pmc_cloud(client: httpx.Client, pmcid: str | None) -> RouteResult:
    """Supplementary files of the newest PMC article version present in the bucket."""
    route = "pmc_cloud"
    if pmcid is None:
        return RouteResult(
            route=route, status=RouteStatus.NOT_FOUND, detail="DOI has no PMCID"
        )
    keys = bucket_keys(client, f"{pmcid}.")
    if not keys:
        return RouteResult(
            route=route,
            status=RouteStatus.NOT_FOUND,
            detail=f"{pmcid} is not in the PMC Article Datasets bucket",
        )
    version = max({k.split("/", 1)[0] for k in keys}, key=_version_number)
    hosted = {k.split("/", 1)[1] for k in keys if k.startswith(f"{version}/")}
    xml_name = f"{version}.xml"
    if xml_name not in hosted:
        raise ValueError(f"{version} has no {xml_name} in the PMC bucket")
    jats = _fetch(client, pmc_cloud_url(f"{version}/{xml_name}")).content
    listed = jats_supplementary_hrefs(jats)
    manuscript = jats_is_author_manuscript(jats)
    if not listed:
        return RouteResult(
            route=route,
            status=RouteStatus.NONE_LISTED,
            detail=f"{version} JATS lists no supplementary material",
            author_manuscript=manuscript,
        )
    candidates = [
        SiCandidate(
            original_filename=href,
            source_url=pmc_cloud_url(f"{version}/{href}"),
            method=RetrievalMethod.pmc_cloud,
            retriever=R_PMC_CLOUD,
            params={"key": f"{version}/{href}"},
        )
        for href in listed
        if href in hosted
    ]
    unretrieved = [href for href in listed if href not in hosted]
    if not candidates:
        return RouteResult(
            route=route,
            status=RouteStatus.NOT_FOUND,
            unretrieved=unretrieved,
            detail=f"{version} lists {len(listed)} supplementary files and the bucket "
            "holds none of them (author manuscript or non-OA)",
            author_manuscript=manuscript,
        )
    return RouteResult(
        route=route,
        status=RouteStatus.FILES,
        candidates=candidates,
        unretrieved=unretrieved,
        detail=f"{version}: {len(candidates)} of {len(listed)} listed files hosted"
        + (" (author manuscript)" if manuscript else ""),
        author_manuscript=manuscript,
    )


# -- publishers -----------------------------------------------------------------


def crossref_work(client: httpx.Client, doi: str) -> dict[str, Any] | None:
    """Crossref's ``message`` for a DOI, or None when Crossref does not know it."""
    resp = client.get(CROSSREF_WORKS + quote(doi, safe="/"))
    if resp.status_code == 404:
        return None
    if _is_blocked(resp):
        raise BlockedError(str(resp.request.url), resp.status_code)
    resp.raise_for_status()
    message: dict[str, Any] = resp.json()["message"]
    return message


def _manual(route: str, url: str, detail: str) -> RouteResult:
    return RouteResult(
        route=route, status=RouteStatus.MANUAL, manual_url=url, detail=detail
    )


def _require_doi_in_page(text: str, doi: str, url: str) -> None:
    """Treat a page that never names the DOI as a block (a challenge page).

    Bot challenges answer HTTP 200 with a stub page, so the status alone cannot tell
    them from the article; an article page always carries its DOI.
    """
    if doi.lower() not in text.lower():
        raise BlockedError(url, 200)


def springer_esm_files(text: str) -> list[tuple[str, str]]:
    """``(static-content URL, file name)`` of each ESM link on a Springer page."""
    files: list[tuple[str, str]] = []
    for art, name in _ESM_LINK.findall(text):
        url = f"https://static-content.springer.com/esm/{art}/MediaObjects/{name}"
        if all(url != seen for seen, _ in files):
            files.append((url, unquote(name)))
    return files


def route_springer(client: httpx.Client, doi: str) -> RouteResult:
    """ESM links on the link.springer.com article page (Nature, BMC, EMBO too)."""
    page = f"https://link.springer.com/article/{doi}"
    try:
        text = _fetch(client, page).text
        _require_doi_in_page(text, doi, page)
    except BlockedError as exc:
        return _manual("springer", page, str(exc))
    files = springer_esm_files(text)
    if not files:
        return RouteResult(
            route="springer",
            status=RouteStatus.NONE_LISTED,
            detail="article page lists no ESM file",
        )
    candidates = [
        SiCandidate(
            original_filename=name,
            source_url=url,
            method=RetrievalMethod.springer_esm,
            retriever=R_SPRINGER,
            params={"url": url},
        )
        for url, name in files
    ]
    return RouteResult(
        route="springer", status=RouteStatus.FILES, candidates=candidates
    )


def plos_filename(client: httpx.Client, url: str) -> str:
    """The stored file name of a PLOS supplementary object, from its redirect.

    The article-file URL answers 302 to a signed storage URL whose path ends in the
    real file name (``pgen.1004120.s030.xlsx``). The XML ``mimetype`` cannot name it:
    PLOS writes values such as ``image`` and ``application/x-excel`` there.
    """
    resp = client.head(url, follow_redirects=False)
    if _is_blocked(resp):
        raise BlockedError(url, resp.status_code)
    if not resp.is_redirect:
        raise ValueError(f"{url} answered {resp.status_code}, expected a redirect")
    return unquote(urlsplit(resp.headers["location"]).path.rsplit("/", 1)[1])


def route_plos(client: httpx.Client, doi: str) -> RouteResult:
    """Supplementary objects listed in the PLOS article XML."""
    match = re.fullmatch(r"10\.1371/journal\.([a-z]+)\.\d+", doi, flags=re.IGNORECASE)
    if match is None or match.group(1).lower() not in PLOS_JOURNALS:
        return _manual("plos", f"https://doi.org/{doi}", "unrecognized PLOS journal")
    journal = PLOS_JOURNALS[match.group(1).lower()]
    xml_url = (
        f"https://journals.plos.org/{journal}/article/file?id={doi}&type=manuscript"
    )
    try:
        root = ET.fromstring(_fetch(client, xml_url).content)
    except BlockedError as exc:
        return _manual("plos", f"https://doi.org/{doi}", str(exc))
    candidates = []
    try:
        for block in root.iter("supplementary-material"):
            href = block.get(XLINK_HREF) or ""
            object_doi = href.removeprefix("info:doi/")
            if not object_doi.startswith("10.1371/"):
                raise ValueError(f"PLOS supplementary href {href!r} is not a DOI")
            url = plos_supplementary_url(journal, object_doi)
            candidates.append(
                SiCandidate(
                    original_filename=plos_filename(client, url),
                    source_url=url,
                    method=RetrievalMethod.direct_url,
                    retriever=R_PLOS,
                    params={"journal": journal, "object_doi": object_doi},
                )
            )
    except BlockedError as exc:
        return _manual("plos", f"https://doi.org/{doi}", str(exc))
    if not candidates:
        return RouteResult(
            route="plos",
            status=RouteStatus.NONE_LISTED,
            detail="article XML lists no supplementary material",
        )
    return RouteResult(route="plos", status=RouteStatus.FILES, candidates=candidates)


def elsevier_pii(work: dict[str, Any]) -> str | None:
    """The unpunctuated PII among Crossref's ``alternative-id`` values."""
    for alt in work.get("alternative-id", []):
        compact = re.sub(r"[^0-9A-Z]", "", str(alt).upper())
        if _PII.fullmatch(compact):
            return compact
    return None


def _head_exists(client: httpx.Client, url: str) -> bool:
    """True on 200, False on 404; raise on a block or any other status."""
    resp = client.head(url)
    if _is_blocked(resp):
        raise BlockedError(url, resp.status_code)
    if resp.status_code == 404:
        return False
    resp.raise_for_status()
    return True


def route_elsevier(client: httpx.Client, doi: str, work: dict[str, Any]) -> RouteResult:
    """Probe the Elsevier CDN for ``mmc1``, ``mmc2``, ... (see module docstring)."""
    pii = elsevier_pii(work)
    if pii is None:
        return _manual("elsevier", f"https://doi.org/{doi}", "no PII in Crossref")
    article = f"https://www.sciencedirect.com/science/article/pii/{pii}"
    candidates: list[SiCandidate] = []
    pending_misses: list[str] = []
    holes: list[str] = []
    number = 0
    try:
        while len(pending_misses) < ELSEVIER_STOP_AFTER_MISSES:
            number += 1
            hit = next(
                (
                    f"mmc{number}.{ext}"
                    for ext in ELSEVIER_EXTENSIONS
                    if _head_exists(client, elsevier_mmc_url(pii, f"mmc{number}.{ext}"))
                ),
                None,
            )
            if hit is None:
                pending_misses.append(f"mmc{number}")
                continue
            holes.extend(pending_misses)
            pending_misses = []
            candidates.append(
                SiCandidate(
                    original_filename=hit,
                    source_url=elsevier_mmc_url(pii, hit),
                    method=RetrievalMethod.direct_url,
                    retriever=R_ELSEVIER,
                    params={"pii": pii, "filename": hit},
                )
            )
    except BlockedError as exc:
        return _manual("elsevier", article, str(exc))
    if not candidates:
        return _manual(
            "elsevier",
            article,
            f"no mmc1 under any of {len(ELSEVIER_EXTENSIONS)} probed extensions; "
            "the probe cannot tell 'no SI' from an unprobed extension",
        )
    unretrieved = [f"{hole} (no file under a probed extension)" for hole in holes]
    return RouteResult(
        route="elsevier",
        status=RouteStatus.FILES,
        candidates=candidates,
        unretrieved=unretrieved,
        manual_url=article if unretrieved else None,
        detail=f"PII {pii}: probe found {len(candidates)} mmc files",
    )


def _elife_files(node: Any, found: list[dict[str, Any]]) -> None:
    """Collect every ``additionalFiles`` / ``sourceData`` entry, depth first."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("additionalFiles", "sourceData") and isinstance(value, list):
                found.extend(v for v in value if isinstance(v, dict) and "uri" in v)
            _elife_files(value, found)
    elif isinstance(node, list):
        for value in node:
            _elife_files(value, found)


def route_elife(client: httpx.Client, doi: str) -> RouteResult:
    """``additionalFiles`` and figure ``sourceData`` from the eLife article API."""
    match = re.fullmatch(r"10\.7554/elife\.(\d+)(?:\.\d+)?", doi, flags=re.IGNORECASE)
    if match is None:
        return _manual("elife", f"https://doi.org/{doi}", "unrecognized eLife DOI")
    api = f"https://api.elifesciences.org/articles/{match.group(1)}"
    try:
        article = _fetch(client, api).json()
    except BlockedError as exc:
        return _manual("elife", f"https://doi.org/{doi}", str(exc))
    entries: list[dict[str, Any]] = []
    _elife_files(article, entries)
    candidates: list[SiCandidate] = []
    for entry in entries:
        uri = str(entry["uri"])
        if any(c.source_url == uri for c in candidates):
            continue
        candidates.append(
            SiCandidate(
                original_filename=str(entry.get("filename") or uri.rsplit("/", 1)[1]),
                source_url=uri,
                method=RetrievalMethod.direct_url,
                retriever=R_DIRECT,
                params={"url": uri},
            )
        )
    if not candidates:
        return RouteResult(
            route="elife",
            status=RouteStatus.NONE_LISTED,
            detail="article API lists no additional file or source data",
        )
    return RouteResult(route="elife", status=RouteStatus.FILES, candidates=candidates)


def _direct_candidates(files: list[tuple[str, str]]) -> list[SiCandidate]:
    """One ``direct_url`` candidate per ``(URL, file name)``."""
    return [
        SiCandidate(
            original_filename=name,
            source_url=url,
            method=RetrievalMethod.direct_url,
            retriever=R_DIRECT,
            params={"url": url},
        )
        for url, name in files
    ]


def atypon_files(text: str, doi: str, host: str) -> list[tuple[str, str]]:
    """``(URL, file name)`` of each ``suppl_file`` link on an Atypon supplement page."""
    pattern = re.compile(
        r'href="(/doi/suppl/' + re.escape(doi) + r'/suppl_file/[^"]+)"',
        flags=re.IGNORECASE,
    )
    files: list[tuple[str, str]] = []
    for path in pattern.findall(text):
        url = host + html.unescape(path)
        if all(url != seen for seen, _ in files):
            files.append((url, unquote(urlsplit(url).path.rsplit("/", 1)[1])))
    return files


def wiley_files(text: str, host: str) -> list[tuple[str, str]]:
    """``(URL, file name)`` of each ``downloadSupplement`` link on a Wiley page."""
    files: list[tuple[str, str]] = []
    for raw in re.findall(r'href="(/action/downloadSupplement\?[^"]+)"', text):
        path = html.unescape(raw)
        url = host + path
        if all(url != seen for seen, _ in files):
            files.append((url, parse_qs(urlsplit(path).query)["file"][0]))
    return files


def route_atypon(client: httpx.Client, doi: str, member: str) -> RouteResult:
    """``suppl_file`` links on an Atypon ``/doi/suppl/<doi>`` page (ASM, ACS, AAAS)."""
    label, host = ATYPON_HOSTS[member]
    route = label.lower()
    page = f"{host}/doi/suppl/{doi}"
    try:
        text = _fetch(client, page).text
        _require_doi_in_page(text, doi, page)
    except BlockedError as exc:
        return _manual(route, page, str(exc))
    files = atypon_files(text, doi, host)
    if not files:
        return RouteResult(
            route=route,
            status=RouteStatus.NONE_LISTED,
            detail="supplementary page lists no file",
        )
    return RouteResult(
        route=route, status=RouteStatus.FILES, candidates=_direct_candidates(files)
    )


def route_wiley(client: httpx.Client, doi: str) -> RouteResult:
    """``downloadSupplement`` links on the Wiley Online Library article page."""
    host = "https://onlinelibrary.wiley.com"
    page = f"{host}/doi/full/{doi}"
    try:
        text = _fetch(client, page).text
        _require_doi_in_page(text, doi, page)
    except BlockedError as exc:
        return _manual("wiley", page, str(exc))
    candidates = _direct_candidates(wiley_files(text, host))
    if not candidates:
        return RouteResult(
            route="wiley",
            status=RouteStatus.NONE_LISTED,
            detail="article page lists no supporting information",
        )
    return RouteResult(route="wiley", status=RouteStatus.FILES, candidates=candidates)


def route_publisher(
    client: httpx.Client, doi: str, work: dict[str, Any] | None
) -> RouteResult:
    """Dispatch on the DOI prefix, then the Crossref member id; others are manual.

    A Springer Nature DOI prefix (:data:`SPRINGER_DOI_PREFIXES`) takes the Springer
    route whatever member Crossref names now.
    """
    if doi.lower().startswith(SPRINGER_DOI_PREFIXES):
        return route_springer(client, doi)
    if work is None:
        return _manual("crossref", f"https://doi.org/{doi}", "DOI not in Crossref")
    member = str(work.get("member", ""))
    if member == MEMBER_SPRINGER:
        return route_springer(client, doi)
    if member == MEMBER_PLOS:
        return route_plos(client, doi)
    if member == MEMBER_ELSEVIER:
        return route_elsevier(client, doi, work)
    if member == MEMBER_ELIFE:
        return route_elife(client, doi)
    if member in ATYPON_HOSTS:
        return route_atypon(client, doi, member)
    if member == MEMBER_WILEY:
        return route_wiley(client, doi)
    publisher = str(work.get("publisher") or f"member {member}")
    if member == MEMBER_CSHL and work.get("type") == "posted-content":
        return _manual(
            "biorxiv",
            f"https://www.biorxiv.org/content/{doi}.supplementary-material",
            "bioRxiv pages refuse scripted clients (HTTP 429/403); no scripted route",
        )
    return _manual(
        "publisher", f"https://doi.org/{doi}", f"no scripted route for {publisher}"
    )


#: Publisher routes whose manual URL is a page listing the supplementary files, and
#: the parser that reads the file links off it (also off an archived copy of it).
ARCHIVE_LISTINGS: dict[str, Callable[[str, str, str], list[tuple[str, str]]]] = {
    "springer": lambda text, doi, host: springer_esm_files(text),
    "asm": atypon_files,
    "acs": atypon_files,
    "aaas": atypon_files,
    "wiley": lambda text, doi, host: wiley_files(text, host),
}


def _archive_candidate(name: str, snap: wayback.Snapshot) -> SiCandidate:
    """The candidate that reads one Wayback capture of a supplementary file."""
    return SiCandidate(
        original_filename=name,
        source_url=snap.archive_url,
        method=RetrievalMethod.internet_archive,
        retriever=R_ARCHIVE,
        params={"url": snap.original, "timestamp": snap.timestamp},
    )


def route_archive(
    client: httpx.Client, doi: str, manual: RouteResult
) -> RouteResult | None:
    """Supplementary files listed on the Wayback capture of a blocked publisher page.

    Runs for a publisher route that ended ``manual`` on a page that lists the files
    (:data:`ARCHIVE_LISTINGS`); returns None for any other (a ``doi.org`` URL names no
    supplement). The newest HTTP 200 capture of the page is read, must name the DOI,
    and is parsed as the live page would be; each listed file is taken from its
    earliest HTTP 200 capture, and a file the archive never captured is named in
    ``unretrieved``.
    """
    parse = ARCHIVE_LISTINGS.get(manual.route)
    page = manual.manual_url
    if parse is None or page is None:
        return None
    route = "archive"
    snap = wayback.find_snapshot(client, page, newest=True)
    if snap is None:
        return RouteResult(
            route=route,
            status=RouteStatus.NOT_FOUND,
            manual_url=page,
            detail=f"the archive holds no capture of {page}",
        )
    data, _ = wayback.fetch_snapshot(client, snap, html=True)
    text = data.decode("utf-8", errors="replace")
    if doi.lower() not in text.lower():
        return RouteResult(
            route=route,
            status=RouteStatus.NOT_FOUND,
            manual_url=page,
            detail=f"capture {snap.timestamp} of {page} does not name {doi} (a stub)",
        )
    parts = urlsplit(snap.original)
    listed = parse(text, doi, f"{parts.scheme}://{parts.netloc}")
    if not listed:
        return RouteResult(
            route=route,
            status=RouteStatus.NONE_LISTED,
            manual_url=page,
            detail=f"capture {snap.timestamp} of {page} lists no file",
        )
    candidates: list[SiCandidate] = []
    unretrieved: list[str] = []
    for url, name in listed:
        file_snap = wayback.find_snapshot(client, url)
        if file_snap is None:
            unretrieved.append(f"{name} ({url}; not archived)")
        else:
            candidates.append(_archive_candidate(name, file_snap))
    return RouteResult(
        route=route,
        status=RouteStatus.FILES if candidates else RouteStatus.NOT_FOUND,
        candidates=candidates,
        unretrieved=unretrieved,
        manual_url=page,
        detail=f"capture {snap.timestamp} of {page} lists {len(listed)} files, "
        f"{len(candidates)} archived",
    )


class ArchiveIndexHost(BaseModel):
    """A journal whose supplements live in HighWire folders named by the DOI.

    Supplement files sit at ``<host><suppl_root><yyyy>/<mm>/<dd>/<folder>/<file>``,
    where the folder name is built from the DOI suffix (Genome Research:
    ``/content/suppl/2012/01/26/gr.129213.111.DC1/``; PNAS:
    ``/content/pnas/suppl/2013/10/23/1318100110.DCSupplemental/``), so the archive
    index finds them from the DOI alone.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    journal: str
    doi_prefix: str = Field(description="Lower-case DOI start, e.g. ``10.1101/gr.``.")
    host: str = Field(description="Journal host, without a leading ``www.``.")
    suppl_root: str = Field(
        default="/content/suppl/",
        description="Path the dated supplement folders sit under.",
    )
    token_prefix: str = Field(
        default="",
        description="Leading part of the DOI suffix the folder name omits "
        "(PNAS: ``pnas.``); the rest of the suffix is the token.",
    )
    folder: str = Field(
        description="Regex the folder segment must fullmatch; ``{token}`` stands for "
        "the escaped token."
    )
    tested_doi: str = Field(
        description="The DOI whose live index query verified this entry."
    )

    def token(self, doi: str) -> str:
        """The part of the DOI suffix that names the supplement folder."""
        suffix = doi.split("/", 1)[1]
        if not suffix.lower().startswith(self.token_prefix):
            raise ValueError(f"{doi} suffix does not start with {self.token_prefix!r}")
        return suffix[len(self.token_prefix) :]

    @property
    def prefix(self) -> str:
        """The CDX ``matchType=prefix`` URL: ``<host><suppl_root>``."""
        return f"{self.host}{self.suppl_root}"

    def folder_file(self, original: str, token: str) -> str | None:
        """The file name when ``original`` is a file directly in the DOI's folder.

        The host must be this journal's (``www.`` and port aside), the URL must have no
        query, and the path must be ``<suppl_root><date>/<folder>/<file>`` with the
        folder fullmatching :attr:`folder`; a URL that merely contains the token
        elsewhere, the folder page itself, and anything nested deeper are None.
        """
        parts = urlsplit(original)
        if (parts.hostname or "").removeprefix("www.") != self.host or parts.query:
            return None
        folder = self.folder.replace("{token}", re.escape(token))
        match = re.fullmatch(
            rf"{re.escape(self.suppl_root)}\d{{4}}/\d{{2}}/\d{{2}}/{folder}/([^/]+)",
            parts.path,
            flags=re.IGNORECASE,
        )
        return unquote(match.group(1)) if match else None


#: Journals whose supplement folders the archive index finds by DOI. Each entry was
#: checked with a live CDX query on 2026-12-07 against ``tested_doi`` before it went
#: in; the comment gives what the index listed. Not added because no tested paper's
#: files were listed: Science (``science.sciencemag.org``, ``/content/suppl/`` and
#: ``/content/sci/suppl/``: Li 2016 and Braberg 2020 nothing, Puchta 2016 the folder
#: page only).
ARCHIVE_INDEX_HOSTS: tuple[ArchiveIndexHost, ...] = (
    # Sharifpoor 2012: the folder page, two PDFs and the tables xlsx
    ArchiveIndexHost(
        journal="Genome Research",
        doi_prefix="10.1101/gr.",
        host="genome.cshlp.org",
        folder=r"{token}\.DC\d+",
        tested_doi="10.1101/gr.129213.111",
    ),
    # Hieronymus 2004: the folder page, three xls and one PDF
    ArchiveIndexHost(
        journal="Genes & Development",
        doi_prefix="10.1101/gad.",
        host="genesdev.cshlp.org",
        folder=r"{token}\.DC\d+",
        tested_doi="10.1101/gad.1241204",
    ),
    # Furic 2007: the folder page and seven PDFs (Melamed 2013, rna.040709.113: none)
    ArchiveIndexHost(
        journal="RNA",
        doi_prefix="10.1261/rna.",
        host="rnajournal.cshlp.org",
        folder=r"{token}\.DC\d+",
        tested_doi="10.1261/rna.720308",
    ),
    # Gibney 2013: sapp.pdf, sd01.txt, sd02.txt, sd03.xlsx; Denervaud 2013
    # (pnas.1308265110): two PDFs and four movies. /content/suppl/ holds only the
    # folder pages (and Giaever 2004's HTML page), so it is not queried.
    ArchiveIndexHost(
        journal="PNAS",
        doi_prefix="10.1073/pnas.",
        host="pnas.org",
        suppl_root="/content/pnas/suppl/",
        token_prefix="pnas.",
        folder=r"{token}\.DCSupplemental",
        tested_doi="10.1073/pnas.1318100110",
    ),
    # Cubillos 2013: 19 PDFs (155515SI, FigureS1-S11, TableS1 and S3-S8)
    ArchiveIndexHost(
        journal="GENETICS",
        doi_prefix="10.1534/genetics.",
        host="genetics.org",
        folder=r"{token}\.DC\d+",
        tested_doi="10.1534/genetics.113.155515",
    ),
    # Kofoed 2015: the folder page and two PDFs
    ArchiveIndexHost(
        journal="G3",
        doi_prefix="10.1534/g3.",
        host="g3journal.org",
        folder=r"{token}\.DC\d+",
        tested_doi="10.1534/g3.115.019174",
    ),
    # Grant 2013: two xlsx in mbc.E13-05-0264v1.DC1 (the folder carries the article
    # version). Causton 2001 (mbc.12.2.323) has no folder: only cgi/content pages.
    ArchiveIndexHost(
        journal="Molecular Biology of the Cell",
        doi_prefix="10.1091/mbc.",
        host="molbiolcell.org",
        folder=r"{token}(?:v\d+)?\.DC\d+",
        tested_doi="10.1091/mbc.E13-05-0264",
    ),
)


def archive_index_host(doi: str) -> ArchiveIndexHost | None:
    """The :data:`ARCHIVE_INDEX_HOSTS` entry whose DOI prefix the DOI starts with."""
    lower = doi.lower()
    return next(
        (h for h in ARCHIVE_INDEX_HOSTS if lower.startswith(h.doi_prefix)), None
    )


def is_supplement_file(snap: wayback.Snapshot, name: str) -> bool:
    """A file, not a page: a non-HTML extension and a non-HTML archived type."""
    suffix = Path(name).suffix.lower()
    return (
        suffix != ""
        and suffix not in wayback.HTML_SUFFIXES
        and not snap.mimetype.lower().startswith("text/html")
    )


def route_archive_index(client: httpx.Client, doi: str) -> RouteResult | None:
    """Supplement files the archive index lists under the DOI's HighWire folder.

    Runs for a DOI whose prefix is in :data:`ARCHIVE_INDEX_HOSTS` (None otherwise).
    The CDX index is asked for every URL under ``<host><suppl_root>`` containing
    the token, earliest HTTP 200 capture each; only files directly in a folder the
    entry's pattern fullmatches are kept (:meth:`ArchiveIndexHost.folder_file`,
    :func:`is_supplement_file`), and each becomes an ``internet_archive`` candidate.
    """
    entry = archive_index_host(doi)
    if entry is None:
        return None
    route = "archive_index"
    token = entry.token(doi)
    prefix = entry.prefix
    rows = wayback.list_prefix(client, prefix, token)
    candidates: list[SiCandidate] = []
    for snap in rows:
        name = entry.folder_file(snap.original, token)
        if name is not None and is_supplement_file(snap, name):
            candidates.append(_archive_candidate(name, snap))
    detail = (
        f"the archive index lists {len(candidates)} {entry.journal} supplement files "
        f"for {token} under {prefix} ({len(rows) - len(candidates)} other captures "
        "skipped)"
    )
    return RouteResult(
        route=route,
        status=RouteStatus.FILES if candidates else RouteStatus.NOT_FOUND,
        candidates=candidates,
        detail=detail,
    )


def resolve_si(client: httpx.Client, doi: str) -> Resolution:
    """Try PMC, then the publisher, then the publisher page's archived copy.

    A complete PMC answer (every listed file hosted) of the version of record ends the
    search; an author manuscript's answer does not, since its supplements can differ
    from the publisher's (Kitzman 2015: three NIHMS files in PMC, an ESM xlsx on the
    Springer page only). Otherwise the publisher route runs and its files win. When
    the publisher route is ``manual`` on a page that lists the files and PMC has none,
    :func:`route_archive` reads the page's Wayback capture, and when that yields no
    files either, :func:`route_archive_index` asks the archive index for the DOI's
    HighWire supplement folder. A partial or author-manuscript PMC answer is used only
    when none yields files.
    """
    pmcid = pmcid_for_doi(client, doi)
    pmc = route_pmc_cloud(client, pmcid)
    resolution = Resolution(doi=doi, pmcid=pmcid, routes=[pmc])
    if (
        pmc.status == RouteStatus.FILES
        and not pmc.unretrieved
        and not pmc.author_manuscript
    ):
        resolution.chosen = pmc
        return resolution
    work = crossref_work(client, doi)
    resolution.publisher = str(work.get("publisher")) if work else None
    publisher = route_publisher(client, doi, work)
    resolution.routes.append(publisher)
    if publisher.status == RouteStatus.FILES:
        resolution.chosen = publisher
        return resolution
    if publisher.status == RouteStatus.MANUAL and pmc.status != RouteStatus.FILES:
        archive = route_archive(client, doi, publisher)
        if archive is not None:
            resolution.routes.append(archive)
            if archive.status == RouteStatus.FILES:
                resolution.chosen = archive
                return resolution
        index = route_archive_index(client, doi)
        if index is not None:
            resolution.routes.append(index)
            if index.status == RouteStatus.FILES:
                resolution.chosen = index
                return resolution
    if pmc.status == RouteStatus.FILES:
        resolution.chosen = pmc
    return resolution


# -- writing into a key -----------------------------------------------------------


def _extension(name: str) -> str:
    """Lower-case extension, keeping ``.tar.gz``-style compound suffixes."""
    lower = name.lower()
    for compound in (".tar.gz", ".tar.bz2", ".tar.xz"):
        if lower.endswith(compound):
            return compound
    return Path(lower).suffix


def next_si_index(key_dir: Path, manifest: Manifest) -> int:
    """One past the largest ``si/si<N>`` index on disk or in the manifest."""
    used = [0]
    for record in manifest.files:
        if record.path.startswith("si/") and record.path.count("/") == 1:
            match = _SI_INDEX.fullmatch(record.path[3:])
            if match:
                used.append(int(match.group(1)))
    si_dir = key_dir / "si"
    if si_dir.is_dir():
        for path in si_dir.iterdir():
            match = _SI_INDEX.fullmatch(path.name)
            if match:
                used.append(int(match.group(1)))
    return max(used) + 1


def _url_key(url: str) -> str:
    """A URL without its scheme, a leading ``www.`` and a default port.

    Used to match a Wayback capture's ``original`` to the URL that was asked for.
    """
    parts = urlsplit(url)
    host = (parts.hostname or "").removeprefix("www.")
    query = f"?{parts.query}" if parts.query else ""
    return f"{host}{parts.path}{query}"


def _is_recorded(manifest: Manifest, candidate: SiCandidate) -> bool:
    """A record already holds the file this candidate's recipe retrieves.

    That includes a record of the archived copy of the candidate's URL (stored when
    the URL was dead), so a rerun does not go back to the archive for it.
    """
    return any(
        r.retrieval is not None
        and (
            (
                r.retrieval.retriever == candidate.retriever
                and r.retrieval.params == candidate.params
            )
            or (
                r.retrieval.retriever == R_ARCHIVE
                and _url_key(str(r.retrieval.params["url"]))
                == _url_key(candidate.source_url)
            )
        )
        for r in manifest.files
    )


def foreign_si(manifest: Manifest) -> list[str]:
    """SI files the key holds that this module did not capture.

    ``capture_si`` sets ``original_filename`` on every file it writes, so an SI PDF or
    data file without it came from another path (a Zotero attachment, Dryad, a hand
    retrieval). Only files directly under ``si/`` count: OCR figures under
    ``si/images/`` are outputs, not supplements.
    """
    return [
        r.path
        for r in manifest.files
        if r.role in (ROLE_SI_PDF, ROLE_SI_DATA)
        and r.original_filename is None
        and r.path.count("/") == 1
    ]


def _plan(candidates: list[SiCandidate], start: int) -> list[tuple[SiCandidate, str]]:
    """Assign ``si/si<N><ext>`` paths from ``start`` in candidate order."""
    return [
        (cand, f"si/si{start + i}{_extension(cand.original_filename)}")
        for i, cand in enumerate(candidates)
    ]


def _store(
    key_dir: Path,
    manifest: Manifest,
    cand: SiCandidate,
    rel: str,
    data: bytes,
    retrieved_at: str,
) -> SiFile:
    """Write one retrieved file at ``rel``, record it and rewrite the manifest.

    The bytes land under a hidden ``.part`` name and are renamed into place, so a
    killed run never leaves a half-written ``si<N>`` file; the manifest is rewritten
    right after, so no written file is ever unrecorded for longer than one write.
    """
    dest = key_dir / rel
    if dest.exists():
        raise FileExistsError(f"{dest} exists and is not in the manifest")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.part")
    part.write_bytes(data)
    part.rename(dest)
    digest = sha256_file(dest)
    manifest.files.append(
        ArtifactRecord(
            path=rel,
            role=_role_for(rel),
            bytes=len(data),
            sha256=digest,
            source=cand.source_url,
            original_filename=cand.original_filename,
            retrieval=RetrievalRecord(
                method=cand.method,
                source_url=cand.source_url,
                retriever=cand.retriever,
                params=cand.params,
                sha256=digest,
                retrieved_at=retrieved_at,
            ),
        )
    )
    if cand.source_url not in manifest.si_data_sources:
        manifest.si_data_sources.append(cand.source_url)
    write_manifest(key_dir, manifest)
    return SiFile(
        path=rel,
        original_filename=cand.original_filename,
        source_url=cand.source_url,
        retriever=cand.retriever,
        bytes=len(data),
        sha256=digest,
    )


def _record_ocr_outputs(key_dir: Path, manifest: Manifest, stems: list[str]) -> None:
    """Append records for the OCR outputs of ``si/<stem>.pdf`` not yet recorded.

    Roles, the ``mineru-ocr`` source and the processing record come from
    :func:`build_manifest`'s scan, so they match what a full rebuild would write.
    A stem is matched only up to a ``.`` or ``_`` boundary, so OCR'ing ``si1`` never
    records an unrecorded ``si/si10.md``.
    """
    recorded = {r.path for r in manifest.files}
    prefixes = tuple(
        prefix
        for stem in stems
        for prefix in (f"si/{stem}.", f"si/{stem}_", f"si/images/{stem}/")
    )
    scan = build_manifest(key_dir, citation_key=manifest.citation_key)
    for record in scan.files:
        if record.path in recorded:
            continue
        if record.path.startswith(prefixes):
            manifest.files.append(record)


def store_zip_member(
    key_dir: Path, manifest: Manifest, zip_rel: str, member: str, *, now: str
) -> SiFile:
    """Store one member of a recorded SI zip as the key's next ``si/si<N>.<ext>``.

    A publisher often ships every supplement in one archive (``si/si1.zip``), while a
    loader's quote audit needs the one document it quotes as a file of its own, with
    an OCR text beside it. The member is read out of the key's own stored zip, whose
    bytes are first checked against the sha256 the manifest records for it, so a
    corrupted or swapped archive raises instead of yielding a different member.

    The new record's retrieval re-runs from source: retriever
    ``torchcell.literature.retrieve.zip_member`` with the zip's recorded
    ``source_url`` and sha256 as ``url`` and ``container_sha256``, and the zip's own
    retrieval ``method`` (the method names the host the bytes come from; the zip is
    the container, not a different host). ``original_filename`` is the member name.

    Idempotent: when a record with the same retriever and params exists, it is
    returned and nothing is written.

    Args:
        key_dir: The mirror key directory.
        manifest: The key's manifest, rewritten in place on a store.
        zip_rel: Key-relative path of the recorded zip (``si/si1.zip``).
        member: Member name inside the zip (``Table_S1.pdf``).
        now: ISO timestamp recorded as ``retrieved_at``.

    Raises:
        KeyError: ``zip_rel`` is not recorded in the manifest, or ``member`` is not in
            the zip.
        ValueError: The zip record has no retrieval, or the stored zip's sha256 does
            not match its record.
    """
    container = next((r for r in manifest.files if r.path == zip_rel), None)
    if container is None:
        raise KeyError(f"{zip_rel} is not recorded in {key_dir / MANIFEST_FILENAME}")
    if container.retrieval is None or container.retrieval.source_url is None:
        raise ValueError(f"{zip_rel} has no recorded retrieval source_url")
    zip_bytes = (key_dir / zip_rel).read_bytes()
    got = hashlib.sha256(zip_bytes).hexdigest()
    if got != container.sha256:
        raise ValueError(
            f"{key_dir / zip_rel} sha256 {got} does not match its record "
            f"{container.sha256}"
        )
    url = container.retrieval.source_url
    cand = SiCandidate(
        original_filename=member,
        source_url=url,
        method=container.retrieval.method,
        retriever=R_ZIP_MEMBER,
        params={"url": url, "member": member, "container_sha256": container.sha256},
    )
    existing = next(
        (
            r
            for r in manifest.files
            if r.retrieval is not None
            and r.retrieval.retriever == cand.retriever
            and r.retrieval.params == cand.params
        ),
        None,
    )
    if existing is not None:
        return SiFile(
            path=existing.path,
            original_filename=member,
            source_url=url,
            retriever=cand.retriever,
            bytes=existing.bytes,
            sha256=existing.sha256,
        )
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        data = archive.read(member)
    rel = f"si/si{next_si_index(key_dir, manifest)}{_extension(member)}"
    return _store(key_dir, manifest, cand, rel, data, now)


def ocr_stored_pdfs(
    key_dir: Path, manifest: Manifest, rels: Sequence[str]
) -> list[str]:
    """OCR stored ``si/*.pdf`` files with :func:`ocr_pdf` and record the outputs.

    The device follows :func:`ocr_pdf` (``$MINERU_DEVICE_MODE``). Returns the
    key-relative markdown paths, in ``rels`` order.
    """
    pdfs = [key_dir / rel for rel in rels]
    written = [str(ocr_pdf(pdf).relative_to(key_dir)) for pdf in pdfs]
    _record_ocr_outputs(key_dir, manifest, [p.stem for p in pdfs])
    write_manifest(key_dir, manifest)
    return written


def recorded_si_pdfs(manifest: Manifest) -> tuple[list[str], list[str]]:
    """Recorded ``si/si<N>.pdf`` paths split by whether ``si/si<N>.md`` is recorded.

    Returns ``(pending, done)``, each in ``N`` order: ``pending`` has no recorded
    markdown, ``done`` has one. A markdown on disk that the manifest does not record
    (an OCR killed before its record was written) leaves its PDF pending.
    """
    recorded = {r.path for r in manifest.files}
    pdfs = sorted(
        (r.path for r in manifest.files if _SI_PDF.fullmatch(r.path)),
        key=lambda rel: int(rel[len("si/si") : -len(".pdf")]),
    )
    pending = [rel for rel in pdfs if f"{rel[: -len('.pdf')]}.md" not in recorded]
    done = [rel for rel in pdfs if rel not in pending]
    return pending, done


def ocr_recorded_key(root: Path, key: str, *, dry_run: bool = False) -> KeyOcrResult:
    """OCR every recorded ``si/si<N>.pdf`` of one key that has no recorded markdown.

    Each PDF's bytes are checked against its recorded sha256, then it is OCR'd with
    :func:`ocr_stored_pdfs` (``ocr_pdf`` + :func:`_record_ocr_outputs` +
    ``write_manifest``, the recording path :func:`capture_key` uses), one PDF at a
    time, so a run that dies mid-key keeps the records of the PDFs it finished and a
    rerun OCRs only the rest. A PDF whose markdown is recorded is never re-OCR'd. The
    device follows :func:`ocr_pdf` (``$MINERU_DEVICE_MODE``).

    Args:
        root: The ``torchcell-library`` directory.
        key: Citation key (mirror directory).
        dry_run: List the PDFs that would be OCR'd; OCR and write nothing.
    """
    key_dir = root / key
    manifest_path = key_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return KeyOcrResult(citation_key=key, error=f"{key}/{MANIFEST_FILENAME} absent")
    manifest = Manifest.model_validate_json(manifest_path.read_text())
    pending, done = recorded_si_pdfs(manifest)
    result = KeyOcrResult(citation_key=key, pending=pending, skipped=done)
    if dry_run:
        return result
    sha_by_path = {r.path: r.sha256 for r in manifest.files}
    try:
        for rel in pending:
            got = sha256_file(key_dir / rel)
            if got != sha_by_path[rel]:
                raise ValueError(
                    f"{key_dir / rel} sha256 {got} does not match its record "
                    f"{sha_by_path[rel]}"
                )
            result.ocr.extend(ocr_stored_pdfs(key_dir, manifest, [rel]))
    except Exception as exc:  # noqa: BLE001 -- report the key, keep the batch going
        log.exception("capture_si: OCR of recorded SI of %s failed", key)
        result.error = f"{type(exc).__name__}: {exc}"
    return result


def ocr_recorded_keys(
    requests: Sequence[KeyRequest], root: Path, *, dry_run: bool = False
) -> SiOcrReport:
    """:func:`ocr_recorded_key` over every request; a DOI with no key is an error."""
    results = []
    for request in requests:
        if request.citation_key is None:
            result = KeyOcrResult(
                citation_key=None,
                doi=request.doi,
                error="no mirror directory with this DOI",
            )
        else:
            result = ocr_recorded_key(root, request.citation_key, dry_run=dry_run)
            result.doi = request.doi
        log.info(
            "capture_si: %-48s ocr=%d skipped=%d%s",
            result.citation_key or result.doi,
            len(result.ocr),
            len(result.skipped),
            f" error={result.error}" if result.error else "",
        )
        results.append(result)
    return SiOcrReport(
        generated_at=datetime.now(UTC).isoformat(),
        mirror_root=str(root),
        dry_run=dry_run,
        results=results,
    )


def _download(
    client: httpx.Client, cand: SiCandidate
) -> tuple[bytes | None, SiCandidate, str | None]:
    """Retrieve a candidate; a dead URL is read from its Wayback capture instead.

    Returns ``(bytes, the candidate they came from, None)``, or ``(None, cand, why)``
    when nothing is stored: ``why`` is None for a host that refuses the client
    (:data:`BLOCKED_STATUS`), otherwise why neither the URL nor an archived copy
    served the file. A dead URL (:data:`DEAD_STATUS`, or no connection: DNS failure)
    is looked up in the archive's index, and its earliest HTTP 200 capture is read
    and checked by :func:`wayback.fetch_snapshot`. An archive candidate whose capture
    :func:`wayback.read_capture` rejects (an HTML stub or a redirect in place of the
    file) is not stored either, with the reason. Any other failure raises.
    """
    try:
        return RETRIEVERS[cand.retriever](**cand.params), cand, None
    except wayback.ArchivedStubError as exc:
        # an archive candidate whose capture is not the file (an HTML stub, a redirect)
        return None, cand, f"archived copy rejected: {exc}"
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in BLOCKED_STATUS:
            return None, cand, None
        if status not in DEAD_STATUS or cand.retriever == R_ARCHIVE:
            raise
        dead = f"HTTP {status}"
    except httpx.ConnectError as exc:
        if cand.retriever == R_ARCHIVE:
            raise
        dead = f"no connection: {exc}"
    snap = wayback.find_snapshot(client, cand.source_url)
    if snap is None:
        return None, cand, f"{dead}; the archive holds no capture"
    try:
        data, _ = wayback.fetch_snapshot(client, snap)
    except wayback.ArchivedStubError as exc:
        return None, cand, f"{dead}; archived copy rejected: {exc}"
    return data, _archive_candidate(cand.original_filename, snap), None


def capture_key(
    client: httpx.Client,
    root: Path,
    request: KeyRequest,
    *,
    dry_run: bool = False,
    do_ocr: bool = False,
    now: str | None = None,
) -> KeySiResult:
    """Resolve and capture the supplementary files of one mirrored key.

    Args:
        client: Discovery client (see :func:`make_client`).
        root: The ``torchcell-library`` directory.
        request: Citation key (and DOI, when the caller knows it).
        dry_run: Resolve and plan; download and write nothing.
        do_ocr: OCR each newly captured SI PDF with :func:`ocr_pdf` and record it.
        now: ISO timestamp for ``retrieved_at``; defaults to now (UTC).
    """
    key = request.citation_key
    if key is None or not (root / key / MANIFEST_FILENAME).is_file():
        detail = (
            "no mirror directory with this DOI"
            if key is None
            else f"{key}/{MANIFEST_FILENAME} absent (paper not captured yet)"
        )
        return KeySiResult(
            citation_key=key,
            doi=request.doi,
            outcome=SiOutcome.NO_MIRROR_DIR,
            detail=detail,
        )
    key_dir = root / key
    manifest = Manifest.model_validate_json((key_dir / MANIFEST_FILENAME).read_text())
    doi = request.doi or manifest.doi
    result = KeySiResult(citation_key=key, doi=doi, outcome=SiOutcome.FAILED)
    if doi is None:
        result.error = "no DOI in the request or the manifest"
        return result
    other = foreign_si(manifest)
    try:
        resolution = resolve_si(client, doi)
    except Exception as exc:  # noqa: BLE001 -- report the key, keep the batch going
        log.exception("capture_si: resolving %s (%s) failed", key, doi)
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    result.pmcid = resolution.pmcid
    result.publisher = resolution.publisher
    result.routes_tried = [f"{r.route}:{r.status}" for r in resolution.routes]
    chosen = resolution.chosen
    if chosen is None:
        last = resolution.routes[1]
        pmc = resolution.routes[0]
        if last.status == RouteStatus.NONE_LISTED and not pmc.unretrieved:
            result.outcome = SiOutcome.NONE_LISTED
            result.route = last.route
            result.detail = last.detail
            return result
        result.outcome = SiOutcome.MANUAL
        result.route = last.route
        result.manual_url = last.manual_url or f"https://doi.org/{doi}"
        details = [r.detail for r in resolution.routes if r.detail]
        if last.status == RouteStatus.NONE_LISTED:
            details.append("PMC lists files the publisher page does not")
        result.detail = "; ".join(details)
        # PMC's unretrieved files, then those the archived page lists uncaptured (an
        # unchosen publisher route lists none)
        result.unretrieved = [u for r in resolution.routes for u in r.unretrieved]
        return result

    result.route = chosen.route
    result.detail = chosen.detail
    if other:
        result.detail = (
            f"{chosen.detail or chosen.route}; the key also holds {len(other)} SI "
            f"files from another path: {other[:3]}"
        )
    result.unretrieved = list(chosen.unretrieved)
    result.manual_url = chosen.manual_url
    if result.unretrieved and result.manual_url is None:
        result.manual_url = next(
            (r.manual_url for r in resolution.routes if r.manual_url),
            f"https://doi.org/{doi}",
        )
    todo = [c for c in chosen.candidates if not _is_recorded(manifest, c)]
    result.already_recorded = len(chosen.candidates) - len(todo)
    if not todo:
        result.outcome = SiOutcome.PARTIAL if result.unretrieved else SiOutcome.PRESENT
        return result
    if dry_run:
        result.outcome = SiOutcome.WOULD_CAPTURE
        result.files = [
            SiFile(
                path=rel,
                original_filename=cand.original_filename,
                source_url=cand.source_url,
                retriever=cand.retriever,
            )
            for cand, rel in _plan(todo, next_si_index(key_dir, manifest))
        ]
        return result

    stamp = now or datetime.now(UTC).isoformat()
    index = next_si_index(key_dir, manifest)
    captured_pdfs: list[Path] = []
    archived: list[str] = []
    try:
        for cand in todo:
            data, source, why = _download(client, cand)
            if data is None:
                result.unretrieved.append(
                    f"{cand.original_filename} ({cand.source_url})"
                    if why is None
                    else f"{cand.original_filename} ({cand.source_url}; {why})"
                )
                result.manual_url = result.manual_url or cand.source_url
                continue
            digest = hashlib.sha256(data).hexdigest()
            held = next((r.path for r in manifest.files if r.sha256 == digest), None)
            if held is not None:
                result.duplicates.append(f"{cand.original_filename} = {held}")
                continue
            rel = f"si/si{index}{_extension(cand.original_filename)}"
            index += 1
            stored = _store(key_dir, manifest, source, rel, data, stamp)
            if source.retriever == R_ARCHIVE:
                stored.archive_snapshot = str(source.params["timestamp"])
                if cand.retriever != R_ARCHIVE:
                    archived.append(
                        f"{cand.original_filename} from the archived copy of "
                        f"{cand.source_url} (capture {stored.archive_snapshot})"
                    )
            result.files.append(stored)
            if rel.endswith(".pdf"):
                captured_pdfs.append(key_dir / rel)
        if archived:
            result.detail = "; ".join([*filter(None, [result.detail]), *archived])
        if chosen.route == "archive_index":
            result.detail = (
                f"{result.detail}; stored {len(result.files)} of the "
                f"{len(chosen.candidates)} listed"
            )
        if do_ocr and captured_pdfs:
            result.ocr.extend(
                ocr_stored_pdfs(
                    key_dir,
                    manifest,
                    [str(p.relative_to(key_dir)) for p in captured_pdfs],
                )
            )
    except Exception as exc:  # noqa: BLE001 -- report the key, keep the batch going
        log.exception("capture_si: capturing %s (%s) failed", key, doi)
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    if result.files:
        result.outcome = SiOutcome.PARTIAL if result.unretrieved else SiOutcome.CAPTURED
    elif result.unretrieved:
        result.outcome = SiOutcome.MANUAL
    else:
        result.outcome = SiOutcome.PRESENT  # every listed file's bytes already held
    return result


def capture_keys(
    requests: Sequence[KeyRequest],
    root: Path,
    *,
    dry_run: bool = False,
    do_ocr: bool = False,
    client: httpx.Client | None = None,
) -> SiCaptureReport:
    """:func:`capture_key` over every request, one discovery client for the run."""
    own = client is None
    http = make_client() if client is None else client
    try:
        results = []
        for request in requests:
            result = capture_key(http, root, request, dry_run=dry_run, do_ocr=do_ocr)
            log.info(
                "capture_si: %-48s %-13s %s",
                result.citation_key or result.doi,
                result.outcome,
                result.route or "",
            )
            results.append(result)
    finally:
        if own:
            http.close()
    return SiCaptureReport(
        generated_at=datetime.now(UTC).isoformat(),
        mirror_root=str(root),
        dry_run=dry_run,
        results=results,
    )


# -- request sources --------------------------------------------------------------


def requests_for_dois(root: Path, dois: Sequence[str]) -> list[KeyRequest]:
    """Map each DOI to the mirror key whose manifest records it (case-insensitive)."""
    if not dois:
        return []
    by_doi: dict[str, str] = {}
    for manifest_path in sorted(root.glob(f"*/{MANIFEST_FILENAME}")):
        if manifest_path.parent.name.startswith("_"):
            continue  # _bib and the other underscore stores are not paper keys
        manifest = Manifest.model_validate_json(manifest_path.read_text())
        if manifest.doi:
            by_doi.setdefault(manifest.doi.strip().lower(), manifest_path.parent.name)
    return [
        KeyRequest(citation_key=by_doi.get(doi.strip().lower()), doi=doi.strip())
        for doi in dois
    ]


def requests_for_collection(collection: str) -> list[KeyRequest]:
    """Every paper of a group-library Zotero collection (read-only)."""
    lib = ZoteroLibrary.from_env()
    items = _collection_items(
        lib, collection, collection_key=lib.collection_key(collection)
    )
    return [
        KeyRequest(
            citation_key=_resolve_citation_key(item),
            doi=(item["data"].get("DOI") or "").strip() or None,
        )
        for item in items
    ]


def dedupe(requests: Sequence[KeyRequest]) -> list[KeyRequest]:
    """Drop repeats of a key (a paper in two collections), keeping the first."""
    seen: set[str] = set()
    out: list[KeyRequest] = []
    for request in requests:
        ident = request.citation_key or f"doi:{request.doi}"
        if ident not in seen:
            seen.add(ident)
            out.append(request)
    return out


def write_report(report: SiCaptureReport | SiOcrReport, report_dir: Path) -> Path:
    """Write ``si_[dryrun_]<UTC stamp>.json`` (``si_ocr_...`` for an OCR pass)."""
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = "si_ocr_" if isinstance(report, SiOcrReport) else "si_"
    prefix = f"{base}dryrun_" if report.dry_run else base
    path = report_dir / f"{prefix}{stamp}.json"
    path.write_text(report.model_dump_json(indent=2))
    return path


def main(argv: list[str] | None = None) -> int:
    """Command line; the caller loads ``.env`` first. Exit 1 when a key failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("keys", nargs="*", help="Citation keys (mirror directories).")
    parser.add_argument(
        "--collection",
        action="append",
        default=[],
        metavar="NAME",
        help="Group-library Zotero collection whose papers to process; repeatable.",
    )
    parser.add_argument(
        "--doi", action="append", default=[], help="A DOI to process; repeatable."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Resolve and list; download nothing."
    )
    parser.add_argument(
        "--ocr", action="store_true", help="OCR captured SI PDFs with MinerU (GPU)."
    )
    parser.add_argument(
        "--mirror-root",
        type=Path,
        default=None,
        help="torchcell-library dir (default: $DATA_ROOT/torchcell-library).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help=f"Where the JSON report goes (default: <mirror-root>/{REPORTS_SUBDIR}).",
    )
    parser.add_argument(
        "--zip-member",
        action="append",
        default=[],
        metavar="ZIP:MEMBER",
        help="Store MEMBER of the key's recorded zip (e.g. si/si1.zip:Table_S1.pdf) "
        "as the next si/si<N> file; repeatable; needs exactly one citation key and "
        "no publisher resolution runs. With --ocr, stored PDFs are OCR'd (device "
        "from $MINERU_DEVICE_MODE).",
    )
    parser.add_argument(
        "--ocr-recorded",
        action="store_true",
        help="No publisher resolution: OCR every recorded si/si<N>.pdf of the keys "
        "that has no recorded si/si<N>.md, record the outputs, and skip the rest "
        "(device from $MINERU_DEVICE_MODE). With --dry-run, list them only.",
    )
    args = parser.parse_args(argv)
    if not (args.keys or args.collection or args.doi):
        parser.error("give citation keys, --collection or --doi")
    if args.ocr_recorded and (args.ocr or args.zip_member):
        parser.error("--ocr-recorded takes neither --ocr nor --zip-member")
    root = args.mirror_root or library_root(os.environ["DATA_ROOT"])
    if args.zip_member:
        if len(args.keys) != 1 or args.collection or args.doi or args.dry_run:
            parser.error("--zip-member takes exactly one citation key and no other")
        specs = [spec.partition(":") for spec in args.zip_member]
        for spec, (zip_rel, sep, member) in zip(args.zip_member, specs, strict=True):
            if not (zip_rel and sep and member):
                parser.error(f"--zip-member {spec!r} is not ZIP:MEMBER")
        key_dir = root / args.keys[0]
        manifest = Manifest.model_validate_json(
            (key_dir / MANIFEST_FILENAME).read_text()
        )
        stamp = datetime.now(UTC).isoformat()
        stored = [
            store_zip_member(key_dir, manifest, zip_rel, member, now=stamp)
            for zip_rel, _, member in specs
        ]
        for si in stored:
            print(f"stored {si.path} <- {si.original_filename} sha256={si.sha256}")
        if args.ocr:
            pdfs = [si.path for si in stored if si.path.endswith(".pdf")]
            for md in ocr_stored_pdfs(key_dir, manifest, pdfs):
                print(f"ocr {md} sha256={sha256_file(key_dir / md)}")
        return 0
    requests = [KeyRequest(citation_key=k) for k in args.keys]
    for collection in args.collection:
        requests.extend(requests_for_collection(collection))
    requests.extend(requests_for_dois(root, args.doi))
    if args.ocr_recorded:
        ocr_report = ocr_recorded_keys(dedupe(requests), root, dry_run=args.dry_run)
        for res in ocr_report.results:
            line = (
                f"{res.citation_key or '-'} ({res.doi}) pending={res.pending} "
                f"ocr={res.ocr} skipped={res.skipped}"
            )
            if res.error:
                line += f" error={res.error}"
            print(line)
        ocr_path = write_report(ocr_report, args.report_dir or root / REPORTS_SUBDIR)
        print(ocr_report.summary())
        print(f"report -> {ocr_path}")
        return 1 if any(r.error for r in ocr_report.results) else 0
    report = capture_keys(dedupe(requests), root, dry_run=args.dry_run, do_ocr=args.ocr)
    for result in report.results:
        line = f"{result.outcome:<13} {result.citation_key or '-'} ({result.doi})"
        if result.route:
            line += f" route={result.route}"
        if result.files:
            line += f" files={len(result.files)}"
        if result.manual_url:
            line += f" manual={result.manual_url}"
        if result.error:
            line += f" error={result.error}"
        print(line)
    path = write_report(report, args.report_dir or root / REPORTS_SUBDIR)
    print(report.summary())
    print(f"report -> {path}")
    return 1 if any(r.outcome == SiOutcome.FAILED for r in report.results) else 0
