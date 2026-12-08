# torchcell/literature/wayback.py
# [[torchcell.literature.wayback]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/wayback.py
# Test file: tests/torchcell/literature/test_wayback.py
"""Retrieval of a file the paper names from its Internet Archive (Wayback) capture.

Lab servers and journal supplement pages die: Deutschbauer 2005's
``chemogenomics.stanford.edu`` no longer resolves in DNS and Sharifpoor 2012's Genome
Research supplement answers 404, while the Wayback Machine holds both files byte for
byte (measured 2026-12-07,
``torchcell-onboarding/investigation_2026-12-07/manual_findings.md``). A capture is a
legitimate source when the URL it archives is the one the paper or the publisher names:
the stored file and its sha256 are canonical, the URL is retrieval metadata, and the
record names the capture timestamp so a rebuild reads the same capture.

Steps:

1. :func:`find_snapshot` asks the CDX index
   (``https://web.archive.org/cdx/search/cdx``) for the URL's captures that answered
   HTTP 200 and picks one: the wanted timestamp when given (it must be in the index),
   otherwise the earliest capture, the one closest to the release, or the newest when
   ``newest=True`` (a listing page, where the latest capture lists the most files).
2. :func:`fetch_snapshot` GETs ``https://web.archive.org/web/<timestamp>id_/<original>``.
   The ``id_`` form returns the archived bytes unmodified (no Wayback toolbar or link
   rewriting). Redirects are not followed: the archive answers a timestamp it holds no
   capture at with a 302 to the nearest one, which would silently be another capture.
3. :func:`validate_payload` rejects what is not the file: an empty body, an HTML page
   where a non-HTML file was expected (an error or redirect stub archived in place of
   the file), and, for binary and spreadsheet types, bytes whose leading signature is
   not the type's (``%PDF``, ``PK``, the OLE header of ``.xls``). A response with no
   ``Memento-Datetime`` header, or one naming another time, is not the capture asked
   for and is rejected too.
4. :class:`ArchivedFile` is the provenance: original URL, capture timestamp, ``id_``
   URL, retrieval method ``internet_archive``, the exact ``curl`` command, sha256,
   size, content type, the CDX digest (the base-32 SHA-1 the index lists) next to the
   base-32 SHA-1 of the bytes received, and ``retrieved_at``.
   :meth:`ArchivedFile.retrieval_record` turns it into a manifest
   :class:`~torchcell.literature.manifest.RetrievalRecord` whose retriever,
   ``torchcell.literature.retrieve.internet_archive``, re-reads the same capture.

The archive answered "Temporarily Offline" or 504 on about a third of CDX calls on
2026-12-07. :class:`ArchivePacing` spaces requests (one second apart) and retries
only those answers (HTTP 503, 504, and an archive HTML page reading "Temporarily
Offline" that carries no ``Memento-Datetime``), and a refused connection
(``httpx.ConnectError``), a bounded number of times with doubling waits, then raises
:class:`ArchiveUnavailableError`. It is the same request again,
later; it never turns to another source.

:func:`list_prefix` lists, instead of one URL's captures, every URL under a prefix
whose original contains a literal string (``matchType=prefix``, ``collapse=urlkey``,
the earliest HTTP 200 capture of each): a HighWire supplement folder found from the
DOI alone (:func:`torchcell.literature.capture_si.route_archive_index`).

Command line, for a raw-stage session (writes the file and prints the provenance)::

    python -m torchcell.literature.wayback lookup <original-url>
    python -m torchcell.literature.wayback fetch <original-url> --out <dir> \
        [--timestamp <YYYYMMDDhhmmss>] [--html]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import shlex
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlencode, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from torchcell.literature.manifest import RetrievalMethod, RetrievalRecord

ARCHIVE_HOST = "https://web.archive.org"
CDX_API = f"{ARCHIVE_HOST}/cdx/search/cdx"
#: A generic, non-browser User-Agent: no person, no address.
ARCHIVE_UA = "torchcell-literature"
R_INTERNET_ARCHIVE = "torchcell.literature.retrieve.internet_archive"
#: Statuses the archive answers when it is overloaded, retried by :class:`ArchivePacing`.
TRANSIENT_STATUS = frozenset({503, 504})
#: Errors raised instead of an answer that the same request may clear later, retried
#: by :class:`ArchivePacing` like :data:`TRANSIENT_STATUS`: archive.org refused the
#: connection outright on 2026-12-07.
TRANSIENT_ERRORS: tuple[type[httpx.HTTPError], ...] = (httpx.ConnectError,)
OFFLINE_MARKER = b"Temporarily Offline"
ARCHIVE_INTERVAL_S = 1.0
ARCHIVE_RETRIES = 4
ARCHIVE_BACKOFF_S = 10.0
CDX_FIELDS = ("timestamp", "original", "mimetype", "statuscode", "digest", "length")
_TIMESTAMP_FORMAT = "%Y%m%d%H%M%S"

#: Leading bytes a file of each type starts with. A capture of a file of one of these
#: types whose bytes start otherwise is a stub, not the file.
SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF",),
    ".xlsx": (b"PK\x03\x04",),
    ".docx": (b"PK\x03\x04",),
    ".pptx": (b"PK\x03\x04",),
    ".zip": (b"PK\x03\x04",),
    ".xls": (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",),
    ".doc": (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",),
    ".ppt": (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",),
    ".gz": (b"\x1f\x8b",),
    ".tgz": (b"\x1f\x8b",),
    ".bz2": (b"BZh",),
    ".xz": (b"\xfd7zXZ\x00",),
    ".7z": (b"7z\xbc\xaf\x27\x1c",),
    ".mat": (b"MATLAB", b"\x89HDF\r\n\x1a\n"),
    ".h5": (b"\x89HDF\r\n\x1a\n",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
}
#: Path suffixes of a URL that names a web page rather than a file.
HTML_SUFFIXES = frozenset({".html", ".htm", ".shtml", ".php", ".asp", ".aspx", ".cgi"})


class ArchiveUnavailableError(RuntimeError):
    """The archive kept answering 503/504/"Temporarily Offline" or refusing to connect."""


class NoSnapshotError(LookupError):
    """The CDX index holds no HTTP 200 capture of the URL (at the wanted timestamp)."""


class ArchivedStubError(ValueError):
    """The capture is not the file: an empty body, an HTML stub, a redirect."""


class Snapshot(BaseModel):
    """One HTTP 200 capture the CDX index lists for a URL."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(description="Capture time, YYYYMMDDhhmmss (UTC).")
    original: str = Field(description="The URL as captured (its scheme and port).")
    mimetype: str
    statuscode: str
    digest: str = Field(description="Base-32 SHA-1 of the captured payload.")
    length: str = Field(
        description="Size of the compressed archive record, not the file."
    )

    @property
    def archive_url(self) -> str:
        """The ``id_`` URL that serves this capture's bytes unmodified."""
        return id_url(self.timestamp, self.original)


class ArchivedFile(BaseModel):
    """Provenance of one file read out of a Wayback capture."""

    model_config = ConfigDict(extra="forbid")

    original_url: str = Field(description="The URL the paper or publisher names.")
    snapshot_timestamp: str = Field(description="Capture time, YYYYMMDDhhmmss (UTC).")
    archive_url: str = Field(description="The id_ URL the bytes were read from.")
    method: RetrievalMethod = RetrievalMethod.internet_archive
    retriever: str = R_INTERNET_ARCHIVE
    command: str = Field(description="The curl command that re-reads the same bytes.")
    content_type: str | None
    bytes: int
    sha256: str
    sha1_base32: str = Field(description="Base-32 SHA-1 of the bytes received.")
    cdx_digest: str | None = Field(
        default=None,
        description="Base-32 SHA-1 the CDX index lists for the capture, when it was "
        "looked up; recorded beside sha1_base32, not enforced.",
    )
    retrieved_at: str

    @property
    def snapshot_date(self) -> str:
        """The capture date, ``YYYY-MM-DD``."""
        ts = self.snapshot_timestamp
        return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"

    def retrieval_record(self) -> RetrievalRecord:
        """The manifest record whose retriever re-reads this capture."""
        return RetrievalRecord(
            method=self.method,
            source_url=self.archive_url,
            retriever=self.retriever,
            params={"url": self.original_url, "timestamp": self.snapshot_timestamp},
            sha256=self.sha256,
            retrieved_at=self.retrieved_at,
        )


def id_url(timestamp: str, original: str) -> str:
    """``https://web.archive.org/web/<timestamp>id_/<original>``."""
    if len(timestamp) != 14 or not timestamp.isdigit():
        raise ValueError(f"capture timestamp {timestamp!r} is not YYYYMMDDhhmmss")
    return f"{ARCHIVE_HOST}/web/{timestamp}id_/{original}"


def cdx_query_url(original: str) -> str:
    """The CDX query listing the URL's HTTP 200 captures as JSON rows."""
    params = {
        "url": original,
        "output": "json",
        "filter": "statuscode:200",
        "fl": ",".join(CDX_FIELDS),
    }
    return f"{CDX_API}?{urlencode(params)}"


def caseless_pattern(literal: str) -> str:
    """A regex matching ``literal`` in any letter case, for the CDX ``filter``.

    The index refuses an inline ``(?i)`` flag (HTTP 500, measured 2026-12-07), so each
    letter becomes a two-letter class (``gr`` -> ``[gG][rR]``) and everything else is
    escaped.
    """
    return "".join(
        f"[{c.lower()}{c.upper()}]" if c.lower() != c.upper() else re.escape(c)
        for c in literal
    )


def cdx_prefix_query_url(prefix: str, contains: str) -> str:
    """The CDX query listing URLs under ``prefix`` whose original contains ``contains``.

    One row per URL (``collapse=urlkey`` keeps the earliest HTTP 200 capture), so a
    supplement folder is listed from an identifier alone, without its listing page.
    ``contains`` is matched literally and ignoring case (:func:`caseless_pattern`; a
    DOI is case-insensitive while the index filter is not); the caller still checks
    where in the URL it sits.
    """
    params = [
        ("url", prefix),
        ("matchType", "prefix"),
        ("filter", f"original:.*{caseless_pattern(contains)}.*"),
        ("filter", "statuscode:200"),
        ("collapse", "urlkey"),
        ("output", "json"),
        ("fl", ",".join(CDX_FIELDS)),
    ]
    return f"{CDX_API}?{urlencode(params)}"


def curl_command(timestamp: str, original: str) -> str:
    """The ``curl`` command that reads the capture's bytes (no redirect followed)."""
    name = PurePosixPath(unquote(urlsplit(original).path)).name or "index.html"
    return shlex.join(
        [
            "curl",
            "--fail",
            "-sS",
            "-A",
            ARCHIVE_UA,
            "-o",
            name,
            id_url(timestamp, original),
        ]
    )


def _is_offline_page(resp: httpx.Response) -> bool:
    """The archive's own "Temporarily Offline" page, not a capture that says so."""
    return (
        "memento-datetime" not in resp.headers
        and resp.headers.get("content-type", "").startswith("text/html")
        and OFFLINE_MARKER in resp.content
    )


def is_transient(resp: httpx.Response) -> bool:
    """An overload answer of the archive that the same request may clear later."""
    return resp.status_code in TRANSIENT_STATUS or _is_offline_page(resp)


class ArchivePacing:
    """Spaces requests to the archive and retries its transient overload answers.

    Requests go out one at a time, at least ``interval_s`` apart. An answer
    :func:`is_transient` judges transient, or an error in :data:`TRANSIENT_ERRORS`, is
    retried after ``backoff_s`` doubling per retry; after ``retries`` retries
    :class:`ArchiveUnavailableError` is raised. Every other answer is returned to the
    caller as it came, and every other error is raised as it came.
    """

    def __init__(
        self,
        *,
        interval_s: float,
        retries: int,
        backoff_s: float,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Hold the pacing settings; ``sleep`` and ``clock`` are for tests."""
        self.interval_s = interval_s
        self.retries = retries
        self.backoff_s = backoff_s
        self.sleep = sleep
        self.clock = clock
        self._lock = threading.Lock()
        self._last: float | None = None

    def _space(self) -> None:
        if self._last is not None:
            delay = self._last + self.interval_s - self.clock()
            if delay > 0:
                self.sleep(delay)
        self._last = self.clock()

    def get(self, client: httpx.Client, url: str) -> httpx.Response:
        """GET ``url`` with the archive User-Agent, no redirect followed."""
        with self._lock:
            for retry in range(self.retries + 1):
                self._space()
                try:
                    resp = client.get(
                        url, headers={"User-Agent": ARCHIVE_UA}, follow_redirects=False
                    )
                except TRANSIENT_ERRORS as error:
                    why = f"{type(error).__name__}: {error}"
                else:
                    if not is_transient(resp):
                        return resp
                    why = f"HTTP {resp.status_code} (archive overloaded)"
                if retry < self.retries:
                    self.sleep(self.backoff_s * 2.0**retry)
        raise ArchiveUnavailableError(f"{url}: {why} after {self.retries} retries")


#: The archive, shared by every request in the process.
ARCHIVE = ArchivePacing(
    interval_s=ARCHIVE_INTERVAL_S, retries=ARCHIVE_RETRIES, backoff_s=ARCHIVE_BACKOFF_S
)


def make_client() -> httpx.Client:
    """A client for the archive (the User-Agent is set per request)."""
    return httpx.Client(timeout=httpx.Timeout(300.0, connect=60.0))


def parse_cdx(rows: list[list[str]]) -> list[Snapshot]:
    """CDX JSON rows (a header row, then one row per capture) as snapshots.

    Repeated rows (the index lists one capture once per shard that holds it) are
    kept once; the order is the index's, oldest first.
    """
    if not rows:
        return []
    header, *body = rows
    if tuple(header) != CDX_FIELDS:
        raise ValueError(f"CDX header {header} is not the requested {CDX_FIELDS}")
    out: list[Snapshot] = []
    for row in body:
        snap = Snapshot(**dict(zip(CDX_FIELDS, row, strict=True)))
        if snap not in out:
            out.append(snap)
    return out


def list_snapshots(client: httpx.Client, original: str) -> list[Snapshot]:
    """Every HTTP 200 capture of ``original`` in the CDX index, oldest first."""
    resp = ARCHIVE.get(client, cdx_query_url(original))
    resp.raise_for_status()
    if not resp.content.strip():
        return []
    return parse_cdx(resp.json())


def list_prefix(client: httpx.Client, prefix: str, contains: str) -> list[Snapshot]:
    """The earliest HTTP 200 capture of each URL :func:`cdx_prefix_query_url` lists."""
    resp = ARCHIVE.get(client, cdx_prefix_query_url(prefix, contains))
    resp.raise_for_status()
    if not resp.content.strip():
        return []
    return parse_cdx(resp.json())


def choose_snapshot(
    snapshots: list[Snapshot], timestamp: str | None = None, *, newest: bool = False
) -> Snapshot | None:
    """The capture at ``timestamp`` (None when the index lacks it), else the earliest.

    ``newest`` picks the latest capture instead of the earliest when no timestamp is
    wanted.
    """
    if timestamp is not None:
        return next((s for s in snapshots if s.timestamp == timestamp), None)
    if not snapshots:
        return None
    ordered = sorted(snapshots, key=lambda s: s.timestamp)
    return ordered[-1] if newest else ordered[0]


def find_snapshot(
    client: httpx.Client,
    original: str,
    timestamp: str | None = None,
    *,
    newest: bool = False,
) -> Snapshot | None:
    """The HTTP 200 capture of ``original`` to read, or None when there is none."""
    return choose_snapshot(list_snapshots(client, original), timestamp, newest=newest)


def expects_html(original: str) -> bool:
    """Whether the URL names a web page (an HTML suffix, no suffix, or a directory)."""
    path = urlsplit(original).path
    suffix = PurePosixPath(path).suffix.lower()
    return path.endswith("/") or suffix == "" or suffix in HTML_SUFFIXES


def _looks_like_html(data: bytes) -> bool:
    head = data[:512].lstrip().lower()
    return head.startswith((b"<!doctype html", b"<html", b"<head"))


def validate_payload(
    original: str, data: bytes, content_type: str | None, *, html: bool | None = None
) -> bytes:
    """Return ``data`` if it is the file the URL names, else raise ArchivedStubError.

    ``html`` says whether an HTML page is what the URL names; None reads it from the
    URL (:func:`expects_html`).
    """
    want_html = expects_html(original) if html is None else html
    if not data:
        raise ArchivedStubError(f"capture of {original} is empty")
    if want_html:
        return data
    if (content_type or "").lower().startswith("text/html") or _looks_like_html(data):
        raise ArchivedStubError(
            f"capture of {original} is an HTML page ({content_type}), not the file: "
            "an error or redirect stub archived in its place"
        )
    suffix = PurePosixPath(urlsplit(original).path).suffix.lower()
    signatures = SIGNATURES.get(suffix)
    if signatures is not None and not data.startswith(signatures):
        raise ArchivedStubError(
            f"capture of {original} starts with {data[:8]!r}, not a {suffix} file "
            f"(expected {signatures[0]!r})"
        )
    return data


def _memento_timestamp(resp: httpx.Response) -> str | None:
    header = resp.headers.get("memento-datetime")
    if header is None:
        return None
    return parsedate_to_datetime(header).astimezone(UTC).strftime(_TIMESTAMP_FORMAT)


def read_capture(
    client: httpx.Client, original: str, timestamp: str, *, html: bool | None = None
) -> httpx.Response:
    """GET one capture's ``id_`` URL and check it is that capture and that file.

    Raises :class:`ArchivedStubError` on a redirect (no capture at ``timestamp``), on a
    response that is not a capture (no ``Memento-Datetime``) or is another one, and on
    bytes :func:`validate_payload` rejects; ``HTTPStatusError`` on any other non-200.
    """
    url = id_url(timestamp, original)
    resp = ARCHIVE.get(client, url)
    if resp.is_redirect:
        raise ArchivedStubError(
            f"{url} redirects to {resp.headers.get('location')}: the archive holds no "
            f"capture of {original} at {timestamp}"
        )
    resp.raise_for_status()
    served = _memento_timestamp(resp)
    if served != timestamp:
        raise ArchivedStubError(
            f"{url} is not the capture at {timestamp} (Memento-Datetime {served})"
        )
    validate_payload(
        original, resp.content, resp.headers.get("content-type"), html=html
    )
    return resp


def _sha1_base32(data: bytes) -> str:
    return base64.b32encode(hashlib.sha1(data).digest()).decode("ascii")


def fetch_snapshot(
    client: httpx.Client,
    snapshot: Snapshot,
    *,
    html: bool | None = None,
    now: str | None = None,
) -> tuple[bytes, ArchivedFile]:
    """Read one capture the index listed, with its provenance record."""
    resp = read_capture(client, snapshot.original, snapshot.timestamp, html=html)
    data = resp.content
    record = ArchivedFile(
        original_url=snapshot.original,
        snapshot_timestamp=snapshot.timestamp,
        archive_url=snapshot.archive_url,
        command=curl_command(snapshot.timestamp, snapshot.original),
        content_type=resp.headers.get("content-type"),
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        sha1_base32=_sha1_base32(data),
        cdx_digest=snapshot.digest,
        retrieved_at=now or datetime.now(UTC).isoformat(),
    )
    return data, record


def retrieve_archived(
    original: str,
    timestamp: str | None = None,
    *,
    html: bool | None = None,
    client: httpx.Client | None = None,
) -> tuple[bytes, ArchivedFile]:
    """Find a capture of ``original`` in the index and read it (see module docstring).

    Raises :class:`NoSnapshotError` when the index holds no HTTP 200 capture (at
    ``timestamp``, when given).
    """
    own = client is None
    http = make_client() if client is None else client
    try:
        snap = find_snapshot(http, original, timestamp)
        if snap is None:
            at = f" at {timestamp}" if timestamp else ""
            raise NoSnapshotError(f"no HTTP 200 capture of {original}{at} in the index")
        return fetch_snapshot(http, snap, html=html)
    finally:
        if own:
            http.close()


def internet_archive(url: str, timestamp: str) -> bytes:
    """Re-read a recorded capture (the ``retrieve.internet_archive`` retriever).

    Goes to the ``id_`` URL directly, without the index: the timestamp is recorded,
    and a capture that is not at it is refused rather than followed.
    """
    with make_client() as client:
        return read_capture(client, url, timestamp).content


def main(argv: list[str] | None = None) -> int:
    """``lookup`` lists a URL's captures; ``fetch`` writes one and prints its record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lookup = sub.add_parser("lookup", help="List the URL's HTTP 200 captures.")
    lookup.add_argument("url")
    fetch = sub.add_parser("fetch", help="Write one capture's bytes; print the record.")
    fetch.add_argument("url")
    fetch.add_argument("--out", type=Path, required=True, help="Directory to write to.")
    fetch.add_argument("--timestamp", default=None, help="YYYYMMDDhhmmss capture.")
    fetch.add_argument(
        "--html", action="store_true", help="The URL names a web page (keep HTML)."
    )
    args = parser.parse_args(argv)
    if args.command == "lookup":
        with make_client() as client:
            for snap in list_snapshots(client, args.url):
                print(snap.model_dump_json())
        return 0
    data, record = retrieve_archived(
        args.url, args.timestamp, html=True if args.html else None
    )
    name = PurePosixPath(unquote(urlsplit(record.original_url).path)).name
    dest = args.out / (name or "index.html")
    if dest.exists():
        raise FileExistsError(f"{dest} exists; refusing to overwrite it")
    args.out.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(record.model_dump_json(indent=2))
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
