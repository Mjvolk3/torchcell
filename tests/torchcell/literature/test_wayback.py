# tests/torchcell/literature/test_wayback.py
# [[tests.torchcell.literature.test_wayback]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_wayback.py
"""Wayback retrieval over an in-memory HTTP transport.

The archive is a scripted ``httpx.MockTransport`` answering exact URLs (a list of
responses per URL is served in order, for the retry tests) and recording each request
with its User-Agent. ``wayback.ARCHIVE`` is replaced by an unpaced copy whose ``sleep``
records the waits it was asked for, so no test takes wall time. Expected sha256 and
base-32 SHA-1 values are computed with ``hashlib``/``base64`` on the scripted bytes;
expected URLs are spelled out literally in the archive's URL forms.
"""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

import torchcell.literature.wayback as wb
from torchcell.literature.manifest import RetrievalMethod, RetrievalRecord
from torchcell.literature.retrieve import RETRIEVERS

_REAL_CLIENT = httpx.Client
ORIG = "http://chemogenomics.stanford.edu/supplements/01yfh/files/OrfGeneData.txt"
TS = "20070627132507"
ID_URL = (
    "https://web.archive.org/web/20070627132507id_/"
    "http://chemogenomics.stanford.edu/supplements/01yfh/files/OrfGeneData.txt"
)
CDX_URL = (
    "https://web.archive.org/cdx/search/cdx?url=http%3A%2F%2Fchemogenomics.stanford.edu"
    "%2Fsupplements%2F01yfh%2Ffiles%2FOrfGeneData.txt&output=json"
    "&filter=statuscode%3A200&fl=timestamp%2Coriginal%2Cmimetype%2Cstatuscode"
    "%2Cdigest%2Clength"
)
HEADER = ["timestamp", "original", "mimetype", "statuscode", "digest", "length"]


def _memento(ts: str) -> str:
    return format_datetime(datetime.strptime(ts + "+0000", "%Y%m%d%H%M%S%z"), True)


def _capture(data: bytes, ts: str = TS, ctype: str = "text/plain") -> httpx.Response:
    return httpx.Response(
        200,
        content=data,
        headers={"content-type": ctype, "memento-datetime": _memento(ts)},
    )


def _cdx(rows: list[list[str]]) -> httpx.Response:
    return httpx.Response(200, json=[HEADER, *rows] if rows else [])


class _Archive:
    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes: dict[str, list[httpx.Response]] = {
            k: v if isinstance(v, list) else [v] for k, v in routes.items()
        }
        self.seen: list[tuple[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.seen.append((url, request.headers["user-agent"]))
        queue = self.routes[url]
        return queue.pop(0) if len(queue) > 1 else queue[0]


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(
        wb,
        "ARCHIVE",
        wb.ArchivePacing(interval_s=0.0, retries=3, backoff_s=10.0, sleep=slept.append),
    )
    return slept


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch, waits: list[float]) -> Any:
    def make(routes: dict[str, Any]) -> _Archive:
        srv = _Archive(routes)

        def factory(**kwargs: Any) -> httpx.Client:
            return _REAL_CLIENT(transport=httpx.MockTransport(srv.handler), **kwargs)

        monkeypatch.setattr(httpx, "Client", factory)
        return srv

    return make


def _sha1_b32(data: bytes) -> str:
    return base64.b32encode(hashlib.sha1(data).digest()).decode()


# -- URL forms -----------------------------------------------------------------


def test_id_url_is_the_unmodified_capture_form() -> None:
    assert wb.id_url(TS, ORIG) == ID_URL


@pytest.mark.parametrize("bad", ["2007062713250", "2007062713250x", ""])
def test_id_url_refuses_a_timestamp_that_is_not_fourteen_digits(bad: str) -> None:
    with pytest.raises(ValueError, match="is not YYYYMMDDhhmmss"):
        wb.id_url(bad, ORIG)


def test_cdx_query_asks_for_http_200_captures_as_json() -> None:
    assert wb.cdx_query_url(ORIG) == CDX_URL


def test_curl_command_reads_the_capture_without_following_redirects() -> None:
    assert wb.curl_command(TS, ORIG) == (
        f"curl --fail -sS -A torchcell-literature -o OrfGeneData.txt {ID_URL}"
    )


# -- index parsing ------------------------------------------------------------------


def test_parse_cdx_keeps_each_capture_once_in_index_order() -> None:
    row_a = [TS, ORIG, "text/plain", "200", "ABC", "1554"]
    row_b = ["20100101000000", ORIG, "text/plain", "200", "DEF", "1600"]
    snaps = wb.parse_cdx([HEADER, row_a, row_a, row_b])
    assert [(s.timestamp, s.digest) for s in snaps] == [
        (TS, "ABC"),
        ("20100101000000", "DEF"),
    ]
    assert snaps[0].archive_url == ID_URL
    assert wb.parse_cdx([]) == []


def test_parse_cdx_refuses_an_unexpected_header() -> None:
    with pytest.raises(ValueError, match="is not the requested"):
        wb.parse_cdx([["urlkey", "timestamp"], ["k", TS]])


def test_choose_snapshot_exact_earliest_and_newest() -> None:
    snaps = wb.parse_cdx(
        [
            HEADER,
            ["20200101000000", ORIG, "text/plain", "200", "B", "1"],
            ["20100101000000", ORIG, "text/plain", "200", "A", "1"],
            ["20220101000000", ORIG, "text/plain", "200", "C", "1"],
        ]
    )
    assert wb.choose_snapshot(snaps) is snaps[1]
    assert wb.choose_snapshot(snaps, newest=True) is snaps[2]
    assert wb.choose_snapshot(snaps, "20200101000000") is snaps[0]
    assert wb.choose_snapshot(snaps, "20200101000001") is None
    assert wb.choose_snapshot([]) is None


def test_an_empty_index_answer_lists_no_snapshot(archive: Any) -> None:
    archive({CDX_URL: httpx.Response(200, content=b"")})
    with httpx.Client() as client:
        assert wb.list_snapshots(client, ORIG) == []


PREFIX_CDX_URL = (
    "https://web.archive.org/cdx/search/cdx?url=genome.cshlp.org%2Fcontent%2Fsuppl%2F"
    "&matchType=prefix&filter=original%3A.%2A%5BgG%5D%5BrR%5D%5C.129213%5C.111.%2A"
    "&filter=statuscode%3A200&collapse=urlkey&output=json"
    "&fl=timestamp%2Coriginal%2Cmimetype%2Cstatuscode%2Cdigest%2Clength"
)


def test_prefix_query_escapes_the_token_and_collapses_by_url() -> None:
    assert (
        wb.cdx_prefix_query_url("genome.cshlp.org/content/suppl/", "gr.129213.111")
        == PREFIX_CDX_URL
    )


def test_caseless_pattern_classes_letters_and_escapes_the_rest() -> None:
    assert wb.caseless_pattern("mbc.E13-05-0264") == r"[mM][bB][cC]\.[eE]13\-05\-0264"
    assert wb.caseless_pattern("1318100110") == "1318100110"


def test_list_prefix_parses_one_row_per_url(archive: Any) -> None:
    folder = "https://genome.cshlp.org/content/suppl/2012/01/26/gr.129213.111.DC1"
    xlsx = f"{folder}/Tables.xlsx"
    srv = archive(
        {
            PREFIX_CDX_URL: _cdx(
                [
                    ["20220122015345", folder, "text/html", "200", "F", "4992"],
                    ["20231123121452", xlsx, "application/zip", "200", "X", "305"],
                ]
            ),
            "https://web.archive.org/cdx/search/cdx?url=x%2F&matchType=prefix"
            "&filter=original%3A.%2A%5ByY%5D.%2A&filter=statuscode%3A200&collapse=urlkey"
            "&output=json&fl=timestamp%2Coriginal%2Cmimetype%2Cstatuscode%2Cdigest"
            "%2Clength": httpx.Response(200, content=b"\n"),
        }
    )
    with httpx.Client() as client:
        snaps = wb.list_prefix(
            client, "genome.cshlp.org/content/suppl/", "gr.129213.111"
        )
        assert wb.list_prefix(client, "x/", "y") == []
    assert [(s.timestamp, s.original, s.mimetype) for s in snaps] == [
        ("20220122015345", folder, "text/html"),
        ("20231123121452", xlsx, "application/zip"),
    ]
    assert [ua for _, ua in srv.seen] == ["torchcell-literature"] * 2


# -- transient answers ---------------------------------------------------------------


OFFLINE = httpx.Response(
    200,
    content=b"<html><h1>Temporarily Offline</h1></html>",
    headers={"content-type": "text/html; charset=utf-8"},
)


def test_503_504_and_the_offline_page_are_retried_with_doubling_waits(
    archive: Any, waits: list[float]
) -> None:
    data = b"ORF\tgene\n"
    srv = archive(
        {
            CDX_URL: [
                httpx.Response(503),
                httpx.Response(504),
                OFFLINE,
                _cdx([[TS, ORIG, "text/plain", "200", "X", "9"]]),
            ],
            ID_URL: _capture(data),
        }
    )
    got, record = wb.retrieve_archived(ORIG)
    assert got == data
    assert record.snapshot_timestamp == TS
    assert waits == [10.0, 20.0, 40.0]
    assert [u for u, _ in srv.seen] == [CDX_URL] * 4 + [ID_URL]
    assert {ua for _, ua in srv.seen} == {"torchcell-literature"}


def test_retries_are_bounded_then_the_archive_is_unavailable(
    archive: Any, waits: list[float]
) -> None:
    srv = archive({CDX_URL: httpx.Response(504)})
    with pytest.raises(wb.ArchiveUnavailableError, match="HTTP 504 .* after 3 retries"):
        wb.retrieve_archived(ORIG)
    assert waits == [10.0, 20.0, 40.0]
    assert len(srv.seen) == 4


def test_a_refused_connection_is_retried_like_an_overload_answer(
    monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    """archive.org refusing the connection (2026-12-07) is retried, then bounded."""
    data = b"ORF\tgene\n"
    refusals = [2]
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == CDX_URL and refusals[0]:
            refusals[0] -= 1
            raise httpx.ConnectError("[Errno 111] Connection refused", request=request)
        if str(request.url) == CDX_URL:
            return _cdx([[TS, ORIG, "text/plain", "200", "X", "9"]])
        return _capture(data)

    def factory(**kwargs: Any) -> httpx.Client:
        return _REAL_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", factory)
    got, _ = wb.retrieve_archived(ORIG)
    assert got == data
    assert waits == [10.0, 20.0]
    assert seen == [CDX_URL] * 3 + [ID_URL]
    refusals[0] = 10
    waits.clear()
    with pytest.raises(
        wb.ArchiveUnavailableError,
        match=r"ConnectError: \[Errno 111\] Connection refused after 3 retries",
    ):
        wb.retrieve_archived(ORIG)
    assert waits == [10.0, 20.0, 40.0]


def test_other_statuses_are_not_retried(archive: Any, waits: list[float]) -> None:
    archive({CDX_URL: httpx.Response(500)})
    with pytest.raises(httpx.HTTPStatusError):
        wb.retrieve_archived(ORIG)
    assert waits == []


def test_a_capture_whose_page_says_temporarily_offline_is_not_retried(
    archive: Any, waits: list[float]
) -> None:
    page = "http://lab.example.org/status.html"
    page_id = f"https://web.archive.org/web/{TS}id_/{page}"
    body = b"<html>Our server is Temporarily Offline for maintenance</html>"
    archive({page_id: _capture(body, ctype="text/html")})
    with httpx.Client() as client:
        assert wb.read_capture(client, page, TS).content == body
    assert waits == []


# -- the capture is the file ---------------------------------------------------------


def test_a_redirect_to_another_capture_is_refused(archive: Any) -> None:
    other = ID_URL.replace(TS, "20070627132411")
    archive({ID_URL: httpx.Response(302, headers={"location": other})})
    with (
        httpx.Client() as client,
        pytest.raises(wb.ArchivedStubError, match="holds no capture"),
    ):
        wb.read_capture(client, ORIG, TS)


def test_a_response_with_another_or_no_memento_time_is_refused(archive: Any) -> None:
    archive(
        {
            ID_URL: [
                _capture(b"data", ts="20070627132411"),
                httpx.Response(200, content=b"data"),
            ]
        }
    )
    with httpx.Client() as client:
        with pytest.raises(wb.ArchivedStubError, match="Memento-Datetime 2007062713"):
            wb.read_capture(client, ORIG, TS)
        with pytest.raises(wb.ArchivedStubError, match="Memento-Datetime None"):
            wb.read_capture(client, ORIG, TS)


@pytest.mark.parametrize(
    ("url", "data", "ctype", "match"),
    [
        ("http://h/t.xlsx", b"", "application/octet-stream", "is empty"),
        ("http://h/t.xlsx", b"PK\x03\x04", "text/html", "is an HTML page"),
        ("http://h/t.txt", b"  <!DOCTYPE html><title>404", "text/plain", "HTML page"),
        ("http://h/t.xls", b"PK\x03\x04", "application/vnd.ms-excel", "not a .xls"),
        ("http://h/t.pdf", b"<?xml?>", "application/pdf", "not a .pdf"),
    ],
)
def test_validate_payload_rejects_stubs(
    url: str, data: bytes, ctype: str, match: str
) -> None:
    with pytest.raises(wb.ArchivedStubError, match=match):
        wb.validate_payload(url, data, ctype)


@pytest.mark.parametrize(
    ("url", "data", "ctype", "html"),
    [
        ("http://h/t.xlsx", b"PK\x03\x04rest", "application/vnd.openxml", None),
        ("http://h/t.xls", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1x", "text/plain", None),
        ("http://h/t.mat", b"MATLAB 5.0 MAT-file", "text/plain", None),
        ("http://h/data.txt", b"ORF\tscore\n", "text/plain", None),
        ("http://h/dir/", b"<html>index</html>", "text/html", None),
        ("http://h/index.html", b"<html>x</html>", "text/html", None),
        ("http://h/doi/full/10.1/x.3927", b"<html>x</html>", "text/html", True),
    ],
)
def test_validate_payload_accepts_the_file(
    url: str, data: bytes, ctype: str, html: bool | None
) -> None:
    assert wb.validate_payload(url, data, ctype, html=html) == data


def test_an_html_stub_in_place_of_a_spreadsheet_is_not_returned(archive: Any) -> None:
    orig = "https://genome.cshlp.org/content/suppl/2012/01/26/gr.1.DC1/Tables.xlsx"
    ts = "20231123121452"
    cdx = wb.cdx_query_url(orig)
    archive(
        {
            cdx: _cdx([[ts, orig, "text/html", "200", "D", "1"]]),
            wb.id_url(ts, orig): _capture(
                b"<!DOCTYPE html><html>Moved</html>", ts=ts, ctype="text/html"
            ),
        }
    )
    with pytest.raises(wb.ArchivedStubError, match="not the file"):
        wb.retrieve_archived(orig)


# -- provenance ------------------------------------------------------------------------


def test_retrieve_archived_returns_bytes_and_the_provenance_record(
    archive: Any,
) -> None:
    data = b"ORF\tgene\tscore\nYAL001C\tTFC3\t0.1\n"
    archive(
        {
            CDX_URL: _cdx(
                [
                    ["20100101000000", ORIG, "text/plain", "200", "LATER", "9"],
                    [TS, ORIG, "text/plain", "200", _sha1_b32(data), "9"],
                ]
            ),
            ID_URL: _capture(data),
        }
    )
    got, record = wb.retrieve_archived(ORIG)
    assert got == data
    dumped = record.model_dump()
    retrieved_at = dumped.pop("retrieved_at")
    assert datetime.fromisoformat(retrieved_at).tzinfo is not None
    assert dumped == {
        "original_url": ORIG,
        "snapshot_timestamp": TS,
        "archive_url": ID_URL,
        "method": RetrievalMethod.internet_archive,
        "retriever": "torchcell.literature.retrieve.internet_archive",
        "command": f"curl --fail -sS -A torchcell-literature -o OrfGeneData.txt {ID_URL}",
        "content_type": "text/plain",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "sha1_base32": _sha1_b32(data),
        "cdx_digest": _sha1_b32(data),
    }
    assert record.snapshot_date == "2007-06-27"
    assert record.retrieval_record() == RetrievalRecord(
        method=RetrievalMethod.internet_archive,
        source_url=ID_URL,
        retriever="torchcell.literature.retrieve.internet_archive",
        params={"url": ORIG, "timestamp": TS},
        sha256=hashlib.sha256(data).hexdigest(),
        retrieved_at=retrieved_at,
    )


def test_a_wanted_timestamp_must_be_in_the_index(archive: Any) -> None:
    srv = archive({CDX_URL: _cdx([[TS, ORIG, "text/plain", "200", "X", "9"]])})
    with pytest.raises(wb.NoSnapshotError, match="at 20990101000000"):
        wb.retrieve_archived(ORIG, "20990101000000")
    assert [u for u, _ in srv.seen] == [CDX_URL]


def test_no_capture_is_no_snapshot(archive: Any) -> None:
    archive({CDX_URL: _cdx([])})
    with pytest.raises(wb.NoSnapshotError, match="no HTTP 200 capture"):
        wb.retrieve_archived(ORIG)


def test_the_registered_retriever_reads_the_recorded_capture_without_the_index(
    archive: Any,
) -> None:
    srv = archive({ID_URL: _capture(b"bytes")})
    retriever = RETRIEVERS["torchcell.literature.retrieve.internet_archive"]
    assert retriever(url=ORIG, timestamp=TS) == b"bytes"
    assert srv.seen == [(ID_URL, "torchcell-literature")]


def test_main_fetch_writes_the_file_prints_the_record_and_never_overwrites(
    archive: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = b"ORF\tgene\n"
    archive(
        {
            CDX_URL: _cdx([[TS, ORIG, "text/plain", "200", "X", "9"]]),
            ID_URL: _capture(data),
        }
    )
    out = tmp_path / "out"
    assert wb.main(["fetch", ORIG, "--out", str(out)]) == 0
    assert (out / "OrfGeneData.txt").read_bytes() == data
    printed = capsys.readouterr().out
    record = json.loads(printed[: printed.rindex("}") + 1])
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["snapshot_timestamp"] == TS
    with pytest.raises(FileExistsError):
        wb.main(["fetch", ORIG, "--out", str(out)])
