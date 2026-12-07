# tests/torchcell/literature/test_capture_si.py
# [[tests.torchcell.literature.test_capture_si]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_capture_si.py
"""Supplementary-file capture over an in-memory HTTP transport.

Fixture: ``httpx.Client`` is replaced (``monkeypatch.setattr(httpx, "Client", ...)``)
by a factory that builds the real client on an ``httpx.MockTransport``, so both the
discovery client (``capture_si.make_client``) and the retrievers
(``retrieve._get``) talk to one scripted server that answers ``(method, url)`` pairs
and records every request. An unscripted request raises ``KeyError`` in the handler,
which the capture reports as ``failed``; nothing leaves the process.

Mirror keys are built under ``tmp_path`` with a real ``manifest.json``. Expected
sha256 values are computed with ``hashlib`` on the scripted bytes (the independent
oracle); expected URLs are spelled out literally from the publishers' URL patterns.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

import torchcell.literature.capture_si as cs
import torchcell.literature.wayback as wb
from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
    _role_for,
    write_manifest,
)
from torchcell.literature.retrieve import RETRIEVERS

_REAL_CLIENT = httpx.Client
NOW = "2026-10-07T00:00:00+00:00"
S3 = "https://pmc-oa-opendata.s3.amazonaws.com"


class _Server:
    def __init__(self, routes: dict[tuple[str, str], httpx.Response]) -> None:
        self.routes = routes
        self.seen: list[tuple[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        key = (request.method, str(request.url))
        self.seen.append(key)
        return self.routes[key]


@pytest.fixture(autouse=True)
def unpaced_idconv(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ID converter without spacing or real sleeps, so tests take no wall time."""
    monkeypatch.setattr(
        cs,
        "IDCONV",
        cs.PacedHost(
            interval_s=0.0, retries=0, backoff_s=0.0, max_wait_s=0.0, sleep=_no_sleep
        ),
    )


def _no_sleep(seconds: float) -> None:
    raise AssertionError(f"unexpected sleep of {seconds} s")


@pytest.fixture(autouse=True)
def unpaced_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Wayback client without spacing, retries or real sleeps."""
    monkeypatch.setattr(
        wb,
        "ARCHIVE",
        wb.ArchivePacing(interval_s=0.0, retries=0, backoff_s=0.0, sleep=_no_sleep),
    )


def _cdx(
    url: str, rows: list[tuple[str, str]], mimetype: str = "text/plain"
) -> tuple[tuple[str, str], httpx.Response]:
    """The CDX answer for ``url``: ``(timestamp, original)`` captures."""
    body: list[list[str]] = []
    if rows:
        body = [list(wb.CDX_FIELDS)] + [
            [ts, orig, mimetype, "200", "DIGEST", "1"] for ts, orig in rows
        ]
    return ("GET", wb.cdx_query_url(url)), httpx.Response(200, json=body)


def _capture(
    ts: str, orig: str, data: bytes, ctype: str = "application/octet-stream"
) -> tuple[tuple[str, str], httpx.Response]:
    """One ``id_`` capture answer, with the Memento-Datetime the archive sends."""
    when = datetime.strptime(ts, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    return ("GET", wb.id_url(ts, orig)), httpx.Response(
        200,
        content=data,
        headers={
            "content-type": ctype,
            "memento-datetime": format_datetime(when, True),
        },
    )


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Any:
    def make(routes: dict[tuple[str, str], httpx.Response]) -> _Server:
        srv = _Server(routes)

        def factory(**kwargs: Any) -> httpx.Client:
            return _REAL_CLIENT(transport=httpx.MockTransport(srv.handler), **kwargs)

        monkeypatch.setattr(httpx, "Client", factory)
        return srv

    return make


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _key(
    root: Path, key: str, doi: str, extra: list[ArtifactRecord] | None = None
) -> Path:
    """A mirrored key: ``paper.pdf`` plus a manifest recording it (and ``extra``)."""
    key_dir = root / key
    key_dir.mkdir(parents=True)
    (key_dir / "paper.pdf").write_bytes(b"%PDF paper")
    files = [
        ArtifactRecord(
            path="paper.pdf",
            role="paper_pdf",
            bytes=10,
            sha256=_sha(b"%PDF paper"),
            source="zotero:attachment:A1",
        ),
        *(extra or []),
    ]
    write_manifest(key_dir, Manifest(citation_key=key, doi=doi, files=files))
    return key_dir


def _idconv(
    doi_quoted: str, pmcid: str | None
) -> tuple[tuple[str, str], httpx.Response]:
    url = (
        "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
        f"?ids={doi_quoted}&format=json&tool=torchcell"
    )
    record: dict[str, Any] = {"requested-id": "x"}
    if pmcid:
        record["pmcid"] = pmcid
    return ("GET", url), httpx.Response(200, json={"records": [record]})


def _listing(prefix: str, keys: list[str]) -> tuple[tuple[str, str], httpx.Response]:
    contents = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
    body = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>false</IsTruncated>{contents}</ListBucketResult>"
    )
    return ("GET", f"{S3}/?list-type=2&prefix={prefix}"), httpx.Response(200, text=body)


JATS = b"""<?xml version="1.0"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>
<supplementary-material id="S1"><media xlink:href="tab_s1.xlsx"/>
  <caption><p>See <ext-link xlink:href="GSE1">GSE1</ext-link></p></caption>
</supplementary-material>
<supplementary-material id="S2"><inline-supplementary-material xlink:href="fig_s1.pdf"/>
  <license xlink:href="https://creativecommons.org/licenses/by/4.0/"/>
</supplementary-material>
<supplementary-material id="S3" xlink:href="data_s1.csv"/>
<sec sec-type="supplementary-material"><media xlink:href="movie_s1.mp4"/></sec>
</body></article>"""


def test_jats_supplementary_hrefs_takes_media_not_links() -> None:
    assert cs.jats_supplementary_hrefs(JATS) == [
        "tab_s1.xlsx",
        "fig_s1.pdf",
        "data_s1.csv",
        "movie_s1.mp4",
    ]


def _pmc_routes(
    hosted: dict[str, bytes], listed_xml: bytes
) -> dict[tuple[str, str], httpx.Response]:
    """The ID converter, PMC9.1 listing, XML and objects for DOI 10.1000/abc."""
    names = ["PMC9.1/PMC9.1.xml", *(f"PMC9.1/{n}" for n in hosted)]
    routes = dict([_idconv("10.1000%2Fabc", "PMC9"), _listing("PMC9.", names)])
    routes[("GET", f"{S3}/PMC9.1/PMC9.1.xml")] = httpx.Response(200, content=listed_xml)
    for name, data in hosted.items():
        routes[("GET", f"{S3}/PMC9.1/{name}")] = httpx.Response(200, content=data)
    return routes


TWO_FILES_XML = b"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
<supplementary-material><media xlink:href="mmc1.pdf"/></supplementary-material>
<supplementary-material><media xlink:href="mmc2.xlsx"/></supplementary-material>
<supplementary-material><media xlink:href="mmc3.docx"/></supplementary-material>
</article>"""


def test_capture_continues_numbering_and_records_provenance(
    server: Any, tmp_path: Path
) -> None:
    """mmc1 is already recorded as si1.pdf; a stray si2 is on disk -> si3, si4."""
    recorded = ArtifactRecord(
        path="si/si1.pdf",
        role="si_pdf",
        bytes=4,
        sha256=_sha(b"%PDF"),
        source=f"{S3}/PMC9.1/mmc1.pdf",
        original_filename="mmc1.pdf",
        retrieval=RetrievalRecord(
            method=RetrievalMethod.pmc_cloud,
            source_url=f"{S3}/PMC9.1/mmc1.pdf",
            retriever="torchcell.literature.retrieve.pmc_cloud_object",
            params={"key": "PMC9.1/mmc1.pdf"},
            sha256=_sha(b"%PDF"),
            retrieved_at="2026-01-01",
        ),
    )
    key_dir = _key(tmp_path, "smith2020", "10.1000/abc", [recorded])
    (key_dir / "si").mkdir()
    (key_dir / "si" / "si1.pdf").write_bytes(b"%PDF")
    (key_dir / "si" / "si2_middle.json").write_text("{}")
    srv = server(
        _pmc_routes(
            {"mmc1.pdf": b"%PDF", "mmc2.xlsx": b"PK xlsx", "mmc3.docx": b"PK docx"},
            TWO_FILES_XML,
        )
    )
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="smith2020"), now=NOW
    )
    assert result.outcome == cs.SiOutcome.CAPTURED
    assert result.route == "pmc_cloud"
    assert result.pmcid == "PMC9"
    assert result.already_recorded == 1
    assert [(f.path, f.original_filename, f.sha256) for f in result.files] == [
        ("si/si3.xlsx", "mmc2.xlsx", _sha(b"PK xlsx")),
        ("si/si4.docx", "mmc3.docx", _sha(b"PK docx")),
    ]
    assert (key_dir / "si" / "si3.xlsx").read_bytes() == b"PK xlsx"
    assert (key_dir / "si" / "si4.docx").read_bytes() == b"PK docx"
    assert ("GET", f"{S3}/PMC9.1/mmc1.pdf") not in srv.seen
    manifest = json.loads((key_dir / "manifest.json").read_text())
    assert manifest["files"][-1] == {
        "path": "si/si4.docx",
        "role": "si_data",
        "bytes": 7,
        "sha256": _sha(b"PK docx"),
        "source": f"{S3}/PMC9.1/mmc3.docx",
        "zotero_md5": None,
        "original_filename": "mmc3.docx",
        "retrieval": {
            "method": "pmc_cloud",
            "source_url": f"{S3}/PMC9.1/mmc3.docx",
            "retriever": "torchcell.literature.retrieve.pmc_cloud_object",
            "params": {"key": "PMC9.1/mmc3.docx"},
            "sha256": _sha(b"PK docx"),
            "retrieved_at": NOW,
            "last_check": None,
        },
        "processing": None,
    }
    assert manifest["si_data_sources"] == [
        f"{S3}/PMC9.1/mmc2.xlsx",
        f"{S3}/PMC9.1/mmc3.docx",
    ]
    # the paper record, written without original_filename, still omits the key
    assert "original_filename" not in manifest["files"][0]


def test_rerun_downloads_nothing_and_leaves_manifest_unchanged(
    server: Any, tmp_path: Path
) -> None:
    key_dir = _key(tmp_path, "smith2020", "10.1000/abc")
    srv = server(
        _pmc_routes(
            {"mmc1.pdf": b"%PDF", "mmc2.xlsx": b"PK xlsx", "mmc3.docx": b"PK docx"},
            TWO_FILES_XML,
        )
    )
    request = cs.KeyRequest(citation_key="smith2020")
    first = cs.capture_key(cs.make_client(), tmp_path, request, now=NOW)
    assert first.outcome == cs.SiOutcome.CAPTURED
    assert [f.path for f in first.files] == ["si/si1.pdf", "si/si2.xlsx", "si/si3.docx"]
    before = (key_dir / "manifest.json").read_bytes()
    srv.seen.clear()
    second = cs.capture_key(cs.make_client(), tmp_path, request, now="2027-01-01")
    assert second.outcome == cs.SiOutcome.PRESENT
    assert second.already_recorded == 3
    assert second.files == []
    assert (key_dir / "manifest.json").read_bytes() == before
    object_gets = [u for m, u in srv.seen if u.startswith(f"{S3}/PMC9.1/mmc")]
    assert object_gets == []
    assert sorted(p.name for p in (key_dir / "si").iterdir()) == [
        "si1.pdf",
        "si2.xlsx",
        "si3.docx",
    ]


def test_dry_run_plans_paths_and_writes_nothing(server: Any, tmp_path: Path) -> None:
    key_dir = _key(tmp_path, "smith2020", "10.1000/abc")
    before = (key_dir / "manifest.json").read_bytes()
    srv = server(
        _pmc_routes(
            {"mmc1.pdf": b"%PDF", "mmc2.xlsx": b"PK xlsx", "mmc3.docx": b"PK docx"},
            TWO_FILES_XML,
        )
    )
    result = cs.capture_key(
        cs.make_client(),
        tmp_path,
        cs.KeyRequest(citation_key="smith2020"),
        dry_run=True,
    )
    assert result.outcome == cs.SiOutcome.WOULD_CAPTURE
    assert [(f.path, f.source_url, f.sha256) for f in result.files] == [
        ("si/si1.pdf", f"{S3}/PMC9.1/mmc1.pdf", None),
        ("si/si2.xlsx", f"{S3}/PMC9.1/mmc2.xlsx", None),
        ("si/si3.docx", f"{S3}/PMC9.1/mmc3.docx", None),
    ]
    assert not (key_dir / "si").exists()
    assert (key_dir / "manifest.json").read_bytes() == before
    assert [u for _, u in srv.seen if "/mmc" in u] == []


def _no_pmc(doi_quoted: str) -> dict[tuple[str, str], httpx.Response]:
    return dict([_idconv(doi_quoted, None)])


def _crossref(
    doi: str, message: dict[str, Any]
) -> tuple[tuple[str, str], httpx.Response]:
    return ("GET", f"https://api.crossref.org/works/{doi}"), httpx.Response(
        200, json={"message": message}
    )


def test_blocked_publisher_page_becomes_manual_with_url(
    server: Any, tmp_path: Path
) -> None:
    doi = "10.1128/aem.01665-20"
    key_dir = _key(tmp_path, "thompson2020", doi)
    before = (key_dir / "manifest.json").read_bytes()
    page = f"https://journals.asm.org/doi/suppl/{doi}"
    routes = _no_pmc("10.1128%2Faem.01665-20")
    routes.update(
        [
            _crossref(doi, {"member": "235", "publisher": "ASM"}),
            (("GET", page), httpx.Response(403, text="Just a moment...")),
            _cdx(page, []),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="thompson2020")
    )
    assert result.outcome == cs.SiOutcome.MANUAL
    assert result.route == "asm"
    assert result.manual_url == page
    assert result.routes_tried == [
        "pmc_cloud:not_found",
        "asm:manual",
        "archive:not_found",
    ]
    assert result.detail == (
        f"DOI has no PMCID; HTTP 403 from {page}; "
        f"the archive holds no capture of {page}"
    )
    assert not (key_dir / "si").exists()
    assert (key_dir / "manifest.json").read_bytes() == before


def test_atypon_page_that_loads_is_parsed(server: Any, tmp_path: Path) -> None:
    doi = "10.1021/acssynbio.8b00429"
    _key(tmp_path, "acs2018", doi)
    page = f"https://pubs.acs.org/doi/suppl/{doi}"
    f1 = f"https://pubs.acs.org/doi/suppl/{doi}/suppl_file/sb8b00429_si_001.pdf"
    body = (
        f'<a href="/doi/suppl/{doi}/suppl_file/sb8b00429_si_001.pdf">SI</a>'
        f'<a href="/doi/suppl/{doi}/suppl_file/sb8b00429_si_001.pdf">again</a>'
    )
    routes = _no_pmc("10.1021%2Facssynbio.8b00429")
    routes.update(
        [
            _crossref(doi, {"member": "316", "publisher": "ACS"}),
            (("GET", page), httpx.Response(200, text=body)),
            (("GET", f1), httpx.Response(200, content=b"%PDF acs")),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="acs2018"), now=NOW
    )
    assert result.outcome == cs.SiOutcome.CAPTURED
    assert [(f.path, f.original_filename, f.retriever) for f in result.files] == [
        (
            "si/si1.pdf",
            "sb8b00429_si_001.pdf",
            "torchcell.literature.retrieve.direct_url",
        )
    ]


def _springer_page(doi: str, names: list[str]) -> str:
    art = "art%3A" + doi.replace("/", "%2F")
    links = "".join(
        f'<a href="https://media.springernature.com/original/springer-static/esm/'
        f'{art}/MediaObjects/{n}">x</a>'
        for n in names
    )
    return f'<meta name="citation_doi" content="{doi}"/>{links}'


def test_pmc_lists_none_then_springer_supplies_files(
    server: Any, tmp_path: Path
) -> None:
    """Measured case (sameith 2015): PMC JATS lists no SI, the ESM page lists 4."""
    doi = "10.1186/s1"
    _key(tmp_path, "bmc2015", doi)
    esm = "https://static-content.springer.com/esm/art%3A10.1186%2Fs1/MediaObjects/"
    routes = dict(
        [
            _idconv("10.1186%2Fs1", "PMC5"),
            _listing("PMC5.", ["PMC5.1/PMC5.1.xml"]),
            _crossref(doi, {"member": "297", "publisher": "Springer"}),
        ]
    )
    routes[("GET", f"{S3}/PMC5.1/PMC5.1.xml")] = httpx.Response(
        200, content=b"<article/>"
    )
    routes[("GET", f"https://link.springer.com/article/{doi}")] = httpx.Response(
        200, text=_springer_page(doi, ["1_MOESM1_ESM.xlsx", "1_MOESM2_ESM.pdf"])
    )
    routes[("GET", esm + "1_MOESM1_ESM.xlsx")] = httpx.Response(200, content=b"PK")
    routes[("GET", esm + "1_MOESM2_ESM.pdf")] = httpx.Response(403)
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="bmc2015"), now=NOW
    )
    assert result.routes_tried == ["pmc_cloud:none_listed", "springer:files"]
    # the 403 on one ESM download leaves the key partial, named with its URL
    assert result.outcome == cs.SiOutcome.PARTIAL
    assert [(f.path, f.source_url) for f in result.files] == [
        ("si/si1.xlsx", esm + "1_MOESM1_ESM.xlsx")
    ]
    assert result.unretrieved == [f"1_MOESM2_ESM.pdf ({esm}1_MOESM2_ESM.pdf)"]
    assert result.manual_url == esm + "1_MOESM2_ESM.pdf"


def test_springer_challenge_page_is_manual(server: Any, tmp_path: Path) -> None:
    doi = "10.1038/nmeth.1"
    _key(tmp_path, "nat2008", doi)
    page = f"https://link.springer.com/article/{doi}"
    routes = _no_pmc("10.1038%2Fnmeth.1")
    routes.update(
        [
            _crossref(doi, {"member": "297"}),
            (("GET", page), httpx.Response(200, text="<html>_fs-ch challenge</html>")),
            _cdx(page, []),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="nat2008")
    )
    assert result.outcome == cs.SiOutcome.MANUAL
    assert result.manual_url == page
    assert result.detail == (
        f"DOI has no PMCID; HTTP 200 from {page}; "
        f"the archive holds no capture of {page}"
    )


def test_elsevier_probe_stops_after_two_misses_and_names_the_hole(server: Any) -> None:
    pii = "S0000000000000001"
    base = f"https://ars.els-cdn.com/content/image/1-s2.0-{pii}-"
    present = {base + "mmc1.pdf", base + "mmc3.xlsx"}

    srv = server({})

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        srv.seen.append((request.method, url))
        assert request.method == "HEAD"
        return httpx.Response(200 if url in present else 404)

    srv.handler = handler
    route = cs.route_elsevier(
        cs.make_client(), "10.1016/x", {"alternative-id": ["S0000-0000(00)00000-1"]}
    )
    assert route.status == cs.RouteStatus.FILES
    assert [(c.original_filename, c.params) for c in route.candidates] == [
        ("mmc1.pdf", {"pii": pii, "filename": "mmc1.pdf"}),
        ("mmc3.xlsx", {"pii": pii, "filename": "mmc3.xlsx"}),
    ]
    assert route.unretrieved == ["mmc2 (no file under a probed extension)"]
    assert (
        route.manual_url == f"https://www.sciencedirect.com/science/article/pii/{pii}"
    )
    n_ext = len(cs.ELSEVIER_EXTENSIONS)
    # mmc1 hits on its first extension, mmc2 misses every one, mmc3 hits on its
    # second (xlsx), then mmc4 and mmc5 miss every one and end the probe.
    assert len(srv.seen) == 1 + n_ext + 2 + n_ext + n_ext


def test_plos_route_names_files_from_the_redirect(server: Any) -> None:
    doi = "10.1371/journal.pgen.1"
    xml = (
        b'<article xmlns:xlink="http://www.w3.org/1999/xlink">'
        b'<supplementary-material mimetype="image" '
        b'xlink:href="info:doi/10.1371/journal.pgen.1.s001"/></article>'
    )
    file_url = (
        "https://journals.plos.org/plosgenetics/article/file"
        "?id=10.1371/journal.pgen.1.s001&type=supplementary"
    )
    server(
        {
            (
                "GET",
                "https://journals.plos.org/plosgenetics/article/file"
                f"?id={doi}&type=manuscript",
            ): httpx.Response(200, content=xml),
            ("HEAD", file_url): httpx.Response(
                302,
                headers={
                    "location": "https://storage.googleapis.com/c/10.1371/"
                    "journal.pgen.1/1/pgen.1.s001.tif?X-Goog-Signature=abc"
                },
            ),
        }
    )
    route = cs.route_plos(cs.make_client(), doi)
    assert route.status == cs.RouteStatus.FILES
    assert [c.model_dump() for c in route.candidates] == [
        {
            "original_filename": "pgen.1.s001.tif",
            "source_url": file_url,
            "method": RetrievalMethod.direct_url,
            "retriever": "torchcell.literature.retrieve.plos_supplementary",
            "params": {
                "journal": "plosgenetics",
                "object_doi": "10.1371/journal.pgen.1.s001",
            },
        }
    ]


def test_publisher_with_no_route_and_unknown_doi_are_manual(server: Any) -> None:
    server({})
    client = cs.make_client()
    oup = cs.route_publisher(
        client, "10.1093/nar/x", {"member": "286", "publisher": "OUP"}
    )
    assert (oup.status, oup.manual_url, oup.detail) == (
        cs.RouteStatus.MANUAL,
        "https://doi.org/10.1093/nar/x",
        "no scripted route for OUP",
    )
    missing = cs.route_publisher(client, "10.9/none", None)
    assert (missing.route, missing.manual_url) == (
        "crossref",
        "https://doi.org/10.9/none",
    )


def test_a_zotero_si_attachment_no_longer_stops_the_publisher_capture(
    server: Any, tmp_path: Path
) -> None:
    """Breslow 2008: si1.pdf is a Zotero attachment; the ESM files are still fetched.

    One ESM file is byte-identical to the attachment and is not stored twice; the
    attachment is never overwritten, and new files continue the numbering.
    """
    doi = "10.1038/nmeth.1234"
    zotero_pdf = b"%PDF author manuscript"
    zotero_si = ArtifactRecord(
        path="si/si1.pdf",
        role="si_pdf",
        bytes=len(zotero_pdf),
        sha256=_sha(zotero_pdf),
        source="zotero:attachment:A2",
    )
    key_dir = _key(tmp_path, "breslow2008", doi, [zotero_si])
    (key_dir / "si").mkdir()
    (key_dir / "si" / "si1.pdf").write_bytes(zotero_pdf)
    esm = (
        "https://static-content.springer.com/esm/art%3A10.1038%2Fnmeth.1234/"
        "MediaObjects/"
    )
    names = [
        "41592_2008_BFnmeth1234_MOESM296_ESM.pdf",
        "41592_2008_BFnmeth1234_MOESM297_ESM.xls",
        "41592_2008_BFnmeth1234_MOESM298_ESM.pdf",
    ]
    routes = _no_pmc("10.1038%2Fnmeth.1234")
    routes.update(
        [
            _crossref(doi, {"member": "297", "publisher": "Springer"}),
            (
                ("GET", f"https://link.springer.com/article/{doi}"),
                httpx.Response(200, text=_springer_page(doi, names)),
            ),
            (("GET", esm + names[0]), httpx.Response(200, content=b"%PDF methods")),
            (("GET", esm + names[1]), httpx.Response(200, content=b"\xd0\xcf xls")),
            (("GET", esm + names[2]), httpx.Response(200, content=zotero_pdf)),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="breslow2008"), now=NOW
    )
    assert result.outcome == cs.SiOutcome.CAPTURED
    assert result.route == "springer"
    assert [(f.path, f.original_filename) for f in result.files] == [
        ("si/si2.pdf", names[0]),
        ("si/si3.xls", names[1]),
    ]
    assert result.duplicates == [f"{names[2]} = si/si1.pdf"]
    assert (key_dir / "si" / "si1.pdf").read_bytes() == zotero_pdf
    assert result.detail == (
        "springer; the key also holds 1 SI files from another path: ['si/si1.pdf']"
    )


def test_a_key_whose_every_listed_file_is_already_held_is_present(
    server: Any, tmp_path: Path
) -> None:
    doi = "10.1038/nmeth.1234"
    held = b"%PDF same bytes"
    zotero_si = ArtifactRecord(
        path="si/si1.pdf",
        role="si_pdf",
        bytes=len(held),
        sha256=_sha(held),
        source="zotero:attachment:A2",
    )
    key_dir = _key(tmp_path, "breslow2008", doi, [zotero_si])
    before = (key_dir / "manifest.json").read_bytes()
    esm = (
        "https://static-content.springer.com/esm/art%3A10.1038%2Fnmeth.1234/"
        "MediaObjects/"
    )
    routes = _no_pmc("10.1038%2Fnmeth.1234")
    routes.update(
        [
            _crossref(doi, {"member": "297"}),
            (
                ("GET", f"https://link.springer.com/article/{doi}"),
                httpx.Response(200, text=_springer_page(doi, ["1_MOESM1_ESM.pdf"])),
            ),
            (("GET", esm + "1_MOESM1_ESM.pdf"), httpx.Response(200, content=held)),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="breslow2008"), now=NOW
    )
    assert result.outcome == cs.SiOutcome.PRESENT
    assert result.files == []
    assert result.duplicates == ["1_MOESM1_ESM.pdf = si/si1.pdf"]
    assert (key_dir / "manifest.json").read_bytes() == before


def test_a_springer_doi_prefix_takes_the_springer_route_whatever_crossref_says(
    server: Any,
) -> None:
    """Pereira 2014: JIMB moved to OUP (member 286); its ESM files still answer."""
    doi = "10.1007/s10295-014-1519-z"
    srv = server(
        {
            ("GET", f"https://link.springer.com/article/{doi}"): httpx.Response(
                200, text=_springer_page(doi, ["10295_2014_1519_MOESM1_ESM.xlsx"])
            )
        }
    )
    client = cs.make_client()
    route = cs.route_publisher(client, doi, {"member": "286", "publisher": "OUP"})
    assert route.route == "springer"
    assert route.status == cs.RouteStatus.FILES
    assert [c.source_url for c in route.candidates] == [
        "https://static-content.springer.com/esm/art%3A10.1007%2Fs10295-014-1519-z/"
        "MediaObjects/10295_2014_1519_MOESM1_ESM.xlsx"
    ]
    assert cs.route_publisher(client, doi, None).route == "springer"
    assert cs.SPRINGER_DOI_PREFIXES == ("10.1007/", "10.1038/", "10.1186/")
    assert srv.seen == [("GET", f"https://link.springer.com/article/{doi}")] * 2


AUTHOR_MANUSCRIPT_XML = b"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
<front><article-meta>
<article-id pub-id-type="pmcid">PMC9</article-id>
<article-id pub-id-type="manuscript-id">NIHMS1</article-id>
</article-meta></front>
<supplementary-material><media xlink:href="NIHMS1-supplement-1.pdf"/></supplementary-material>
</article>"""


def test_jats_author_manuscript_is_detected() -> None:
    assert cs.jats_is_author_manuscript(AUTHOR_MANUSCRIPT_XML) is True
    assert cs.jats_is_author_manuscript(TWO_FILES_XML) is False


def test_an_author_manuscript_answer_still_runs_the_publisher_route(
    server: Any, tmp_path: Path
) -> None:
    """Kitzman 2015: PMC holds the NIHMS supplements; Springer lists an ESM xlsx."""
    doi = "10.1000/abc"
    _key(tmp_path, "kitzman2015", doi)
    routes = _pmc_routes(
        {"NIHMS1-supplement-1.pdf": b"%PDF nihms"}, AUTHOR_MANUSCRIPT_XML
    )
    esm = "https://static-content.springer.com/esm/art%3A10.1000%2Fabc/MediaObjects/"
    routes.update(
        [
            _crossref(doi, {"member": "297"}),
            (
                ("GET", f"https://link.springer.com/article/{doi}"),
                httpx.Response(200, text=_springer_page(doi, ["1_MOESM306_ESM.xlsx"])),
            ),
            (("GET", esm + "1_MOESM306_ESM.xlsx"), httpx.Response(200, content=b"PK")),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="kitzman2015"), now=NOW
    )
    assert result.routes_tried == ["pmc_cloud:files", "springer:files"]
    assert result.route == "springer"
    assert [(f.path, f.original_filename) for f in result.files] == [
        ("si/si1.xlsx", "1_MOESM306_ESM.xlsx")
    ]


def _springer_key_with_dead_esm(
    tmp_path: Path, failure: httpx.Response
) -> tuple[Path, str, dict[tuple[str, str], httpx.Response]]:
    doi = "10.1186/s2"
    key_dir = _key(tmp_path, "dead2012", doi)
    url = (
        "https://static-content.springer.com/esm/art%3A10.1186%2Fs2/MediaObjects/"
        "1_MOESM1_ESM.xlsx"
    )
    routes = _no_pmc("10.1186%2Fs2")
    routes.update(
        [
            (
                ("GET", f"https://link.springer.com/article/{doi}"),
                httpx.Response(200, text=_springer_page(doi, ["1_MOESM1_ESM.xlsx"])),
            ),
            (("GET", url), failure),
            _crossref(doi, {"member": "297"}),
        ]
    )
    return key_dir, url, routes


def test_a_dead_supplement_url_is_read_from_its_archived_copy(
    server: Any, tmp_path: Path
) -> None:
    key_dir, url, routes = _springer_key_with_dead_esm(tmp_path, httpx.Response(404))
    ts = "20231123121452"
    data = b"PK\x03\x04 the tables"
    routes.update([_cdx(url, [(ts, url)]), _capture(ts, url, data)])
    srv = server(routes)
    request = cs.KeyRequest(citation_key="dead2012")
    result = cs.capture_key(cs.make_client(), tmp_path, request, now=NOW)
    assert result.outcome == cs.SiOutcome.CAPTURED
    assert [(f.path, f.archive_snapshot, f.sha256) for f in result.files] == [
        ("si/si1.xlsx", ts, _sha(data))
    ]
    assert result.detail is not None
    assert result.detail.endswith(
        f"1_MOESM1_ESM.xlsx from the archived copy of {url} (capture {ts})"
    )
    assert (key_dir / "si" / "si1.xlsx").read_bytes() == data
    record = json.loads((key_dir / "manifest.json").read_text())["files"][-1]
    assert record["original_filename"] == "1_MOESM1_ESM.xlsx"
    assert record["retrieval"] == {
        "method": "internet_archive",
        "source_url": f"https://web.archive.org/web/{ts}id_/{url}",
        "retriever": "torchcell.literature.retrieve.internet_archive",
        "params": {"url": url, "timestamp": ts},
        "sha256": _sha(data),
        "retrieved_at": NOW,
        "last_check": None,
    }
    # a rerun counts the archived record as the file and asks the archive nothing
    srv.seen.clear()
    again = cs.capture_key(cs.make_client(), tmp_path, request, now=NOW)
    assert again.outcome == cs.SiOutcome.PRESENT
    assert again.already_recorded == 1
    assert [u for _, u in srv.seen if "archive.org" in u or u == url] == []


def test_a_dns_failure_is_dead_too_and_an_html_stub_is_never_stored(
    server: Any, tmp_path: Path
) -> None:
    key_dir, url, routes = _springer_key_with_dead_esm(tmp_path, httpx.Response(200))
    ts = "20220122000000"
    routes.update(
        [
            _cdx(url, [(ts, url)]),
            _capture(ts, url, b"<!DOCTYPE html><html>Moved</html>", "text/html"),
        ]
    )
    srv = server(routes)

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == url:
            raise httpx.ConnectError("[Errno -2] Name or service not known")
        return routes[(request.method, str(request.url))]

    srv.handler = handler
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="dead2012"), now=NOW
    )
    assert result.outcome == cs.SiOutcome.MANUAL
    assert result.files == []
    assert len(result.unretrieved) == 1
    assert result.unretrieved[0].startswith(
        f"1_MOESM1_ESM.xlsx ({url}; no connection: [Errno -2] Name or service not "
        "known; archived copy rejected: capture of"
    )
    assert not (key_dir / "si").exists()


def test_a_dead_url_the_archive_never_captured_is_named(
    server: Any, tmp_path: Path
) -> None:
    _, url, routes = _springer_key_with_dead_esm(tmp_path, httpx.Response(404))
    routes.update([_cdx(url, [])])
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="dead2012"), now=NOW
    )
    assert result.outcome == cs.SiOutcome.MANUAL
    assert result.unretrieved == [
        f"1_MOESM1_ESM.xlsx ({url}; HTTP 404; the archive holds no capture)"
    ]
    assert result.manual_url == url


def test_a_blocked_supplement_page_is_read_from_its_archived_copy(
    server: Any, tmp_path: Path
) -> None:
    doi = "10.1128/aem.01665-20"
    key_dir = _key(tmp_path, "thompson2020", doi)
    page = f"https://journals.asm.org/doi/suppl/{doi}"
    f1 = f"https://journals.asm.org/doi/suppl/{doi}/suppl_file/aem.01665-20-s0001.pdf"
    f2 = f"https://journals.asm.org/doi/suppl/{doi}/suppl_file/aem.01665-20-s0002.xlsx"
    listing = (
        f"<html>{doi}"
        f'<a href="/doi/suppl/{doi}/suppl_file/aem.01665-20-s0001.pdf">S1</a>'
        f'<a href="/doi/suppl/{doi}/suppl_file/aem.01665-20-s0002.xlsx">S2</a></html>'
    ).encode()
    routes = _no_pmc("10.1128%2Faem.01665-20")
    routes.update(
        [
            _crossref(doi, {"member": "235", "publisher": "ASM"}),
            (("GET", page), httpx.Response(403, text="Just a moment...")),
            _cdx(page, [("20210101000000", page), ("20240101000000", page)]),
            _capture("20240101000000", page, listing, "text/html"),
            _cdx(f1, [("20220202000000", f1)]),
            _capture("20220202000000", f1, b"%PDF s1", "application/pdf"),
            _cdx(f2, []),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="thompson2020"), now=NOW
    )
    assert result.routes_tried == ["pmc_cloud:not_found", "asm:manual", "archive:files"]
    assert result.outcome == cs.SiOutcome.PARTIAL
    assert result.route == "archive"
    assert [(f.path, f.archive_snapshot) for f in result.files] == [
        ("si/si1.pdf", "20220202000000")
    ]
    assert result.unretrieved == [f"aem.01665-20-s0002.xlsx ({f2}; not archived)"]
    assert result.manual_url == page
    assert result.detail == (
        f"capture 20240101000000 of {page} lists 2 files, 1 archived"
    )
    assert (key_dir / "si" / "si1.pdf").read_bytes() == b"%PDF s1"


def test_a_publisher_with_no_listing_page_is_not_sent_to_the_archive(
    server: Any, tmp_path: Path
) -> None:
    doi = "10.1093/nar/x"
    _key(tmp_path, "oup2020", doi)
    routes = _no_pmc("10.1093%2Fnar%2Fx")
    routes.update([_crossref(doi, {"member": "286", "publisher": "OUP"})])
    srv = server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="oup2020")
    )
    assert result.outcome == cs.SiOutcome.MANUAL
    assert result.routes_tried == ["pmc_cloud:not_found", "publisher:manual"]
    assert [u for _, u in srv.seen if "archive.org" in u] == []


def test_missing_key_dir_or_manifest_is_no_mirror_dir(
    server: Any, tmp_path: Path
) -> None:
    (tmp_path / "halfCaptured2026").mkdir()
    srv = server({})
    client = cs.make_client()
    absent = cs.capture_key(client, tmp_path, cs.KeyRequest(citation_key="nope2026"))
    half = cs.capture_key(
        client, tmp_path, cs.KeyRequest(citation_key="halfCaptured2026")
    )
    no_key = cs.capture_key(
        client, tmp_path, cs.KeyRequest(citation_key=None, doi="10.1/x")
    )
    assert [r.outcome for r in (absent, half, no_key)] == [
        cs.SiOutcome.NO_MIRROR_DIR
    ] * 3
    assert (
        half.detail == "halfCaptured2026/manifest.json absent (paper not captured yet)"
    )
    assert no_key.detail == "no mirror directory with this DOI"
    assert srv.seen == []


def test_requests_for_dois_skips_underscore_stores(tmp_path: Path) -> None:
    _key(tmp_path, "smith2020", "10.1000/ABC")
    (tmp_path / "_bib").mkdir()
    (tmp_path / "_bib" / "manifest.json").write_text('{"version": 1, "bibs": []}')
    requests = cs.requests_for_dois(tmp_path, ["10.1000/abc", "10.2/none"])
    assert requests == [
        cs.KeyRequest(citation_key="smith2020", doi="10.1000/abc"),
        cs.KeyRequest(citation_key=None, doi="10.2/none"),
    ]
    assert cs.dedupe([*requests, requests[0]]) == requests


def test_main_dry_run_writes_report_under_report_dir(
    server: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mirror = tmp_path / "torchcell-library"
    _key(mirror, "smith2020", "10.1000/abc")
    server(
        _pmc_routes(
            {"mmc1.pdf": b"%PDF"},
            b'<article xmlns:xlink="http://www.w3.org/1999/xlink"><supplementary-material xlink:href="mmc1.pdf"/></article>',
        )
    )
    reports = tmp_path / "reports"
    code = cs.main(
        [
            "smith2020",
            "absent2026",
            "--dry-run",
            "--mirror-root",
            str(mirror),
            "--report-dir",
            str(reports),
        ]
    )
    assert code == 0
    [path] = list(reports.iterdir())
    assert path.name.startswith("si_dryrun_") and path.suffix == ".json"
    report = cs.SiCaptureReport.model_validate_json(path.read_text())
    assert report.dry_run is True
    assert report.tally() == {"no_mirror_dir": 1, "would_capture": 1}
    assert report.summary() == "2 keys | no_mirror_dir=1 would_capture=1"
    assert not (mirror / "_sync_reports").exists()
    assert "2 keys | no_mirror_dir=1 would_capture=1" in capsys.readouterr().out


def test_route_retrievers_are_registered() -> None:
    for name in (cs.R_PMC_CLOUD, cs.R_SPRINGER, cs.R_PLOS, cs.R_ELSEVIER, cs.R_DIRECT):
        assert RETRIEVERS[name].__module__ == "torchcell.literature.retrieve"
    assert RETRIEVERS[cs.R_PMC_CLOUD].__name__ == "pmc_cloud_object"


def test_original_filename_is_omitted_from_json_when_unset() -> None:
    bare = ArtifactRecord(path="paper.pdf", role="paper_pdf", bytes=1, sha256="0")
    named = bare.model_copy(update={"original_filename": "mmc1.pdf"})
    assert "original_filename" not in json.loads(bare.model_dump_json())
    assert json.loads(named.model_dump_json())["original_filename"] == "mmc1.pdf"


def test_ocr_records_only_the_outputs_of_captured_pdfs(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``do_ocr`` OCRs the new SI PDF and records its MinerU outputs, nothing else.

    The fake ``ocr_pdf`` writes what ``_run_mineru.py`` + ``ocr_pdf`` write beside a
    PDF (markdown, layout JSON, the processing record, a figure under
    ``si/images/<stem>/``). A stray file at the key root must stay unrecorded.
    """
    key_dir = _key(tmp_path, "smith2020", "10.1000/abc")
    (key_dir / "stray.txt").write_text("not ours")
    server(
        _pmc_routes(
            {"mmc1.pdf": b"%PDF si", "mmc2.xlsx": b"PK xlsx", "mmc3.docx": b"PK"},
            TWO_FILES_XML,
        )
    )
    ocr_calls: list[str] = []
    provenance = {
        "processor": "torchcell.literature.ocr.ocr_pdf",
        "tool": "mineru",
        "version": "2.5.4",
        "params": {"dpi": 200},
        "input_sha256": [_sha(b"%PDF si")],
    }

    def fake_ocr(pdf: Path) -> Path:
        ocr_calls.append(pdf.name)
        md = pdf.with_suffix(".md")
        md.write_text("# si\n")
        (pdf.parent / f"{pdf.stem}_content_list.json").write_text("[]")
        (pdf.parent / f"{pdf.stem}_ocr_provenance.json").write_text(
            json.dumps(provenance)
        )
        images = pdf.parent / "images" / pdf.stem
        images.mkdir(parents=True)
        (images / "f1.jpg").write_bytes(b"jpg")
        return md

    monkeypatch.setattr(cs, "ocr_pdf", fake_ocr)
    result = cs.capture_key(
        cs.make_client(),
        tmp_path,
        cs.KeyRequest(citation_key="smith2020"),
        do_ocr=True,
        now=NOW,
    )
    assert result.outcome == cs.SiOutcome.CAPTURED
    assert ocr_calls == ["si1.pdf"]
    assert result.ocr == ["si/si1.md"]
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    roles = {r.path: r.role for r in manifest.files}
    assert roles == {
        "paper.pdf": "paper_pdf",
        "si/si1.pdf": "si_pdf",
        "si/si2.xlsx": "si_data",
        "si/si3.docx": "si_data",
        "si/si1.md": "si_ocr",
        "si/si1_content_list.json": "ocr_layout",
        "si/si1_ocr_provenance.json": "ocr_provenance",
        "si/images/si1/f1.jpg": "ocr_image",
    }
    md = next(r for r in manifest.files if r.path == "si/si1.md")
    assert (md.source, md.sha256) == ("mineru-ocr", _sha(b"# si\n"))
    assert md.processing is not None
    assert md.processing.input_sha256 == [_sha(b"%PDF si")]
    # the OCR'd markdown carries no original_filename, yet a rerun stays ours
    rerun = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="smith2020")
    )
    assert rerun.outcome == cs.SiOutcome.PRESENT


def test_elife_route_collects_additional_files_and_figure_source_data(
    server: Any,
) -> None:
    cdn = "https://cdn.elifesciences.org/articles/05224/"
    article = {
        "additionalFiles": [
            {
                "uri": cdn + "elife-05224-supp1-v2.xlsx",
                "filename": "elife-05224-supp1-v2.xlsx",
            }
        ],
        "body": [
            {
                "type": "figure",
                "assets": [
                    {
                        "sourceData": [
                            {"uri": cdn + "elife-05224-fig1-data1-v2.csv"},
                            {"uri": cdn + "elife-05224-supp1-v2.xlsx"},
                        ]
                    }
                ],
            }
        ],
    }
    server(
        {
            ("GET", "https://api.elifesciences.org/articles/05224"): httpx.Response(
                200, json=article
            )
        }
    )
    route = cs.route_elife(cs.make_client(), "10.7554/eLife.05224")
    assert route.status == cs.RouteStatus.FILES
    assert [(c.original_filename, c.params) for c in route.candidates] == [
        ("elife-05224-supp1-v2.xlsx", {"url": cdn + "elife-05224-supp1-v2.xlsx"}),
        (
            "elife-05224-fig1-data1-v2.csv",
            {"url": cdn + "elife-05224-fig1-data1-v2.csv"},
        ),
    ]


def test_wiley_route_parses_download_supplement_links(server: Any) -> None:
    doi = "10.1111/1462-2920.70095"
    link = "/action/downloadSupplement?doi=10.1111%2F1462-2920.70095&amp;file=emi70095-sup-0001-Table.xlsx"
    page = f'<html>{doi}<a href="{link}">S1</a><a href="{link}">S1</a></html>'
    server(
        {
            ("GET", f"https://onlinelibrary.wiley.com/doi/full/{doi}"): httpx.Response(
                200, text=page
            )
        }
    )
    route = cs.route_wiley(cs.make_client(), doi)
    url = (
        "https://onlinelibrary.wiley.com/action/downloadSupplement"
        "?doi=10.1111%2F1462-2920.70095&file=emi70095-sup-0001-Table.xlsx"
    )
    assert [(c.original_filename, c.source_url) for c in route.candidates] == [
        ("emi70095-sup-0001-Table.xlsx", url)
    ]


def _zipped_key(root: Path) -> tuple[Path, bytes, bytes]:
    """A key whose ``si/si1.zip`` (two members) is recorded with a pmc_cloud retrieval.

    Returns the key dir, the zip bytes and the ``Table_S1.pdf`` member bytes.
    """
    import io
    import zipfile

    member = b"%PDF table s1"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("Dataset1.xlsx", b"PK xlsx")
        archive.writestr("Table_S1.pdf", member)
    zip_bytes = buf.getvalue()
    url = f"{S3}/PMC1.1/supp.zip"
    record = ArtifactRecord(
        path="si/si1.zip",
        role="si_data",
        bytes=len(zip_bytes),
        sha256=_sha(zip_bytes),
        source=url,
        original_filename="supp.zip",
        retrieval=RetrievalRecord(
            method=RetrievalMethod.pmc_cloud,
            source_url=url,
            retriever=cs.R_PMC_CLOUD,
            params={"key": "PMC1.1/supp.zip"},
            sha256=_sha(zip_bytes),
            retrieved_at=NOW,
        ),
    )
    key_dir = _key(root, "smith2020", "10.1000/abc", extra=[record])
    (key_dir / "si").mkdir()
    (key_dir / "si" / "si1.zip").write_bytes(zip_bytes)
    return key_dir, zip_bytes, member


def test_store_zip_member_writes_next_si_file_with_a_zip_member_retrieval(
    tmp_path: Path,
) -> None:
    key_dir, zip_bytes, member = _zipped_key(tmp_path)
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    si = cs.store_zip_member(key_dir, manifest, "si/si1.zip", "Table_S1.pdf", now=NOW)
    assert (si.path, si.sha256, si.bytes) == ("si/si2.pdf", _sha(member), len(member))
    assert (key_dir / "si" / "si2.pdf").read_bytes() == member
    reloaded = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    record = next(r for r in reloaded.files if r.path == "si/si2.pdf")
    assert record.role == "si_pdf"
    assert record.original_filename == "Table_S1.pdf"
    assert record.retrieval is not None
    assert record.retrieval.model_dump() == {
        "method": RetrievalMethod.pmc_cloud,
        "source_url": f"{S3}/PMC1.1/supp.zip",
        "retriever": "torchcell.literature.retrieve.zip_member",
        "params": {
            "url": f"{S3}/PMC1.1/supp.zip",
            "member": "Table_S1.pdf",
            "container_sha256": _sha(zip_bytes),
        },
        "sha256": _sha(member),
        "retrieved_at": NOW,
        "last_check": None,
    }
    assert reloaded.si_data_sources == [f"{S3}/PMC1.1/supp.zip"]
    # a second call is a no-op returning the recorded file
    again = cs.store_zip_member(
        key_dir, reloaded, "si/si1.zip", "Table_S1.pdf", now="2027-01-01"
    )
    assert (again.path, again.sha256) == ("si/si2.pdf", _sha(member))
    assert sorted(p.name for p in (key_dir / "si").iterdir()) == ["si1.zip", "si2.pdf"]
    assert RETRIEVERS[cs.R_ZIP_MEMBER].__name__ == "zip_member"


def test_store_zip_member_refuses_a_changed_zip_and_an_unrecorded_one(
    tmp_path: Path,
) -> None:
    key_dir, _, _ = _zipped_key(tmp_path)
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    with pytest.raises(KeyError, match="si/si9.zip is not recorded"):
        cs.store_zip_member(key_dir, manifest, "si/si9.zip", "Table_S1.pdf", now=NOW)
    (key_dir / "si" / "si1.zip").write_bytes(b"PK swapped")
    with pytest.raises(ValueError, match="does not match its record"):
        cs.store_zip_member(key_dir, manifest, "si/si1.zip", "Table_S1.pdf", now=NOW)
    assert not (key_dir / "si" / "si2.pdf").exists()


def test_main_zip_member_stores_and_ocrs_the_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key_dir, _, member = _zipped_key(tmp_path)
    calls: list[str] = []

    def fake_ocr(pdf: Path) -> Path:
        calls.append(pdf.name)
        md = pdf.with_suffix(".md")
        md.write_text("| Furfural | 8 mM |\n")
        return md

    monkeypatch.setattr(cs, "ocr_pdf", fake_ocr)
    code = cs.main(
        [
            "smith2020",
            "--zip-member",
            "si/si1.zip:Table_S1.pdf",
            "--ocr",
            "--mirror-root",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert calls == ["si2.pdf"]
    out = capsys.readouterr().out
    assert f"stored si/si2.pdf <- Table_S1.pdf sha256={_sha(member)}" in out
    md_sha = _sha(b"| Furfural | 8 mM |\n")
    assert f"ocr si/si2.md sha256={md_sha}" in out
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    md = next(r for r in manifest.files if r.path == "si/si2.md")
    assert (md.role, md.source, md.sha256) == ("si_ocr", "mineru-ocr", md_sha)


def test_main_zip_member_needs_exactly_one_key(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cs.main(["a", "b", "--zip-member", "si/si1.zip:x.pdf"])
    with pytest.raises(SystemExit):
        cs.main(["a", "--zip-member", "si/si1.zip"])


def _si_record(rel: str, data: bytes) -> ArtifactRecord:
    """A recorded SI file with no retrieval (a manual deposit or a Zotero attachment)."""
    return ArtifactRecord(
        path=rel, role=_role_for(rel), bytes=len(data), sha256=_sha(data)
    )


def _stub_ocr(calls: list[str]) -> Any:
    """Fake ``ocr_pdf``: the markdown and processing record ``ocr_pdf`` writes."""

    def fake_ocr(pdf: Path) -> Path:
        calls.append(pdf.name)
        md = pdf.with_suffix(".md")
        md.write_text(f"# {pdf.stem}\n")
        (pdf.parent / f"{pdf.stem}_ocr_provenance.json").write_text(
            json.dumps(
                {
                    "processor": "torchcell.literature.ocr.ocr_pdf",
                    "tool": "mineru",
                    "version": "2.5.4",
                    "params": {"dpi": 200},
                    "input_sha256": [_sha(pdf.read_bytes())],
                }
            )
        )
        return md

    return fake_ocr


def _recorded_si_key(root: Path) -> Path:
    """A key recording ``si/si1.pdf`` (with markdown), ``si/si2.pdf`` and
    ``si/si10.pdf`` (no markdown) and ``si/si3.xlsx``.

    ``si/si10.md`` sits on disk unrecorded, as an OCR killed before its record was
    written leaves it.
    """
    files = {
        "si/si1.pdf": b"%PDF one",
        "si/si1.md": b"# si1\n",
        "si/si2.pdf": b"%PDF two",
        "si/si3.xlsx": b"PK xlsx",
        "si/si10.pdf": b"%PDF ten",
    }
    key_dir = _key(
        root,
        "smith2020",
        "10.1000/abc",
        extra=[_si_record(rel, data) for rel, data in files.items()],
    )
    (key_dir / "si").mkdir()
    for rel, data in files.items():
        (key_dir / rel).write_bytes(data)
    (key_dir / "si" / "si10.md").write_text("# stale\n")
    return key_dir


def test_recorded_si_pdfs_splits_by_recorded_markdown_in_index_order(
    tmp_path: Path,
) -> None:
    key_dir = _recorded_si_key(tmp_path)
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    assert cs.recorded_si_pdfs(manifest) == (
        ["si/si2.pdf", "si/si10.pdf"],
        ["si/si1.pdf"],
    )


def test_ocr_recorded_records_markdown_and_a_rerun_is_a_no_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir = _recorded_si_key(tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(cs, "ocr_pdf", _stub_ocr(calls))
    result = cs.ocr_recorded_key(tmp_path, "smith2020")
    assert result.error is None
    assert result.pending == ["si/si2.pdf", "si/si10.pdf"]
    assert result.ocr == ["si/si2.md", "si/si10.md"]
    assert result.skipped == ["si/si1.pdf"]
    assert calls == ["si2.pdf", "si10.pdf"]
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    by_path = {r.path: r for r in manifest.files}
    assert sorted(by_path) == [
        "paper.pdf",
        "si/si1.md",
        "si/si1.pdf",
        "si/si10.md",
        "si/si10.pdf",
        "si/si10_ocr_provenance.json",
        "si/si2.md",
        "si/si2.pdf",
        "si/si2_ocr_provenance.json",
        "si/si3.xlsx",
    ]
    for stem, pdf_bytes in (("si2", b"%PDF two"), ("si10", b"%PDF ten")):
        md = by_path[f"si/{stem}.md"]
        assert (md.role, md.source, md.sha256) == (
            "si_ocr",
            "mineru-ocr",
            _sha(f"# {stem}\n".encode()),
        )
        assert md.processing is not None
        assert md.processing.input_sha256 == [_sha(pdf_bytes)]
        assert by_path[f"si/{stem}_ocr_provenance.json"].role == "ocr_provenance"
    # the stale si10.md was overwritten by the OCR, not recorded as found
    assert (key_dir / "si" / "si10.md").read_text() == "# si10\n"
    before = (key_dir / "manifest.json").read_bytes()
    rerun = cs.ocr_recorded_key(tmp_path, "smith2020")
    assert (rerun.pending, rerun.ocr, rerun.error) == ([], [], None)
    assert rerun.skipped == ["si/si1.pdf", "si/si2.pdf", "si/si10.pdf"]
    assert calls == ["si2.pdf", "si10.pdf"]
    assert (key_dir / "manifest.json").read_bytes() == before


def test_ocr_recorded_refuses_a_pdf_that_differs_from_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir = _recorded_si_key(tmp_path)
    (key_dir / "si" / "si10.pdf").write_bytes(b"%PDF swapped")
    calls: list[str] = []
    monkeypatch.setattr(cs, "ocr_pdf", _stub_ocr(calls))
    result = cs.ocr_recorded_key(tmp_path, "smith2020")
    # si2 is OCR'd and recorded before si10 is refused
    assert calls == ["si2.pdf"]
    assert result.ocr == ["si/si2.md"]
    assert result.error is not None
    assert result.error.startswith("ValueError: ") and "si10.pdf sha256" in result.error
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    recorded = {r.path for r in manifest.files}
    assert "si/si2.md" in recorded and "si/si10.md" not in recorded


def test_record_ocr_outputs_matches_a_stem_only_at_a_boundary(tmp_path: Path) -> None:
    key_dir = _recorded_si_key(tmp_path)
    (key_dir / "si" / "si1_content_list.json").write_text("[]")
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    cs._record_ocr_outputs(key_dir, manifest, ["si1"])
    recorded = {r.path for r in manifest.files}
    assert "si/si1_content_list.json" in recorded
    assert "si/si10.md" not in recorded


def test_main_ocr_recorded_reports_per_key_and_dry_run_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mirror = tmp_path / "torchcell-library"
    key_dir = _recorded_si_key(mirror)
    reports = tmp_path / "reports"
    calls: list[str] = []
    monkeypatch.setattr(cs, "ocr_pdf", _stub_ocr(calls))
    common = ["--ocr-recorded", "--mirror-root", str(mirror)]
    before = (key_dir / "manifest.json").read_bytes()
    dry = cs.main(["smith2020", *common, "--dry-run", "--report-dir", str(reports)])
    assert dry == 0
    assert calls == []
    assert (key_dir / "manifest.json").read_bytes() == before
    [dry_path] = list(reports.iterdir())
    assert dry_path.name.startswith("si_ocr_dryrun_")
    code = cs.main(["smith2020", "absent2026", *common, "--report-dir", str(reports)])
    assert code == 1
    assert calls == ["si2.pdf", "si10.pdf"]
    out = capsys.readouterr().out
    assert (
        "smith2020 (None) pending=['si/si2.pdf', 'si/si10.pdf'] "
        "ocr=['si/si2.md', 'si/si10.md'] skipped=['si/si1.pdf']"
    ) in out
    assert "absent2026 (None) pending=[] ocr=[] skipped=[] error=absent2026/" in out
    assert "2 keys | pending=2 ocr=2 skipped=1 errors=1" in out
    [path] = [p for p in reports.iterdir() if p != dry_path]
    assert path.name.startswith("si_ocr_") and "dryrun" not in path.name
    report = cs.SiOcrReport.model_validate_json(path.read_text())
    assert [r.citation_key for r in report.results] == ["smith2020", "absent2026"]
    assert report.results[0].ocr == ["si/si2.md", "si/si10.md"]


def test_main_ocr_recorded_refuses_ocr_and_zip_member() -> None:
    with pytest.raises(SystemExit):
        cs.main(["a", "--ocr-recorded", "--ocr"])
    with pytest.raises(SystemExit):
        cs.main(["a", "--ocr-recorded", "--zip-member", "si/si1.zip:x.pdf"])


IDCONV_URL = (
    "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
    "?ids=10.1000%2Fabc&format=json&tool=torchcell"
)


class _Clock:
    """A monotonic clock that only ``sleep`` advances; every sleep is kept."""

    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds

    def clock(self) -> float:
        return self.t


def _queued(responses: list[httpx.Response], seen: list[str]) -> httpx.Client:
    """A client whose transport answers with ``responses`` in order."""

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return responses.pop(0)

    return _REAL_CLIENT(transport=httpx.MockTransport(handler))


def _host(clock: _Clock, **overrides: float) -> cs.PacedHost:
    settings: dict[str, float] = {
        "interval_s": 1.0,
        "retries": 4,
        "backoff_s": 15.0,
        "max_wait_s": 300.0,
        **overrides,
    }
    return cs.PacedHost(
        interval_s=settings["interval_s"],
        retries=int(settings["retries"]),
        backoff_s=settings["backoff_s"],
        max_wait_s=settings["max_wait_s"],
        sleep=clock.sleep,
        clock=clock.clock,
        now=lambda: datetime(2026, 12, 4, 22, 30, 0, tzinfo=UTC),
    )


def test_a_429_is_retried_after_the_retry_after_the_server_sends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock, seen = _Clock(), list[str]()
    monkeypatch.setattr(cs, "IDCONV", _host(clock))
    client = _queued(
        [
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(
                429, headers={"Retry-After": "Fri, 04 Dec 2026 22:30:20 GMT"}
            ),
            httpx.Response(200, json={"records": [{"pmcid": "PMC9"}]}),
        ],
        seen,
    )
    assert cs.pmcid_for_doi(client, "10.1000/abc") == "PMC9"
    # 7 s as asked; then 20 s to the HTTP date; then the 1 s spacing has passed
    assert clock.sleeps == [7.0, 20.0]
    assert seen == [IDCONV_URL] * 3


def test_a_429_without_retry_after_backs_off_doubling_then_raises() -> None:
    clock, seen = _Clock(), list[str]()
    host = _host(clock, retries=3)
    client = _queued([httpx.Response(429) for _ in range(4)], seen)
    with pytest.raises(cs.BlockedError) as info:
        host.get(client, IDCONV_URL)
    assert str(info.value) == f"HTTP 429 from {IDCONV_URL} (after 3 retries)"
    assert info.value.status == 429
    assert clock.sleeps == [15.0, 30.0, 60.0]
    assert len(seen) == 4


def test_a_wait_longer_than_the_cap_is_not_taken() -> None:
    clock, seen = _Clock(), list[str]()
    host = _host(clock)
    client = _queued([httpx.Response(429, headers={"Retry-After": "3600"})], seen)
    with pytest.raises(cs.BlockedError) as info:
        host.get(client, IDCONV_URL)
    assert str(info.value) == (
        f"HTTP 429 from {IDCONV_URL} (asked to wait 3600 s, over 300)"
    )
    assert clock.sleeps == [] and len(seen) == 1


def test_requests_are_spaced_and_other_statuses_pass_through() -> None:
    clock, seen = _Clock(), list[str]()
    host = _host(clock, interval_s=1.0)
    client = _queued(
        [
            httpx.Response(200, json={"records": []}),
            httpx.Response(200, json={"records": []}),
            httpx.Response(403),
            httpx.Response(500),
        ],
        seen,
    )
    host.get(client, IDCONV_URL)
    clock.t += 0.25  # a quarter second of work between two lookups
    host.get(client, IDCONV_URL)
    assert clock.sleeps == [0.75]
    with pytest.raises(cs.BlockedError, match="HTTP 403"):
        host.get(client, IDCONV_URL)
    with pytest.raises(httpx.HTTPStatusError):
        host.get(client, IDCONV_URL)
    assert clock.sleeps == [0.75, 1.0, 1.0]


def test_a_429_from_the_id_converter_no_longer_fails_the_key(
    server: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    monkeypatch.setattr(cs, "IDCONV", _host(clock))
    _key(tmp_path, "smith2020", "10.1000/abc")
    idconv_key, no_pmcid = _idconv("10.1000%2Fabc", None)
    answers = [httpx.Response(429, headers={"Retry-After": "2"}), no_pmcid]

    class Flaky(dict[tuple[str, str], httpx.Response]):
        """Routes whose ID converter answers 429 once, then the record."""

        def __getitem__(self, key: tuple[str, str]) -> httpx.Response:
            if key == idconv_key:
                return answers.pop(0)
            return super().__getitem__(key)

    srv = server(
        Flaky([_crossref("10.1000/abc", {"member": "286", "publisher": "OUP"})])
    )
    report = cs.capture_keys(
        [cs.KeyRequest(citation_key="smith2020", doi="10.1000/abc")], tmp_path
    )
    (result,) = report.results
    assert (result.outcome, result.error) == (cs.SiOutcome.MANUAL, None)
    assert result.routes_tried == ["pmc_cloud:not_found", "publisher:manual"]
    assert result.manual_url == "https://doi.org/10.1000/abc"
    assert srv.seen.count(("GET", IDCONV_URL)) == 2
    assert clock.sleeps == [2.0]


def test_foreign_si_counts_only_files_directly_under_si() -> None:
    """Older manifests (Breslow 2008's) record OCR figures with the si_data role."""

    def rec(path: str, original: str | None = None) -> ArtifactRecord:
        return ArtifactRecord(
            path=path,
            role="si_data" if path.endswith(".jpg") else _role_for(path),
            bytes=1,
            sha256=_sha(path.encode()),
            source="zotero:attachment:A2",
            original_filename=original,
        )

    manifest = Manifest(
        citation_key="k",
        files=[
            rec("si/si1.pdf"),
            rec("si/si2.xlsx", original="MOESM1_ESM.xlsx"),
            rec("si/images/si1/fig.jpg"),
        ],
    )
    assert cs.foreign_si(manifest) == ["si/si1.pdf"]


def test_an_archived_page_whose_files_were_never_captured_names_them(
    server: Any, tmp_path: Path
) -> None:
    doi = "10.1002/yea.3927"
    _key(tmp_path, "brettner2024", doi)
    page = f"https://onlinelibrary.wiley.com/doi/full/{doi}"
    f1 = (
        "https://onlinelibrary.wiley.com/action/downloadSupplement"
        "?doi=10.1002%2Fyea.3927&file=yea3927-sup-0002-tables2.xlsx"
    )
    listing = (
        f'<html>{doi}<a href="/action/downloadSupplement?doi=10.1002%2Fyea.3927'
        '&amp;file=yea3927-sup-0002-tables2.xlsx">S2</a></html>'
    ).encode()
    routes = _no_pmc("10.1002%2Fyea.3927")
    routes.update(
        [
            _crossref(doi, {"member": "311", "publisher": "Wiley"}),
            (("GET", page), httpx.Response(403, text="Just a moment...")),
            _cdx(page, [("20240202085009", page)]),
            _capture("20240202085009", page, listing, "text/html"),
            _cdx(f1, []),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="brettner2024")
    )
    assert result.outcome == cs.SiOutcome.MANUAL
    assert result.routes_tried == [
        "pmc_cloud:not_found",
        "wiley:manual",
        "archive:not_found",
    ]
    assert result.manual_url == page
    assert result.unretrieved == [f"yea3927-sup-0002-tables2.xlsx ({f1}; not archived)"]


# -- archive index by DOI suffix (HighWire supplement folders) ---------------------

GR_DOI = "10.1101/gr.129213.111"
GR_PREFIX = "genome.cshlp.org/content/suppl/"
GR_FOLDER = "https://genome.cshlp.org/content/suppl/2012/01/26/gr.129213.111.DC1"
GR_XLSX = f"{GR_FOLDER}/Supplementary_Tables.xlsx"
GR_PDF = "http://genome.cshlp.org:80/content/suppl/2012/01/26/gr.129213.111.DC1/Sup.pdf"
#: The token inside another paper's folder and file names, and a longer token.
GR_DECOYS = (
    "https://genome.cshlp.org/content/suppl/2015/03/03/gr.200001.115.DC1/"
    "cites_gr.129213.111.pdf",
    "https://genome.cshlp.org/content/suppl/2013/05/05/gr.129213.1112.DC1/x.pdf",
    "https://genome.cshlp.org/content/suppl/2013/05/05/xgr.129213.111.DC1/x.pdf",
)


def _index_cdx(
    prefix: str, token: str, rows: list[tuple[str, str, str]]
) -> tuple[tuple[str, str], httpx.Response]:
    """The prefix-query answer: ``(timestamp, original, mimetype)`` rows."""
    body: list[list[str]] = []
    if rows:
        body = [list(wb.CDX_FIELDS)] + [
            [ts, orig, mime, "200", "DIGEST", "1"] for ts, orig, mime in rows
        ]
    return ("GET", wb.cdx_prefix_query_url(prefix, token)), httpx.Response(
        200, json=body
    )


def _cshl_routes(
    rows: list[tuple[str, str, str]],
) -> dict[tuple[str, str], httpx.Response]:
    routes = _no_pmc("10.1101%2Fgr.129213.111")
    routes.update(
        [
            _crossref(
                GR_DOI,
                {
                    "member": "246",
                    "publisher": "Cold Spring Harbor Laboratory",
                    "type": "journal-article",
                },
            ),
            _index_cdx(GR_PREFIX, "gr.129213.111", rows),
        ]
    )
    return routes


def test_archive_index_host_table_lookup_and_token() -> None:
    gr = cs.archive_index_host("10.1101/GR.129213.111")
    assert gr is not None
    assert (gr.host, gr.token(GR_DOI)) == ("genome.cshlp.org", "gr.129213.111")
    assert cs.archive_index_host("10.1093/nar/x") is None
    assert cs.archive_index_host("10.1101/2020.01.01.123456") is None  # bioRxiv
    for entry in cs.ARCHIVE_INDEX_HOSTS:
        assert cs.archive_index_host(entry.tested_doi) is entry
        assert not entry.host.startswith("www.")
    pnas = cs.archive_index_host("10.1073/pnas.1318100110")
    assert pnas is not None
    assert (pnas.token("10.1073/pnas.1318100110"), pnas.prefix) == (
        "1318100110",
        "pnas.org/content/pnas/suppl/",
    )
    assert gr.prefix == "genome.cshlp.org/content/suppl/"
    odd = pnas.model_copy(update={"doi_prefix": "10.1073/"})
    with pytest.raises(ValueError, match="does not start with 'pnas.'"):
        odd.token("10.1073/other.1")


#: (DOI, a URL the live index listed on 2026-12-07, the file name taken from it)
LIVE_FOLDER_URLS = [
    (
        "10.1101/gad.1241204",
        "https://genesdev.cshlp.org/content/suppl/2004/10/15/gad.1241204.DC1/"
        "HieronymousSuppData1.xls",
        "HieronymousSuppData1.xls",
    ),
    (
        "10.1261/rna.720308",
        "https://rnajournal.cshlp.org/content/suppl/2007/12/19/rna.720308.DC1/"
        "TABLE_S7r.pdf",
        "TABLE_S7r.pdf",
    ),
    (
        "10.1073/pnas.1318100110",
        "https://www.pnas.org/content/pnas/suppl/2013/10/23/1318100110.DCSupplemental/"
        "sd03.xlsx",
        "sd03.xlsx",
    ),
    (
        "10.1534/genetics.113.155515",
        "https://www.genetics.org/content/suppl/2013/09/11/genetics.113.155515.DC1/"
        "TableS1.pdf",
        "TableS1.pdf",
    ),
    (
        "10.1534/g3.115.019174",
        "https://www.g3journal.org/content/suppl/2015/07/14/g3.115.019174.DC1/"
        "019174SI.pdf",
        "019174SI.pdf",
    ),
    (
        "10.1091/mbc.e13-05-0264",  # a lower-cased DOI still names the folder
        "http://www.molbiolcell.org:80/content/suppl/2013/10/07/mbc.E13-05-0264v1.DC1/"
        "mc-E13-05-0264-s03.xlsx",
        "mc-E13-05-0264-s03.xlsx",
    ),
]


@pytest.mark.parametrize(("doi", "url", "name"), LIVE_FOLDER_URLS)
def test_every_host_entry_takes_the_folder_shape_its_index_listed(
    doi: str, url: str, name: str
) -> None:
    entry = cs.archive_index_host(doi)
    assert entry is not None
    assert entry.folder_file(url, entry.token(doi)) == name


def test_host_entries_refuse_neighboring_folders() -> None:
    mbc = cs.archive_index_host("10.1091/mbc.E13-05-0264")
    pnas = cs.archive_index_host("10.1073/pnas.1318100110")
    assert mbc is not None and pnas is not None
    root = "http://www.molbiolcell.org/content/suppl/2013/10/07"
    for folder in (
        "mbc.E13-05-02640v1.DC1",
        "mbc.E13-05-0264v1",
        "mbc.E13-05-0264x.DC1",
    ):
        assert mbc.folder_file(f"{root}/{folder}/s1.xlsx", "mbc.E13-05-0264") is None
    old_root = (
        "https://www.pnas.org/content/suppl/2013/10/23/1318100110.DCSupplemental/s.pdf"
    )
    assert pnas.folder_file(old_root, "1318100110") is None  # untested root


def test_folder_file_takes_only_files_directly_in_the_dois_folder() -> None:
    gr = cs.archive_index_host(GR_DOI)
    assert gr is not None
    token = gr.token(GR_DOI)
    assert gr.folder_file(GR_XLSX, token) == "Supplementary_Tables.xlsx"
    assert gr.folder_file(GR_PDF, token) == "Sup.pdf"  # http, port 80
    assert gr.folder_file(f"{GR_FOLDER}/Table%20S1.xls", token) == "Table S1.xls"
    for url in (
        GR_FOLDER,  # the folder page
        f"{GR_FOLDER}/",
        f"{GR_FOLDER}/sub/x.pdf",  # nested below the folder
        f"{GR_XLSX}?download=true",
        "https://genesdev.cshlp.org/content/suppl/2012/01/26/gr.129213.111.DC1/x.pdf",
        *GR_DECOYS,
    ):
        assert gr.folder_file(url, token) is None, url


def test_archive_index_captures_the_folder_files_and_skips_page_and_decoys(
    server: Any, tmp_path: Path
) -> None:
    key_dir = _key(tmp_path, "sharifpoor2012", GR_DOI)
    xlsx = b"PK\x03\x04 the tables"
    pdf = b"%PDF figures"
    rows = [
        ("20220122015345", GR_FOLDER, "text/html"),
        ("20220122015451", GR_PDF, "application/pdf"),
        ("20231123121452", GR_XLSX, "application/vnd.ms-excel"),
        ("20220122015500", f"{GR_FOLDER}/index.html", "text/html"),
        *(("20200101000000", url, "application/pdf") for url in GR_DECOYS),
    ]
    routes = _cshl_routes(rows)
    routes.update(
        [
            _capture("20220122015451", GR_PDF, pdf, "application/pdf"),
            _capture("20231123121452", GR_XLSX, xlsx),
        ]
    )
    srv = server(routes)
    request = cs.KeyRequest(citation_key="sharifpoor2012")
    result = cs.capture_key(cs.make_client(), tmp_path, request, now=NOW)
    assert result.outcome == cs.SiOutcome.CAPTURED
    assert result.routes_tried == [
        "pmc_cloud:not_found",
        "publisher:manual",
        "archive_index:files",
    ]
    assert result.route == "archive_index"
    assert [
        (f.path, f.original_filename, f.archive_snapshot, f.sha256)
        for f in result.files
    ] == [
        ("si/si1.pdf", "Sup.pdf", "20220122015451", _sha(pdf)),
        ("si/si2.xlsx", "Supplementary_Tables.xlsx", "20231123121452", _sha(xlsx)),
    ]
    assert result.detail == (
        "the archive index lists 2 Genome Research supplement files for "
        "gr.129213.111 under genome.cshlp.org/content/suppl/ (5 other captures "
        "skipped); stored 2 of the 2 listed"
    )
    assert (key_dir / "si" / "si2.xlsx").read_bytes() == xlsx
    record = json.loads((key_dir / "manifest.json").read_text())["files"][-1]
    assert record["original_filename"] == "Supplementary_Tables.xlsx"
    assert record["retrieval"] == {
        "method": "internet_archive",
        "source_url": f"https://web.archive.org/web/20231123121452id_/{GR_XLSX}",
        "retriever": "torchcell.literature.retrieve.internet_archive",
        "params": {"url": GR_XLSX, "timestamp": "20231123121452"},
        "sha256": _sha(xlsx),
        "retrieved_at": NOW,
        "last_check": None,
    }
    # no decoy and no page was ever read from the archive
    assert [u for _, u in srv.seen if "id_/" in u] == [
        wb.id_url("20220122015451", GR_PDF),
        wb.id_url("20231123121452", GR_XLSX),
    ]
    # a rerun resolves the same files, reads no capture and rewrites nothing
    before = (key_dir / "manifest.json").read_bytes()
    srv.seen.clear()
    again = cs.capture_key(cs.make_client(), tmp_path, request, now=NOW)
    assert again.outcome == cs.SiOutcome.PRESENT
    assert again.already_recorded == 2
    assert [u for _, u in srv.seen if "id_/" in u] == []
    assert (key_dir / "manifest.json").read_bytes() == before


def test_archive_index_never_overwrites_an_unrecorded_file(
    server: Any, tmp_path: Path
) -> None:
    key_dir = _key(tmp_path, "sharifpoor2012", GR_DOI)
    (key_dir / "si").mkdir()
    (key_dir / "si" / "si1.xlsx").write_bytes(b"a hand deposit")
    xlsx = b"PK\x03\x04 the tables"
    routes = _cshl_routes([("20231123121452", GR_XLSX, "application/octet-stream")])
    routes.update([_capture("20231123121452", GR_XLSX, xlsx)])
    server(routes)
    result = cs.capture_key(
        cs.make_client(),
        tmp_path,
        cs.KeyRequest(citation_key="sharifpoor2012"),
        now=NOW,
    )
    assert result.outcome == cs.SiOutcome.CAPTURED
    assert [f.path for f in result.files] == ["si/si2.xlsx"]
    assert (key_dir / "si" / "si1.xlsx").read_bytes() == b"a hand deposit"
    assert (key_dir / "si" / "si2.xlsx").read_bytes() == xlsx


def test_an_archive_index_stub_capture_is_named_not_stored(
    server: Any, tmp_path: Path
) -> None:
    key_dir = _key(tmp_path, "sharifpoor2012", GR_DOI)
    routes = _cshl_routes(
        [
            ("20220122015451", GR_PDF, "application/pdf"),
            ("20231123121452", GR_XLSX, "application/octet-stream"),
        ]
    )
    routes.update(
        [
            _capture("20220122015451", GR_PDF, b"%PDF figures", "application/pdf"),
            _capture("20231123121452", GR_XLSX, b"<html>Not Found</html>", "text/html"),
        ]
    )
    server(routes)
    result = cs.capture_key(
        cs.make_client(),
        tmp_path,
        cs.KeyRequest(citation_key="sharifpoor2012"),
        now=NOW,
    )
    assert result.outcome == cs.SiOutcome.PARTIAL
    assert [f.path for f in result.files] == ["si/si1.pdf"]
    assert len(result.unretrieved) == 1
    assert result.unretrieved[0].startswith(
        "Supplementary_Tables.xlsx (https://web.archive.org/web/20231123121452id_/"
        f"{GR_XLSX}; archived copy rejected: capture of {GR_XLSX} is an HTML page"
    )
    assert result.detail is not None
    assert result.detail.endswith("stored 1 of the 2 listed")
    assert not (key_dir / "si" / "si2.xlsx").exists()


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [("20220122015345", GR_FOLDER, "text/html")]
        + [("20200101000000", url, "application/pdf") for url in GR_DECOYS],
    ],
    ids=["empty_index", "only_page_and_decoys"],
)
def test_an_archive_index_miss_leaves_the_key_manual(
    server: Any, tmp_path: Path, rows: list[tuple[str, str, str]]
) -> None:
    key_dir = _key(tmp_path, "sharifpoor2012", GR_DOI)
    before = (key_dir / "manifest.json").read_bytes()
    srv = server(_cshl_routes(rows))
    result = cs.capture_key(
        cs.make_client(), tmp_path, cs.KeyRequest(citation_key="sharifpoor2012")
    )
    assert result.outcome == cs.SiOutcome.MANUAL
    assert result.route == "publisher"
    assert result.manual_url == f"https://doi.org/{GR_DOI}"
    assert result.routes_tried == [
        "pmc_cloud:not_found",
        "publisher:manual",
        "archive_index:not_found",
    ]
    assert result.detail == (
        "DOI has no PMCID; no scripted route for Cold Spring Harbor Laboratory; the "
        "archive index lists 0 Genome Research supplement files for gr.129213.111 "
        f"under genome.cshlp.org/content/suppl/ ({len(rows)} other captures skipped)"
    )
    assert result.unretrieved == []
    assert [u for _, u in srv.seen if "id_/" in u] == []
    assert (key_dir / "manifest.json").read_bytes() == before
