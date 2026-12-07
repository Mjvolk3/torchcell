# tests/torchcell/literature/test_dryad.py
# [[tests.torchcell.literature.test_dryad]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_dryad.py
"""Dryad deposits read from their Zenodo copy, over an in-memory HTTP transport.

Dryad and Zenodo are one scripted ``httpx.MockTransport`` answering exact URLs in the
two APIs' JSON shapes (copied from the 2026-12-07 probes of Nguyen Ba 2022: the Dryad
file listing pages 20 entries with ``_links.next`` and a ``total``; the Zenodo record
lists ``key``, ``size``, ``checksum`` ``md5:<hex>`` and ``links.self``). Expected
digests are computed with ``hashlib`` on the scripted bytes.
"""

from __future__ import annotations

import hashlib
from typing import Any

import httpx
import pytest

import torchcell.literature.dryad as dr
from torchcell.literature.manifest import RetrievalMethod
from torchcell.literature.retrieve import RETRIEVERS

_REAL_CLIENT = httpx.Client
DOI = "10.5061/dryad.1rn8pk0vd"
DATASET = "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.1rn8pk0vd"
FILES_1 = "https://datadryad.org/api/v2/versions/175928/files"
FILES_2 = "https://datadryad.org/api/v2/versions/175928/files?page=2"
SEARCH = "https://zenodo.org/api/records?q=doi%3A%2210.5061%2Fdryad.1rn8pk0vd%22"
RECORD = "https://zenodo.org/api/records/6565864"


def _content(name: str) -> str:
    return f"https://zenodo.org/api/records/6565864/files/{name}/content"


def _data(i: int) -> bytes:
    return f"file {i} bytes".encode()


def _entry(i: int, *, digest: bool = True) -> dict[str, Any]:
    entry: dict[str, Any] = {"path": f"f{i}.txt.gz", "size": len(_data(i))}
    if digest:
        entry |= {
            "digest": hashlib.sha256(_data(i)).hexdigest(),
            "digestType": "sha-256",
        }
    return entry


def _page(entries: list[dict[str, Any]], nxt: str | None) -> httpx.Response:
    links: dict[str, Any] = {"self": {"href": "/api/v2/versions/175928/files"}}
    if nxt:
        links["next"] = {"href": nxt}
    return httpx.Response(
        200,
        json={
            "_links": links,
            "count": len(entries),
            "total": 26,
            "_embedded": {"stash:files": entries},
        },
    )


def _zenodo_file(i: int) -> dict[str, Any]:
    name = f"f{i}.txt.gz"
    return {
        "key": name,
        "size": len(_data(i)),
        "checksum": "md5:" + hashlib.md5(_data(i)).hexdigest(),
        "links": {"self": _content(name)},
    }


def _routes(zenodo_files: range = range(1, 26)) -> dict[str, httpx.Response]:
    routes = {
        DATASET: httpx.Response(
            200,
            json={
                "identifier": f"doi:{DOI}",
                "_links": {"stash:version": {"href": "/api/v2/versions/175928"}},
            },
        ),
        FILES_1: _page(
            [_entry(i) for i in range(1, 21)], "/api/v2/versions/175928/files?page=2"
        ),
        FILES_2: _page([_entry(i) for i in range(21, 27)], None),
        SEARCH: httpx.Response(
            200, json={"hits": {"hits": [{"id": 6565864, "doi": DOI}], "total": 1}}
        ),
        RECORD: httpx.Response(
            200,
            json={
                "id": 6565864,
                "doi": DOI,
                "files": [_zenodo_file(i) for i in zenodo_files],
            },
        ),
    }
    for i in zenodo_files:
        routes[_content(f"f{i}.txt.gz")] = httpx.Response(200, content=_data(i))
    return routes


class _Server:
    def __init__(self, routes: dict[str, httpx.Response]) -> None:
        self.routes = routes
        self.seen: list[tuple[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.seen.append((url, request.headers["user-agent"]))
        return self.routes[url]


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Any:
    def make(routes: dict[str, httpx.Response]) -> _Server:
        srv = _Server(routes)

        def factory(**kwargs: Any) -> httpx.Client:
            return _REAL_CLIENT(transport=httpx.MockTransport(srv.handler), **kwargs)

        monkeypatch.setattr(httpx, "Client", factory)
        return srv

    return make


def test_the_listing_reads_every_page(server: Any) -> None:
    srv = server(_routes())
    with dr.make_client() as client:
        listing = dr.dryad_listing(client, DOI)
    assert [f.path for f in listing.files] == [f"f{i}.txt.gz" for i in range(1, 27)]
    assert listing.version == "/api/v2/versions/175928"
    assert [u for u, _ in srv.seen] == [DATASET, FILES_1, FILES_2]
    assert {ua for _, ua in srv.seen} == {"torchcell-literature"}


def test_a_listing_shorter_than_the_reported_total_raises(server: Any) -> None:
    routes = _routes()
    routes[FILES_2] = _page([_entry(i) for i in range(21, 25)], None)
    server(routes)
    with (
        dr.make_client() as client,
        pytest.raises(ValueError, match="read 24 files, the API reports 26"),
    ):
        dr.dryad_listing(client, f"doi:{DOI}")


def test_zenodo_lookup_takes_only_the_record_with_that_doi(server: Any) -> None:
    routes = _routes()
    server(routes)
    with dr.make_client() as client:
        record = dr.zenodo_record_for_doi(client, DOI)
        assert record is not None
        assert (record.record_id, record.doi, len(record.files)) == (6565864, DOI, 25)
        routes[SEARCH] = httpx.Response(
            200, json={"hits": {"hits": [{"id": 1, "doi": "10.5061/dryad.other"}]}}
        )
        assert dr.zenodo_record_for_doi(client, DOI) is None
        routes[SEARCH] = httpx.Response(
            200, json={"hits": {"hits": [{"id": 1, "doi": DOI}, {"id": 2, "doi": DOI}]}}
        )
        with pytest.raises(ValueError, match=r"2 Zenodo records carry .*\[1, 2\]"):
            dr.zenodo_record_for_doi(client, DOI)


def test_plan_pairs_each_dryad_file_and_names_what_zenodo_lacks(server: Any) -> None:
    server(_routes())
    with dr.make_client() as client:
        planned = dr.plan(client, DOI)
    assert planned.zenodo_record == 6565864
    assert len(planned.files) == 26
    assert planned.missing == ["f26.txt.gz"]
    assert planned.files[0].zenodo is not None
    assert planned.files[0].zenodo.url == _content("f1.txt.gz")


def test_fetch_checks_both_digests_and_records_the_provenance(server: Any) -> None:
    server(_routes())
    with dr.make_client() as client:
        data, record = dr.fetch_file(client, DOI, "f3.txt.gz")
    assert data == _data(3)
    assert record.sha256 == hashlib.sha256(data).hexdigest()
    assert record.dryad_digest_checked is True
    assert record.method == RetrievalMethod.zenodo
    assert record.command == (
        f"curl --fail -sSL -A torchcell-literature -o f3.txt.gz {_content('f3.txt.gz')}"
    )
    rec = record.retrieval_record()
    assert (rec.retriever, rec.params, rec.source_url) == (
        "torchcell.literature.retrieve.dryad_zenodo",
        {"dryad_doi": DOI, "record_id": 6565864, "path": "f3.txt.gz"},
        _content("f3.txt.gz"),
    )


def test_bytes_that_differ_from_the_dryad_digest_raise(server: Any) -> None:
    routes = _routes()
    tampered = {
        "path": "f3.txt.gz",
        "size": 1,
        "digest": "0" * 64,
        "digestType": "sha-256",
    }
    routes[FILES_1] = _page(
        [tampered if i == 3 else _entry(i) for i in range(1, 21)],
        "/api/v2/versions/175928/files?page=2",
    )
    server(routes)
    with (
        dr.make_client() as client,
        pytest.raises(dr.DigestMismatchError, match="Dryad digest"),
    ):
        dr.fetch_file(client, DOI, "f3.txt.gz")


def test_bytes_that_differ_from_the_zenodo_checksum_raise(server: Any) -> None:
    routes = _routes()
    routes[_content("f3.txt.gz")] = httpx.Response(200, content=b"truncated")
    server(routes)
    with (
        dr.make_client() as client,
        pytest.raises(dr.DigestMismatchError, match="Zenodo checksum"),
    ):
        dr.fetch_file(client, DOI, "f3.txt.gz")


def test_a_dryad_entry_without_a_digest_is_checked_against_zenodo_only(
    server: Any,
) -> None:
    routes = _routes()
    routes[FILES_1] = _page(
        [_entry(i, digest=i != 3) for i in range(1, 21)],
        "/api/v2/versions/175928/files?page=2",
    )
    server(routes)
    with dr.make_client() as client:
        _, record = dr.fetch_file(client, DOI, "f3.txt.gz")
    assert (record.dryad_digest, record.dryad_digest_checked) == (None, False)


def test_a_file_zenodo_lacks_is_a_key_error(server: Any) -> None:
    server(_routes())
    with dr.make_client() as client, pytest.raises(KeyError, match="no f26.txt.gz"):
        dr.fetch_file(client, DOI, "f26.txt.gz")


def test_the_registered_retriever_repeats_the_lookup_and_the_checks(
    server: Any,
) -> None:
    routes = _routes()
    srv = server(routes)
    retriever = RETRIEVERS["torchcell.literature.retrieve.dryad_zenodo"]
    assert retriever(dryad_doi=DOI, record_id=6565864, path="f2.txt.gz") == _data(2)
    assert SEARCH not in [u for u, _ in srv.seen]
    routes[RECORD] = httpx.Response(
        200, json={"id": 6565864, "doi": "10.5281/zenodo.6565864", "files": []}
    )
    with pytest.raises(ValueError, match="carries 10.5281/zenodo.6565864"):
        retriever(dryad_doi=DOI, record_id=6565864, path="f2.txt.gz")
