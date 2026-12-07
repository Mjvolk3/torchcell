# torchcell/literature/dryad.py
# [[torchcell.literature.dryad]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/dryad.py
# Test file: tests/torchcell/literature/test_dryad.py
"""A Dryad deposit's files, read from the Zenodo record that carries the same DOI.

Dryad's file download answers HTTP 401 ("must have current bearer token") without an
API account, while its dataset and file-listing endpoints answer without one. Zenodo
holds copies of many Dryad deposits under the Dryad DOI (Nguyen Ba 2022,
``10.5061/dryad.1rn8pk0vd``, is Zenodo record 6565864, CC0, 26 files; its
``pheno_data_23C.txt.gz`` hashed to the sha256 Dryad lists, measured 2026-12-07).

Steps:

1. :func:`dryad_listing` reads the deposit's current version and every page of its
   file listing (``/api/v2/versions/<id>/files``, 20 entries a page, followed through
   ``_links.next``); the entries read must equal the ``total`` Dryad reports. Reading
   the first page only once made 6 of 26 files look absent.
2. :func:`zenodo_record_for_doi` searches Zenodo for ``doi:"<dryad doi>"``. The record
   must carry exactly that DOI; no hit is ``None``, two hits raise.
3. :func:`plan` pairs each Dryad file with the Zenodo file of the same name.
4. :func:`dryad_zenodo` (registered as ``retrieve.dryad_zenodo``) GETs one file from
   Zenodo, checks it against the md5 Zenodo lists and against the digest Dryad lists
   (sha-256, sha-1 or md5, whichever ``digestType`` names) and raises
   :class:`DigestMismatchError` on any difference. A Dryad entry without a digest is
   checked against Zenodo's md5 only, and the record says the Dryad digest was absent.

The record (:class:`DryadZenodoFile`) uses method ``zenodo`` and the
``dryad_zenodo`` retriever, so a rebuild re-runs the lookup and both checks.

Command line, for a raw-stage session::

    python -m torchcell.literature.dryad list <dryad-doi>
    python -m torchcell.literature.dryad fetch <dryad-doi> <file name> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import shlex
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from torchcell.literature.manifest import RetrievalMethod, RetrievalRecord

DRYAD_HOST = "https://datadryad.org"
ZENODO_RECORDS = "https://zenodo.org/api/records"
#: A generic, non-browser User-Agent (Zenodo refuses a browser string; see
#: ``retrieve.PLAIN_UA_HOSTS``).
DRYAD_UA = "torchcell-literature"
R_DRYAD_ZENODO = "torchcell.literature.retrieve.dryad_zenodo"
_HASHES = {"sha-256": "sha256", "sha256": "sha256", "sha-1": "sha1", "md5": "md5"}


class DigestMismatchError(ValueError):
    """The bytes Zenodo served do not hash to the digest Zenodo or Dryad lists."""


class DryadFile(BaseModel):
    """One file of a Dryad deposit's listing."""

    model_config = ConfigDict(extra="forbid")

    path: str
    size: int
    digest: str | None = None
    digest_type: str | None = None


class DryadListing(BaseModel):
    """Every file of a Dryad deposit's current version."""

    model_config = ConfigDict(extra="forbid")

    doi: str
    version: str = Field(description="The version's API path, /api/v2/versions/<id>.")
    files: list[DryadFile]


class ZenodoFile(BaseModel):
    """One file of a Zenodo record."""

    model_config = ConfigDict(extra="forbid")

    key: str
    size: int
    checksum: str = Field(description="Zenodo's '<algorithm>:<hex>', md5 today.")
    url: str


class ZenodoRecord(BaseModel):
    """A Zenodo record found by DOI."""

    model_config = ConfigDict(extra="forbid")

    record_id: int
    doi: str
    files: list[ZenodoFile]


class PlannedFile(BaseModel):
    """A Dryad file and the Zenodo copy of it, when Zenodo holds one."""

    model_config = ConfigDict(extra="forbid")

    dryad: DryadFile
    zenodo: ZenodoFile | None


class DryadPlan(BaseModel):
    """A Dryad deposit paired with its Zenodo record."""

    model_config = ConfigDict(extra="forbid")

    doi: str
    zenodo_record: int | None
    files: list[PlannedFile]

    @property
    def missing(self) -> list[str]:
        """Dryad files Zenodo does not hold."""
        return [f.dryad.path for f in self.files if f.zenodo is None]


class DryadZenodoFile(BaseModel):
    """Provenance of one Dryad file read from its Zenodo copy."""

    model_config = ConfigDict(extra="forbid")

    dryad_doi: str
    zenodo_record: int
    path: str
    source_url: str
    method: RetrievalMethod = RetrievalMethod.zenodo
    retriever: str = R_DRYAD_ZENODO
    command: str
    bytes: int
    sha256: str
    zenodo_checksum: str
    dryad_digest: str | None
    dryad_digest_type: str | None
    dryad_digest_checked: bool = Field(
        description="False when Dryad lists no digest (Zenodo's md5 was still checked)."
    )
    retrieved_at: str

    def retrieval_record(self) -> RetrievalRecord:
        """The manifest record whose retriever repeats the lookup and the checks."""
        return RetrievalRecord(
            method=self.method,
            source_url=self.source_url,
            retriever=self.retriever,
            params={
                "dryad_doi": self.dryad_doi,
                "record_id": self.zenodo_record,
                "path": self.path,
            },
            sha256=self.sha256,
            retrieved_at=self.retrieved_at,
        )


def make_client() -> httpx.Client:
    """A client for Dryad and Zenodo: redirects followed, the generic User-Agent."""
    return httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(600.0, connect=60.0),
        headers={"User-Agent": DRYAD_UA},
    )


def _bare_doi(doi: str) -> str:
    return doi.strip().removeprefix("doi:").removeprefix("https://doi.org/")


def _get_json(client: httpx.Client, url: str) -> Any:
    resp = client.get(url)
    resp.raise_for_status()
    return resp.json()


def dryad_listing(client: httpx.Client, doi: str) -> DryadListing:
    """Every file of the deposit's current version, all pages read."""
    bare = _bare_doi(doi)
    dataset = _get_json(
        client, f"{DRYAD_HOST}/api/v2/datasets/{quote('doi:' + bare, safe='')}"
    )
    version = str(dataset["_links"]["stash:version"]["href"])
    files: list[DryadFile] = []
    href: str | None = f"{version}/files"
    total: int | None = None
    while href is not None:
        page = _get_json(client, DRYAD_HOST + href)
        total = int(page["total"])
        for entry in page["_embedded"]["stash:files"]:
            files.append(
                DryadFile(
                    path=entry["path"],
                    size=int(entry["size"]),
                    digest=entry.get("digest"),
                    digest_type=entry.get("digestType"),
                )
            )
        nxt = page["_links"].get("next")
        href = str(nxt["href"]) if nxt else None
    if total is None or len(files) != total:
        raise ValueError(
            f"Dryad listing of {bare} read {len(files)} files, the API reports {total}"
        )
    return DryadListing(doi=bare, version=version, files=files)


def zenodo_search_url(doi: str) -> str:
    """The Zenodo search for records carrying ``doi``."""
    return f"{ZENODO_RECORDS}?q={quote(f'doi:"{_bare_doi(doi)}"', safe='')}"


def zenodo_record(client: httpx.Client, record_id: int) -> ZenodoRecord:
    """One Zenodo record with its file list."""
    record = _get_json(client, f"{ZENODO_RECORDS}/{record_id}")
    return ZenodoRecord(
        record_id=int(record["id"]),
        doi=str(record["doi"]),
        files=[
            ZenodoFile(
                key=f["key"],
                size=int(f["size"]),
                checksum=f["checksum"],
                url=f["links"]["self"],
            )
            for f in record["files"]
        ],
    )


def zenodo_record_for_doi(client: httpx.Client, doi: str) -> ZenodoRecord | None:
    """The Zenodo record whose DOI is ``doi``, None when Zenodo holds none."""
    bare = _bare_doi(doi).lower()
    hits = _get_json(client, zenodo_search_url(doi))["hits"]["hits"]
    exact = [h for h in hits if str(h.get("doi", "")).lower() == bare]
    if not exact:
        return None
    if len(exact) > 1:
        ids = [h["id"] for h in exact]
        raise ValueError(f"{len(exact)} Zenodo records carry {bare}: {ids}")
    return zenodo_record(client, int(exact[0]["id"]))


def plan(client: httpx.Client, doi: str) -> DryadPlan:
    """The deposit's files, each paired with its Zenodo copy (None if Zenodo has none)."""
    listing = dryad_listing(client, doi)
    record = zenodo_record_for_doi(client, doi)
    by_name = {f.key: f for f in record.files} if record else {}
    return DryadPlan(
        doi=listing.doi,
        zenodo_record=record.record_id if record else None,
        files=[PlannedFile(dryad=f, zenodo=by_name.get(f.path)) for f in listing.files],
    )


def _check(data: bytes, algorithm: str, expected: str, what: str) -> None:
    got = hashlib.new(algorithm, data).hexdigest()
    if got != expected.lower():
        raise DigestMismatchError(f"{what}: {algorithm} {got}, listed {expected}")


def fetch_planned(
    client: httpx.Client, doi: str, record_id: int, entry: PlannedFile
) -> tuple[bytes, DryadZenodoFile]:
    """Read one planned file from Zenodo and check both listed digests."""
    if entry.zenodo is None:
        raise KeyError(f"Zenodo record {record_id} has no {entry.dryad.path}")
    resp = client.get(entry.zenodo.url)
    resp.raise_for_status()
    data = resp.content
    what = f"{entry.dryad.path} from Zenodo {record_id}"
    algorithm, _, value = entry.zenodo.checksum.partition(":")
    _check(data, algorithm, value, f"{what} (Zenodo checksum)")
    checked = False
    if entry.dryad.digest is not None:
        kind = (entry.dryad.digest_type or "").lower()
        if kind not in _HASHES:
            raise ValueError(f"Dryad digestType {entry.dryad.digest_type!r} unknown")
        _check(data, _HASHES[kind], entry.dryad.digest, f"{what} (Dryad digest)")
        checked = True
    record = DryadZenodoFile(
        dryad_doi=_bare_doi(doi),
        zenodo_record=record_id,
        path=entry.dryad.path,
        source_url=entry.zenodo.url,
        command=shlex.join(
            [
                "curl",
                "--fail",
                "-sSL",
                "-A",
                DRYAD_UA,
                "-o",
                entry.dryad.path,
                entry.zenodo.url,
            ]
        ),  # fmt: skip
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        zenodo_checksum=entry.zenodo.checksum,
        dryad_digest=entry.dryad.digest,
        dryad_digest_type=entry.dryad.digest_type,
        dryad_digest_checked=checked,
        retrieved_at=datetime.now(UTC).isoformat(),
    )
    return data, record


def fetch_file(
    client: httpx.Client, doi: str, path: str
) -> tuple[bytes, DryadZenodoFile]:
    """Find the Zenodo copy of one Dryad file and read it with both checks."""
    planned = plan(client, doi)
    entry = next((f for f in planned.files if f.dryad.path == path), None)
    if entry is None:
        raise KeyError(f"Dryad deposit {planned.doi} lists no {path}")
    if planned.zenodo_record is None:
        raise LookupError(f"Zenodo holds no record with DOI {planned.doi}")
    return fetch_planned(client, doi, planned.zenodo_record, entry)


def dryad_zenodo(dryad_doi: str, record_id: int, path: str) -> bytes:
    """Re-read a recorded Dryad file from Zenodo (the ``retrieve.dryad_zenodo`` path).

    The Zenodo record must still carry ``dryad_doi`` and hold ``path``; the bytes are
    checked against both listed digests.
    """
    with make_client() as client:
        record = zenodo_record(client, record_id)
        if record.doi.lower() != _bare_doi(dryad_doi).lower():
            raise ValueError(
                f"Zenodo {record_id} carries {record.doi}, not {dryad_doi}"
            )
        listing = dryad_listing(client, dryad_doi)
        dryad = next((f for f in listing.files if f.path == path), None)
        if dryad is None:
            raise KeyError(f"Dryad deposit {dryad_doi} lists no {path}")
        zen = next((f for f in record.files if f.key == path), None)
        entry = PlannedFile(dryad=dryad, zenodo=zen)
        return fetch_planned(client, dryad_doi, record_id, entry)[0]


def main(argv: list[str] | None = None) -> int:
    """``list`` prints the pairing; ``fetch`` writes one file and prints its record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lister = sub.add_parser("list", help="Dryad files and their Zenodo copies.")
    lister.add_argument("doi")
    fetch = sub.add_parser("fetch", help="Write one file; print its record.")
    fetch.add_argument("doi")
    fetch.add_argument("path")
    fetch.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with make_client() as client:
        if args.command == "list":
            print(plan(client, args.doi).model_dump_json(indent=2))
            return 0
        dest = args.out / args.path
        if dest.exists():
            raise FileExistsError(f"{dest} exists; refusing to overwrite it")
        data, record = fetch_file(client, args.doi, args.path)
    args.out.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(record.model_dump_json(indent=2))
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
