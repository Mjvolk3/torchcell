# torchcell/literature/retrieve.py
# [[torchcell.literature.retrieve]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/retrieve.py
# Test file: tests/torchcell/literature/test_provenance.py
"""Versioned artifact retrievers.

Retrieval provenance references these functions by dotted path (not a free-form
shell command), so *how* an artifact was fetched is versioned source code we can
test and re-run. A ``RetrievalRecord`` stores the retriever's dotted path + its
params; ``run_retriever`` resolves and calls it.

Retrieval-method reality (verified 2026.07): Springer ESM
(``static-content.springer.com``) and the PMC OA API are scriptable; PMC file
downloads (JS proof-of-work) and ``nature.com`` (auth redirect) are not -- those
route through Zotero or, in future, the Radiant VM endpoint (issue #20).

Measured 2026-10-07 and again 2026-12-07 (``oa.fcgi?id=PMC3404734``, HTTP 404): the
PMC OA web service is retired, so its ``pmc_oa_api`` retriever was removed on
2026-12-07; no stored record names it (the ``RetrievalMethod.pmc_oa_api`` value stays,
since records of files fetched through other NCBI services carry it). Its successor is
the PMC Article Datasets bucket on AWS (``pmc-oa-opendata``), read with
:func:`pmc_cloud_object`. The supplementary-file retrievers used by
``torchcell.literature.capture_si`` (:func:`pmc_cloud_object`,
:func:`plos_supplementary`, :func:`elsevier_mmc`, plus :func:`springer_esm` and
:func:`direct_url`) are each a plain GET of one URL built from their params.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Iterator
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120 Safari/537.36 torchcell-literature"
)

_PLAIN_UA = "torchcell-literature (+https://github.com/Mjvolk3/torchcell)"
"""The non-browser User-Agent, for hosts that refuse a browser string.

Zenodo answers :data:`_UA` with HTTP **403** and a non-browser agent with 200/206
(measured 2026-10-07 with curl: ``torchcell-literature``, ``python-httpx/0.27.0`` and
``Mozilla/5.0 torchcell-literature`` all 206, the Chrome 120 string 403), so a recorded
``zip_member`` retrieval of the PRECISE-1K archive did not re-run. The browser string is
kept as the default because the publisher CDNs the other retrievers use were chosen
against it; only the hosts in :data:`PLAIN_UA_HOSTS` get this one.
"""

PLAIN_UA_HOSTS: frozenset[str] = frozenset({"zenodo.org", "figshare.com"})
"""Hosts served :data:`_PLAIN_UA` instead of the browser string.

Matched on the URL's host, exactly or as a subdomain of a listed host: ``zenodo.org``
covers ``sandbox.zenodo.org`` (the same software), and the match is on a dotted boundary,
so a host that merely ends in the same letters (``notzenodo.org``) is not covered. A host
is added here only after its refusal is measured, with the measurement recorded.

``figshare.com`` (its ``ndownloader.figshare.com`` file host), measured 2026-10-11 with
curl on file 43268517 (Hale 2024 ``code.zip``): ``torchcell-literature`` and
``python-httpx/0.27.0`` 200 with all 84,433 bytes, the Chrome 120 string 202 with an
empty body, so a recorded ``zip_member`` retrieval of the Figshare archive did not
re-run under the browser string.
"""

#: The PMC Article Datasets bucket: ``<PMCID>.<version>/<file>`` per article version.
PMC_CLOUD_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
#: Elsevier's asset CDN; supplementary files are ``1-s2.0-<PII>-mmc<N>.<ext>``.
ELSEVIER_ARS = "https://ars.els-cdn.com/content/image"


def user_agent_for(url: str) -> str:
    """The User-Agent this URL's host is served.

    :data:`_PLAIN_UA` for a host in :data:`PLAIN_UA_HOSTS` (or a subdomain of one),
    :data:`_UA` otherwise. Case-insensitive, since a host name is.
    """
    host = (urlsplit(url).hostname or "").lower()
    return (
        _PLAIN_UA
        if any(host == plain or host.endswith(f".{plain}") for plain in PLAIN_UA_HOSTS)
        else _UA
    )


def _get(url: str, *, timeout: float = 120.0) -> bytes:
    """GET a URL following redirects; raise on non-2xx (no silent partials)."""
    with httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": user_agent_for(url)},
    ) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.content


def springer_esm(url: str) -> bytes:
    """Retrieve a Springer ESM (supplementary) file.

    ``static-content.springer.com/esm/...`` is a directly scriptable CDN (unlike
    nature.com's auth gate). Example ``url``:
    ``https://static-content.springer.com/esm/art%3A10.1038%2Fnmeth.1534/MediaObjects/41592_2010_BFnmeth1534_MOESM167_ESM.pdf``
    """
    return _get(url)


def direct_url(url: str) -> bytes:
    """Retrieve any directly-downloadable URL (Dryad, GEO, lab servers, Zenodo).

    A Zenodo URL is sent the non-browser User-Agent (:data:`PLAIN_UA_HOSTS`), which is
    what it answers; the browser string gets 403 there.
    """
    return _get(url)


def zip_member(url: str, member: str, container_sha256: str | None) -> bytes:
    """Retrieve one member file out of a zip archive served at ``url``.

    The whole container is downloaded and, when ``container_sha256`` is given, its
    sha256 is asserted BEFORE any member is read, so a rebuild that meets a re-packed
    archive whose contents changed fails loudly instead of silently yielding a
    different member. ``None`` is for hosts that re-zip per request with a fresh
    container hash but stable members (Europe PMC's supplementaryFiles endpoint,
    measured 2026-09-12: two retrievals, two container hashes, one member hash); the
    member's own sha256, pinned by the caller, is then the only anchor. The member
    bytes are returned as-is.
    """
    import hashlib
    import io
    import zipfile

    container = _get(url, timeout=1800.0)
    if container_sha256 is not None:
        got = hashlib.sha256(container).hexdigest()
        if got != container_sha256:
            raise ValueError(
                f"zip container sha256 mismatch for {url}: got {got}, "
                f"expected {container_sha256}"
            )
    with zipfile.ZipFile(io.BytesIO(container)) as archive:
        return archive.read(member)


class ContainerHashMismatchError(ValueError):
    """A streamed archive's bytes no longer hash to the sha256 its record pins."""


class _HashingStream(io.RawIOBase):
    """Read-only file object over an iterator of byte chunks that hashes as it reads."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks
        self._buffer = b""
        self.digest = hashlib.sha256()
        self.md5 = hashlib.md5()

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        while not self._buffer:
            chunk = next(self._chunks, None)
            if chunk is None:
                return 0
            self.digest.update(chunk)
            self.md5.update(chunk)
            self._buffer = chunk
        n = min(len(buffer), len(self._buffer))
        buffer[:n] = self._buffer[:n]
        self._buffer = self._buffer[n:]
        return n

    def drain(self) -> None:
        """Consume (and hash) every remaining chunk."""
        if self._buffer:
            self._buffer = b""
        for chunk in self._chunks:
            self.digest.update(chunk)
            self.md5.update(chunk)


def _stream_tar_member(url: str, member: str) -> tuple[bytes | None, str, str]:
    """Stream the tar at ``url``; return the member (None when absent) and the
    container's sha256 and md5, so a caller checks the container before the member.
    """
    import tarfile

    found: bytes | None = None
    with (
        httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(600.0),
            headers={"User-Agent": user_agent_for(url)},
        ) as client,
        client.stream("GET", url) as resp,
    ):
        resp.raise_for_status()
        raw = _HashingStream(resp.iter_bytes(chunk_size=8 << 20))
        with tarfile.open(
            fileobj=io.BufferedReader(raw, buffer_size=8 << 20), mode="r|*"
        ) as archive:
            for info in archive:
                if info.name == member and info.isfile():
                    handle = archive.extractfile(info)
                    if handle is None:
                        raise KeyError(f"{member} is not a regular file in {url}")
                    found = handle.read()
        raw.drain()
    return found, raw.digest.hexdigest(), raw.md5.hexdigest()


def _require_member(found: bytes | None, member: str, url: str) -> bytes:
    if found is None:
        raise KeyError(f"{member} is not a member of the tar served at {url}")
    return found


def tar_member(url: str, member: str, container_sha256: str) -> bytes:
    """Retrieve one member file out of a (possibly gzip-compressed) tar served at ``url``.

    The container is STREAMED, never held in memory or on disk: it can be larger than
    either (Boocock 2025's Zenodo deposit is one 111.9 GB ``.tar.gz``). Its bytes are
    hashed as they pass, the member is read when the tar stream reaches it, and the rest
    is drained so the whole container's sha256 is checked before the member is
    returned; a container whose bytes changed raises :class:`ContainerHashMismatchError`
    and a member that is not in it raises ``KeyError``.
    """
    found, got, _ = _stream_tar_member(url, member)
    if got != container_sha256:
        raise ContainerHashMismatchError(
            f"tar container sha256 mismatch for {url}: got {got}, "
            f"expected {container_sha256}"
        )
    return _require_member(found, member, url)


def tar_member_pin(
    url: str, member: str, container_md5: str | None
) -> tuple[bytes, str]:
    """First retrieval of a tar member: the member and the container sha256 to pin.

    A repository lists an archive's md5 (Zenodo) but rarely its sha256, which a
    :func:`tar_member` record needs. This streams the container once as
    :func:`tar_member` does, checks it against ``container_md5`` when the repository
    lists one (:class:`ContainerHashMismatchError` otherwise), and returns the member
    with the container's sha256. The record then names :func:`tar_member` with that
    sha256, so every later retrieval checks it. Only the member is kept; the container
    is never written to disk, so only the member's size counts against a storage
    limit.
    """
    found, sha256, md5 = _stream_tar_member(url, member)
    if container_md5 is not None and md5 != container_md5.lower():
        raise ContainerHashMismatchError(
            f"tar container md5 mismatch for {url}: got {md5}, listed {container_md5}"
        )
    return _require_member(found, member, url), sha256


def pmc_cloud_url(key: str) -> str:
    """HTTPS URL of one object in the PMC Article Datasets bucket."""
    return f"{PMC_CLOUD_BUCKET}/{quote(key, safe='/')}"


def pmc_cloud_object(key: str) -> bytes:
    """Retrieve one object of the PMC Article Datasets bucket (``pmc-oa-opendata``).

    ``key`` is the bucket key, ``<PMCID>.<version>/<file>``, e.g.
    ``PMC11176082.1/41588_2024_1769_MOESM3_ESM.xlsx``. The bucket holds the
    open-access and author-manuscript subsets of PMC, one prefix per article version,
    and is the scriptable successor of the retired OA package service.
    """
    return _get(pmc_cloud_url(key))


def plos_supplementary_url(journal: str, object_doi: str) -> str:
    """PLOS article-file URL of one supplementary object (``<doi>.s001`` ...)."""
    return (
        f"https://journals.plos.org/{journal}/article/file"
        f"?id={object_doi}&type=supplementary"
    )


def plos_supplementary(journal: str, object_doi: str) -> bytes:
    """Retrieve one PLOS supplementary file by its object DOI.

    ``journal`` is the site slug (``plosgenetics``, ``plosone`` ...) and
    ``object_doi`` the file's own DOI, e.g. ``10.1371/journal.pgen.1004120.s001``. The
    URL redirects to a signed storage URL that changes per request; the article-file
    URL is the stable one and is what the record keeps.
    """
    return _get(plos_supplementary_url(journal, object_doi))


def elsevier_mmc_url(pii: str, filename: str) -> str:
    """Elsevier CDN URL of a supplementary file (``filename`` like ``mmc2.xlsx``)."""
    return f"{ELSEVIER_ARS}/1-s2.0-{pii}-{filename}"


def elsevier_mmc(pii: str, filename: str) -> bytes:
    """Retrieve one Elsevier / Cell Press supplementary file from ``ars.els-cdn.com``.

    ``pii`` is the article's PII without punctuation (Crossref ``alternative-id``,
    e.g. ``S2405471220303665``) and ``filename`` the multimedia component name
    (``mmc1.pdf``). The CDN serves these directly although ScienceDirect and cell.com
    article pages answer scripted clients with HTTP 403.
    """
    return _get(elsevier_mmc_url(pii, filename))


def internet_archive(url: str, timestamp: str) -> bytes:
    """Retrieve the unmodified bytes of one Wayback Machine capture of ``url``.

    ``timestamp`` is the recorded capture time (``YYYYMMDDhhmmss``); the bytes come
    from ``https://web.archive.org/web/<timestamp>id_/<url>``. A capture that is not at
    that time (the archive redirects to the nearest one) or that is an HTML stub in
    place of the file is refused, and the archive's transient overload answers are
    retried a bounded number of times; see :mod:`torchcell.literature.wayback`.
    """
    from torchcell.literature.wayback import internet_archive as read

    return read(url, timestamp)


def dryad_zenodo(dryad_doi: str, record_id: int, path: str) -> bytes:
    """Retrieve one file of a Dryad deposit from the Zenodo record with its DOI.

    Dryad downloads answer HTTP 401 without an API token; Zenodo holds many Dryad
    deposits under the same DOI. The bytes are checked against the md5 Zenodo lists
    and the digest Dryad lists; see :mod:`torchcell.literature.dryad`.
    """
    from torchcell.literature.dryad import dryad_zenodo as read

    return read(dryad_doi, record_id, path)


class ArchiveHashMismatchError(ValueError):
    """A local-archive file's bytes no longer hash to the sha256 its record pins."""


def local_archive(path: str, sha256: str) -> bytes:
    """Read one file out of a local archive, refusing bytes that do not hash to ``sha256``.

    For in-house material with no public URL (the thesis archive on ``/bulk``): the
    archive keeps its own manifest of where every file originally lived, and the
    record pins the sha256 that manifest lists. A rebuild re-reads the archive copy; a
    file edited, replaced or truncated since raises :class:`ArchiveHashMismatchError`
    instead of being followed, and a missing file raises ``FileNotFoundError``.
    """
    import hashlib
    from pathlib import Path

    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise ArchiveHashMismatchError(
            f"local archive sha256 mismatch for {path}: got {got}, expected {sha256}"
        )
    return data


def git_clone_commands(repo: str, commit: str, directory: str) -> list[list[str]]:
    """The commands that put ``repo`` at ``commit`` in ``directory``, in order.

    ``gh repo clone`` (which carries the owner's authentication to a private
    repository) with a depth-1 clone of the default branch, then a depth-1 fetch of the
    pinned commit (a no-op when it is already the tip) and a detached checkout of it.
    The list is what :func:`git_checkout` runs and what a provenance note prints.
    """
    return [
        ["gh", "repo", "clone", repo, directory, "--", "--depth", "1"],
        ["git", "-C", directory, "fetch", "--depth", "1", "origin", commit],
        ["git", "-C", directory, "checkout", "--detach", commit],
    ]


def git_checkout(repo: str, commit: str, directory: str) -> None:
    """Clone ``repo`` into ``directory`` and check out ``commit`` (an empty or absent
    directory only); a checkout whose ``HEAD`` is not ``commit`` afterwards raises.
    """
    import subprocess

    for command in git_clone_commands(repo, commit, directory):
        subprocess.run(command, check=True, capture_output=True)
    head = subprocess.run(
        ["git", "-C", directory, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != commit:
        raise ValueError(f"{repo} checked out at {head}, not the pinned {commit}")


def git_show(directory: str, commit: str, path_in_repo: str) -> bytes:
    """The bytes of ``path_in_repo`` as committed at ``commit`` in a local clone.

    Read from the commit's tree (``git show <commit>:<path>``), not the working tree,
    so a file edited after checkout is never what is returned.
    """
    import subprocess

    return subprocess.run(
        ["git", "-C", directory, "show", f"{commit}:{path_in_repo}"],
        check=True,
        capture_output=True,
    ).stdout


def git_repository(repo: str, commit: str, path_in_repo: str) -> bytes:
    """Retrieve one file of a git repository at a pinned commit.

    ``repo`` is ``<owner>/<name>`` on GitHub. The repository is cloned into a temporary
    directory by :func:`git_clone_commands` (``gh`` authentication is needed for a
    private repository), and the file is read out of the pinned commit's tree.
    """
    import tempfile

    with tempfile.TemporaryDirectory(prefix="torchcell-git-") as scratch:
        directory = f"{scratch}/repo"
        git_checkout(repo, commit, directory)
        return git_show(directory, commit, path_in_repo)


# Registry: dotted path -> retriever. RetrievalRecord.retriever names a key here.
# The ``radiant_endpoint`` RetrievalMethod slot (issue #20) is intentionally left
# without a retriever here: it is reserved for the Radiant VM serving library-rebuild
# artifacts, a separate concern from the private literature endpoint in
# ``torchcell.literature.server`` (which runs on GilaHyper). Its retriever is added
# when that rebuild path is actually built.
RETRIEVERS: dict[str, Callable[..., bytes]] = {
    "torchcell.literature.retrieve.springer_esm": springer_esm,
    "torchcell.literature.retrieve.direct_url": direct_url,
    "torchcell.literature.retrieve.zip_member": zip_member,
    "torchcell.literature.retrieve.tar_member": tar_member,
    "torchcell.literature.retrieve.pmc_cloud_object": pmc_cloud_object,
    "torchcell.literature.retrieve.plos_supplementary": plos_supplementary,
    "torchcell.literature.retrieve.elsevier_mmc": elsevier_mmc,
    "torchcell.literature.retrieve.local_archive": local_archive,
    "torchcell.literature.retrieve.git_repository": git_repository,
    "torchcell.literature.retrieve.internet_archive": internet_archive,
    "torchcell.literature.retrieve.dryad_zenodo": dryad_zenodo,
}
