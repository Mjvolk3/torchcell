# torchcell/sequence/genome/provision.py
# [[torchcell.sequence.genome.provision]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/sequence/genome/provision.py
# Test file: tests/torchcell/sequence/genome/test_provision.py
"""Deposit one annotated assembly into the genomes tier from a data row.

The fetch, check, manifest and deposit steps of ``scripts/provision_yeast_genomes.py``
and ``scripts/provision_bacterial_genomes.py``, with the strain taken out of the code:
a :class:`NcbiAssemblySource` or an :class:`AuthorSiteSource` says where one strain's
files come from, and :func:`provision` does the rest. A new strain is therefore a row
(``database/genome_sources/<assembly_set>.json``, a :class:`GenomeSourceRow`), written by
the onboarding pipeline's host stage after it has deposited the set, never a new script.

Integrity, as in the scripts:

- An NCBI member is checked against the md5 its assembly directory publishes in
  ``md5checksums.txt``; the sha256 the manifest pins is computed from the bytes that
  passed. A changed upstream file fails its md5 check and stops the deposit.
- An author site publishes no checksum, so each member carries the sha256 measured at
  its first retrieval (:func:`pin_author_site`), and a later fetch whose bytes differ
  stops. A changed upstream file is a new versioned set, never an overwrite.

Steps of :func:`provision`, each stopping before anything reaches the tier: fetch every
member into the staging directory through the recorded ``direct_url`` retriever (a file
already there is reused only when it still matches its ``.retrieval.json`` sidecar);
check it; build one ``GenomeManifest``; copy into the set directory (an existing file
stops the deposit); ``deposit_assembly_set`` and ``verify_assembly_set``; read the set
back (:func:`readback`), which is the measurement behind ``GenomeSourceRow.annotated``.

Downloaded files are untrusted: the staging directory holds nothing else, and nothing
in it is ever imported or executed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from torchcell.literature.manifest import (
    ArtifactRecord,
    RetrievalMethod,
    RetrievalRecord,
    sha256_file,
)
from torchcell.literature.retrieve import RETRIEVERS
from torchcell.sequence.genome.bacterial import read_fasta
from torchcell.sequence.genome.registry import (
    MANIFEST_FILENAME,
    ROLE_ANNOTATION,
    ROLE_INDEX,
    ROLE_SEQUENCE,
    GenomeManifest,
    assembly_set_dir,
    deposit_assembly_set,
    genomes_root,
    resolve,
    verify_assembly_set,
)

REPO: Final = Path(__file__).resolve().parents[3]
#: One :class:`GenomeSourceRow` per set the pipeline deposited, named by the set.
SOURCES_DIR: Final = REPO / "database" / "genome_sources"
DIRECT_URL: Final = "torchcell.literature.retrieve.direct_url"
NCBI_ALL: Final = "https://ftp.ncbi.nlm.nih.gov/genomes/all"
MD5_LISTING: Final = "md5checksums.txt"
SIDECAR_SUFFIX: Final = ".retrieval.json"
NCBI_FASTA_SUFFIX: Final = "_genomic.fna.gz"
NCBI_GFF_SUFFIX: Final = "_genomic.gff.gz"

Get = Callable[[str], bytes]


def direct_get(url: str) -> bytes:
    """One GET through the retriever a ``RetrievalRecord`` names (``direct_url``)."""
    return RETRIEVERS[DIRECT_URL](url)


class _Frozen(BaseModel):
    """Frozen, closed records: a source row is provenance, never edited in place."""

    model_config = ConfigDict(frozen=True, extra="forbid")


def ncbi_stem(accession: str, assembly_name: str) -> str:
    """The prefix of every file in an NCBI assembly directory.

    NCBI writes the assembly name into its paths with each space as an underscore
    (``Y55 Assembly v2`` is ``GCA_903819135.2_Y55_Assembly_v2``).
    """
    return f"{accession}_{assembly_name.replace(' ', '_')}"


def ncbi_directory_url(accession: str, assembly_name: str) -> str:
    """An assembly's own directory under ``genomes/all``, where its md5 listing lives."""
    digits = accession.split("_")[1].split(".")[0]
    parts = "/".join(digits[i : i + 3] for i in (0, 3, 6))
    stem = ncbi_stem(accession, assembly_name)
    return f"{NCBI_ALL}/{accession[:3]}/{parts}/{stem}"


class NcbiAssemblySource(_Frozen):
    """One NCBI assembly: the members a genome class and the gate read."""

    kind: Literal["ncbi"] = "ncbi"
    assembly_set: str
    organism: str = Field(description='The binomial, "Saccharomyces cerevisiae".')
    strain: str
    source: str
    release: str
    accession: str = Field(pattern=r"^GC[AF]_\d{9}\.\d+$")
    assembly_name: str = Field(min_length=1)
    notes: str

    @property
    def stem(self) -> str:
        """The prefix every member file carries."""
        return ncbi_stem(self.accession, self.assembly_name)

    @property
    def directory_url(self) -> str:
        """The assembly's NCBI directory."""
        return ncbi_directory_url(self.accession, self.assembly_name)

    @property
    def members(self) -> dict[str, str]:
        """Member file name to its role in the set."""
        return {
            f"{self.stem}_genomic.gbff.gz": ROLE_ANNOTATION,
            f"{self.stem}{NCBI_GFF_SUFFIX}": ROLE_ANNOTATION,
            f"{self.stem}{NCBI_FASTA_SUFFIX}": ROLE_SEQUENCE,
            f"{self.stem}_protein.faa.gz": ROLE_SEQUENCE,
            f"{self.stem}_assembly_report.txt": ROLE_INDEX,
        }

    @property
    def required(self) -> frozenset[str]:
        """The members without which the set is not a genome with its annotation."""
        return frozenset(
            (f"{self.stem}{NCBI_GFF_SUFFIX}", f"{self.stem}{NCBI_FASTA_SUFFIX}")
        )


class AuthorSiteMember(_Frozen):
    """One file of an author-hosted release, pinned by the sha256 first measured."""

    site_path: str = Field(description="Path under the release's base URL.")
    role: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @property
    def name(self) -> str:
        """The member's file name in the flat set directory."""
        return self.site_path.rsplit("/", 1)[-1]


class AuthorSiteSource(_Frozen):
    """An assembly set taken from its authors' own data page, which lists no digest."""

    kind: Literal["author_site"] = "author_site"
    assembly_set: str
    organism: str
    strain: str
    source: str
    release: str
    citation_key: str
    base_url: str
    members: tuple[AuthorSiteMember, ...] = Field(min_length=1)
    notes: str


GenomeSource = Annotated[
    NcbiAssemblySource | AuthorSiteSource, Field(discriminator="kind")
]


class Readback(_Frozen):
    """What a deposited set reads back as: its sequences and its GFF gene features."""

    assembly_set: str
    sequences: int = Field(description="FASTA records over the set's genome members.")
    base_pairs: int
    gff_genes: int = Field(description='GFF3 rows of type "gene".')
    gff_pseudogenes: int = Field(description='GFF3 rows of type "pseudogene".')
    gff_cds: int = Field(description='GFF3 rows of type "CDS".')

    @property
    def annotated(self) -> bool:
        """A sequence with gene rows on it: the minimum a host must have."""
        return self.sequences > 0 and self.gff_genes > 0


class GenomeSourceRow(_Frozen):
    """A set the pipeline deposited: its source, and what the deposit read back as."""

    source: GenomeSource
    readback: Readback
    found_by: str = Field(
        min_length=1,
        description="The lookup that named this source: the query and where it ran.",
    )
    deposited_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    citation_key: str | None = Field(
        default=None, description="The dataset whose host stage deposited the set."
    )

    @property
    def annotated(self) -> bool:
        """Whether the deposited set read back with a sequence and gene rows."""
        return self.readback.annotated


def source_row_path(assembly_set: str, directory: Path = SOURCES_DIR) -> Path:
    """Where the row of one deposited set is committed."""
    return directory / f"{assembly_set}.json"


def load_source_rows(directory: Path = SOURCES_DIR) -> tuple[GenomeSourceRow, ...]:
    """Every committed source row, in file-name order; a row under another name raises."""
    rows = []
    for path in sorted(directory.glob("*.json")):
        row = GenomeSourceRow.model_validate_json(path.read_text())
        if path.stem != row.source.assembly_set:
            raise ValueError(
                f"{path} holds the row of {row.source.assembly_set!r}; a source row "
                "is named by its assembly set"
            )
        rows.append(row)
    return tuple(rows)


def write_source_row(row: GenomeSourceRow, directory: Path = SOURCES_DIR) -> Path:
    """Write a new row; a set that already has one is refused."""
    path = source_row_path(row.source.assembly_set, directory)
    if path.exists():
        raise FileExistsError(
            f"{path} exists; a deposited set's row is never rewritten"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(row.model_dump_json(indent=2) + "\n")
    return path


def md5_file(path: Path) -> str:
    """Streaming md5 of a file, the digest form NCBI's listing publishes."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, dest: Path, get: Get = direct_get) -> RetrievalRecord:
    """Fetch ``url`` to ``dest`` and record the retrieval, or reuse the bytes.

    A file already present with its ``<file>.retrieval.json`` sidecar is reused when
    its sha256 still matches that record; a file whose bytes have changed stops the
    run rather than being silently fetched again.
    """
    sidecar = dest.with_suffix(dest.suffix + SIDECAR_SUFFIX)
    if dest.exists() and sidecar.exists():
        record = RetrievalRecord.model_validate_json(sidecar.read_text())
        if sha256_file(dest) != record.sha256:
            raise RuntimeError(f"{dest} no longer matches its recorded sha256")
        return record
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(get(url))
    record = RetrievalRecord(
        method=RetrievalMethod.direct_url,
        source_url=url,
        retriever=DIRECT_URL,
        params={"url": url},
        sha256=sha256_file(dest),
        retrieved_at=datetime.now(UTC).date().isoformat(),
    )
    sidecar.write_text(record.model_dump_json(indent=2))
    return record


def published_md5s(listing: str) -> dict[str, str]:
    """An NCBI directory's ``md5checksums.txt``, keyed by member name."""
    out: dict[str, str] = {}
    for line in listing.splitlines():
        if not line.strip():
            continue
        digest, path = line.split()
        out[path.removeprefix("./")] = digest
    return out


def build_ncbi_manifest(
    source: NcbiAssemblySource, staged: Path, get: Get = direct_get
) -> GenomeManifest:
    """Fetch and md5-check every member, then the manifest that pins their sha256s.

    The genome FASTA and the GFF3 are required; the flat file, the proteins and the
    assembly report are deposited when the directory lists them, and a directory
    that lacks one (a GenBank submission with no protein file) deposits without it.
    """
    listing = staged / MD5_LISTING
    fetch(f"{source.directory_url}/{MD5_LISTING}", listing, get)
    published = published_md5s(listing.read_text())
    files: list[ArtifactRecord] = []
    for name, role in source.members.items():
        if name not in published:
            if name in source.required:
                raise RuntimeError(f"{name} is not in the directory's {MD5_LISTING}")
            # A companion (flat file, proteins, report) the directory does not hold.
            continue
        path = staged / name
        record = fetch(f"{source.directory_url}/{name}", path, get)
        measured = md5_file(path)
        if measured != published[name]:
            raise RuntimeError(
                f"{name}: md5 {measured} does not match the published {published[name]}"
            )
        files.append(
            ArtifactRecord(
                path=name,
                role=role,
                bytes=path.stat().st_size,
                sha256=record.sha256,
                source=f"{source.directory_url}/{name}",
                retrieval=record,
            )
        )
    return GenomeManifest(
        assembly_set=source.assembly_set,
        organism=source.organism,
        strain_or_population=source.strain,
        source=source.source,
        release=source.release,
        source_url=source.directory_url,
        files=files,
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
        notes=source.notes,
    )


def build_author_site_manifest(
    source: AuthorSiteSource, staged: Path, get: Get = direct_get
) -> GenomeManifest:
    """Fetch every member and hold it to its pinned sha256, then the manifest."""
    files: list[ArtifactRecord] = []
    for member in source.members:
        url = f"{source.base_url}/{member.site_path}"
        path = staged / member.name
        record = fetch(url, path, get)
        if record.sha256 != member.sha256:
            raise RuntimeError(
                f"{member.name}: sha256 {record.sha256} does not match the pinned "
                f"{member.sha256}; a changed upstream file is a new versioned set"
            )
        files.append(
            ArtifactRecord(
                path=member.name,
                role=member.role,
                bytes=path.stat().st_size,
                sha256=record.sha256,
                source=url,
                retrieval=record,
            )
        )
    return GenomeManifest(
        assembly_set=source.assembly_set,
        organism=source.organism,
        strain_or_population=source.strain,
        source=source.source,
        release=source.release,
        citation_key=source.citation_key,
        source_url=source.base_url,
        files=files,
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
        notes=source.notes,
    )


def build_manifest(
    source: NcbiAssemblySource | AuthorSiteSource, staged: Path, get: Get = direct_get
) -> GenomeManifest:
    """The manifest of either kind of source, every member fetched and checked."""
    if isinstance(source, NcbiAssemblySource):
        return build_ncbi_manifest(source, staged, get)
    return build_author_site_manifest(source, staged, get)


def pin_author_site(
    *,
    assembly_set: str,
    organism: str,
    strain: str,
    source: str,
    release: str,
    citation_key: str,
    base_url: str,
    layout: tuple[tuple[str, str], ...],
    notes: str,
    staged: Path,
    get: Get = direct_get,
) -> AuthorSiteSource:
    """Fetch an author site's members once and pin each by the sha256 measured.

    ``layout`` is ``(site path, role)`` per member. This is the first retrieval of a
    strain the site lists: the digests it measures are the pins every later fetch is
    held to, and they are committed with the set's source row.
    """
    members = tuple(
        AuthorSiteMember(
            site_path=site_path,
            role=role,
            sha256=fetch(
                f"{base_url}/{site_path}", staged / site_path.rsplit("/", 1)[-1], get
            ).sha256,
        )
        for site_path, role in layout
    )
    return AuthorSiteSource(
        assembly_set=assembly_set,
        organism=organism,
        strain=strain,
        source=source,
        release=release,
        citation_key=citation_key,
        base_url=base_url,
        members=members,
        notes=notes,
    )


def deposit(manifest: GenomeManifest, staged: Path, data_root: str | None) -> str:
    """Copy every member into the set directory, then deposit and verify the manifest."""
    target = Path(assembly_set_dir(manifest.assembly_set, data_root))
    target.mkdir(parents=True, exist_ok=True)
    for record in manifest.files:
        dest = target / record.path
        if dest.exists():
            raise RuntimeError(f"{dest} already exists; refusing to deposit over it")
        shutil.copy2(staged / record.path, dest)
        if sha256_file(dest) != record.sha256:
            raise RuntimeError(f"{dest} does not match the sha256 of the fetch")
    path = deposit_assembly_set(manifest, data_root)
    verify_assembly_set(manifest.assembly_set, data_root)
    return path


_FASTA_MEMBER: Final = re.compile(r"(?:_genomic\.fna|genome\.fa)\.gz$")
_GFF_MEMBER: Final = re.compile(r"(?:_genomic|all_feature)\.gff\.gz$")


def fasta_and_gff_members(
    manifest: GenomeManifest,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """A set's genome FASTA members and its GFF3 members, by file name.

    The two namings the tier holds: NCBI's ``*_genomic.fna.gz`` with
    ``*_genomic.gff.gz``, and the Yue 2017 page's ``*genome.fa.gz`` with
    ``*all_feature.gff.gz``. A member named otherwise is neither, so a set in a third
    naming reads back with no sequence and is not called annotated.
    """
    names = [record.path for record in manifest.files]
    return (
        tuple(name for name in names if _FASTA_MEMBER.search(name)),
        tuple(name for name in names if _GFF_MEMBER.search(name)),
    )


def gff_type_counts(path: str) -> dict[str, int]:
    """Feature rows of a gzipped GFF3 member, counted by the type column."""
    counts: dict[str, int] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            feature_type = line.split("\t")[2]
            counts[feature_type] = counts.get(feature_type, 0) + 1
    return counts


def readback(assembly_set: str, data_root: str | None = None) -> Readback:
    """Read a DEPOSITED set through ``resolve`` (sha256-verified) and count it.

    The sequences go through the tier's own FASTA reader and the genes are the GFF3's
    ``gene`` rows, the two files that make a set annotated. This is the evidence that
    a deposit holds a genome and its annotation, not a genome class.
    """
    manifest = _manifest(assembly_set, data_root)
    fastas, gffs = fasta_and_gff_members(manifest)
    sequences = 0
    base_pairs = 0
    for name in fastas:
        records = read_fasta(resolve(assembly_set, name, data_root=data_root))
        sequences += len(records)
        base_pairs += sum(len(record) for record in records.values())
    totals = {"gene": 0, "pseudogene": 0, "CDS": 0}
    for name in gffs:
        counts = gff_type_counts(resolve(assembly_set, name, data_root=data_root))
        for feature_type in totals:
            totals[feature_type] += counts.get(feature_type, 0)
    return Readback(
        assembly_set=assembly_set,
        sequences=sequences,
        base_pairs=base_pairs,
        gff_genes=totals["gene"],
        gff_pseudogenes=totals["pseudogene"],
        gff_cds=totals["CDS"],
    )


def _manifest(assembly_set: str, data_root: str | None) -> GenomeManifest:
    path = Path(assembly_set_dir(assembly_set, data_root)) / MANIFEST_FILENAME
    return GenomeManifest.model_validate_json(path.read_text())


#: What a strain name may write between two of its alphanumeric runs without naming
#: another strain: a space, a hyphen, an underscore or a dot.
STRAIN_SEPARATORS: Final = re.compile(r"[ ._-]+")


def separator_key(name: str) -> str:
    """``name`` without its spaces, hyphens, underscores and dots; nothing else changes.

    Two spellings with the same key write the same alphanumeric runs: Sardi 2018's
    ``EthanolRed``, ``UWOPS05_217_3`` and ``L1374`` against NCBI's ``Ethanol Red``,
    ``UWOPS05-217.3`` and ``L_1374``. Case and every other character are kept.
    """
    return STRAIN_SEPARATORS.sub("", name)


def deposited_set(
    *, source_url: str, strain: str, data_root: str | None = None
) -> str | None:
    """The tier's set fetched from ``source_url`` for ``strain``, or None.

    A set is recognized by where its manifest says it came from, never by its name: an
    NCBI set's ``source_url`` is its assembly directory, which names one assembly, and
    an author-site set's is the site's base URL, which the strain then narrows. The
    strain is compared by :func:`separator_key`, so NCBI's ``L_1374`` finds the set
    deposited as ``L1374``. Two sets that both match are a defect of the tier and raise.

    Only three keys of each manifest are read, as JSON: the tier is shared by every
    checkout, so it can hold a manifest written by a newer ``GenomeManifest`` than this
    one (a field this tree does not know), and a scan that validated every set would
    stop on a set it was not asked about.
    """
    root = Path(genomes_root(data_root))
    found = []
    for path in sorted(root.glob(f"*/{MANIFEST_FILENAME}")):
        manifest = json.loads(path.read_text())
        if manifest["source_url"] == source_url and separator_key(
            manifest["strain_or_population"]
        ) == separator_key(strain):
            found.append(str(manifest["assembly_set"]))
    if len(found) > 1:
        raise RuntimeError(
            f"{found} were all deposited from {source_url} for strain {strain}"
        )
    return found[0] if found else None


def provision(
    source: NcbiAssemblySource | AuthorSiteSource,
    staging_root: Path,
    data_root: str | None = None,
    get: Get = direct_get,
) -> Readback:
    """Fetch, check, deposit and read back one source; return what it read back as."""
    staged = staging_root / source.assembly_set
    manifest = build_manifest(source, staged, get)
    deposit(manifest, staged, data_root)
    return readback(source.assembly_set, data_root)
