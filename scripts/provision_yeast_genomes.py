# scripts/provision_yeast_genomes.py
# [[scripts.provision_yeast_genomes]]
# https://github.com/Mjvolk3/torchcell/tree/main/scripts/provision_yeast_genomes.py

"""Deposit an NCBI yeast assembly set into the genomes tier.

The yeast counterpart of ``scripts/provision_bacterial_genomes.py``, for a strain the
SGD release does not cover. First set, for the Zhang 2020 row (#990):

- ``scerevisiae_CENPK113-7D_ASM257140v2``: NCBI ``GCA_002571405.2`` (ASM257140v2), the
  CEN.PK113-7D reference. Five members: the GenBank flat file (the primary ingest), the
  GenBank GFF3, the replicon FASTA, the proteins, and the assembly report, which is the
  replicon table a multi-chromosome genome class needs. No GO file: no GO release is
  keyed to this assembly's ``SCEN_*`` locus tags, so the set carries none and a genome
  class reading it reports GO as absent rather than borrowing S288C's.

Second wave (2026-12-08), the hosts whose rows were blocked on "genome to deposit" and
that have a public ANNOTATED assembly (FASTA and GFF both released):

- eight more NCBI GenBank assemblies, each with the same five members: the Duke
  100-genomes strains YJM320, YJM326, YJM428, YJM470, YJM981 and YJM1133 (Strope et al.
  2015), the 2007 Stanford YJM789 scaffolds, and the Boise State Y55 assembly;
- three Yue et al. 2017 PacBio assemblies (DBVPG6765, Y12, SK1), which NCBI holds
  without annotation (ENA PRJEB7245), so they are taken from the authors' own data page
  ``https://yjx1217.github.io/Yeast_PacBio_2016/data/``: the nuclear and mitochondrial
  genome, GFF3, CDS and protein files, eight members per strain.

Third wave (2026-12-10): the Broad RM11-1a assembly ``GCA_000149365.1`` (ASM14936v1),
scaffold level with the Broad annotation in the GenBank directory, the same five
members as the other NCBI sets.

Integrity for an NCBI set is NCBI's own: every member is checked against the md5 its assembly
directory publishes in ``md5checksums.txt``, which is fetched with the members and is
not itself deposited. The sha256 the manifest pins is computed from the bytes that
passed that check. Nothing here is hashed from a value typed into this file, so there
is no drift table to keep: a changed upstream file fails its md5 check and stops the
run.

The Yue 2017 data page publishes no checksum, so an author-site set is the one place a
digest IS typed here: every member carries the sha256 measured at its first retrieval
(2026-12-08, the page's repository ``yjx1217/Yeast_PacBio_2016`` then at commit
``fabfe0f68a46e97f9e01bca6e6cbd2024cc9661a``, last pushed 2018-08-22), and a fetch whose
bytes differ stops the run. A changed upstream file is a new versioned set, never an
overwrite of this one.

Steps, each halting the run before anything reaches the tier:

  (a) fetch: every member and the directory's ``md5checksums.txt`` through the
      ``direct_url`` retriever into ``--refetch-dir/<assembly_set>/``, skipped when the
      file is already there and still matches its ``<file>.retrieval.json`` sidecar;
  (b) md5: every member against the published listing; a mismatch stops the run (an
      author-site member is held to its pinned sha256 instead);
  (c) manifest: one ``GenomeManifest``, printed; ``--dry-run`` stops here;
  (d) deposit: ``shutil.copy2`` into the set directory (an existing file stops the
      run), a re-hash against the fetch, ``deposit_assembly_set`` (which re-hashes
      again and refuses an existing manifest), then ``verify_assembly_set``.

Usage::

    PYTHONPATH=$WT python scripts/provision_yeast_genomes.py --refetch-dir $R --dry-run
    PYTHONPATH=$WT python scripts/provision_yeast_genomes.py --refetch-dir $R
    PYTHONPATH=$WT python scripts/provision_yeast_genomes.py --refetch-dir $R \
        --set scerevisiae_CENPK113-7D_ASM257140v2
    PYTHONPATH=$WT python scripts/provision_yeast_genomes.py --refetch-dir $R --readback
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os.path as osp
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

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
    ROLE_ANNOTATION,
    ROLE_INDEX,
    ROLE_SEQUENCE,
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_DBVPG6765_YUE2017,
    SCEREVISIAE_RM11_1A,
    SCEREVISIAE_SK1_YUE2017,
    SCEREVISIAE_Y12_YUE2017,
    SCEREVISIAE_Y55,
    SCEREVISIAE_YJM320,
    SCEREVISIAE_YJM326,
    SCEREVISIAE_YJM428,
    SCEREVISIAE_YJM470,
    SCEREVISIAE_YJM789,
    SCEREVISIAE_YJM981,
    SCEREVISIAE_YJM1133,
    GenomeManifest,
    assembly_set_dir,
    deposit_assembly_set,
    resolve,
    verify_assembly_set,
)

DIRECT_URL = "torchcell.literature.retrieve.direct_url"
NCBI_ALL = "https://ftp.ncbi.nlm.nih.gov/genomes/all"
MD5_LISTING = "md5checksums.txt"


class YeastAssemblySpec(BaseModel):
    """One NCBI yeast assembly set: where its files come from and what they are."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assembly_set: str
    organism: str
    strain: str
    source: str
    release: str
    accession: str = Field(description='e.g. "GCA_002571405.2".')
    assembly_name: str = Field(description='e.g. "ASM257140v2".')
    notes: str

    @property
    def stem(self) -> str:
        """The prefix every member file of an NCBI assembly directory carries."""
        return f"{self.accession}_{self.assembly_name}"

    @property
    def directory_url(self) -> str:
        """The assembly's own NCBI directory, where its md5 listing lives."""
        digits = self.accession.split("_")[1].split(".")[0]
        parts = "/".join(digits[i : i + 3] for i in (0, 3, 6))
        return f"{NCBI_ALL}/{self.accession[:3]}/{parts}/{self.stem}"

    @property
    def members(self) -> dict[str, str]:
        """Member file name to its role in the set."""
        return {
            f"{self.stem}_genomic.gbff.gz": ROLE_ANNOTATION,
            f"{self.stem}_genomic.gff.gz": ROLE_ANNOTATION,
            f"{self.stem}_genomic.fna.gz": ROLE_SEQUENCE,
            f"{self.stem}_protein.faa.gz": ROLE_SEQUENCE,
            f"{self.stem}_assembly_report.txt": ROLE_INDEX,
        }


CENPK113_7D = YeastAssemblySpec(
    assembly_set=SCEREVISIAE_CENPK113_7D,
    organism="Saccharomyces cerevisiae",
    strain="CEN.PK113-7D",
    source="NCBI GenBank (ASM257140v2)",
    release="2017-10 (GCA_002571405.2)",
    accession="GCA_002571405.2",
    assembly_name="ASM257140v2",
    notes=(
        "The CEN.PK113-7D reference the Zhang 2020 platform strain (CEN.PK2-1C) is "
        "written against (#990). Chromosome-level, haploid, 17 replicons by its own "
        'assembly report; the GenBank flat file states /strain="CEN.PK113-7D; CBS '
        '8340" and its locus tags are the SCEN_* namespace, which is the identifier '
        "space a genotype written against this assembly uses. No GO file is deposited: "
        "no GO release is keyed to SCEN_* tags, so GO is absent for this set rather "
        "than borrowed from S288C."
    ),
)

def _duke_100_genomes(
    assembly_set: str, strain: str, accession: str, date: str
) -> YeastAssemblySpec:
    """One chromosome-level Duke University assembly of the 100-genomes panel."""
    return YeastAssemblySpec(
        assembly_set=assembly_set,
        organism="Saccharomyces cerevisiae",
        strain=strain,
        source=f"NCBI GenBank (Sc_{strain}_v1)",
        release=f"{date} ({accession})",
        accession=accession,
        assembly_name=f"Sc_{strain}_v1",
        notes=(
            f"Strain {strain} of the 100-genomes panel (Strope et al. 2015, Genome Res. "
            "25:762, doi:10.1101/gr.185538.114), submitted by Duke University; its "
            f"assembly report states strain={strain}, assembly level Chromosome and "
            f"this accession's date {date}. Deposited 2026-12-08 for the rows whose "
            "host gate was blocked on this strain's genome. NCBI releases the GenBank "
            "flat file and GFF3 with the sequence, so the set is annotated. No GO file: "
            "no GO release is keyed to this assembly's locus tags."
        ),
    )


YJM320 = _duke_100_genomes(
    SCEREVISIAE_YJM320, "YJM320", "GCA_000975885.2", "2017-01-23"
)
YJM326 = _duke_100_genomes(
    SCEREVISIAE_YJM326, "YJM326", "GCA_000975915.3", "2017-01-23"
)
YJM428 = _duke_100_genomes(
    SCEREVISIAE_YJM428, "YJM428", "GCA_000975945.2", "2017-01-23"
)
YJM470 = _duke_100_genomes(
    SCEREVISIAE_YJM470, "YJM470", "GCA_000976095.2", "2017-01-05"
)
YJM981 = _duke_100_genomes(
    SCEREVISIAE_YJM981, "YJM981", "GCA_000976515.2", "2017-01-23"
)
YJM1133 = _duke_100_genomes(
    SCEREVISIAE_YJM1133, "YJM1133", "GCA_000976695.3", "2017-01-05"
)

YJM789 = YeastAssemblySpec(
    assembly_set=SCEREVISIAE_YJM789,
    organism="Saccharomyces cerevisiae",
    strain="YJM789",
    source="NCBI GenBank (ASM18143v1)",
    release="2007-07-13 (GCA_000181435.1)",
    accession="GCA_000181435.1",
    assembly_name="ASM18143v1",
    notes=(
        "The Stanford University YJM789 assembly (WGS project AAFW02). Its assembly "
        "report states strain=YJM789 and assembly level Scaffold: the sequences are "
        "AAFW02 scaffolds that the report assigns to chromosomes as unlocalized, not "
        "one sequence per chromosome. Deposited 2026-12-08 for the rows whose host "
        "gate was blocked on this strain's genome. NCBI releases the GenBank flat file "
        "and GFF3 with the sequence, so the set is annotated. No GO file."
    ),
)

Y55 = YeastAssemblySpec(
    assembly_set=SCEREVISIAE_Y55,
    organism="Saccharomyces cerevisiae",
    strain="Y55",
    source="NCBI GenBank (Y55_Assembly_v2)",
    release="2020-11-16 (GCA_903819135.2)",
    accession="GCA_903819135.2",
    assembly_name="Y55_Assembly_v2",
    notes=(
        "The Boise State University Y55 assembly. Its assembly report states "
        "strain=Y55 and assembly level Complete Genome, with replicons LR813534.2 "
        "onward named chrI onward. Deposited 2026-12-08 for the rows whose host gate "
        "was blocked on this strain's genome. NCBI releases the GenBank flat file and "
        "GFF3 with the sequence, so the set is annotated. MEASURED on the fetched flat "
        "file: its locus tag PACBIOSEQ_LOCUS2 is repeated, so "
        "torchcell.sequence.genome.bacterial.read_genbank refuses it; a genome class "
        "for this set reads the GFF3 or handles that tag by name. No GO file."
    ),
)


RM11_1A = YeastAssemblySpec(
    assembly_set=SCEREVISIAE_RM11_1A,
    organism="Saccharomyces cerevisiae",
    strain="RM11-1a",
    source="NCBI GenBank (ASM14936v1)",
    release="2008-05-05 (GCA_000149365.1)",
    accession="GCA_000149365.1",
    assembly_name="ASM14936v1",
    notes=(
        "The Broad Institute RM11-1a assembly (BioProject PRJNA13674, 'WGS sequencing "
        "and assembly'). NCBI's dataset report (2026-12-10) states strain=RM11-1a, "
        "assembly level Scaffold, and 'Annotation submitted by Broad Institute' "
        "released 2016-07-26 (5,960 genes, 5,377 protein coding); NCBI lists no paired "
        "RefSeq assembly. The GenBank directory holds the GFF3 and the flat file, so "
        "the set is annotated from GenBank itself. Its scaffolds are unplaced (the "
        "directory's assembly_structure holds only unplaced_scaffolds), so no sequence "
        "is assigned to a chromosome. RM11-1a is also the Peter 2018 isolate AAA. "
        "Deposited 2026-12-10. No GO file."
    ),
)


class AuthorSiteMember(BaseModel):
    """One file of an author-hosted release, pinned by the sha256 first measured."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    site_path: str = Field(description="Path under the release's base URL.")
    role: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @property
    def name(self) -> str:
        """The member's file name in the flat set directory."""
        return self.site_path.rsplit("/", 1)[-1]


class AuthorSiteAssemblySpec(BaseModel):
    """An assembly set taken from its authors' own data page, which lists no digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assembly_set: str
    organism: str
    strain: str
    source: str
    release: str
    citation_key: str
    base_url: str
    members: tuple[AuthorSiteMember, ...]
    notes: str


YUE2017_DATA = "https://yjx1217.github.io/Yeast_PacBio_2016/data"
YUE2017_CITATION_KEY = "yueContrastingEvolutionaryGenome2017"
#: Directory on the data page and file suffix of each member, with its role.
YUE2017_LAYOUT: tuple[tuple[str, str, str], ...] = (
    ("Nuclear_Genome", "genome.fa.gz", ROLE_SEQUENCE),
    ("Nuclear_GFF", "all_feature.gff.gz", ROLE_ANNOTATION),
    ("Nuclear_CDS", "cds.fa.gz", ROLE_SEQUENCE),
    ("Nuclear_PEP", "pep.fa.gz", ROLE_SEQUENCE),
    ("Mitochondrial_Genome", "mt.genome.fa.gz", ROLE_SEQUENCE),
    ("Mitochondrial_GFF", "mt.all_feature.gff.gz", ROLE_ANNOTATION),
    ("Mitochondrial_CDS", "mt.cds.fa.gz", ROLE_SEQUENCE),
    ("Mitochondrial_PEP", "mt.pep.fa.gz", ROLE_SEQUENCE),
)


def _yue2017(
    assembly_set: str, strain: str, digests: tuple[str, ...]
) -> AuthorSiteAssemblySpec:
    """One Yue 2017 strain; ``digests`` are in :data:`YUE2017_LAYOUT` order."""
    if len(digests) != len(YUE2017_LAYOUT):
        raise ValueError(f"{strain}: {len(digests)} digests for {len(YUE2017_LAYOUT)}")
    return AuthorSiteAssemblySpec(
        assembly_set=assembly_set,
        organism="Saccharomyces cerevisiae",
        strain=strain,
        source="Yue et al. 2017 (Yeast_PacBio_2016 data page)",
        release="2018-08-22 (yjx1217/Yeast_PacBio_2016 fabfe0f6)",
        citation_key=YUE2017_CITATION_KEY,
        base_url=YUE2017_DATA,
        members=tuple(
            AuthorSiteMember(
                site_path=f"{directory}/{strain}.{suffix}", role=role, sha256=digest
            )
            for (directory, suffix, role), digest in zip(
                YUE2017_LAYOUT, digests, strict=True
            )
        ),
        notes=(
            f"The {strain} PacBio assembly and annotation of Yue et al. 2017 (Nat. "
            "Genet. 49:913, doi:10.1038/ng.3847), from the authors' data page, the "
            "location the paper's data-availability statement gives. Nuclear genome "
            "(chrI to chrXVI) and mitochondrial genome (chrMT) are separate FASTA "
            "files, each with its own GFF3, CDS and protein file; nuclear gene ids are "
            f"the assembly's own {strain}_<chr>G<number> namespace, with the S288C name "
            "a gene was matched to in the GFF Name attribute, and mitochondrial gene "
            "ids are gene symbols. The same assemblies are in "
            "ENA PRJEB7245 without annotation, which is why the set is taken here. The "
            "page lists no checksum: each sha256 was measured at first retrieval on "
            "2026-12-08 and is pinned in scripts/provision_yeast_genomes.py. No GO file."
        ),
    )


DBVPG6765_YUE2017 = _yue2017(
    SCEREVISIAE_DBVPG6765_YUE2017,
    "DBVPG6765",
    (
        "c83bffa37ba032ab5b8a41e3036d305bf894ed469fc7dac0ddb8516e4423e45b",
        "f4403aaf71e1ed499b5662254f6aefd77fe4a849ddbde619691ee4d50ae78150",
        "2ad366ffe277b113b2c99d5812b5db899bbfc9f92ba9de11c68756c72c48e8b1",
        "26a0ab4528cfc6d16e2349bcac6e91790cf1a7cc35fdaa66f8384fcc1d32971b",
        "9cf35a2537ec3ea0c0b301232197cf0992a78c5d839f0232c60d58c48e8349cb",
        "71643098923f5447cfde8cceac8617451dea43db268ded3f70adc16997382fc7",
        "0e79191355e86033ee4ef2b706698218ef8ce49ce51bdc3ff0f7c7d2680e454b",
        "87c782a5843738f10848c894f447d7abaaf0bdf7f0c6ccd867333547fdb6f159",
    ),
)
Y12_YUE2017 = _yue2017(
    SCEREVISIAE_Y12_YUE2017,
    "Y12",
    (
        "3b2cd8bd164711d544323613b86d732d12676d164af1a99ced67129c4bda1fc6",
        "c948cf9371b32b965a7002a58c75c588182922f18cb51edeeac36aa8ae28690d",
        "58a50a829700a0b6203220f6fb6b6cdf3f982f38f4bff1602188229a50f67a76",
        "9ef508f8fe11b3ecd2b6fd6fb4d89d83da9d4da5fe2288edbcded6c501cd2119",
        "9ff4e292509c27f7d442a6e4bcbc479e4540fbf096a6bec71fbf0aeaf0d4b99c",
        "b8aa1b4354ed89f499ad1abdda7b77ace1b93b0701f118e384a63d3ff9e6d568",
        "1991f30b6d2cbbbd9e9776a4851c395c559b83abbc6d86b1887b84a607dbf772",
        "52594afcc8b4d59b3e4bb44b4540e6a1398e20b7e3c3ac29f7f2396af8bfcd8f",
    ),
)
SK1_YUE2017 = _yue2017(
    SCEREVISIAE_SK1_YUE2017,
    "SK1",
    (
        "90f67a2786ffc6eb800e6e4c1e5fda94e1f85881b439793d5cb298681708a03b",
        "92053837504ff9b22e84676ada38ff7b58a8ab0971c66f64a5b58cb51586edc1",
        "7d7a06336cbff3015405ff01e10dfb08972c9c05f2f3f5865c96f06eafc2f03d",
        "203677c78691b9cffc682a141000698fbcf768e95221be3381ac679e50ce66c9",
        "2b95688fd47b34211e695e6ad6d8fc3504885ce51478f7fe377b2019062f7d24",
        "39c0c0e1788ce5dad5051fc8eddb58baeccf64b57a7d78a7d44437068fa7953d",
        "08c8de5e3760ca4836df6cbeb9cfee396fd5bb28560bb92c903248e43fbffc65",
        "521ce9799f921f83d0280e0a45cb54a250afc68256423199ba695fb0b8cb6004",
    ),
)

SPECS: dict[str, YeastAssemblySpec | AuthorSiteAssemblySpec] = {
    spec.assembly_set: spec
    for spec in (
        CENPK113_7D,
        YJM789,
        YJM320,
        YJM326,
        YJM428,
        YJM470,
        YJM981,
        YJM1133,
        Y55,
        RM11_1A,
        DBVPG6765_YUE2017,
        Y12_YUE2017,
        SK1_YUE2017,
    )
}


def md5_file(path: Path) -> str:
    """Streaming md5 of a file, the digest form NCBI's listing publishes."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, dest: Path) -> RetrievalRecord:
    """Fetch ``url`` to ``dest`` through the recorded retriever, or reuse the bytes.

    A file already present with its ``<file>.retrieval.json`` sidecar is reused when
    its sha256 still matches that record; a file whose bytes have changed stops the run
    rather than being silently re-fetched.
    """
    sidecar = dest.with_suffix(dest.suffix + ".retrieval.json")
    if dest.exists() and sidecar.exists():
        record = RetrievalRecord.model_validate_json(sidecar.read_text())
        if sha256_file(dest) != record.sha256:
            raise RuntimeError(f"{dest} no longer matches its recorded sha256")
        return record
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(RETRIEVERS[DIRECT_URL](url))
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


def published_md5s(listing: Path) -> dict[str, str]:
    """The assembly directory's own ``md5checksums.txt``, keyed by member name."""
    out: dict[str, str] = {}
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        digest, path = line.split()
        out[path.lstrip("./")] = digest
    return out


def build_manifest(spec: YeastAssemblySpec, staged: Path) -> GenomeManifest:
    """Fetch and md5-check every member, then the manifest that pins their sha256s."""
    listing = staged / MD5_LISTING
    fetch(f"{spec.directory_url}/{MD5_LISTING}", listing)
    published = published_md5s(listing)
    files: list[ArtifactRecord] = []
    for name, role in spec.members.items():
        path = staged / name
        record = fetch(f"{spec.directory_url}/{name}", path)
        expected = published.get(name)
        if expected is None:
            raise RuntimeError(f"{name} is not in the directory's {MD5_LISTING}")
        measured = md5_file(path)
        if measured != expected:
            raise RuntimeError(
                f"{name}: md5 {measured} does not match the published {expected}"
            )
        files.append(
            ArtifactRecord(
                path=name,
                role=role,
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
                source=f"{spec.directory_url}/{name}",
                retrieval=record,
            )
        )
    return GenomeManifest(
        assembly_set=spec.assembly_set,
        organism=spec.organism,
        strain_or_population=spec.strain,
        source=spec.source,
        release=spec.release,
        source_url=spec.directory_url,
        files=files,
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
        notes=spec.notes,
    )


def build_author_site_manifest(
    spec: AuthorSiteAssemblySpec, staged: Path
) -> GenomeManifest:
    """Fetch every member and hold it to its pinned sha256, then the manifest."""
    files: list[ArtifactRecord] = []
    for member in spec.members:
        url = f"{spec.base_url}/{member.site_path}"
        path = staged / member.name
        record = fetch(url, path)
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
        assembly_set=spec.assembly_set,
        organism=spec.organism,
        strain_or_population=spec.strain,
        source=spec.source,
        release=spec.release,
        citation_key=spec.citation_key,
        source_url=spec.base_url,
        files=files,
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
        notes=spec.notes,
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


class Readback(BaseModel):
    """What a deposited set reads back as: its sequences and its GFF gene features."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assembly_set: str
    sequences: int = Field(description="FASTA records over the set's genome members.")
    base_pairs: int
    gff_genes: int = Field(description='GFF3 rows of type "gene".')
    gff_pseudogenes: int = Field(description='GFF3 rows of type "pseudogene".')
    gff_cds: int = Field(description='GFF3 rows of type "CDS".')


def genome_and_gff_members(
    spec: YeastAssemblySpec | AuthorSiteAssemblySpec,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The set's genome FASTA members and its GFF3 members, by file name."""
    if isinstance(spec, YeastAssemblySpec):
        return (f"{spec.stem}_genomic.fna.gz",), (f"{spec.stem}_genomic.gff.gz",)
    names = [member.name for member in spec.members]
    return (
        tuple(name for name in names if name.endswith("genome.fa.gz")),
        tuple(name for name in names if name.endswith("all_feature.gff.gz")),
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


def readback(
    spec: YeastAssemblySpec | AuthorSiteAssemblySpec, data_root: str | None
) -> Readback:
    """Read a DEPOSITED set through ``resolve`` (sha256-verified) and count it.

    The sequences go through the tier's own FASTA reader and the genes are the GFF3's
    ``gene`` rows, the two files that make a set annotated. This is the evidence that a
    deposit holds a genome and its annotation, not a genome class.
    """
    fastas, gffs = genome_and_gff_members(spec)
    sequences = 0
    base_pairs = 0
    for name in fastas:
        records = read_fasta(resolve(spec.assembly_set, name, data_root=data_root))
        sequences += len(records)
        base_pairs += sum(len(record.seq) for record in records.values())
    totals = {"gene": 0, "pseudogene": 0, "CDS": 0}
    for name in gffs:
        counts = gff_type_counts(resolve(spec.assembly_set, name, data_root=data_root))
        for feature_type in totals:
            totals[feature_type] += counts.get(feature_type, 0)
    return Readback(
        assembly_set=spec.assembly_set,
        sequences=sequences,
        base_pairs=base_pairs,
        gff_genes=totals["gene"],
        gff_pseudogenes=totals["pseudogene"],
        gff_cds=totals["CDS"],
    )


def main(argv: list[str] | None = None) -> int:
    """Provision the named sets (every set by default); ``--dry-run`` stops at (c)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--refetch-dir", required=True)
    parser.add_argument("--set", action="append", dest="sets", default=[])
    parser.add_argument("--data-root")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--readback",
        action="store_true",
        help="fetch nothing: read the named deposited sets back and print the counts",
    )
    args = parser.parse_args(argv)
    names = args.sets or sorted(SPECS)
    unknown = [name for name in names if name not in SPECS]
    if unknown:
        print(f"unknown set(s): {unknown}; known: {sorted(SPECS)}", file=sys.stderr)
        return 2
    if args.readback:
        for name in names:
            print(readback(SPECS[name], args.data_root).model_dump_json())
        return 0
    for name in names:
        spec = SPECS[name]
        staged = Path(args.refetch_dir) / name
        if isinstance(spec, AuthorSiteAssemblySpec):
            manifest = build_author_site_manifest(spec, staged)
            checked = "every sha256 matched its pin"
        else:
            manifest = build_manifest(spec, staged)
            checked = "every md5 matched NCBI"
        print(f"{name}: {len(manifest.files)} member(s), {checked}")
        for record in manifest.files:
            print(f"  {record.path:58} {record.role:10} {record.sha256[:16]}")
        if args.dry_run:
            print("  --dry-run: nothing deposited")
            continue
        path = deposit(manifest, staged, args.data_root)
        print(f"  deposited and verified: {osp.dirname(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
