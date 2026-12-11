# tests/torchcell/scripts/test_provision_yeast_genomes.py
# [[tests.torchcell.scripts.test_provision_yeast_genomes]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/scripts/test_provision_yeast_genomes.py
"""``scripts/provision_yeast_genomes.py``: the URL it fetches from, and the md5 gate.

Hermetic: the retriever is stubbed, so no byte leaves the machine. What is checked is
what makes a deposit trustworthy -- that the script reads NCBI's own ``md5checksums.txt``
and stops when a member's bytes do not match it, that a member the listing does not name
stops the run, and that the manifest it writes pins the sha256 of the bytes that passed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from scripts import provision_yeast_genomes as p
from torchcell.literature.retrieve import RETRIEVERS
from torchcell.sequence.genome.registry import ROLE_INDEX

MEMBERS = {
    "GCA_002571405.2_ASM257140v2_genomic.gbff.gz": b"flat file",
    "GCA_002571405.2_ASM257140v2_genomic.gff.gz": b"gff",
    "GCA_002571405.2_ASM257140v2_genomic.fna.gz": b"fasta",
    "GCA_002571405.2_ASM257140v2_protein.faa.gz": b"proteins",
    "GCA_002571405.2_ASM257140v2_assembly_report.txt": b"report",
}


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _listing(payloads: dict[str, bytes]) -> bytes:
    return "".join(f"{_md5(v)}  ./{k}\n" for k, v in payloads.items()).encode()


def _serve(
    monkeypatch: pytest.MonkeyPatch, payloads: dict[str, bytes], listing: bytes
) -> list[str]:
    """Stub the direct-URL retriever with the given payloads; record every URL."""
    urls: list[str] = []

    def fetch(url: str, *args: Any, **kwargs: Any) -> bytes:
        urls.append(url)
        name = url.rsplit("/", 1)[-1]
        if name == p.MD5_LISTING:
            return listing
        if name not in payloads:
            raise AssertionError(f"unexpected fetch: {url}")
        return payloads[name]

    monkeypatch.setitem(RETRIEVERS, p.DIRECT_URL, fetch)
    return urls


def test_the_directory_url_is_the_accessions_own_ncbi_path() -> None:
    """GCA_002571405.2 lives under GCA/002/571/405, which is how NCBI shards them."""
    assert p.CENPK113_7D.directory_url == (
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/002/571/405/"
        "GCA_002571405.2_ASM257140v2"
    )
    assert set(p.CENPK113_7D.members) == set(MEMBERS)
    assert (
        p.CENPK113_7D.members["GCA_002571405.2_ASM257140v2_assembly_report.txt"]
        == ROLE_INDEX
    )


def test_the_manifest_pins_the_sha256_of_every_member_that_passed_its_md5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every member is fetched, md5-checked against the listing, then sha256-pinned."""
    urls = _serve(monkeypatch, MEMBERS, _listing(MEMBERS))
    manifest = p.build_manifest(p.CENPK113_7D, tmp_path / "staged")
    assert manifest.assembly_set == p.CENPK113_7D.assembly_set
    assert manifest.organism == "Saccharomyces cerevisiae"
    assert manifest.strain_or_population == "CEN.PK113-7D"
    assert [record.path for record in manifest.files] == list(MEMBERS)
    for record in manifest.files:
        assert record.sha256 == hashlib.sha256(MEMBERS[record.path]).hexdigest()
        assert record.retrieval is not None
        assert record.retrieval.method.value == "direct_url"
    # The listing is fetched first, then the members, each from the assembly directory.
    assert urls[0].endswith(p.MD5_LISTING)
    assert len(urls) == len(MEMBERS) + 1
    assert all(url.startswith(p.CENPK113_7D.directory_url) for url in urls)


def test_a_member_whose_bytes_do_not_match_the_listing_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NCBI's own digest is the gate: a drifted member is never deposited."""
    drifted = dict(MEMBERS)
    listing = _listing(MEMBERS)
    drifted["GCA_002571405.2_ASM257140v2_genomic.fna.gz"] = b"other bytes"
    _serve(monkeypatch, drifted, listing)
    with pytest.raises(RuntimeError, match="does not match the published"):
        p.build_manifest(p.CENPK113_7D, tmp_path / "staged")


def test_a_member_the_listing_does_not_name_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unlisted member has no published digest, so there is nothing to check it against."""
    partial = {k: v for k, v in MEMBERS.items() if not k.endswith("protein.faa.gz")}
    _serve(monkeypatch, MEMBERS, _listing(partial))
    with pytest.raises(RuntimeError, match="is not in the directory's"):
        p.build_manifest(p.CENPK113_7D, tmp_path / "staged")


def test_a_staged_file_whose_bytes_changed_since_its_sidecar_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reused fetch is reused only while it still matches what was recorded."""
    _serve(monkeypatch, MEMBERS, _listing(MEMBERS))
    staged = tmp_path / "staged"
    p.build_manifest(p.CENPK113_7D, staged)
    member = next(iter(MEMBERS))
    (staged / member).write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="no longer matches its recorded sha256"):
        p.build_manifest(p.CENPK113_7D, staged)


def test_published_md5s_reads_the_listings_own_paths(tmp_path: Path) -> None:
    """The listing's ``./`` prefix is stripped, so its keys are member names."""
    path = tmp_path / p.MD5_LISTING
    path.write_bytes(_listing(MEMBERS))
    assert p.published_md5s(path) == {k: _md5(v) for k, v in MEMBERS.items()}


# --------------------------------------------------------------------------- #
# 2026.12.08: the second wave (eight NCBI sets, three Yue 2017 author-site sets)
# --------------------------------------------------------------------------- #
def test_the_specs_are_cenpk_plus_the_twelve_annotated_host_sets() -> None:
    """Thirteen sets, each keyed by its own id: CEN.PK113-7D, the eleven 2026-12-08
    host sets and RM11-1a (2026-12-10); three come from the authors' page.
    """
    assert len(p.SPECS) == 13
    assert "scerevisiae_RM11-1a_ASM14936v1" in p.SPECS
    assert all(name == spec.assembly_set for name, spec in p.SPECS.items())
    author_site = [
        name
        for name, spec in p.SPECS.items()
        if isinstance(spec, p.AuthorSiteAssemblySpec)
    ]
    assert author_site == [
        "scerevisiae_DBVPG6765_yue2017",
        "scerevisiae_Y12_yue2017",
        "scerevisiae_SK1_yue2017",
    ]


@pytest.mark.parametrize(
    ("spec", "url"),
    [
        (
            p.YJM789,
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/181/435/"
            "GCA_000181435.1_ASM18143v1",
        ),
        (
            p.YJM1133,
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/976/695/"
            "GCA_000976695.3_Sc_YJM1133_v1",
        ),
        (
            p.Y55,
            "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/903/819/135/"
            "GCA_903819135.2_Y55_Assembly_v2",
        ),
    ],
)
def test_each_ncbi_spec_points_at_its_own_assembly_directory(
    spec: p.YeastAssemblySpec, url: str
) -> None:
    """The accession and the assembly name give the directory NCBI serves."""
    assert spec.directory_url == url
    assert f"{spec.stem}_genomic.gff.gz" in spec.members
    assert f"{spec.stem}_genomic.fna.gz" in spec.members


YUE_PAYLOADS = {
    "SK1.genome.fa.gz": b"nuclear genome",
    "SK1.all_feature.gff.gz": b"nuclear gff",
    "SK1.cds.fa.gz": b"nuclear cds",
    "SK1.pep.fa.gz": b"nuclear proteins",
    "SK1.mt.genome.fa.gz": b"mt genome",
    "SK1.mt.all_feature.gff.gz": b"mt gff",
    "SK1.mt.cds.fa.gz": b"mt cds",
    "SK1.mt.pep.fa.gz": b"mt proteins",
}


def _yue_spec() -> p.AuthorSiteAssemblySpec:
    """The SK1 layout with the digests of the fixture payloads in place of the pins."""
    return p._yue2017(
        "scerevisiae_SK1_yue2017",
        "SK1",
        tuple(hashlib.sha256(data).hexdigest() for data in YUE_PAYLOADS.values()),
    )


def test_the_yue_2017_members_are_the_eight_files_of_the_data_page() -> None:
    """Nuclear and mitochondrial genome, GFF, CDS and proteins, by the page's paths."""
    assert [member.site_path for member in p.SK1_YUE2017.members] == [
        "Nuclear_Genome/SK1.genome.fa.gz",
        "Nuclear_GFF/SK1.all_feature.gff.gz",
        "Nuclear_CDS/SK1.cds.fa.gz",
        "Nuclear_PEP/SK1.pep.fa.gz",
        "Mitochondrial_Genome/SK1.mt.genome.fa.gz",
        "Mitochondrial_GFF/SK1.mt.all_feature.gff.gz",
        "Mitochondrial_CDS/SK1.mt.cds.fa.gz",
        "Mitochondrial_PEP/SK1.mt.pep.fa.gz",
    ]
    assert [member.name for member in p.SK1_YUE2017.members] == list(YUE_PAYLOADS)
    assert p.SK1_YUE2017.members[0].sha256 == (
        "90f67a2786ffc6eb800e6e4c1e5fda94e1f85881b439793d5cb298681708a03b"
    )
    assert p.genome_and_gff_members(p.SK1_YUE2017) == (
        ("SK1.genome.fa.gz", "SK1.mt.genome.fa.gz"),
        ("SK1.all_feature.gff.gz", "SK1.mt.all_feature.gff.gz"),
    )


def test_an_author_site_manifest_pins_every_member_that_matched_its_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each member comes from its own path on the page and carries its retrieval."""
    urls = _serve(monkeypatch, YUE_PAYLOADS, b"")
    manifest = p.build_author_site_manifest(_yue_spec(), tmp_path / "staged")
    assert manifest.assembly_set == "scerevisiae_SK1_yue2017"
    assert manifest.citation_key == "yueContrastingEvolutionaryGenome2017"
    assert manifest.source_url == "https://yjx1217.github.io/Yeast_PacBio_2016/data"
    assert manifest.provenance_complete is True
    assert [record.path for record in manifest.files] == list(YUE_PAYLOADS)
    for record in manifest.files:
        assert record.sha256 == hashlib.sha256(YUE_PAYLOADS[record.path]).hexdigest()
        assert record.bytes == len(YUE_PAYLOADS[record.path])
        assert record.retrieval is not None
        assert record.retrieval.source_url == record.source
    assert urls[0] == (
        "https://yjx1217.github.io/Yeast_PacBio_2016/data/Nuclear_Genome/"
        "SK1.genome.fa.gz"
    )
    assert len(urls) == 8


def test_an_author_site_member_that_drifted_from_its_pin_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page lists no checksum, so the pinned sha256 is the gate."""
    drifted = {**YUE_PAYLOADS, "SK1.all_feature.gff.gz": b"another annotation"}
    _serve(monkeypatch, drifted, b"")
    with pytest.raises(RuntimeError, match="does not match the pinned"):
        p.build_author_site_manifest(_yue_spec(), tmp_path / "staged")


def test_readback_counts_sequences_and_gff_gene_rows_of_a_deposited_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two FASTA members (2 + 1 records, 8 + 4 + 2 bp) and two GFFs (2 + 1 genes)."""
    import gzip

    payloads = {
        **YUE_PAYLOADS,
        "SK1.genome.fa.gz": gzip.compress(b">chrI\nACGTACGT\n>chrII\nACGT\n"),
        "SK1.mt.genome.fa.gz": gzip.compress(b">chrMT\nAC\n"),
        "SK1.all_feature.gff.gz": gzip.compress(
            b"##gff-version 3\n"
            b"chrI\tSK1\tgene\t1\t4\t.\t+\t.\tID=g1\n"
            b"chrI\tSK1\tCDS\t1\t4\t.\t+\t.\tID=c1\n"
            b"chrII\tSK1\tgene\t1\t4\t.\t-\t.\tID=g2\n"
            b"chrII\tSK1\ttRNA\t1\t4\t.\t-\t.\tID=t1\n"
        ),
        "SK1.mt.all_feature.gff.gz": gzip.compress(
            b"chrMT\tSK1\tgene\t1\t2\t.\t+\t.\tID=ATP6\n"
            b"chrMT\tSK1\tCDS\t1\t2\t.\t+\t.\tID=ATP6.p01\n"
        ),
    }
    _serve(monkeypatch, payloads, b"")
    spec = p._yue2017(
        "scerevisiae_SK1_yue2017",
        "SK1",
        tuple(hashlib.sha256(data).hexdigest() for data in payloads.values()),
    )
    staged = tmp_path / "staged"
    manifest = p.build_author_site_manifest(spec, staged)
    p.deposit(manifest, staged, str(tmp_path / "root"))
    assert p.readback(spec, str(tmp_path / "root")) == p.Readback(
        assembly_set="scerevisiae_SK1_yue2017",
        sequences=3,
        base_pairs=14,
        gff_genes=3,
        gff_pseudogenes=0,
        gff_cds=2,
    )
