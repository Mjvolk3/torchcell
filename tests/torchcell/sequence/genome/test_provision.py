# tests/torchcell/sequence/genome/test_provision.py
# [[tests.torchcell.sequence.genome.test_provision]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/test_provision.py
"""Deposit by data row: the URLs fetched, the integrity gates, the tier written.

Hermetic: every fetch goes through an injected ``get`` and the tier is ``tmp_path``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from torchcell.sequence.genome import provision as p
from torchcell.sequence.genome.registry import (
    ROLE_ANNOTATION,
    ROLE_INDEX,
    ROLE_SEQUENCE,
    load_genome_manifest,
)

FASTA = gzip.compress(b">chrI\nACGTACGT\n>chrII\nACG\n")
GFF = gzip.compress(
    b"##gff-version 3\n"
    b"chrI\tx\tgene\t1\t4\t.\t+\t.\tID=g1\n"
    b"chrI\tx\tCDS\t1\t4\t.\t+\t0\tParent=g1\n"
    b"chrII\tx\tpseudogene\t1\t3\t.\t+\t.\tID=g2\n"
)
STEM = "GCA_000181435.1_ASM18143v1"
MEMBERS = {
    f"{STEM}_genomic.gbff.gz": b"flat file",
    f"{STEM}_genomic.gff.gz": GFF,
    f"{STEM}_genomic.fna.gz": FASTA,
    f"{STEM}_protein.faa.gz": b"proteins",
    f"{STEM}_assembly_report.txt": b"report",
}
DIRECTORY = f"https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/181/435/{STEM}"

SOURCE = p.NcbiAssemblySource(
    assembly_set="scerevisiae_YJM789_ASM18143v1",
    organism="Saccharomyces cerevisiae",
    strain="YJM789",
    source="NCBI GenBank (ASM18143v1)",
    release="2007-07-13 (GCA_000181435.1)",
    accession="GCA_000181435.1",
    assembly_name="ASM18143v1",
    notes="fixture",
)


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Server:
    """Serves fixed payloads by URL and records every URL asked for."""

    def __init__(self, payloads: dict[str, bytes]) -> None:
        """Hold the payloads, keyed by full URL."""
        self.payloads = payloads
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        """Return the URL's payload; an unknown URL is a test failure."""
        self.urls.append(url)
        if url not in self.payloads:
            raise AssertionError(f"unexpected fetch: {url}")
        return self.payloads[url]


def ncbi_server(
    members: dict[str, bytes] | None = None, replace: dict[str, bytes] | None = None
) -> Server:
    """NCBI's directory: the listing of ``members``, serving ``replace`` over them."""
    held = MEMBERS if members is None else members
    listing = "".join(f"{_md5(v)}  ./{k}\n" for k, v in held.items()).encode()
    payloads = {f"{DIRECTORY}/{k}": v for k, v in {**held, **(replace or {})}.items()}
    return Server({**payloads, f"{DIRECTORY}/{p.MD5_LISTING}": listing})


def test_an_ncbi_source_names_its_directory_and_its_five_members() -> None:
    assert SOURCE.directory_url == DIRECTORY
    assert SOURCE.members == {
        f"{STEM}_genomic.gbff.gz": ROLE_ANNOTATION,
        f"{STEM}_genomic.gff.gz": ROLE_ANNOTATION,
        f"{STEM}_genomic.fna.gz": ROLE_SEQUENCE,
        f"{STEM}_protein.faa.gz": ROLE_SEQUENCE,
        f"{STEM}_assembly_report.txt": ROLE_INDEX,
    }


def test_a_space_in_the_assembly_name_is_an_underscore_in_ncbi_paths() -> None:
    assert p.ncbi_stem("GCA_903819135.2", "Y55 Assembly v2") == (
        "GCA_903819135.2_Y55_Assembly_v2"
    )
    assert p.ncbi_directory_url("GCA_903819135.2", "Y55 Assembly v2") == (
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/903/819/135/"
        "GCA_903819135.2_Y55_Assembly_v2"
    )


def test_published_md5s_keys_the_listing_by_member_name() -> None:
    assert p.published_md5s("aa  ./x.gz\n\nbb  ./dir/y.txt\n") == {
        "x.gz": "aa",
        "dir/y.txt": "bb",
    }


def test_the_manifest_pins_the_sha256_of_bytes_that_passed_ncbis_md5(
    tmp_path: Path,
) -> None:
    server = ncbi_server()
    manifest = p.build_ncbi_manifest(SOURCE, tmp_path, server)
    assert server.urls[0] == f"{DIRECTORY}/md5checksums.txt"
    assert [f.path for f in manifest.files] == list(MEMBERS)
    assert {f.path: f.sha256 for f in manifest.files} == {
        name: _sha(data) for name, data in MEMBERS.items()
    }
    assert manifest.source_url == DIRECTORY
    assert manifest.strain_or_population == "YJM789"
    gff = manifest.record(f"{STEM}_genomic.gff.gz")
    assert gff.retrieval is not None
    assert gff.retrieval.retriever == "torchcell.literature.retrieve.direct_url"
    assert gff.retrieval.params == {"url": f"{DIRECTORY}/{STEM}_genomic.gff.gz"}


def test_a_member_whose_md5_differs_from_the_listing_stops_the_deposit(
    tmp_path: Path,
) -> None:
    server = ncbi_server(replace={f"{STEM}_genomic.fna.gz": b"tampered"})
    with pytest.raises(RuntimeError, match="does not match the published"):
        p.build_ncbi_manifest(SOURCE, tmp_path, server)


def test_a_member_the_listing_does_not_name_stops_before_it_is_fetched(
    tmp_path: Path,
) -> None:
    unlisted = {k: v for k, v in MEMBERS.items() if not k.endswith("gff.gz")}
    server = ncbi_server(unlisted)
    with pytest.raises(RuntimeError, match="_genomic.gff.gz is not in the directory"):
        p.build_ncbi_manifest(SOURCE, tmp_path, server)
    assert not any(url.endswith("_genomic.gff.gz") for url in server.urls)


def test_a_companion_the_directory_does_not_hold_is_left_out_of_the_set(
    tmp_path: Path,
) -> None:
    """A GenBank submission with no protein file still deposits its FASTA and GFF."""
    held = {k: v for k, v in MEMBERS.items() if not k.endswith("_protein.faa.gz")}
    manifest = p.build_ncbi_manifest(SOURCE, tmp_path, ncbi_server(held))
    assert [f.path for f in manifest.files] == list(held)
    assert SOURCE.required == {f"{STEM}_genomic.gff.gz", f"{STEM}_genomic.fna.gz"}


def test_fetch_reuses_a_staged_file_and_refuses_one_whose_bytes_changed(
    tmp_path: Path,
) -> None:
    server = Server({"https://x/a.gz": b"one"})
    first = p.fetch("https://x/a.gz", tmp_path / "a.gz", server)
    again = p.fetch("https://x/a.gz", tmp_path / "a.gz", server)
    assert again == first and server.urls == ["https://x/a.gz"]
    assert first.sha256 == _sha(b"one")
    (tmp_path / "a.gz").write_bytes(b"two")
    with pytest.raises(RuntimeError, match="no longer matches its recorded sha256"):
        p.fetch("https://x/a.gz", tmp_path / "a.gz", server)


def test_provision_deposits_a_set_that_reads_back_annotated(tmp_path: Path) -> None:
    tier = str(tmp_path / "data")
    back = p.provision(SOURCE, tmp_path / "staging", tier, ncbi_server())
    assert back == p.Readback(
        assembly_set="scerevisiae_YJM789_ASM18143v1",
        sequences=2,
        base_pairs=11,
        gff_genes=1,
        gff_pseudogenes=1,
        gff_cds=1,
    )
    assert back.annotated is True
    manifest = load_genome_manifest("scerevisiae_YJM789_ASM18143v1", tier)
    assert len(manifest.files) == 5 and manifest.provenance_complete is True
    assert p.deposited_set(source_url=DIRECTORY, strain="YJM789", data_root=tier) == (
        "scerevisiae_YJM789_ASM18143v1"
    )
    assert p.deposited_set(source_url=DIRECTORY, strain="Y55", data_root=tier) is None
    # The strain is compared across spaces, hyphens, underscores and dots only.
    assert p.deposited_set(source_url=DIRECTORY, strain="YJM_789", data_root=tier) == (
        "scerevisiae_YJM789_ASM18143v1"
    )
    assert (
        p.deposited_set(source_url=DIRECTORY, strain="yjm789", data_root=tier) is None
    )


def test_the_separator_key_drops_only_spaces_hyphens_underscores_and_dots() -> None:
    assert p.separator_key("UWOPS05-217.3") == p.separator_key("UWOPS05_217_3")
    assert p.separator_key("Ethanol Red") == "EthanolRed"
    assert p.separator_key("W303(a)") == "W303(a)"


def test_the_tier_scan_reads_a_manifest_written_by_a_newer_tree(tmp_path: Path) -> None:
    """A set another checkout deposited with a field this tree does not know."""
    newer = tmp_path / "data" / "torchcell-genomes" / "scerevisiae_W303_ASM29281v1"
    newer.mkdir(parents=True)
    (newer / "manifest.json").write_text(
        json.dumps(
            {
                "assembly_set": "scerevisiae_W303_ASM29281v1",
                "strain_or_population": "W303",
                "source_url": "https://ftp.example/W303",
                "derived_annotations": [{"kind": "derived_annotation"}],
            }
        )
    )
    held = p.deposited_set(
        source_url="https://ftp.example/W303",
        strain="W303",
        data_root=str(tmp_path / "data"),
    )
    assert held == "scerevisiae_W303_ASM29281v1"


def test_a_second_deposit_of_the_same_set_is_refused(tmp_path: Path) -> None:
    tier = str(tmp_path / "data")
    p.provision(SOURCE, tmp_path / "staging", tier, ncbi_server())
    with pytest.raises(RuntimeError, match="already exists; refusing to deposit"):
        p.provision(SOURCE, tmp_path / "staging", tier, ncbi_server())


def test_a_set_with_no_gene_rows_reads_back_unannotated(tmp_path: Path) -> None:
    bare = gzip.compress(b"##gff-version 3\nchrI\tx\tregion\t1\t8\t.\t+\t.\tID=r\n")
    members = {**MEMBERS, f"{STEM}_genomic.gff.gz": bare}
    tier = str(tmp_path / "data")
    back = p.provision(SOURCE, tmp_path / "staging", tier, ncbi_server(members))
    assert (back.sequences, back.gff_genes, back.annotated) == (2, 0, False)


SITE = "https://site.example/data"
SITE_FILES = {
    "Nuclear_Genome/AB1.genome.fa.gz": (ROLE_SEQUENCE, FASTA),
    "Nuclear_GFF/AB1.all_feature.gff.gz": (ROLE_ANNOTATION, GFF),
}


def site_server(**replace: bytes) -> Server:
    return Server(
        {f"{SITE}/{k}": replace.get(k, data) for k, (_, data) in SITE_FILES.items()}
    )


def pinned_site(staged: Path) -> p.AuthorSiteSource:
    return p.pin_author_site(
        assembly_set="scerevisiae_AB1_site",
        organism="Saccharomyces cerevisiae",
        strain="AB1",
        source="A site",
        release="2018",
        citation_key="siteKey2017",
        base_url=SITE,
        layout=tuple((path, role) for path, (role, _) in SITE_FILES.items()),
        notes="fixture",
        staged=staged,
        get=site_server(),
    )


def test_an_author_site_member_is_pinned_by_the_sha256_first_measured(
    tmp_path: Path,
) -> None:
    source = pinned_site(tmp_path / "s")
    assert [(m.name, m.sha256) for m in source.members] == [
        ("AB1.genome.fa.gz", _sha(FASTA)),
        ("AB1.all_feature.gff.gz", _sha(GFF)),
    ]
    back = p.provision(source, tmp_path, str(tmp_path / "data"), site_server())
    assert (back.sequences, back.gff_genes) == (2, 1)
    manifest = load_genome_manifest("scerevisiae_AB1_site", str(tmp_path / "data"))
    assert manifest.citation_key == "siteKey2017" and manifest.source_url == SITE


def test_an_author_site_file_that_changed_since_its_pin_stops_the_deposit(
    tmp_path: Path,
) -> None:
    source = pinned_site(tmp_path / "first")
    changed = site_server(**{"Nuclear_Genome/AB1.genome.fa.gz": b"new bytes"})
    with pytest.raises(RuntimeError, match="a changed upstream file is a new"):
        p.build_author_site_manifest(source, tmp_path / "second", changed)


def source_row() -> p.GenomeSourceRow:
    return p.GenomeSourceRow(
        source=SOURCE,
        readback=p.Readback(
            assembly_set=SOURCE.assembly_set,
            sequences=16,
            base_pairs=12_000_000,
            gff_genes=5900,
            gff_pseudogenes=0,
            gff_cds=5900,
        ),
        found_by="NCBI Datasets search for YJM789",
        deposited_on="2026-12-08",
        citation_key="aKey2020",
    )


def test_a_source_row_round_trips_and_is_never_rewritten(tmp_path: Path) -> None:
    row = source_row()
    path = p.write_source_row(row, tmp_path)
    assert path == tmp_path / "scerevisiae_YJM789_ASM18143v1.json"
    assert json.loads(path.read_text())["source"]["kind"] == "ncbi"
    assert p.load_source_rows(tmp_path) == (row,)
    assert row.annotated is True
    with pytest.raises(FileExistsError, match="is never rewritten"):
        p.write_source_row(row, tmp_path)


def test_a_source_row_filed_under_another_set_is_refused(tmp_path: Path) -> None:
    (tmp_path / "other_set.json").write_text(source_row().model_dump_json())
    with pytest.raises(ValueError, match="a source row is named by its assembly set"):
        p.load_source_rows(tmp_path)


def test_no_source_rows_directory_means_no_rows(tmp_path: Path) -> None:
    assert p.load_source_rows(tmp_path / "absent") == ()
