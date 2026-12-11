# tests/torchcell/sequence/genome/test_lookup.py
# [[tests.torchcell.sequence.genome.test_lookup]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/test_lookup.py
"""Genome lookup by strain name: what is kept, what is measured, how it is classified.

Hermetic: NCBI and the author site are a dict of URL to bytes. The report shapes are
those the Datasets v2 API returned on 2026-12-08 for YJM789, Y55 and W303.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from torchcell.sequence.genome import lookup as lk
from torchcell.sequence.genome.provision import (
    MD5_LISTING,
    NcbiAssemblySource,
    ncbi_directory_url,
    ncbi_stem,
)
from torchcell.sequence.genome.registry import GenomeManifest

YEAST = lk.ORGANISMS["scerevisiae"]
ECOLI = lk.ORGANISMS["ecoli"]


def report(
    accession: str,
    name: str,
    strain: str | None,
    *,
    paired: str | None = None,
    level: str = "Chromosome",
) -> dict[str, Any]:
    organism: dict[str, Any] = {"tax_id": 4932}
    if strain is not None:
        organism["infraspecific_names"] = {"strain": strain}
    out: dict[str, Any] = {
        "accession": accession,
        "organism": organism,
        "assembly_info": {
            "assembly_name": name,
            "assembly_level": level,
            "release_date": "2020-11-16",
            "submitter": "A University",
        },
    }
    if paired:
        out["paired_accession"] = paired
    return out


def listing(accession: str, name: str, *, gff: bool, fasta: bool = True) -> bytes:
    stem = ncbi_stem(accession, name)
    lines = [f"aa  ./{stem}_assembly_report.txt"]
    if fasta:
        lines.append(f"bb  ./{stem}_genomic.fna.gz")
    if gff:
        lines.append(f"cc  ./{stem}_genomic.gff.gz")
    return ("\n".join(lines) + "\n").encode()


GENES = (
    b"##gff-version 3\n"
    b"chrI\tx\tregion\t1\t9\t.\t+\t.\tID=r\n"
    b"chrI\tx\tgene\t1\t4\t.\t+\t.\tID=g1\n"
    b"chrI\tx\tgene\t5\t9\t.\t-\t.\tID=g2\n"
)
REGIONS_ONLY = b"##gff-version 3\nchrI\tx\tregion\t1\t9\t.\t+\t.\tID=r\n"


class Web:
    """URL to bytes, recording what was read."""

    def __init__(self) -> None:
        """Start with nothing served."""
        self.pages: dict[str, bytes] = {}
        self.read: list[str] = []

    def search(
        self,
        organism: lk.Organism,
        strain: str,
        reports: list[dict[str, Any]],
        **page: Any,
    ) -> None:
        """Serve the search page of ``strain`` with these reports."""
        url = lk.search_url(organism.taxon, strain)
        self.pages[url] = json.dumps({"reports": reports, **page}).encode()

    def directory(
        self, accession: str, name: str, *, gff: bool, rows: bytes = GENES
    ) -> None:
        """Serve an assembly directory: its listing and, with ``gff``, its GFF."""
        directory = ncbi_directory_url(accession, name)
        self.pages[f"{directory}/{MD5_LISTING}"] = listing(accession, name, gff=gff)
        if gff:
            stem = ncbi_stem(accession, name)
            self.pages[f"{directory}/{stem}_genomic.gff.gz"] = gzip.compress(rows)

    def __call__(self, url: str) -> bytes:
        """Serve a page; an unknown URL is a test failure."""
        self.read.append(url)
        if url not in self.pages:
            raise AssertionError(f"unexpected fetch: {url}")
        return self.pages[url]


SITE = lk.KnownSite(
    name="yue2017",
    citation_key="yueContrastingEvolutionaryGenome2017",
    source="Yue et al. 2017",
    release="2018-08-22",
    index_url="https://site.example/data/",
    base_url="https://site.example/data",
    strains={"Saccharomyces cerevisiae": ("DBVPG6765", "UWOPS034614")},
    layout=(
        lk.SiteLayout(
            directory="Nuclear_Genome", suffix="genome.fa.gz", role="sequence"
        ),
        lk.SiteLayout(
            directory="Nuclear_GFF", suffix="all_feature.gff.gz", role="annotation"
        ),
    ),
    gff_directory="Nuclear_GFF",
    notes="A PacBio assembly.",
)


def test_the_search_url_is_the_datasets_v2_genome_report_of_the_taxon() -> None:
    assert lk.search_url(4932, "Y55") == (
        "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/taxon/4932/dataset_report"
        "?filters.search_text=Y55&page_size=200"
    )
    assert lk.search_url(562, "BL21(DE3)", "tok").endswith(
        "?filters.search_text=BL21%28DE3%29&page_size=200&page_token=tok"
    )


def test_one_annotated_assembly_is_the_genome() -> None:
    web = Web()
    web.search(YEAST, "YJM789", [report("GCA_000181435.1", "ASM18143v1", "YJM789")])
    web.directory("GCA_000181435.1", "ASM18143v1", gff=True)
    found = lk.lookup("YJM789", YEAST, looked_up_on="2026-12-08", get=web, sites=())
    assert found.outcome == "annotated"
    assert found.chosen is not None and found.chosen.accession == "GCA_000181435.1"
    assert found.chosen.url == (
        "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCA/000/181/435/"
        "GCA_000181435.1_ASM18143v1"
    )
    assert found.chosen.gff_genes == 2
    assert found.queries == tuple(web.read) and len(web.read) == 3
    assert web.read[2].endswith("/GCA_000181435.1_ASM18143v1_genomic.gff.gz")
    assert found.summary == (
        "YJM789: annotated (GCA_000181435.1 ASM18143v1 (Chromosome, A University))"
    )


def test_annotation_is_measured_on_the_directory_and_one_of_four_is_chosen() -> None:
    """Y55 on 2026-12-08: four assemblies, one with a GFF."""
    web = Web()
    web.search(
        YEAST,
        "Y55",
        [
            report("GCA_903819135.2", "Y55 Assembly v2", "Y55"),
            report("GCA_025434875.2", "ASM2543487v2", "Y55"),
            report("GCA_019393955.1", "ASM1939395v1", "Y55"),
            report("GCA_000766245.2", "ASM76624v2", "Y55"),
        ],
    )
    web.directory("GCA_903819135.2", "Y55 Assembly v2", gff=True)
    for accession, name in (
        ("GCA_025434875.2", "ASM2543487v2"),
        ("GCA_019393955.1", "ASM1939395v1"),
        ("GCA_000766245.2", "ASM76624v2"),
    ):
        web.directory(accession, name, gff=False)
    found = lk.lookup("Y55", YEAST, looked_up_on="2026-12-08", get=web, sites=())
    assert found.outcome == "annotated"
    assert [(c.gff, c.gff_genes) for c in found.candidates] == [
        (True, 2),
        (False, 0),
        (False, 0),
        (False, 0),
    ]
    assert found.chosen == found.candidates[0]
    assert lk.assembly_set_id(found.candidates[0], YEAST) == (
        "scerevisiae_Y55_Y55_Assembly_v2"
    )


def test_assemblies_without_a_gff_are_fasta_only_and_a_fuzzy_hit_is_never_used() -> (
    None
):
    """W303 on 2026-12-08: the search also returns W303-G49 and nothing is annotated."""
    web = Web()
    web.search(
        YEAST,
        "W303",
        [
            report("GCA_000292815.1", "ASM29281v1", "W303"),
            report("GCA_965282845.1", "W303", "W303-G49"),
            report("GCA_902192325.1", "YPS606", None),
        ],
    )
    web.directory("GCA_000292815.1", "ASM29281v1", gff=False)
    found = lk.lookup("W303", YEAST, looked_up_on="2026-12-08", get=web, sites=())
    assert found.outcome == "fasta_only" and found.chosen is None
    assert [c.accession for c in found.candidates] == ["GCA_000292815.1"]
    assert found.other_strains == ("W303-G49", "GCA_902192325.1")


def test_a_gff_with_no_gene_row_is_not_an_annotation() -> None:
    """The Princeton W303 assembly on 2026-12-08: its GFF holds regions only."""
    web = Web()
    web.search(YEAST, "W303", [report("GCA_002163515.1", "ASM216351v1", "W303")])
    web.directory("GCA_002163515.1", "ASM216351v1", gff=True, rows=REGIONS_ONLY)
    found = lk.lookup("W303", YEAST, looked_up_on="2026-12-08", get=web, sites=())
    assert found.outcome == "fasta_only" and found.chosen is None
    assert [(c.fasta, c.gff, c.gff_genes, c.annotated) for c in found.candidates] == [
        (True, True, 0, False)
    ]


def test_gene_rows_counts_the_type_column_only() -> None:
    assert lk.gene_rows(gzip.compress(GENES)) == 2
    assert lk.gene_rows(gzip.compress(b"# gene\n\nchrI\tgene\tCDS\t1\t2\n")) == 0


def test_no_assembly_under_the_name_is_none() -> None:
    web = Web()
    web.search(YEAST, "DBY7286", [])
    found = lk.lookup("DBY7286", YEAST, looked_up_on="2026-12-08", get=web, sites=())
    assert (found.outcome, found.candidates, found.chosen) == ("none", (), None)
    assert found.summary == "DBY7286: none (no assembly)"


def test_two_annotated_assemblies_are_listed_and_neither_is_chosen() -> None:
    web = Web()
    web.search(
        YEAST,
        "AB1",
        [
            report("GCA_000000001.1", "A1", "AB1"),
            report("GCA_000000002.1", "A2", "ab-1"),
        ],
    )
    web.directory("GCA_000000001.1", "A1", gff=True)
    web.directory("GCA_000000002.1", "A2", gff=True)
    found = lk.lookup("AB1", YEAST, looked_up_on="2026-12-08", get=web, sites=())
    assert found.outcome == "several_annotated" and found.chosen is None
    assert [c.strain for c in found.candidates] == ["AB1", "ab-1"]


def test_a_refseq_copy_is_the_same_assembly_and_is_used_when_only_it_has_a_gff() -> (
    None
):
    web = Web()
    web.search(
        ECOLI,
        "DH1",
        [
            report("GCA_000023365.1", "ASM2336v1", "DH1", paired="GCF_000023365.1"),
            report("GCF_000023365.1", "ASM2336v1", "DH1", paired="GCA_000023365.1"),
        ],
    )
    web.directory("GCA_000023365.1", "ASM2336v1", gff=False)
    web.directory("GCF_000023365.1", "ASM2336v1", gff=True)
    found = lk.lookup("DH1", ECOLI, looked_up_on="2026-12-08", get=web, sites=())
    assert len(found.candidates) == 1 and found.outcome == "annotated"
    assert found.candidates[0].accession == "GCF_000023365.1"
    assert found.candidates[0].url.endswith(
        "/GCF/000/023/365/GCF_000023365.1_ASM2336v1"
    )


def test_a_further_page_of_reports_is_read() -> None:
    web = Web()
    web.search(YEAST, "AB1", [], next_page_token="t2")
    web.pages[lk.search_url(4932, "AB1", "t2")] = json.dumps(
        {"reports": [report("GCA_000000001.1", "A1", "AB1")]}
    ).encode()
    web.directory("GCA_000000001.1", "A1", gff=False)
    found = lk.lookup("AB1", YEAST, looked_up_on="2026-12-08", get=web, sites=())
    assert found.outcome == "fasta_only" and len(found.queries) == 3
    assert found.queries[1].endswith("page_size=200&page_token=t2")


def test_a_known_site_gives_the_annotation_ncbi_lacks() -> None:
    """DBVPG6765: NCBI holds the PacBio assembly bare, the authors' page annotates it."""
    web = Web()
    web.search(
        YEAST, "DBVPG6765", [report("GCA_002057885.1", "ASM205788v1", "DBVPG6765")]
    )
    web.directory("GCA_002057885.1", "ASM205788v1", gff=False)
    web.pages[SITE.index_url] = (
        b'<a href="http://site.example/data/Nuclear_Genome/DBVPG6765.genome.fa.gz">'
        b'<a href="http://site.example/data/Nuclear_GFF/DBVPG6765.all_feature.gff.gz">'
    )
    web.pages["https://site.example/data/Nuclear_GFF/DBVPG6765.all_feature.gff.gz"] = (
        gzip.compress(GENES)
    )
    found = lk.lookup(
        "DBVPG6765", YEAST, looked_up_on="2026-12-08", get=web, sites=(SITE,)
    )
    assert found.outcome == "annotated"
    assert found.chosen is not None and found.chosen.origin == "site"
    assert found.chosen.label == "yue2017 site (DBVPG6765)"
    assert lk.assembly_set_id(found.chosen, YEAST) == "scerevisiae_DBVPG6765_yue2017"
    assert lk.source_url(found.chosen, (SITE,)) == "https://site.example/data"


def test_a_site_strain_is_matched_ignoring_punctuation_and_measured_on_the_page() -> (
    None
):
    web = Web()
    web.search(YEAST, "UWOPS03-461.4", [])
    web.pages[SITE.index_url] = (
        b'<a href="http://site.example/data/Nuclear_Genome/UWOPS034614.genome.fa.gz">'
    )
    found = lk.lookup(
        "UWOPS03-461.4", YEAST, looked_up_on="2026-12-08", get=web, sites=(SITE,)
    )
    assert found.outcome == "fasta_only"
    assert [(c.strain, c.fasta, c.gff, c.gff_genes) for c in found.candidates] == [
        ("UWOPS034614", True, False, 0)
    ]


def test_a_site_is_not_asked_about_a_strain_it_does_not_list() -> None:
    web = Web()
    web.search(YEAST, "YJM789", [])
    found = lk.lookup(
        "YJM789", YEAST, looked_up_on="2026-12-08", get=web, sites=(SITE,)
    )
    assert found.outcome == "none" and SITE.index_url not in web.read


@pytest.mark.parametrize(
    ("text", "part"),
    [
        ("BL21(DE3)", "BL21-DE3"),
        ("Y55 Assembly v2", "Y55_Assembly_v2"),
        ("CEN.PK113-7D", "CEN.PK113-7D"),
        ("Sc_YJM320_v1", "Sc_YJM320_v1"),
        (" a/b ", "a-b"),
    ],
)
def test_set_name_part_keeps_the_ids_the_tier_already_uses(
    text: str, part: str
) -> None:
    assert lk.set_name_part(text) == part


def ncbi_candidate() -> lk.AssemblyCandidate:
    return lk.AssemblyCandidate(
        origin="ncbi",
        strain="YJM789",
        fasta=True,
        gff=True,
        gff_genes=5000,
        accession="GCA_000181435.1",
        assembly_name="ASM18143v1",
        level="Scaffold",
        release_date="2007-07-13",
        submitter="Stanford University",
        url=ncbi_directory_url("GCA_000181435.1", "ASM18143v1"),
    )


def test_source_for_an_ncbi_candidate_is_the_row_the_deposit_reads(
    tmp_path: Path,
) -> None:
    source = lk.source_for(
        ncbi_candidate(), YEAST, found_by="Found by name", staging_root=tmp_path
    )
    assert isinstance(source, NcbiAssemblySource)
    assert source.assembly_set == "scerevisiae_YJM789_ASM18143v1"
    assert source.release == "2007-07-13 (GCA_000181435.1)"
    assert source.directory_url == ncbi_candidate().url
    assert source.notes.startswith("Found by name. The one assembly with strain=YJM789")


def test_source_for_refuses_a_candidate_with_no_annotation(tmp_path: Path) -> None:
    bare = ncbi_candidate().model_copy(update={"gff_genes": 0})
    with pytest.raises(ValueError, match="is not annotated; nothing to deposit"):
        lk.source_for(bare, YEAST, found_by="x", staging_root=tmp_path)


def test_source_for_a_site_candidate_pins_each_member_it_fetches(
    tmp_path: Path,
) -> None:
    web = Web()
    web.pages["https://site.example/data/Nuclear_Genome/DBVPG6765.genome.fa.gz"] = b"fa"
    web.pages["https://site.example/data/Nuclear_GFF/DBVPG6765.all_feature.gff.gz"] = (
        b"gff"
    )
    candidate = lk.AssemblyCandidate(
        origin="site",
        strain="DBVPG6765",
        fasta=True,
        gff=True,
        gff_genes=6000,
        site="yue2017",
        url=SITE.index_url,
    )
    source = lk.source_for(
        candidate,
        YEAST,
        found_by="Found by name",
        staging_root=tmp_path,
        get=web,
        sites=(SITE,),
    )
    assert source.kind == "author_site"
    assert [(m.site_path, m.role) for m in source.members] == [
        ("Nuclear_Genome/DBVPG6765.genome.fa.gz", "sequence"),
        ("Nuclear_GFF/DBVPG6765.all_feature.gff.gz", "annotation"),
    ]
    staged = tmp_path / "scerevisiae_DBVPG6765_yue2017" / "DBVPG6765.genome.fa.gz"
    assert staged.read_bytes() == b"fa"


def test_adopted_source_keeps_the_set_id_the_tier_already_has() -> None:
    manifest = GenomeManifest(
        assembly_set="scerevisiae_YJM789_ASM18143v1",
        organism="Saccharomyces cerevisiae",
        strain_or_population="YJM789",
        source="NCBI GenBank (ASM18143v1)",
        release="2007-07-13 (GCA_000181435.1)",
        provenance_complete=True,
        created_at="2026-12-08",
        notes="hand deposit",
    )
    source = lk.adopted_source(manifest, ncbi_candidate(), YEAST, ())
    assert isinstance(source, NcbiAssemblySource)
    assert (source.assembly_set, source.accession, source.notes) == (
        "scerevisiae_YJM789_ASM18143v1",
        "GCA_000181435.1",
        "hand deposit",
    )


def test_the_committed_site_rows_load_and_name_the_yue_2017_page() -> None:
    sites = lk.load_sites()
    assert [s.name for s in sites] == ["yue2017"]
    yue = sites[0]
    assert yue.base_url == "https://yjx1217.github.io/Yeast_PacBio_2016/data"
    assert yue.strains["Saccharomyces cerevisiae"] == (
        "S288C",
        "DBVPG6044",
        "DBVPG6765",
        "SK1",
        "Y12",
        "YPS128",
        "UWOPS034614",
    )
    assert yue.member_path("Y12", yue.layout[1]) == "Nuclear_GFF/Y12.all_feature.gff.gz"
    assert len(yue.layout) == 8


def test_a_site_row_filed_under_another_name_is_refused(tmp_path: Path) -> None:
    (tmp_path / "other.json").write_text(SITE.model_dump_json())
    with pytest.raises(ValueError, match="holds the site 'yue2017'"):
        lk.load_sites(tmp_path)


def test_a_strain_of_another_species_is_looked_up_under_that_species() -> None:
    """Yue 2017's CBS432 is S. paradoxus: asked under 4932, NCBI returns nothing.

    The sweep of 2026-12-09 reported "no public assembly" for five S. paradoxus
    strains because the lookup used the candidate table's taxon. Asked under the
    species the source states, NCBI holds GCA_002079055.1 for CBS432.
    """
    web = Web()
    url = lk.search_url("Saccharomyces paradoxus", "CBS432")
    assert url == (
        "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/taxon/"
        "Saccharomyces%20paradoxus/dataset_report"
        "?filters.search_text=CBS432&page_size=200"
    )
    web.pages[url] = json.dumps(
        {"reports": [report("GCA_002079055.1", "ASM207905v1", "CBS432")]}
    ).encode()
    web.directory("GCA_002079055.1", "ASM207905v1", gff=True)
    paradoxus_site = SITE.model_copy(
        update={"strains": {"Saccharomyces paradoxus": ("CBS432",)}}
    )
    web.pages[SITE.index_url] = b"no member of CBS432 is linked here"
    found = lk.lookup(
        "CBS432",
        YEAST,
        looked_up_on="2026-12-09",
        get=web,
        sites=(paradoxus_site,),
        species="Saccharomyces paradoxus",
    )
    assert (found.outcome, found.organism) == ("annotated", "Saccharomyces paradoxus")
    assert found.chosen is not None and found.chosen.accession == "GCA_002079055.1"
    assert web.read[0] == url and SITE.index_url in web.read
    assert not any("/taxon/4932/" in read for read in web.read)
    # The candidate's own species named explicitly is the ordinary lookup.
    own = Web()
    own.search(YEAST, "CBS432", [])
    same = lk.lookup(
        "CBS432",
        YEAST,
        looked_up_on="2026-12-09",
        get=own,
        sites=(),
        species="Saccharomyces cerevisiae",
    )
    assert (same.outcome, own.read) == ("none", [lk.search_url(4932, "CBS432")])


def test_a_greek_beta_is_the_latin_b_of_the_strain_name() -> None:
    """``DH10β`` (Jervis 2019) and ``DH10B`` are one name, in either case; a letter
    with no stated Latin spelling (``α``) is kept as written.
    """
    assert lk.latin_spelling("DH10β") == "DH10B"
    assert lk.latin_spelling("DH10Β") == "DH10B"
    assert lk.strain_key("DH10β") == lk.strain_key("DH10B") == "dh10b"
    assert lk.strain_key("dh10-β") == "dh10b"
    assert lk.strain_key("DH5α") == "dh5α"
    assert lk.search_url(562, "DH10β") == lk.search_url(562, "DH10B")


@pytest.mark.parametrize(
    ("label", "names"),
    [
        ("K-12 substr. DH10B", ("K-12 substr. DH10B", "DH10B")),
        ("K-12 substr. MG1655", ("K-12 substr. MG1655", "MG1655")),
        ("K-12", ("K-12",)),
        ("RM11-1a", ("RM11-1a",)),
    ],
)
def test_a_substrain_label_states_its_substrain_and_never_the_lineage_alone(
    label: str, names: tuple[str, ...]
) -> None:
    """NCBI's ``<strain> substr. <substrain>`` names the substrain; the lineage is not
    returned, since it names every substrain of it.
    """
    assert lk.label_names(label) == names


def test_dh10_beta_finds_the_durfee_assembly_under_its_substrain_label() -> None:
    """The NCBI report shapes of 2026-12-10: the Durfee 2008 assembly is labeled
    ``K-12 substr. DH10B`` and a 2023 one ``DH10B``. ``DH10β`` searches ``DH10B``, both
    are kept, and two annotated assemblies are listed with neither chosen; a strain
    whose label only contains the name (``DH10B-T1R``) is not kept.
    """
    web = Web()
    web.search(
        ECOLI,
        "DH10B",
        [
            report(
                "GCA_000019425.1",
                "ASM1942v1",
                "K-12 substr. DH10B",
                paired="GCF_000019425.1",
                level="Complete Genome",
            ),
            report("GCA_030028215.1", "ASM3002821v1", "DH10B"),
            report("GCA_000000009.1", "X1", "K-12 substr. DH10B-T1R"),
        ],
    )
    web.directory("GCA_000019425.1", "ASM1942v1", gff=True)
    web.directory("GCA_030028215.1", "ASM3002821v1", gff=True)
    found = lk.lookup("DH10β", ECOLI, looked_up_on="2026-12-10", get=web, sites=())
    assert web.read[0] == lk.search_url(562, "DH10B")
    assert found.outcome == "several_annotated" and found.chosen is None
    assert [c.accession for c in found.candidates] == [
        "GCA_000019425.1",
        "GCA_030028215.1",
    ]
    assert found.candidates[0].strain == "K-12 substr. DH10B"
    assert found.other_strains == ("K-12 substr. DH10B-T1R",)


@pytest.mark.parametrize(
    ("name", "other", "same"),
    [
        ("EthanolRed", "Ethanol Red", True),
        ("UWOPS05_217_3", "UWOPS05-217.3", True),
        ("L1374", "L_1374", True),
        ("L1374", "L-1374", True),
        ("EthanolRed", "ethanolred", False),
        ("W303a", "W303(a)", False),
        ("YJM975", "YJM975_1b", False),
        ("L1374", "L1375", False),
    ],
)
def test_two_spellings_are_one_name_only_across_separators(
    name: str, other: str, same: bool
) -> None:
    """Spaces, hyphens, underscores and dots between the same alphanumeric runs, and
    nothing else: not case, not brackets, not a suffix.
    """
    assert lk.same_spelling(name, other) is same


def test_a_lookup_searches_each_spelling_and_pools_what_it_finds() -> None:
    """``EthanolRed`` finds one assembly labeled so; ``Ethanol Red`` finds two more.
    The search runs under both and keeps all three, each label being the strain.
    """
    web = Web()
    web.search(YEAST, "EthanolRed", [report("GCA_019394525.1", "A1", "EthanolRed")])
    web.search(
        YEAST,
        "Ethanol Red",
        [
            report("GCA_029255905.1", "A2", "Ethanol Red"),
            report("GCA_001078105.1", "A3", "Ethanol Red"),
        ],
    )
    for accession, name in (
        ("GCA_019394525.1", "A1"),
        ("GCA_029255905.1", "A2"),
        ("GCA_001078105.1", "A3"),
    ):
        web.directory(accession, name, gff=False)
    found = lk.lookup(
        "EthanolRed",
        YEAST,
        looked_up_on="2026-12-11",
        get=web,
        sites=(),
        spellings=("Ethanol Red",),
    )
    assert found.outcome == "fasta_only"
    assert [c.accession for c in found.candidates] == [
        "GCA_019394525.1",
        "GCA_029255905.1",
        "GCA_001078105.1",
    ]
    assert found.queries[0] == lk.search_url(4932, "EthanolRed")


def test_a_spelling_that_is_another_name_is_refused() -> None:
    with pytest.raises(ValueError, match="more than spaces, hyphens"):
        lk.lookup(
            "L1374",
            YEAST,
            looked_up_on="2026-12-11",
            get=Web(),
            sites=(),
            spellings=("L1375",),
        )


def test_held_spellings_are_the_tiers_other_spellings_of_the_name(
    tmp_path: Path,
) -> None:
    """The manifest's strain and the strain its NCBI report states; a different name,
    another organism's set and the name itself are not returned.
    """
    genomes = tmp_path / "torchcell-genomes"
    sets = {
        "scerevisiae_L1374_ASM2572718v1": ("L1374", "L_1374"),
        "scerevisiae_EthanolRed_ASM2925590v1": ("Ethanol Red", "Ethanol Red"),
        "scerevisiae_L1375_X": ("L-1375", None),
        "ecoli_L1374_X": ("L 1374", None),
    }
    for assembly_set, (strain, stated) in sets.items():
        directory = genomes / assembly_set
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(
            json.dumps({"assembly_set": assembly_set, "strain_or_population": strain})
        )
        if stated is not None:
            (directory / "GCA_1_A_assembly_report.txt").write_text(
                f"# Assembly name:  A\n# Infraspecific name:  strain={stated}\n"
            )
    root = str(tmp_path)
    assert lk.held_spellings("L1374", YEAST, root) == ("L_1374",)
    assert lk.held_spellings("EthanolRed", YEAST, root) == ("Ethanol Red",)
    assert lk.held_spellings("Ethanol Red", YEAST, root) == ()
    assert lk.held_spellings("L1374", ECOLI, root) == ("L 1374",)
