# tests/torchcell/candidates/test_gates.py
# [[tests.torchcell.candidates.test_gates]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/candidates/test_gates.py
"""The deterministic gates on fixture rows, a fixture genomes tier, mirrors and a store.

G2 covers the plan's four outcomes on MG1655 and W3110 (readable; W3110 since #910), a
set no genome class reads (resolvable, not ingestible: W3110 with its genome class taken
out of the readable sets), BL21(DE3) (readable since its genome class, 2026-12-08), a
named host with no set (REL606, provisionable), an unnamed host, and a
Bloom 2019-shaped mosaic. Every BL21-family name resolves to the BL21(DE3) reference and
records what the source wrote, which is the perturbation-on-reference model. G3 reads a concatenated-archive fixture. G4-value runs on a
Thompson-shaped fixture (one released column, the right sample and a wrong one).
"""

import io
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from tests.torchcell.candidates._builders import (
    COMMIT,
    aggregation,
    compendium_paper,
    evidence,
    fitness_record,
    sha,
    source,
    write_assembly_set,
    write_mirror,
    write_store,
    xlsx_bytes,
)
from torchcell.candidates import gates
from torchcell.candidates.gates import CandidateRow, G1Run, GateRun, SourceKindFinding
from torchcell.candidates.verdict import (
    G2Record,
    G4KeyRecord,
    G4ValueRecord,
    G5Record,
    GateResult,
    InventoryRecord,
)
from torchcell.sequence.genome.registry import (
    ECOLI_B_BL21_DE3,
    ECOLI_K12_BW25113,
    ECOLI_K12_DH10B,
    ECOLI_K12_MG1655,
    ECOLI_K12_W3110,
    HALE2024_3S_VARIANTS,
    PETER2018_1011,
    SCEREVISIAE_DBVPG6765_YUE2017,
    SCEREVISIAE_RM11_1A,
    SCEREVISIAE_SK1_YUE2017,
    SCEREVISIAE_W303_ASM216351V1,
    SCEREVISIAE_Y12_YUE2017,
    SCEREVISIAE_Y55,
    SCEREVISIAE_YJM320,
    SCEREVISIAE_YJM326,
    SCEREVISIAE_YJM428,
    SCEREVISIAE_YJM470,
    SCEREVISIAE_YJM789,
    SCEREVISIAE_YJM981,
    SCEREVISIAE_YJM1133,
    SCEREVISIAE_YPH499_SCYPH499,
    SGD_S288C_R64,
)


class FakeRow(BaseModel):
    """Stands in for a table script's Candidate: only model_dump is read."""

    model_config = ConfigDict(extra="allow")


BACTERIA_FIELDS: dict[str, Any] = {
    "name": "Fixture 2020",
    "organism": "E. coli",
    "citation": "Fixture A. A screen. J 2020",
    "url": "https://doi.org/10.1000/fixture",
    "klass": "Transposon fitness",
    "genotypes": "100 mutants",
    "env": "1 condition",
    "phenotype": "fitness",
    "seq_basis": "K-12+transposon",
    "modality": "transposon insertion",
    "why": "a screen",
    "accession": "GSE123 (supplement)",
    "accession_confirmed": True,
    "status": "candidate",
    "schema_need": "",
}


def bacteria_row(**overrides: Any) -> CandidateRow:
    """A bacteria-table row through row_from_table."""
    return gates.row_from_table("bacteria", FakeRow(**{**BACTERIA_FIELDS, **overrides}))


def yeast_row(**overrides: Any) -> CandidateRow:
    """A yeast-table row through row_from_table (no organism, no accession flag)."""
    fields = {
        "name": "Yeast 2019",
        "citation": "Y. A cross. J 2019",
        "url": "https://doi.org/10.1000/yeast",
        "klass": "Natural variation",
        "genotypes": "segregants",
        "env": "38 conditions",
        "phenotype": "growth",
        "shape": "scalar",
        "seq_basis": "segregant-WGS",
        "why": "a cross",
        "accession": "",
        "status": "candidate",
    }
    return gates.row_from_table("yeast", FakeRow(**{**fields, **overrides}))


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #
def test_row_from_table_projects_both_tables() -> None:
    """Bacteria keep organism and the accession flag; yeast rows get neither."""
    b = bacteria_row()
    assert (b.organism, b.accession_confirmed, b.doi) == (
        "E. coli",
        True,
        "10.1000/fixture",
    )
    assert b.text.splitlines()[0] == "Fixture A. A screen. J 2020"
    y = yeast_row()
    assert (y.organism, y.accession_confirmed, y.doi) == (
        "S. cerevisiae",
        None,
        "10.1000/yeast",
    )
    assert bacteria_row(url="https://zenodo.org/records/1").doi is None


def test_find_row_exact_then_unique_prefix() -> None:
    """An exact name wins; a prefix must match one row; zero or two raise."""
    rows = [
        bacteria_row(name="CeCaFDB flux compendium"),
        bacteria_row(name="Lim 2022 putidaPRECISE321"),
        bacteria_row(name="Lim 2025 isoprenol TALE"),
    ]
    assert gates.find_row(rows, "CeCaFDB").name == "CeCaFDB flux compendium"
    assert (
        gates.find_row(rows, "Lim 2022 putidaPRECISE321").name
        == "Lim 2022 putidaPRECISE321"
    )
    with pytest.raises(LookupError, match="2 prefix matches"):
        gates.find_row(rows, "Lim")
    with pytest.raises(LookupError, match="0 prefix matches"):
        gates.find_row(rows, "Nope")


# --------------------------------------------------------------------------- #
# G1
# --------------------------------------------------------------------------- #
def finding(kind: str, row: str = "Fixture 2020") -> SourceKindFinding:
    """A finding of the given kind (an aggregation carries its record)."""
    return SourceKindFinding(
        row_name=row,
        citation_key="fixtureKey2020",
        source_kind=kind,  # type: ignore[arg-type]
        reason="read",
        evidence=(evidence(),),
        aggregation=aggregation(4) if kind == "aggregation" else None,
    )


@pytest.mark.parametrize(
    ("kind", "outcome"),
    [
        ("primary", "pass"),
        ("aggregation", "pass"),
        ("transcription", "fail"),
        ("prediction", "fail"),
    ],
)
def test_g1_reads_a_recorded_finding(kind: str, outcome: str) -> None:
    """A finding decides G1 and its quotes become the gate's evidence."""
    run = gates.evaluate_g1(bacteria_row(status="aggregation"), finding(kind))
    assert (run.result.outcome, run.source_kind) == (outcome, kind)
    assert run.result.reason == f"{kind}: read"
    assert run.result.evidence == (evidence(),)
    assert (run.aggregation is not None) == (kind == "aggregation")


def test_g1_finding_must_be_for_the_row() -> None:
    """A finding filed under another row is refused."""
    with pytest.raises(
        ValueError, match="finding for 'Other' given for 'Fixture 2020'"
    ):
        gates.evaluate_g1(bacteria_row(), finding("primary", row="Other"))


def test_finding_aggregation_record_iff_aggregation() -> None:
    """A finding validates the record against its kind."""
    with pytest.raises(ValueError, match="required for, and only for"):
        SourceKindFinding(
            row_name="r",
            citation_key="k",
            source_kind="aggregation",
            reason="x",
            evidence=(evidence(),),
            aggregation=None,
        )


@pytest.mark.parametrize(
    ("overrides", "outcome", "kind", "phrase"),
    [
        ({"status": "aggregation"}, "unmeasured", None, "agentic G1 judgment"),
        ({"klass": "Aggregation / support"}, "unmeasured", None, "agentic G1 judgment"),
        ({"accession_confirmed": False}, "unmeasured", None, "not established"),
        ({}, "pass", "primary", "no aggregation marker"),
    ],
)
def test_g1_without_a_finding(
    overrides: dict[str, Any], outcome: str, kind: str | None, phrase: str
) -> None:
    """Off row fields alone: a marked aggregation or unconfirmed accession is unmeasured."""
    run = gates.evaluate_g1(bacteria_row(**overrides), None)
    assert (run.result.outcome, run.source_kind) == (outcome, kind)
    assert phrase in run.result.reason


def test_g1_yeast_row_is_primary_without_the_bacteria_flag() -> None:
    """The yeast table has no accession flag, so only the aggregation marker matters."""
    assert gates.evaluate_g1(yeast_row(), None).source_kind == "primary"


# --------------------------------------------------------------------------- #
# G2
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "seq_basis", "organism", "expected"),
    [
        ("BW25113 Keio deletions", "K-12-KO", "E. coli", ("BW25113",)),
        ("the Keio collection", "K-12-KO", "E. coli", ("BW25113",)),
        ("a K-12 screen", "K-12-KO", "E. coli", ("MG1655", "BW25113")),
        (
            "MG1655 and BL21(DE3)",
            "engineered-chassis",
            "E. coli",
            ("MG1655", "BL21(DE3)"),
        ),
        ("wild type", "KT2440-KO", "P. putida", ("KT2440",)),
        ("wild type", "reference-only", "E. coli", ()),
    ],
)
def test_hosts_named(
    text: str, seq_basis: str, organism: str, expected: tuple[str, ...]
) -> None:
    """Strain tokens in the row text (seq_basis included), K-12 alone -> both K-12 sets."""
    row = bacteria_row(
        why=text, seq_basis=seq_basis, organism=organism, citation="c", genotypes="g"
    )
    assert gates.hosts_named(row) == expected


def test_hosts_named_yeast_and_unknown_organism() -> None:
    """BY47xx is S288C; 1,011 is the Peter panel; an unknown organism raises."""
    row = yeast_row(why="BY4741 x the 1,011 isolates", genotypes="g")
    assert gates.hosts_named(row) == ("S288C", "Peter 2018 isolates")
    weird = bacteria_row().model_copy(update={"organism": "B. subtilis"})
    with pytest.raises(ValueError, match="unknown organism 'B. subtilis'"):
        gates.hosts_named(weird)


@pytest.mark.parametrize(
    ("text", "written", "edits"),
    [
        ("BL21(DE3) fermentation", "BL21(DE3)", False),
        ("BL21 (DE3) fermentation", "BL21 (DE3)", False),
        ("a BL21-DE3 library", "BL21-DE3", False),
        ("BL21 production", "BL21", True),
        ("BL21-trxB(DE3) and origami(DE3)", "BL21-trxB(DE3)", True),
        ("BL21 Star (DE3) host", "BL21 Star (DE3)", True),
        ("BL21star(DE3) host", "BL21star(DE3)", True),
        ("BL21(DE3)pLysS cells", "BL21(DE3)pLysS", True),
        ("the BL21DE3C43 electroporation", "BL21DE3C43", True),
        ("C41(DE3) cultures", "C41(DE3)", True),
        ("E. coli BL21 Dub-seq library", "BL21", True),
    ],
)
def test_hosts_named_every_bl21_name_is_the_de3_reference_plus_edits(
    text: str, written: str, edits: bool
) -> None:
    """Every BL21-family name resolves to the one BL21(DE3) reference, and the gate
    records the name the source wrote.

    A paper's strain name is an annotation, not a strain definition, so the token does
    not enumerate derivatives: ``BL21star(DE3)``, ``BL21(DE3)pLysS``, ``BL21DE3C43``
    and ``C41(DE3)`` all resolve to the Jeong 2009 assembly with
    ``edits_on_reference`` set, and only the reference's own spellings clear it. The
    two-token arrangement this replaced left three of these names matching no token at
    all, which dropped them from the gate silently.
    """
    row = bacteria_row(
        why=text, seq_basis="reference-only", citation="c", genotypes="g"
    )
    assert gates.hosts_named(row) == ("BL21(DE3)",)
    token = next(h for h in gates.HOSTS if h.name == "BL21(DE3)")
    assert gates.written_name(token, text) == written
    assert gates.is_reference_name(token, written) is not edits


@pytest.mark.parametrize(
    ("text", "written", "edits"),
    [
        # Jervis 2019 (#1623) writes the Greek letter.
        ("E. coli DH10β cells", "DH10β", False),
        ("E. coli DH10B cells", "DH10B", False),
        ("strain DH10-beta", "DH10-beta", False),
        # A derivative NEB states (fhuA, T1 resistance), never a spelling.
        ("NEB 10-beta competent cells", "NEB 10-beta", True),
        ("DH10B-T1R cells", "DH10B-T1R", True),
    ],
)
def test_hosts_named_dh10_beta_is_the_durfee_reference_and_neb_10_beta_has_edits(
    text: str, written: str, edits: bool
) -> None:
    """``DH10β``, ``DH10B`` and ``DH10-beta`` are the Durfee 2008 reference itself;
    NEB 10-beta and DH10B-T1R resolve to the same assembly as the reference plus edits.
    """
    row = bacteria_row(
        why=text, seq_basis="reference-only", citation="c", genotypes="g"
    )
    assert gates.hosts_named(row) == ("DH10B",)
    token = next(h for h in gates.HOSTS if h.name == "DH10B")
    assert token.assembly_set == ECOLI_K12_DH10B
    assert gates.written_name(token, text) == written
    assert gates.is_reference_name(token, written) is not edits


@pytest.mark.parametrize(
    ("text", "written", "edits"),
    [
        ("E. coli K-12 W3110 cells", "W3110", False),
        # Hu 2009: "the lysogenic E. coli strain DY330 (W3110 background)".
        ("the lysogenic E. coli strain DY330 (W3110 background)", "DY330", True),
    ],
)
def test_hosts_named_dy330_is_w3110_plus_edits(
    text: str, written: str, edits: bool
) -> None:
    """DY330 resolves to the W3110 assembly as the reference plus edits."""
    row = bacteria_row(
        why=text, seq_basis="reference-only", citation="c", genotypes="g"
    )
    assert gates.hosts_named(row) == ("W3110",)
    token = next(h for h in gates.HOSTS if h.name == "W3110")
    assert gates.written_name(token, text) == written
    assert gates.is_reference_name(token, written) is not edits


def test_the_2026_12_10_deposits_are_readable_and_annotated() -> None:
    """DH10B and RM11-1a's own assembly have a genome class and read back with gene
    rows; RM11-1a's set has no token yet (the RM11-1a token is the Peter 2018 member).
    """
    for assembly_set in (ECOLI_K12_DH10B, SCEREVISIAE_RM11_1A):
        assert assembly_set in gates.READABLE_ASSEMBLY_SETS
        assert assembly_set in gates.ANNOTATED_ASSEMBLY_SETS
    assert not any(h.assembly_set == SCEREVISIAE_RM11_1A for h in gates.HOSTS)
    rm11 = next(h for h in gates.HOSTS if h.name == "RM11-1a")
    assert rm11.assembly_set == PETER2018_1011


@pytest.mark.parametrize(
    ("text", "written", "edits"),
    [
        # Huh 2003, paper.md:86.
        (
            "The haploid parent yeast strain (ATCC 201388: MATa his3D1)",
            "ATCC 201388",
            False,
        ),
        # Jackson 2023, paper.md:215 and :233.
        ("derived from the prototrophic FY4 (MATa) and FY5 (MATα)", "FY4", True),
        ("Three wild-type FY4/5 (MATa/MATα) replicates", "FY4", True),
        ("transformed into FY5 (MATα) and selected", "FY5", True),
        # Sharon 2012, paper.md:315.
        (
            "the library plasmid into the Y8205 strain (kind gift from C. Boone)",
            "Y8205",
            True,
        ),
        ("S288C reference", "S288C", False),
        ("BY4741 deletion collection", "BY4741", False),
        # Spellman 1998, paper.md:86 and :82.
        ("Nine liters of yeast strain DBY7286 were grown in YEP", "DBY7286", True),
        ("Yeast strain DBY8724 was grown to an OD600 of 0.2", "DBY8724", True),
        # Gasch 2000, paper.md:109 and Table 1 (paper.md:21).
        ("Wild-type DBY7286 cells harboring each plasmid", "DBY7286", True),
        ("DBY9435 MATa msn2::KANMX4 msn4::URA3 GAL2 DeRisi", "DBY9435", True),
        ("DBY9440 DBY7286 harboring pTS1 Tae Bum Shin", "DBY9440", True),
        ("DBY9441 DBY7286 harboring pTS2 Tae Bum Shin", "DBY9441", True),
        # Gasch 2001, paper.md:32.
        ("DBY9439 | MATa ura3-52 GAL2 pRS416 | Gasch et al., 2000", "DBY9439", True),
        # Sadhu 2016 Supplementary Table 2: BY4742 under its lab stock number.
        ("YLK3218 MATα leu2Δ his3Δ ura3Δ lys2Δ BY parent", "YLK3218", False),
        # Braberg 2020, paper.md:251 and the MDAR checklist (si/si2.md:29).
        (
            "mutations) were generated in the YMS196 background (MATa his3D",
            "YMS196",
            True,
        ),
        # Venkataram 2016, paper.md:443 and :444.
        (
            "| S. cerevisiae YFP-tagged ancestor strain | Levy et al., 2015 | GSY5306 |",
            "GSY5306",
            True,
        ),
        (
            "| S. cerevisiae neutral strain with ApaLI restriction site in | This "
            "paper | GSY5929 |",
            "GSY5929",
            True,
        ),
        # Kinsler 2020, paper.md:276, writes the number after a space.
        (
            "| S. cerevisiae constructed | Venkataram et al., 2016a | GSY 6704 |  |",
            "GSY 6704",
            True,
        ),
    ],
)
def test_hosts_named_a_sourced_yeast_name_is_s288c_plus_edits(
    text: str, written: str, edits: bool
) -> None:
    """A strain name a source places on S288C resolves to the S288C token as written.

    ATCC 201388 is the catalog number of BY4741, so it is the reference the way
    BY4741 is; FY4, FY5 (Winston 1995) and Y8205 (Tong and Boone 2007) are S288C
    plus edits the loader states.
    """
    row = yeast_row(why=text, seq_basis="reference-only", citation="c", genotypes="g")
    assert gates.hosts_named(row) == ("S288C",)
    token = next(h for h in gates.HOSTS if h.name == "S288C")
    assert gates.written_name(token, text) == written
    assert gates.is_reference_name(token, written) is not edits


@pytest.mark.parametrize(
    "text",
    [
        # Hackett 2016, paper.md:209: a bare FY inside prose never fires.
        "FY derivative strains of Saccharomyces cerevisiae were grown",
        "funded in FY 2019",
        "FY45 and FY40 panels",
        "the SFY4 allele",
        "ATCC 201389",
        "ATCC 2013880",
        "Y82050 and XY8205",
        # Names with no retrieved statement of their reference stay unplaced.
        # Spellman 1998, paper.md:96 and :90: strain 31 has no stated background
        # (held out by the ruling of 2026-12-11), and DBY8728 is not placed.
        "For the Cln3 experiment strain 31 (DBY8725) was grown",
        "DBY87250",
        "DBY95180 and XDBY8768",
        "The cdc15-2 (DBY8728) strain was grown",
        # Boer 2010's DBY7284 is not DBY7286.
        "the uracil auxotroph DBY7284 (MATa ura3-52)",
        "DBY72860",
        "XDBY7286",
        "YLK24420",
        "YLK32180",
        # Aggeli 2021 names other GSY stocks; only three numbers are sourced here.
        "GSY5096/ SHA118 MATα ura3Δ ybr209w:: GalCre-natMX",
        "GSY53060 and XGSY5306",
        "strain YLC80",
        "the D343 yeast strain",
        "strain PJ69-4alpha",
        "S. cerevisiae strain SR8",
        "Y3000 and Y5770 and XY580",
        "RM-11b",
    ],
)
def test_hosts_named_yeast_names_that_match_no_token(text: str) -> None:
    """Text that only resembles a sourced name, and names no source settled, name no
    host: the gate blocks on them, it does not place them on S288C by resemblance.
    """
    row = yeast_row(why=text, seq_basis="reference-only", citation="c", genotypes="g")
    assert gates.hosts_named(row) == ()


@pytest.mark.parametrize(
    ("stated", "written", "edits"),
    [
        ("ATCC 201388", "ATCC 201388", False),
        ("ATCC201388", "ATCC201388", False),
        ("FY", "FY", True),
        ("FY4", "FY4", True),
        ("FY5", "FY5", True),
        ("Y8205", "Y8205", True),
        ("DBY7286", "DBY7286", True),
        ("DBY8724", "DBY8724", True),
        ("DBY9435", "DBY9435", True),
        ("DBY9439", "DBY9439", True),
        ("DBY9440", "DBY9440", True),
        ("DBY9441", "DBY9441", True),
        ("YLK3218", "YLK3218", False),
        ("YMS196", "YMS196", True),
        ("GSY5306", "GSY5306", True),
        ("GSY5929", "GSY5929", True),
        ("GSY 6704", "GSY 6704", True),
        ("GSY6704", "GSY6704", True),
        # Sadhu 2016 Supplementary Materials: "The parent strain used for BY was
        # BY4742".
        ("BY4742", "BY4742", False),
    ],
)
def test_g2_a_stated_sourced_yeast_name_resolves_to_s288c(
    tier: Path, stated: str, written: str, edits: bool
) -> None:
    """A stated name resolves to the S288C set and records what the paper wrote.

    ``FY`` is how Hackett 2016 names its strains ("FY derivative strains"), so it is
    accepted as a whole stated name only.
    """
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row, str(tier), source_kind="primary", stated_hosts=(stated,), isolates=ISOLATES
    )
    assert (run.result.outcome, run.record.outcome) == ("pass", "resolvable_readable")
    assert [
        (h.name, h.assembly_set, h.written_as, h.edits_on_reference)
        for h in run.record.hosts
    ] == [("S288C", SGD_S288C_R64, written, edits)]


@pytest.mark.parametrize(
    "stated",
    [
        "FY derivative",
        "FYI",
        "DBY8725",
        "DBY8728",
        "GSY5096",
        "D343",
        "SR8",
        "PJ69-4alpha",
        "BY",
        "RM",
    ],
)
def test_g2_a_stated_yeast_name_without_a_sourced_reference_blocks(
    tier: Path, stated: str
) -> None:
    """A name whose reference no retrieved source states is not placed: it has no
    assembly set and blocks the row for provisioning.
    """
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row, str(tier), source_kind="primary", stated_hosts=(stated,), isolates=ISOLATES
    )
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "provision")
    assert [(h.name, h.assembly_set) for h in run.record.hosts] == [(stated, None)]


@pytest.fixture
def tier(tmp_path: Path) -> Path:
    """A genomes tier holding MG1655, BW25113, W3110, BL21(DE3), S288C and the Peter
    panel.
    """
    for assembly_set in (
        ECOLI_K12_MG1655,
        ECOLI_K12_BW25113,
        ECOLI_K12_W3110,
        ECOLI_B_BL21_DE3,
        SGD_S288C_R64,
        PETER2018_1011,
    ):
        write_assembly_set(tmp_path, assembly_set)
    return tmp_path


@pytest.mark.parametrize(
    ("why", "outcome", "kind", "g2"),
    [
        ("MG1655 screen", "pass", None, "resolvable_readable"),
        ("W3110 screen", "pass", None, "resolvable_readable"),
        ("REL606 lines", "blocked", "provision", "absent_provisionable"),
        ("no strain at all", "fail", None, "absent_unnamed"),
    ],
)
def test_g2_outcomes(
    tier: Path, why: str, outcome: str, kind: str | None, g2: str
) -> None:
    """Readable, not ingestible, provisionable (no set / set not in tier), unnamed."""
    row = bacteria_row(why=why, seq_basis="reference-only", citation="c", genotypes="g")
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    assert (run.result.outcome, run.result.blocked_kind) == (outcome, kind)
    assert run.record.outcome == g2


def test_g2_reason_names_each_host(tier: Path) -> None:
    """The reason states what the tier said about every host."""
    row = bacteria_row(why="MG1655 and W3110", seq_basis="reference-only", citation="c")
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    assert run.result.reason == (
        "assembly_set: MG1655 -> ecoli_K12_MG1655_ASM584v2 resolves and reads; "
        "W3110 -> ecoli_K12_W3110_ASM1024v1 resolves and reads"
    )


def test_g2_a_set_no_genome_class_reads_is_not_ingestible(
    tier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deposited set outside the readable sets is blocked on ingest, not refused
    (W3110 was this case until its genome class landed in #910).
    """
    monkeypatch.setattr(
        gates,
        "READABLE_ASSEMBLY_SETS",
        gates.READABLE_ASSEMBLY_SETS - {ECOLI_K12_W3110},
    )
    row = bacteria_row(why="MG1655 and W3110", seq_basis="reference-only", citation="c")
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "ingest")
    assert run.record.outcome == "resolvable_not_ingestible"
    assert run.result.reason == (
        "assembly_set: MG1655 -> ecoli_K12_MG1655_ASM584v2 resolves and reads; "
        "W3110 -> ecoli_K12_W3110_ASM1024v1 resolves but no genome class reads it"
    )


def test_g2_bl21_de3_resolves_to_its_deposit_and_reads(tier: Path) -> None:
    """BL21(DE3) resolves to the Jeong 2009 set, which is annotated (FASTA and GFF)
    and read by ``EcoliBBL21DE3Genome``, so the row passes. The set is readable by its
    registry id: it is not a member of the schema's ``BacterialAssemblySet``.
    """
    assert ECOLI_B_BL21_DE3 in gates.READABLE_ASSEMBLY_SETS
    row = bacteria_row(
        why="BL21(DE3) and its derived strains",
        seq_basis="reference-only",
        citation="c",
    )
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    assert (run.result.outcome, run.result.blocked_kind) == ("pass", None)
    assert run.record.outcome == "resolvable_readable"
    assert [
        (h.name, h.assembly_set, h.annotated, h.readable) for h in run.record.hosts
    ] == [("BL21(DE3)", "ecoli_B_BL21-DE3_ASM2266v1", True, True)]
    assert run.result.reason == (
        "assembly_set: BL21(DE3) -> ecoli_B_BL21-DE3_ASM2266v1 resolves and reads"
    )


def test_g2_a_written_derivative_resolves_and_is_reported_as_edits(tier: Path) -> None:
    """A row writing BL21star(DE3) resolves to the reference and says so in the reason.

    Jones 2015's ePathOptimize strain is BL21 Star, whose difference from BL21(DE3) is
    the rne131 allele. The gate places the material (the reference) and keeps the
    paper's label; stating rne131 as an allele is the loader's job.
    """
    row = bacteria_row(
        why="BL21star(DE3) ePathOptimize libraries",
        seq_basis="reference-only",
        citation="c",
    )
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    host = run.record.hosts[0]
    assert (host.name, host.written_as, host.edits_on_reference) == (
        "BL21(DE3)",
        "BL21star(DE3)",
        True,
    )
    assert run.result.reason == (
        "assembly_set: BL21(DE3) -> ecoli_B_BL21-DE3_ASM2266v1 resolves and reads; "
        "the source writes 'BL21star(DE3)', which is that reference plus the edits "
        "the loader states"
    )


@pytest.mark.parametrize(
    ("stated", "written", "edits"),
    [
        ("BL21(DE3)", "BL21(DE3)", False),
        ("bl21 (de3)", "bl21 (de3)", False),
        ("BL21star(DE3)", "BL21star(DE3)", True),
        ("BL21 Star (DE3)", "BL21 Star (DE3)", True),
        ("BL21(DE3)pLysS", "BL21(DE3)pLysS", True),
    ],
)
def test_g2_a_stated_bl21_host(
    tier: Path, stated: str, written: str, edits: bool
) -> None:
    """A stated BL21-family name resolves to the reference whatever its spelling.

    The case-insensitive match is what makes ``bl21 (de3)`` the reference itself; a
    derivative resolves to the same bytes and is marked as edits on them.
    """
    row = bacteria_row(why="a production host", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row, str(tier), source_kind="primary", stated_hosts=(stated,)
    )
    assert run.record.outcome == "resolvable_readable"
    assert [
        (h.name, h.assembly_set, h.written_as, h.edits_on_reference)
        for h in run.record.hosts
    ] == [("BL21(DE3)", ECOLI_B_BL21_DE3, written, edits)]


def test_g2_a_set_with_sequence_but_no_annotation_goes_to_the_backlog(
    tier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FASTA without GFF is not enough: the row is blocked on annotation, and the
    host that lacks it is named.
    """
    monkeypatch.setattr(
        gates,
        "ANNOTATED_ASSEMBLY_SETS",
        gates.ANNOTATED_ASSEMBLY_SETS - {ECOLI_K12_W3110},
    )
    row = bacteria_row(why="MG1655 and W3110", seq_basis="reference-only", citation="c")
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "annotation")
    assert run.record.outcome == "resolvable_unannotated"
    assert [(h.name, h.annotated) for h in run.record.hosts] == [
        ("MG1655", True),
        ("W3110", False),
    ]
    assert run.result.reason.endswith(
        "W3110 -> ecoli_K12_W3110_ASM1024v1 has sequence but no gene annotation "
        "(backlog: develop the GFF)"
    )


def test_g2_a_host_with_no_public_genome_refuses_the_row(tier: Path) -> None:
    """One parent without a public genome refuses the cross, whatever the other
    parent resolves to: unknown material is not admitted.
    """
    row = yeast_row(why="4CAR1 x RM11-1a segregants", genotypes="g")
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    assert (run.result.outcome, run.result.blocked_kind) == ("fail", None)
    assert run.record.outcome == "absent_no_public_genome"
    assert [(h.name, h.public) for h in run.record.hosts] == [
        ("RM11-1a", True),
        ("4CAR1", False),
    ]
    assert "4CAR1 has no public genome" in run.result.reason


def test_every_set_a_host_resolves_to_is_declared_annotated() -> None:
    """No host resolves to a sequence-only set: each set is declared annotated with
    its released annotation, or derived (W303 and YPH499, since 2026-12-10).
    """
    sets = {h.assembly_set for h in gates.HOSTS if h.assembly_set is not None}
    assert (
        sets <= gates.ANNOTATED_ASSEMBLY_SETS | gates.DERIVED_ANNOTATION_ASSEMBLY_SETS
    )
    assert sets & gates.DERIVED_ANNOTATION_ASSEMBLY_SETS == {
        SCEREVISIAE_W303_ASM216351V1,
        SCEREVISIAE_YPH499_SCYPH499,
    }


ISOLATES = {"YJM975": "YBA", "YPS128": "AKN"}


def test_g2_stated_hosts_resolve_by_token_then_by_isolate_name(tier: Path) -> None:
    """A row that names no host takes the strains the paper states: a token match
    resolves as the token, an exact Peter 2018 isolate name resolves to that member.
    """
    row = yeast_row(why="a panel of isolates", seq_basis="reference-only")
    assert gates.hosts_named(row) == ()
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("BY4743 (S288C)", "YJM975", "YJM975"),
        isolates=ISOLATES,
    )
    assert (run.result.outcome, run.record.outcome) == ("pass", "resolvable_readable")
    assert [(h.name, h.assembly_set, h.member) for h in run.record.hosts] == [
        ("S288C", SGD_S288C_R64, None),
        ("YJM975", PETER2018_1011, "YBA"),
    ]
    assert run.result.reason.endswith(
        "YJM975 -> peter2018_1011_assemblies member YBA (matched by isolate name) "
        "resolves and reads"
    )


def test_g2_a_stated_background_matches_its_token_whatever_the_case(tier: Path) -> None:
    """Papers write S288c; the stated background still resolves to the S288C set,
    and stating it twice in two spellings names one host.
    """
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("S288c", "S288c leu2-1", "by4741"),
        isolates=ISOLATES,
    )
    assert (run.result.outcome, run.record.outcome) == ("pass", "resolvable_readable")
    assert [h.name for h in run.record.hosts] == ["S288C"]


def test_g2_a_stated_host_the_gate_cannot_place_blocks_and_is_named(tier: Path) -> None:
    """An unplaced strain is never skipped: one unknown isolate blocks the panel,
    and a near miss of an isolate name is not a match.
    """
    row = yeast_row(why="a panel of isolates", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("YPS128", "YJM975_1b", "DBY8725"),
        isolates=ISOLATES,
    )
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "provision")
    assert [(h.name, h.assembly_set) for h in run.record.hosts] == [
        ("YPS128", PETER2018_1011),
        ("YJM975_1b", None),
        ("DBY8725", None),
    ]
    assert "DBY8725 has no assembly set" in run.result.reason


LAB_ISOLATES = {
    **ISOLATES,
    "W303": "SACE_GAV",
    "SK1": "SACE_GAL",
    "UWOPS87-2421": "SACE_GAT",
    "YS2": "SACE_ZZZ",
}


def _w303_without_a_set() -> tuple[gates.HostToken, ...]:
    """The host table as it was before W303 resolved to its own derived set."""
    return tuple(
        t.model_copy(
            update={
                "assembly_set": None,
                "pattern": r"\bW303\b",
                "reference_spellings": None,
            }
        )
        if t.name == "W303"
        else t
        for t in gates.HOSTS
    )


def test_g2_an_isolate_name_wins_over_a_token_without_an_assembly_set(
    tier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A token with no set of its own whose name is an exact Peter 2018 isolate
    name (W303 before 2026-12-10, Causton 2001): the isolate's assembly is the
    material, in whatever case the name is stated. Sigma1278b is no isolate name
    and still blocks; YS2 has no public genome and still refuses, whatever the
    isolate table holds.
    """
    monkeypatch.setattr(gates, "HOSTS", _w303_without_a_set())
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("W303", "Sigma1278b"),
        isolates=LAB_ISOLATES,
    )
    assert [
        (h.name, h.assembly_set, h.member, h.isolate_name) for h in run.record.hosts
    ] == [("W303", PETER2018_1011, "SACE_GAV", None), ("Sigma1278b", None, None, None)]
    assert run.result.reason == (
        "assembly_set: W303 -> peter2018_1011_assemblies member SACE_GAV (matched by "
        "isolate name) resolves and reads; Sigma1278b has no assembly set "
        "(genomes-tier deposit PR first)"
    )
    lower = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("w303",),
        isolates=LAB_ISOLATES,
    )
    assert [(h.name, h.member, h.isolate_name) for h in lower.record.hosts] == [
        ("w303", "SACE_GAV", "W303")
    ]
    refused = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("YS2",),
        isolates=LAB_ISOLATES,
    )
    assert refused.record.outcome == "absent_no_public_genome"


@pytest.fixture
def tier_with_sk1(tier: Path) -> Path:
    """The tier after #1598's deposit: it also holds the Yue 2017 SK1 assembly."""
    write_assembly_set(tier, SCEREVISIAE_SK1_YUE2017)
    return tier


@pytest.mark.parametrize(
    ("stated", "written"),
    [
        # Warringer 2011 Table S1, Sardi 2018 S1 Table and Strope 2015 Table S19 all
        # write the bare name.
        ("SK1", "SK1"),
        ("sk1", "sk1"),
        # Strope 2015, si2.md:39: "SK1 (single spore clone: YJM1077)".
        ("YJM1077", "YJM1077"),
    ],
)
def test_g2_sk1_resolves_to_its_own_assembly_not_to_the_panel_member(
    tier_with_sk1: Path, stated: str, written: str
) -> None:
    """SK1 is one strain the tier holds twice: the name resolves to the strain's own
    Yue 2017 assembly whatever the isolate table holds, and the Peter 2018 member
    SACE_GAL is recorded as a second representation, never as the set resolved to.
    The set is annotated and its genome class reads it (#1600), so the row passes.
    """
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier_with_sk1),
        source_kind="primary",
        stated_hosts=(stated,),
        isolates=LAB_ISOLATES,
    )
    assert [
        (
            h.name,
            h.assembly_set,
            h.member,
            h.panel_member,
            h.written_as,
            h.edits_on_reference,
            h.annotated,
            h.readable,
        )
        for h in run.record.hosts
    ] == [
        ("SK1", "scerevisiae_SK1_yue2017", None, "SACE_GAL", written, False, True, True)
    ]
    assert (run.result.outcome, run.result.blocked_kind, run.record.outcome) == (
        "pass",
        None,
        "resolvable_readable",
    )
    assert run.result.reason == (
        "assembly_set: SK1 -> scerevisiae_SK1_yue2017 resolves and reads; the same "
        "strain is also Peter 2018 member SACE_GAL, a second representation and not a "
        "second host"
    )


def test_g2_sk1_in_a_rows_text_resolves_the_same_way_without_the_isolate_table(
    tier_with_sk1: Path,
) -> None:
    """Pan 2011, paper.md:254, writes "Strains are diploid derivatives of SK1": the
    row's own text resolves to the same set, with no isolate table loaded, so the
    answer does not depend on which path named the host.
    """
    row = yeast_row(
        why="Strains are diploid derivatives of SK1 (Table S4)",
        seq_basis="reference-only",
    )
    assert gates.hosts_named(row) == ("SK1",)
    run = gates.evaluate_g2(row, str(tier_with_sk1), source_kind="primary")
    assert [
        (h.assembly_set, h.panel_member, h.written_as) for h in run.record.hosts
    ] == [("scerevisiae_SK1_yue2017", "SACE_GAL", "SK1")]


def test_g2_sk1_blocks_for_provisioning_where_the_deposit_is_absent(tier: Path) -> None:
    """On a tier without #1598's deposit the name does not fall back to the panel
    member: the set is named and reported missing.
    """
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("SK1",),
        isolates=LAB_ISOLATES,
    )
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "provision")
    assert run.result.reason == (
        "assembly_set: SK1 -> scerevisiae_SK1_yue2017 is not in the tier"
    )
    assert [h.member for h in run.record.hosts] == [None]


@pytest.mark.parametrize(
    "text",
    [
        "SK10 and SK11 isolates",
        "the MSK1 kinase",
        "YJM10770",
        "YJM1078, a clinical isolate",
        "Rhodotorula mucilaginosa SK2 and SK3",
    ],
)
def test_sk1_look_alikes_name_no_host(text: str) -> None:
    assert gates.hosts_named(yeast_row(why=text, seq_basis="reference-only")) == ()


def test_g2_a_panel_isolate_named_with_a_suffix_is_not_the_deposited_strain(
    tier_with_sk1: Path,
) -> None:
    """Peter 2018 lists ``Y12_1b`` (ACK), a different derivative from the ``Y12``
    Yue 2017 assembled: the suffixed name stays its own panel member and never
    reaches a strain token, and no token invents a panel member for it.
    """
    row = yeast_row(why="a panel of isolates", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier_with_sk1),
        source_kind="primary",
        stated_hosts=("Y12_1b",),
        isolates={**LAB_ISOLATES, "Y12_1b": "ACK"},
    )
    assert [
        (h.name, h.assembly_set, h.member, h.panel_member) for h in run.record.hosts
    ] == [("Y12_1b", PETER2018_1011, "ACK", None)]


def test_only_sk1_declares_a_panel_member() -> None:
    """The second representation is a sourced, per-token statement, never derived
    from a name match: SK1 is the one token that declares it.
    """
    assert {h.name: h.panel_member for h in gates.HOSTS if h.panel_member} == {
        "SK1": "SACE_GAL"
    }


def test_g2_a_token_the_row_names_also_resolves_to_its_isolate(
    tier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row's own text names a set-less token that is an isolate name (W303
    before it had a set); with the isolate table loaded, it resolves.
    """
    monkeypatch.setattr(gates, "HOSTS", _w303_without_a_set())
    row = yeast_row(why="msn2 msn4 in W303", seq_basis="reference-only")
    assert gates.hosts_named(row) == ("W303",)
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("W303",),
        isolates=LAB_ISOLATES,
    )
    assert (run.result.outcome, [h.member for h in run.record.hosts]) == (
        "pass",
        ["SACE_GAV"],
    )


@pytest.mark.parametrize(
    ("stated", "edits"),
    [("W303", False), ("w303", False), ("W303a", True), ("W303-1A", True)],
)
def test_g2_w303_resolves_to_its_own_set_whatever_the_isolate_table_holds(
    tier: Path, stated: str, edits: bool
) -> None:
    """W303 resolves to its own assembly, GCA_002163515.1, and never to the Peter
    2018 isolate of that name; a W303-prefixed name is W303 plus edits. This tier
    does not hold the set, so G2 blocks on provisioning; the derived set's admission
    is tested where it is deposited (test_provision_yeast_derived_annotation.py).
    """
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=(stated,),
        isolates=LAB_ISOLATES,
    )
    assert [
        (h.name, h.assembly_set, h.member, h.resolvable) for h in run.record.hosts
    ] == [("W303", SCEREVISIAE_W303_ASM216351V1, None, False)]
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "provision")
    host = gates.probe_named(stated, "S. cerevisiae", str(tier), LAB_ISOLATES)
    assert (host.written_as, host.edits_on_reference) == (stated, edits)


def test_isolate_names_match_ignoring_case_and_punctuation_but_never_a_suffix() -> None:
    """Three Sardi 2018 and Warringer 2011 spellings differ from Peter 2018 only in
    punctuation; a suffix is a different name, and two isolates that compare equal
    once normalized match neither.
    """
    assert gates.match_isolate("UWOPS87_2421", LAB_ISOLATES) == "UWOPS87-2421"
    assert gates.match_isolate("uwops87 2421", LAB_ISOLATES) == "UWOPS87-2421"
    assert gates.match_isolate("YJM975", LAB_ISOLATES) == "YJM975"
    assert gates.match_isolate("YJM975_1b", LAB_ISOLATES) is None
    assert gates.match_isolate("W303a", LAB_ISOLATES) is None
    twins = {"AB-1": "X", "AB_1": "Y"}
    assert gates.match_isolate("ab1", twins) is None
    assert gates.match_isolate("AB-1", twins) == "AB-1"


def test_g2_a_mosaic_with_more_than_two_stated_parents_is_refused(tier: Path) -> None:
    row = yeast_row(why="four-founder cross", genotypes="g")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("YPS128", "YJM975", "RM11-1a"),
        isolates=ISOLATES,
    )
    assert (run.result.outcome, run.record.outcome) == ("fail", "absent_unnamed")
    assert run.result.reason == (
        "haplotype_mosaic: 3 parent(s) named (YPS128, YJM975, RM11-1a); "
        "a mosaic needs exactly two"
    )


def test_g2_a_stated_host_without_a_public_genome_refuses_the_row(tier: Path) -> None:
    row = yeast_row(why="a cross", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("YPS128", "4CAR1"),
        isolates=ISOLATES,
    )
    assert (run.result.outcome, run.record.outcome) == (
        "fail",
        "absent_no_public_genome",
    )


def test_g2_unnamed_aggregation_is_unmeasured(tier: Path) -> None:
    """An aggregation with no host is resolved per source study, not refused."""
    row = bacteria_row(why="many studies", seq_basis="reference-only", citation="c")
    run = gates.evaluate_g2(row, str(tier), source_kind="aggregation")
    assert (run.result.outcome, run.record) == ("unmeasured", None)


def test_g2_bloom_mosaic(tier: Path) -> None:
    """Both parents resolve and read -> pass; one named parent -> absent_unnamed."""
    both = yeast_row(why="BY4716 x the 1,011 panel", genotypes="g")
    run = gates.evaluate_g2(both, str(tier), source_kind="primary", verify=True)
    assert (run.result.outcome, run.record.branch, run.record.outcome) == (
        "pass",
        "haplotype_mosaic",
        "resolvable_readable",
    )
    assert [h.assembly_set for h in run.record.hosts] == [SGD_S288C_R64, PETER2018_1011]
    one = yeast_row(why="BY4741 only", genotypes="g")
    run = gates.evaluate_g2(one, str(tier), source_kind="primary")
    assert (run.result.outcome, run.record.outcome) == ("fail", "absent_unnamed")


def test_g2_by_x_rm11_mosaic_resolves_rm_to_the_peter_panel(tier: Path) -> None:
    """RM11-1a is the 1011 assemblies' member AAA (Peter 2018 Table S1), so a BY x RM
    row names two parents that both resolve and read.
    """
    row = yeast_row(why="BY (S288C) x RM11-1a segregants", genotypes="g")
    run = gates.evaluate_g2(row, str(tier), source_kind="primary", verify=True)
    assert (run.result.outcome, run.record.outcome) == ("pass", "resolvable_readable")
    assert [(h.name, h.assembly_set) for h in run.record.hosts] == [
        ("S288C", SGD_S288C_R64),
        ("RM11-1a", PETER2018_1011),
    ]


def test_g2_hale_mosaic_pins_3s_to_its_variant_table(tier: Path) -> None:
    """322134S names the 3S variant set: absent from the tier it is provisionable, and
    once deposited it resolves and reads, so the BYx3S mosaic passes.
    """
    row = yeast_row(genotypes="169 BY4716 x 322134S segregants x 1,721 genes")
    assert gates.hosts_named(row) == ("S288C", "322134S")
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "provision")
    assert run.result.reason == (
        "haplotype_mosaic: S288C -> sgd_S288C_R64-4-1_20230830 resolves and reads; "
        "322134S -> hale2024_322134S_variants is not in the tier"
    )
    write_assembly_set(tier, HALE2024_3S_VARIANTS)
    run = gates.evaluate_g2(row, str(tier), source_kind="primary")
    assert (run.result.outcome, run.record.outcome) == ("pass", "resolvable_readable")
    assert [h.assembly_set for h in run.record.hosts] == [
        SGD_S288C_R64,
        HALE2024_3S_VARIANTS,
    ]


def test_probe_host_detects_tampered_bytes(tier: Path) -> None:
    """resolve() re-hashes the tier, so altered bytes raise."""
    (tier / "torchcell-genomes" / ECOLI_K12_MG1655 / "genome.fna").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="sha256"):
        gates.probe_host("MG1655", str(tier))
    assert gates.probe_host("MG1655", str(tier), verify=False).readable is True


# --------------------------------------------------------------------------- #
# G3
# --------------------------------------------------------------------------- #
def test_leading_archive_of_a_concatenated_file() -> None:
    """The leading archive is the first zip; a file with no EOCD raises."""
    first = xlsx_bytes({"S1": [["a"], [1]]})
    assert gates.leading_archive(first + first) == first
    with pytest.raises(ValueError, match="no zip end-of-central-directory"):
        gates.leading_archive(b"plain text")


def test_leading_archive_skips_a_signature_inside_member_data() -> None:
    """A stored member carrying the EOCD signature does not truncate the archive.

    The Hackett 2020 IDEA zip holds the four signature bytes inside its deflate stream
    ahead of its real record; a stored member reproduces that deterministically.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("member.bin", b"head" + gates._EOCD_SIGNATURE + b"\x00" * 40)
    data = buffer.getvalue()
    assert data.find(gates._EOCD_SIGNATURE) < data.rfind(gates._EOCD_SIGNATURE)
    assert gates.leading_archive(data) == data
    assert gates.leading_archive(data + data) == data
    with pytest.raises(ValueError, match="no consistent zip end-of-central-directory"):
        gates.leading_archive(b"x" + gates._EOCD_SIGNATURE + b"\x00" * 30)


def test_inventory_of_a_concatenated_archive(tmp_path: Path) -> None:
    """Full-bytes sha, leading-archive sha, testzip and openpyxl row counts."""
    book = xlsx_bytes(
        {"S1A": [["gene", "fit"], ["b0001", 0.1], ["b0002", 0.2]], "S1B": [["x"]]}
    )
    concatenated = book + book
    write_mirror(
        tmp_path,
        "torchcell-raw",
        "tongKey2020",
        {"data/t.xlsx": concatenated, "paper/p.txt": b"text"},
    )
    record = gates.inventory("tongKey2020", str(tmp_path))
    assert record is not None
    assert record.trees_read == ("raw",)
    (only,) = record.files
    assert (only.path, only.sha256_disk, only.leading_archive_sha256) == (
        "data/t.xlsx",
        sha(concatenated),
        sha(book),
    )
    assert (only.is_zip, only.zip_ok, only.intact) == (True, True, True)
    assert [(s.sheet, s.rows) for s in only.sheets] == [("S1A", 3), ("S1B", 1)]
    run = gates.evaluate_g3(record)
    assert (run.result.outcome, run.result.reason) == (
        "pass",
        "1 file(s) in raw, 4 worksheet row(s) counted; all intact",
    )


def test_inventory_plain_file_has_no_zip_fields(tmp_path: Path) -> None:
    """A CSV is hashed and nothing else."""
    write_mirror(tmp_path, "torchcell-library", "k", {"si/a.csv": b"a,b\n"})
    record = gates.inventory("k", str(tmp_path))
    assert record is not None
    (only,) = record.files
    assert (
        only.tree,
        only.is_zip,
        only.zip_ok,
        only.leading_archive_sha256,
        only.sheets,
    ) == ("library", False, None, None, ())


def test_g3_outcomes(tmp_path: Path) -> None:
    """None -> unmeasured; drift -> fail; a wall -> blocked; missing script -> deposit."""
    assert gates.evaluate_g3(None).result.outcome == "unmeasured"
    write_mirror(
        tmp_path,
        "torchcell-raw",
        "drift",
        {"data/a.csv": b"x"},
        pinned={"data/a.csv": "0" * 64},
    )
    drift = gates.evaluate_g3(gates.inventory("drift", str(tmp_path)))
    assert (drift.result.outcome, drift.result.reason) == (
        "fail",
        "1 file(s) in raw, 0 worksheet row(s) counted; sha256 drift or a bad zip "
        "member: raw:data/a.csv",
    )
    write_mirror(
        tmp_path, "torchcell-raw", "wall", {"si/s1.xlsx": None}, manual=("si/s1.xlsx",)
    )
    wall = gates.evaluate_g3(gates.inventory("wall", str(tmp_path)))
    assert (wall.result.outcome, wall.result.blocked_kind) == ("blocked", "wall")
    assert wall.record.walls == ("raw:si/s1.xlsx: {'recipe': 'fetch si/s1.xlsx'}",)
    write_mirror(tmp_path, "torchcell-raw", "gone", {"data/a.csv": None})
    gone = gates.evaluate_g3(gates.inventory("gone", str(tmp_path)))
    assert (gone.result.outcome, gone.result.blocked_kind) == ("blocked", "deposit")
    write_mirror(tmp_path, "torchcell-library", "paperonly", {"paper.md": b"x"})
    empty = gates.evaluate_g3(gates.inventory("paperonly", str(tmp_path)))
    assert (empty.result.outcome, empty.record) == ("unmeasured", None)


def test_g3_bad_zip_fails(tmp_path: Path) -> None:
    """A zip whose member CRC is wrong reads as zip_ok False."""
    book = bytearray(xlsx_bytes({"S": [["a"]]}))
    # Flip a byte inside the first member's compressed data (after its 30-byte header
    # and file name), leaving the central directory intact.
    name_length = int.from_bytes(book[26:28], "little")
    book[30 + name_length + 2] ^= 0xFF
    write_mirror(tmp_path, "torchcell-raw", "bad", {"data/b.xlsx": bytes(book)})
    record = gates.inventory("bad", str(tmp_path))
    assert record is not None
    assert (record.files[0].zip_ok, record.files[0].sheets) == (False, ())
    assert gates.evaluate_g3(record).result.outcome == "fail"


def test_truncated_and_unreadable_archives(tmp_path: Path) -> None:
    """A zip header with no EOCD, and an EOCD pointing at no directory, are both bad."""
    book = xlsx_bytes({"S": [["a"]]})
    write_mirror(tmp_path, "torchcell-raw", "cut", {"data/c.xlsx": book[:100]})
    record = gates.inventory("cut", str(tmp_path))
    assert record is not None
    assert (record.files[0].is_zip, record.files[0].zip_ok) == (True, False)
    eocd = (
        b"PK\x05\x06"
        + (0).to_bytes(4, "little")
        + (1).to_bytes(2, "little") * 2
        + (46).to_bytes(4, "little")
        + (0).to_bytes(4, "little")
        + b"\x00\x00"
    )
    assert gates._zip_ok(b"junk" + eocd) is False


# --------------------------------------------------------------------------- #
# G4-key
# --------------------------------------------------------------------------- #
@pytest.fixture
def index(tmp_path: Path) -> tuple[gates.ModuleKeys, ...]:
    """Two dataset modules: the candidate's own, and a compendium that mentions it."""
    datasets = tmp_path / "torchcell" / "datasets" / "ecoli"
    datasets.mkdir(parents=True)
    (datasets / "own.py").write_text(
        'CITATION_KEY = "fixtureKey2020"\nDOI: str = "10.1000/fixture"\n'
    )
    (datasets / "compendium.py").write_text(
        'CITATION_KEY = "compendiumKey2024"\nPAPER_DOI = "10.1000/compendium"\n'
        '"""Samples of 10.1000/fixture are in here, and GSE999."""\n'
    )
    return gates.module_index(tmp_path / "torchcell" / "datasets")


def test_module_index_reads_constants_without_importing(
    index: tuple[gates.ModuleKeys, ...],
) -> None:
    """Paths, keys and own DOIs, sorted by path."""
    assert [(m.path, m.citation_key, m.own_dois) for m in index] == [
        (
            "torchcell/datasets/ecoli/compendium.py",
            "compendiumKey2024",
            ("10.1000/compendium",),
        ),
        ("torchcell/datasets/ecoli/own.py", "fixtureKey2020", ("10.1000/fixture",)),
    ]


def test_citation_key_for_doi(
    index: tuple[gates.ModuleKeys, ...], tmp_path: Path
) -> None:
    """A module's own DOI first, then a mirror manifest, else None."""
    assert (
        gates.citation_key_for_doi("10.1000/fixture", index, None) == "fixtureKey2020"
    )
    root = tmp_path / "root"
    write_mirror(
        root, "torchcell-raw", "rawKey2019", {"data/a.csv": b"x"}, doi="10.1000/RAW"
    )
    assert gates.citation_key_for_doi("10.1000/raw", index, str(root)) == "rawKey2019"
    bib_store = root / "torchcell-library" / "_bib"
    bib_store.mkdir(parents=True)
    (bib_store / "manifest.json").write_text('{"version": 1, "bibs": []}')
    assert gates.citation_key_for_doi("10.1000/none", index, str(root)) is None
    assert gates.citation_key_for_doi("10.1000/none", index, None) is None


def test_citation_key_for_doi_skips_a_failing_manifest_and_names_it(
    index: tuple[gates.ModuleKeys, ...],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#923: a manifest that fails validation is skipped with a warning, not raised."""
    root = tmp_path / "root"
    bad = root / "torchcell-library" / "aaaBroken2020"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text(
        '{"citation_key": "aaaBroken2020", "doi": "10.1000/raw", "files": '
        '[{"path": "a", "role": "raw_data", "bytes": 1, "sha256": "x", '
        '"retrieval": {"method": "direct_url", "retrieved_at": "2026-09-14", '
        '"pinned_commit": "f95f"}}]}'
    )
    write_mirror(
        root, "torchcell-raw", "rawKey2019", {"data/a.csv": b"x"}, doi="10.1000/raw"
    )
    with caplog.at_level("WARNING", logger="torchcell.candidates.gates"):
        found = gates.citation_key_for_doi("10.1000/raw", index, str(root))
    assert found == "rawKey2019"
    assert [r.getMessage() for r in caplog.records] == [
        "torchcell-library/aaaBroken2020: manifest fails validation (3 errors), not "
        "searched for 10.1000/raw; run `python -m torchcell.literature.manifest "
        "validate`"
    ]
    twice = (
        *index,
        index[1].model_copy(update={"path": "x.py", "citation_key": "otherKey"}),
    )
    with pytest.raises(LookupError, match="modules disagree"):
        gates.citation_key_for_doi("10.1000/fixture", twice, None)


def test_g4_key_own_module_and_mention_pass(
    index: tuple[gates.ModuleKeys, ...],
) -> None:
    """The candidate's own module is not an overlap; a mention is recorded, not failed."""
    run = gates.evaluate_g4_key(
        bacteria_row(accession="none"),
        "fixtureKey2020",
        index,
        doi_to_pmid=None,
        aggregator_pmids=None,
    )
    assert [(h.where.split("/")[-1], h.relation) for h in run.record.hits] == [
        ("compendium.py", "mentioned"),
        ("own.py", "own"),
    ]
    assert (run.result.outcome, run.result.reason) == (
        "pass",
        "no key held by another module (1 mention(s)); no PMID check; values not "
        "compared (no dev store named)",
    )


def test_g4_key_shared_doi_or_accession_needs_a_content_comparison(
    index: tuple[gates.ModuleKeys, ...],
) -> None:
    """#913, owner 2026-10-12: a key another module holds is a citation, not a duplicate.

    It leaves G4 unmeasured (the content must be compared) instead of refusing the row.
    """
    by_doi = gates.evaluate_g4_key(
        bacteria_row(url="https://doi.org/10.1000/compendium", accession="none"),
        "fixtureKey2020",
        index,
        doi_to_pmid=None,
        aggregator_pmids=None,
    )
    assert (by_doi.result.outcome, by_doi.result.reason) == (
        "unmeasured",
        "key shared with doi 10.1000/compendium in "
        "torchcell/datasets/ecoli/compendium.py: a citation is not a duplicate; "
        "compare the released values against that store (candidate-gate overlap) "
        "before admitting",
    )
    by_accession = gates.evaluate_g4_key(
        bacteria_row(accession="GEO GSE999"),
        "fixtureKey2020",
        index,
        doi_to_pmid=None,
        aggregator_pmids=None,
    )
    assert by_accession.record.accessions == ("GSE999",)
    assert by_accession.result.outcome == "unmeasured"


def test_g4_key_pmid_against_aggregators(index: tuple[gates.ModuleKeys, ...]) -> None:
    """A PMID an aggregator re-serves needs the comparison; no aggregator data passes."""
    row = bacteria_row(accession="none")
    hit = gates.evaluate_g4_key(
        row,
        "fixtureKey2020",
        index,
        doi_to_pmid={"10.1000/fixture": "123"},
        aggregator_pmids={"SynLethDB SL": frozenset({"123"})},
    )
    assert (hit.record.pmid, hit.record.pmid_checked, hit.result.outcome) == (
        "123",
        True,
        "unmeasured",
    )
    unchecked = gates.evaluate_g4_key(
        row,
        "fixtureKey2020",
        index,
        doi_to_pmid={"10.1000/fixture": "123"},
        aggregator_pmids=None,
    )
    assert (unchecked.record.pmid_checked, unchecked.result.outcome) == (False, "pass")


def test_g4_shared_key_passes_when_content_is_not_held_and_fails_when_it_is() -> None:
    """Both directions of the content rule: same released values under another key
    fail; a shared accession whose values no store holds passes.
    """
    from torchcell.candidates.verdict import G4KeyHit

    key = G4KeyRecord(
        doi=None,
        pmid=None,
        accessions=("PRJNA1",),
        hits=(
            G4KeyHit(
                key_kind="accession",
                key="PRJNA1",
                where="torchcell/datasets/x/compendium.py",
                relation="primary_of_other",
            ),
        ),
        pmid_checked=False,
    )
    held = G4ValueRecord(
        store="compendium_store",
        store_commit=None,
        records_read=4,
        tolerance=0.01,
        matches=gates.match_by_value(
            {"arm": {"g1": 1.0, "g2": 2.0}}, {"s1": {"g1": 1.0, "g2": 2.0}}
        ),
    )
    duplicate = gates.g4_result(key, held)
    assert duplicate.outcome == "fail"
    assert duplicate.reason.startswith("subsumed: every released column matches")
    not_held = G4ValueRecord(
        store="compendium_store",
        store_commit=None,
        records_read=4,
        tolerance=0.01,
        matches=gates.match_by_value(
            {"arm": {"g1": 30.0, "g2": -5.0}}, {"s1": {"g1": 1.0, "g2": 2.0}}
        ),
    )
    assert (
        gates.g4_result(key, not_held).outcome,
        gates.g4_result(key, not_held).reason,
    ) == (
        "pass",
        "key shared with accession PRJNA1 in torchcell/datasets/x/compendium.py, "
        "content not held: released values checked on 1 column(s) against "
        "compendium_store, not subsumed (the compendium is the derived copy; the "
        "primary release is collected from source)",
    )
    assert gates.g4_result(key, None).outcome == "unmeasured"


def test_g4_result_with_values() -> None:
    """A subsumed value record fails G4 with the margin; a clean one passes."""
    key = G4KeyRecord(doi=None, pmid=None, accessions=(), hits=(), pmid_checked=False)
    matches = gates.match_by_value(
        {"lysine": {"g1": 1.0, "g2": 2.0}},
        {"s1": {"g1": 1.01, "g2": 2.0}, "s2": {"g1": 0.0, "g2": 2.0}},
    )
    value = G4ValueRecord(
        store="st", store_commit=None, records_read=4, tolerance=0.05, matches=matches
    )
    assert gates.g4_result(key, value).reason == (
        "subsumed: every released column matches a sample of st within 0.05 (max abs "
        "diff 0.01, nearest-wrong margin >= 0.99)"
    )
    clean = value.model_copy(update={"tolerance": 0.001})
    assert gates.g4_result(key, clean).reason == (
        "no key held by another module (0 mention(s)); no PMID check; values checked "
        "on 1 column(s), not subsumed"
    )


# --------------------------------------------------------------------------- #
# G4-value
# --------------------------------------------------------------------------- #
def test_match_by_value_thompson_shape() -> None:
    """Best and runner-up by max abs difference over shared keys; no shared key raises."""
    released = {"glucose": {"PP_1": 0.10, "PP_2": -1.20, "PP_3": 0.40}}
    served = {
        "set5IT001": {"PP_1": 0.12, "PP_2": -1.20, "PP_3": 0.40, "PP_9": 3.0},
        "set5IT002": {"PP_1": 0.70, "PP_2": -0.50, "PP_3": 0.40},
        "other": {"PP_8": 1.0},
    }
    (match,) = gates.match_by_value(released, served)
    assert (match.best_sample, match.runner_up_sample, match.keys_compared) == (
        "set5IT001",
        "set5IT002",
        3,
    )
    assert match.best_max_abs_diff == pytest.approx(0.02)
    assert match.runner_up_max_abs_diff == pytest.approx(0.70)
    (single,) = gates.match_by_value(released, {"only": served["set5IT001"]})
    assert (single.runner_up_sample, single.margin) == (None, None)
    with pytest.raises(LookupError, match="shares no key"):
        gates.match_by_value(released, {"other": served["other"]})


def test_read_store_values(tmp_path: Path) -> None:
    """Records by dotted path, interned refs resolved, sample filter applied."""
    store = tmp_path / "store"
    records = [
        fitness_record("s1", "PP_1", 0.5),
        fitness_record("s1", "PP_2", -0.25),
        fitness_record("s2", "PP_1", 1.5),
        {"experiment": {"$ref": "exp:0"}},
    ]
    write_store(
        store,
        records,
        interned={"exp:0": fitness_record("s3", "PP_3", 9.0)["experiment"]},
    )
    n, commit, values = gates.read_store_values(
        str(store),
        sample_path="experiment.phenotype.screen_id",
        key_path="experiment.genotype.perturbations.0.systematic_gene_name",
        value_path="experiment.phenotype.environment_response",
    )
    assert (n, commit) == (4, COMMIT)
    assert values == {
        "s1": {"PP_1": 0.5, "PP_2": -0.25},
        "s2": {"PP_1": 1.5},
        "s3": {"PP_3": 9.0},
    }
    _, _, only = gates.read_store_values(
        str(store),
        sample_path="experiment.phenotype.screen_id",
        key_path="experiment.genotype.perturbations.0.systematic_gene_name",
        value_path="experiment.phenotype.environment_response",
        samples=frozenset({"s2"}),
    )
    assert only == {"s2": {"PP_1": 1.5}}


def test_read_store_values_refuses(tmp_path: Path) -> None:
    """A dirty build, no build manifest, and no LMDB are refused."""
    dirty = tmp_path / "dirty"
    write_store(dirty, [], dirty=True)
    with pytest.raises(gates.DirtyStoreError, match="built from a dirty tree"):
        gates.read_store_values(
            str(dirty), sample_path="a", key_path="b", value_path="c"
        )
    with pytest.raises(FileNotFoundError, match="no build manifest"):
        gates.read_store_values(
            str(tmp_path / "missing"), sample_path="a", key_path="b", value_path="c"
        )
    nolmdb = tmp_path / "nolmdb"
    write_store(nolmdb, [])
    (nolmdb / "processed" / "lmdb" / "data.mdb").unlink()
    (nolmdb / "processed" / "lmdb" / "lock.mdb").unlink()
    (nolmdb / "processed" / "lmdb").rmdir()
    with pytest.raises(FileNotFoundError, match="has no records LMDB"):
        gates.read_store_values(
            str(nolmdb), sample_path="a", key_path="b", value_path="c"
        )


# --------------------------------------------------------------------------- #
# G5
# --------------------------------------------------------------------------- #
def test_phenotype_class_exists() -> None:
    """A Phenotype subclass of schema.py; a non-phenotype or absent name is not."""
    assert gates.phenotype_class_exists("FitnessPhenotype") is True
    assert gates.phenotype_class_exists("Genotype") is False
    assert gates.phenotype_class_exists("NoSuchPhenotype") is False


def test_g5_outcomes() -> None:
    """Pass; a filed gap; an unfiled gap blocks; unresolved compounds are named."""
    ok = gates.evaluate_g5("FitnessPhenotype", ["glucose"], issue=None)
    assert (ok.result.outcome, ok.record.unresolved_compounds) == ("pass", ())
    gap = gates.evaluate_g5(
        "ProteinDegradationPhenotype",
        [],
        issue=857,
        proposed_class="ProteinDegradationPhenotype",
    )
    assert (gap.result.outcome, gap.result.issue, gap.result.reason) == (
        "gap",
        857,
        "no Phenotype subclass 'ProteinDegradationPhenotype' in schema.py",
    )
    unfiled = gates.evaluate_g5(
        "FitnessPhenotype", ["notacompoundxyz", "glucose"], issue=None
    )
    assert (unfiled.result.outcome, unfiled.result.blocked_kind) == (
        "blocked",
        "unfiled_gap",
    )
    assert unfiled.result.reason == (
        "1 compound(s) unresolved: notacompoundxyz; file the issue and re-run with its number"
    )


# --------------------------------------------------------------------------- #
# Zotero, aggregators, composition
# --------------------------------------------------------------------------- #
def test_zotero_item(tmp_path: Path) -> None:
    """Present only when the literature manifest names a Zotero item."""
    write_mirror(
        tmp_path, "torchcell-library", "z", {"si/a.csv": b"x"}, zotero_item_key="ABCD"
    )
    write_mirror(tmp_path, "torchcell-library", "n", {"si/a.csv": b"x"})
    assert [gates.zotero_item(k, str(tmp_path)) for k in ("z", "n", "missing")] == [
        "present",
        "absent",
        "absent",
    ]


def test_aggregator_pmid_sets(tmp_path: Path) -> None:
    """Column 5 digits per aggregator; one aggregator missing -> None."""
    for name, rel in (
        ("SL", "data/torchcell/syn_leth_db_yeast/raw/Yeast_SL.csv"),
        ("SR", "data/torchcell/syn_rescue_db_yeast/raw/Yeast_SR.csv"),
    ):
        path = tmp_path / rel
        assert gates.aggregator_pmid_sets(str(tmp_path)) is None
        path.parent.mkdir(parents=True)
        path.write_text(
            f"h0,h1,h2,h3,h4,h5\na,b,c,d,e,1{name == 'SR'}\na,b,c,d,e,42\na,b\n"
        )
    assert gates.aggregator_pmid_sets(str(tmp_path)) == {
        "SynLethDB SL": frozenset({"42"}),
        "SynLethDB SR": frozenset({"42"}),
    }


def test_compose_verdict_keeps_every_gate_after_a_failure() -> None:
    """A gate evaluated after G2 fails keeps its result and record; G2 decides."""
    row = bacteria_row()
    g1 = G1Run(
        result=gates.evaluate_g1(row, None).result,
        source_kind="primary",
        aggregation=None,
    )
    g2 = GateRun(
        result=GateResult(gate="G2", outcome="fail", reason="unnamed"),
        record=G2Record(branch="assembly_set", outcome="absent_unnamed", hosts=()),
    )
    g3 = gates.evaluate_g3(None)
    g5 = gates.evaluate_g5("FitnessPhenotype", (), issue=None)
    verdict = gates.compose_verdict(
        row=row,
        citation_key="fixtureKey2020",
        g1=g1,
        runs={"G2": g2, "G3": g3, "G5": g5},
        zotero="absent",
        decided_at="2026-10-10",
        torchcell_commit="0" * 40,
    )
    assert [(g.outcome, g.reason) for g in verdict.gates[1:]] == [
        ("fail", "unnamed"),
        ("unmeasured", "no manifest in the literature or the raw mirror"),
        ("unmeasured", "not evaluated: G2 stopped the run"),
        ("pass", "FitnessPhenotype exists; compounds resolve"),
    ]
    assert (verdict.outcome, verdict.g3, verdict.g5) == ("refused", None, g5.record)


def test_compose_verdict_marks_skipped_gates() -> None:
    """A gate missing from runs is unmeasured 'not evaluated on this call'."""
    row = bacteria_row()
    verdict = gates.compose_verdict(
        row=row,
        citation_key="fixtureKey2020",
        g1=gates.evaluate_g1(row, None),
        runs={},
        zotero="present",
        decided_at="2026-10-10",
        torchcell_commit="0" * 40,
    )
    assert [g.reason for g in verdict.gates[1:]] == ["not evaluated on this call"] * 4
    assert verdict.outcome == "pending"


# --------------------------------------------------------------------------- #
# G1 decomposition (plan decision 16)
# --------------------------------------------------------------------------- #
def _decomposition_file(tmp_path: Path, *records: gates.DecompositionRecord) -> Path:
    path = tmp_path / "audit.json"
    path.write_text(
        '{"script": "s", "audit": [], "decompositions": ['
        + ", ".join(r.model_dump_json() for r in records)
        + "]}"
    )
    return path


def test_read_decompositions_keys_by_citation_key_and_refuses_repeats(
    tmp_path: Path,
) -> None:
    """Only the ``decompositions`` key is read; a key decomposed twice is refused."""
    record = gates.DecompositionRecord(
        citation_key="compendiumKey2024", sources=(source(),)
    )
    path = _decomposition_file(tmp_path, record)
    assert gates.read_decompositions(path) == {"compendiumKey2024": record}
    twice = _decomposition_file(tmp_path, record, record)
    with pytest.raises(ValueError, match="compendiumKey2024 is decomposed twice"):
        gates.read_decompositions(twice)


def test_decompose_recounts_from_the_sources(
    index: tuple[gates.ModuleKeys, ...],
) -> None:
    """Studies, mirrored and net-new come from the decomposition; the rest is kept."""
    own = source("doi:10.1000/fixture", doi="10.1000/fixture")
    new = source("doi:10.1/new", doi="10.1/NEW", citation_key=None, mirrored=False)
    bare = source("bioproject:PRJNA1", role="unattributed_release", doi=None)
    paper = compendium_paper("doi:10.1000/compendium", doi="10.1000/compendium")
    record = gates.decompose(aggregation(4), (own, new, bare, paper), index)
    assert (
        record.n_source_studies,
        record.n_sources_mirrored,
        record.net_new_vs_served,
        record.attribution_field,
        record.sources,
    ) == (4, 3, 2, "Publication", (own, new, bare, paper))


def test_with_decomposition_only_for_an_aggregation(
    index: tuple[gates.ModuleKeys, ...],
) -> None:
    """An aggregation's G1 takes the decomposed record; a primary G1 is refused."""
    decomposition = gates.DecompositionRecord(citation_key="k", sources=(source(),))
    g1 = gates.evaluate_g1(bacteria_row(status="aggregation"), finding("aggregation"))
    folded = gates.with_decomposition(g1, decomposition, index)
    assert folded.result == g1.result
    assert folded.aggregation is not None and folded.aggregation.sources == (source(),)
    primary = gates.evaluate_g1(bacteria_row(), finding("primary"))
    with pytest.raises(ValueError, match="k: G1 settled on 'primary'"):
        gates.with_decomposition(primary, decomposition, index)


# --------------------------------------------------------------------------- #
# 2026.12.08: yeast hosts with a deposited, annotated assembly set
# --------------------------------------------------------------------------- #
YEAST_HOST_TOKENS = [
    ("DBVPG6765", SCEREVISIAE_DBVPG6765_YUE2017, "scerevisiae_DBVPG6765_yue2017"),
    ("Y12", SCEREVISIAE_Y12_YUE2017, "scerevisiae_Y12_yue2017"),
    ("YJM789", SCEREVISIAE_YJM789, "scerevisiae_YJM789_ASM18143v1"),
    ("YJM320", SCEREVISIAE_YJM320, "scerevisiae_YJM320_Sc_YJM320_v1"),
    ("YJM326", SCEREVISIAE_YJM326, "scerevisiae_YJM326_Sc_YJM326_v1"),
    ("YJM428", SCEREVISIAE_YJM428, "scerevisiae_YJM428_Sc_YJM428_v1"),
    ("YJM470", SCEREVISIAE_YJM470, "scerevisiae_YJM470_Sc_YJM470_v1"),
    ("YJM981", SCEREVISIAE_YJM981, "scerevisiae_YJM981_Sc_YJM981_v1"),
    ("YJM1133", SCEREVISIAE_YJM1133, "scerevisiae_YJM1133_Sc_YJM1133_v1"),
    ("Y55", SCEREVISIAE_Y55, "scerevisiae_Y55_Y55_Assembly_v2"),
]


@pytest.mark.parametrize(("name", "assembly_set", "literal"), YEAST_HOST_TOKENS)
def test_g2_a_yeast_host_with_a_deposited_annotated_set_resolves_and_reads(
    tier: Path, name: str, assembly_set: str, literal: str
) -> None:
    """Each strain's token is pinned to its own set, which is annotated and read.

    Before the 2026-12-08 deposits a stated ``YJM320`` had no assembly set and the row
    was ``blocked:provision`` ("genomes-tier deposit PR first"); with the set in the
    tier and no genome class it was ``blocked:ingest``. The genome classes of
    ``scerevisiae/ncbi.py`` and ``scerevisiae/gff3_fasta.py`` make it readable.
    """
    assert assembly_set == literal
    token = next(h for h in gates.HOSTS if h.name == name)
    assert (token.organism, token.assembly_set) == ("S. cerevisiae", literal)
    assert literal in gates.ANNOTATED_ASSEMBLY_SETS
    assert literal in gates.READABLE_ASSEMBLY_SETS
    write_assembly_set(tier, assembly_set)
    row = yeast_row(why="a panel of isolates", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row, str(tier), source_kind="primary", stated_hosts=(name,), isolates=ISOLATES
    )
    assert (run.result.outcome, run.result.blocked_kind) == ("pass", None)
    assert run.record.outcome == "resolvable_readable"
    assert [
        (h.name, h.assembly_set, h.resolvable, h.annotated, h.readable, h.member)
        for h in run.record.hosts
    ] == [(name, literal, True, True, True, None)]
    assert run.result.reason == f"assembly_set: {name} -> {literal} resolves and reads"


def test_every_readable_set_has_a_genome_class_or_a_named_reader() -> None:
    """A set is readable because something reads it: each 2026-12-08 set maps to the
    genome class (or classes) bound to it, and the SK1 token resolves to the SK1 set.
    """
    from torchcell.sequence.genome.ecoli.bl21de3 import EcoliBBL21DE3Genome
    from torchcell.sequence.genome.scerevisiae.gff3_fasta import GFF3_FASTA_GENOMES
    from torchcell.sequence.genome.scerevisiae.ncbi import NCBI_YEAST_GENOMES

    readers: dict[str, tuple[type[Any], ...]] = {
        **{k: (v,) for k, v in NCBI_YEAST_GENOMES.items()},
        **GFF3_FASTA_GENOMES,
        ECOLI_B_BL21_DE3: (EcoliBBL21DE3Genome,),
    }
    deposited = {literal for _, _, literal in YEAST_HOST_TOKENS} | {
        SCEREVISIAE_SK1_YUE2017,
        ECOLI_B_BL21_DE3,
    }
    assert deposited <= set(readers)
    assert deposited <= gates.READABLE_ASSEMBLY_SETS
    assert deposited <= gates.ANNOTATED_ASSEMBLY_SETS
    for assembly_set in deposited:
        assert all(cls.ASSEMBLY_SET == assembly_set for cls in readers[assembly_set])
    assert [
        h.name for h in gates.HOSTS if h.assembly_set == SCEREVISIAE_SK1_YUE2017
    ] == ["SK1"]


def test_every_derived_set_is_readable_by_its_bound_class_and_still_derived() -> None:
    """Since 2026-12-11 the fourteen derived sets are readable: each maps to the class
    ``derived.py`` binds to it, and none is declared released, so a host on one keeps
    its derived label in G2.
    """
    from torchcell.sequence.genome.scerevisiae.derived import DERIVED_ANNOTATION_GENOMES

    derived = gates.DERIVED_ANNOTATION_ASSEMBLY_SETS
    assert len(derived) == 14
    assert derived <= gates.READABLE_ASSEMBLY_SETS
    assert derived.isdisjoint(gates.ANNOTATED_ASSEMBLY_SETS)
    assert set(DERIVED_ANNOTATION_GENOMES) == derived
    for assembly_set, cls in DERIVED_ANNOTATION_GENOMES.items():
        assert (cls.ASSEMBLY_SET, cls.ANNOTATION_ORIGIN) == (assembly_set, "derived")


def test_g2_a_yeast_host_whose_set_is_not_in_the_tier_is_still_provisionable(
    tier: Path,
) -> None:
    """The token names the set; a machine that has not seeded it says so by id."""
    row = yeast_row(why="a panel of isolates", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row, str(tier), source_kind="primary", stated_hosts=("Y55",), isolates=ISOLATES
    )
    assert (run.result.outcome, run.result.blocked_kind) == ("blocked", "provision")
    assert run.result.reason == (
        "assembly_set: Y55 -> scerevisiae_Y55_Y55_Assembly_v2 is not in the tier"
    )


SUFFIXED_ISOLATES = {**ISOLATES, "Y12_1b": "SACE_YAA", "YJM320b": "SACE_YAB"}


def test_g2_a_suffixed_isolate_name_is_not_the_strains_own_deposit(tier: Path) -> None:
    """``Y12_1b`` and ``YJM320b`` are Peter 2018 isolate names, not ``Y12`` and
    ``YJM320``: the word boundary keeps them off the strain tokens, so each resolves
    to its own member of the 1,011 assemblies and never to the strain's deposit.
    """
    write_assembly_set(tier, SCEREVISIAE_Y12_YUE2017)
    write_assembly_set(tier, SCEREVISIAE_YJM320)
    row = yeast_row(why="a panel of isolates", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("Y12_1b", "YJM320b", "Y12"),
        isolates=SUFFIXED_ISOLATES,
    )
    assert [(h.name, h.assembly_set, h.member) for h in run.record.hosts] == [
        ("Y12_1b", PETER2018_1011, "SACE_YAA"),
        ("YJM320b", PETER2018_1011, "SACE_YAB"),
        ("Y12", "scerevisiae_Y12_yue2017", None),
    ]


# --------------------------------------------------------------------------- #
# G2 over names the host stage resolved (data rows), and its re-evaluation
# --------------------------------------------------------------------------- #
def _resolved(name: str, reference: str, *, same_strain: bool) -> gates.HostToken:
    reference_token = next(h for h in gates.HAND_HOSTS if h.name == reference)
    return gates.HostToken(
        name=name,
        organism=reference_token.organism,
        pattern=rf"(?<!\w){name}(?!\w)",
        assembly_set=reference_token.assembly_set,
        reference_spellings=None if same_strain else gates.NO_REFERENCE_SPELLING,
        reference=reference,
        origin=f"database/host_tokens/scerevisiae/{name}.json",
    )


def test_g2_a_resolved_name_reads_its_references_set_and_reports_the_edits(
    tier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name placed on S288C by a data row (TCY0001, a fictional name): the host
    resolves, named as written.
    """
    monkeypatch.setattr(
        gates,
        "HOSTS",
        (
            *gates.HAND_HOSTS,
            _resolved("TCY0001", "S288C", same_strain=False),
            _resolved("ATCC4040002", "S288C", same_strain=True),
        ),
    )
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("TCY0001", "ATCC4040002"),
        isolates=ISOLATES,
    )
    assert (run.result.outcome, run.record.outcome) == ("pass", "resolvable_readable")
    assert [
        (h.name, h.assembly_set, h.written_as, h.edits_on_reference)
        for h in run.record.hosts
    ] == [
        ("TCY0001", SGD_S288C_R64, "TCY0001", True),
        ("ATCC4040002", SGD_S288C_R64, "ATCC4040002", False),
    ]
    assert run.result.reason == (
        "assembly_set: TCY0001 -> sgd_S288C_R64-4-1_20230830 resolves and reads; the "
        "source writes 'TCY0001', which is that reference plus the edits the loader "
        "states; ATCC4040002 -> sgd_S288C_R64-4-1_20230830 resolves and reads"
    )


def test_restated_hosts_are_the_stated_names_under_the_spelling_the_source_wrote(
    tier: Path,
) -> None:
    """What a G2 re-evaluation asks about: every host beyond the row's own text."""
    row = yeast_row(why="BY4741 deletions", seq_basis="reference-only")
    assert gates.hosts_named(row) == ("S288C",)
    first = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("YPS128", "YPH499", "CEN.PK2-1C"),
        isolates=ISOLATES,
    )
    assert gates.restated_hosts(first.record, row) == ("YPS128", "YPH499", "CEN.PK2-1C")
    again = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=gates.restated_hosts(first.record, row),
        isolates=ISOLATES,
    )
    assert again.record == first.record


def test_the_owner_held_names_are_tokens_with_no_set() -> None:
    """A held name is one the table still leaves open; a token with a set is settled."""
    for organism, name in gates.OWNER_HELD_HOSTS:
        token = next(
            h for h in gates.HAND_HOSTS if (h.organism, h.name) == (organism, name)
        )
        assert token.assembly_set is None, name
    # SK1 was the one held name; it resolves to its own Yue 2017 assembly now.
    assert list(gates.OWNER_HELD_HOSTS) == []


def token_named(name: str) -> gates.HostToken:
    """The host token of that name."""
    return next(h for h in gates.HOSTS if h.name == name)


# --------------------------------------------------------------------------- #
# Strain rulings of 2026-12-11 (lead's rulings on the owner's delegation)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("stated", "reference", "assembly_set", "edits", "kind", "cited"),
    [
        # W303 by Hu 2001's "W303-derived Y300", the others "as/in Y300".
        (
            "Y300",
            "W303",
            SCEREVISIAE_W303_ASM216351V1,
            True,
            "quoted",
            "huAsf1LinksRad532001 paper.md:129",
        ),
        (
            "Y580",
            "W303",
            SCEREVISIAE_W303_ASM216351V1,
            True,
            "quoted",
            "desanyRecoveryDNAReplicational1998 paper.md:273",
        ),
        (
            "Y581",
            "W303",
            SCEREVISIAE_W303_ASM216351V1,
            True,
            "quoted",
            "chromosome IV is duplicated",
        ),
        (
            "Y578",
            "W303",
            SCEREVISIAE_W303_ASM216351V1,
            True,
            "quoted",
            "schollaertRoleSaccharomycesCerevisiae2004 paper.md:35",
        ),
        (
            "Y577",
            "W303",
            SCEREVISIAE_W303_ASM216351V1,
            True,
            "quoted",
            "basraiNORF5HUG1Component1999 paper.md:41",
        ),
        # S288C by the DBY7286 markers ura3-52 and GAL2, never printed.
        (
            "DBY8768",
            "S288C",
            SGD_S288C_R64,
            True,
            "inferred",
            "Ferea 1999 is not mirrored",
        ),
        ("DBY9434", "S288C", SGD_S288C_R64, True, "inferred", "si/si1.md:5"),
        (
            "DBY9518",
            "S288C",
            SGD_S288C_R64,
            True,
            "inferred",
            "DBY7286 harboring pRS416",
        ),
        # BY4741 by gene-level marker identity: S288C plus the printed deletions.
        ("YLC8", "S288C", SGD_S288C_R64, True, "inferred", "GSM351491.txt:12"),
        # Lutz 2019 S8 Table: YLK2442 is "RM-11a"; RM-11a is RM11-1a by reading.
        (
            "YLK2442",
            "RM11-1a",
            PETER2018_1011,
            True,
            "quoted",
            "lutzDNAVariantsAffecting2019 si/si1.xlsx (S8 Table) row 2",
        ),
        ("RM-11a", "RM11-1a", PETER2018_1011, False, "inferred", "the lead's reading"),
        ("RM11a", "RM11-1a", PETER2018_1011, False, "inferred", "paper.md:59"),
    ],
)
def test_g2_a_ruled_name_resolves_with_its_edits_and_placement_kind(
    tier: Path,
    stated: str,
    reference: str,
    assembly_set: str,
    edits: bool,
    kind: str,
    cited: str,
) -> None:
    """Each name ruled on 2026-12-11 resolves to its reference's set, records what the
    source wrote and whether that is the reference plus edits, and carries whether a
    source prints the placement (quoted) or it is inferred, with the basis.
    """
    host = gates.probe_named(stated, "S. cerevisiae", str(tier), ISOLATES)
    assert (host.name, host.assembly_set, host.written_as, host.edits_on_reference) == (
        reference,
        assembly_set,
        stated,
        edits,
    )
    assert host.placement is not None
    assert host.placement.kind == kind
    assert cited in host.placement.basis


def test_g2_an_inferred_placement_is_named_in_the_reason(tier: Path) -> None:
    """A verdict's G2 reason says when a host's name was placed by inference, and the
    record carries the kind for every ruled name it names.
    """
    row = yeast_row(why="a lab strain", seq_basis="reference-only")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("DBY9518", "YLC8"),
        isolates=ISOLATES,
    )
    assert (run.result.outcome, run.record.outcome) == ("pass", "resolvable_readable")
    # One reference, so one host: the first name stated is the one recorded.
    assert [(h.name, h.written_as, h.placement) for h in run.record.hosts] == [
        (
            "S288C",
            "DBY9518",
            next(
                p for p in token_named("S288C").placements if p.names == "DBY9518"
            ).record(),
        )
    ]
    assert run.result.reason.startswith(
        f"assembly_set: S288C -> {SGD_S288C_R64} resolves and reads; the source writes "
        "'DBY9518', which is that reference plus the edits the loader states; "
        "'DBY9518' is placed on that reference by INFERENCE, which no source prints: "
    )


@pytest.mark.parametrize(
    ("text", "host", "written"),
    [
        # Gasch 2001 paper.md:30 and :27.
        (
            "| Y300 | MATa can1-100, ade2-1, his3-11,15, leu2-3,12, trp1-1, ura3-1 | "
            "Zhou and Elledge, 1993 |",
            "W303",
            "Y300",
        ),
        (
            "| Y580 | MATa trp1::GAP-RNR1-TRP1, can1-100, ade2-1, his3-11,15, "
            "leu2-3,12, trp1-1, ura3-1 | Desany et al., 1998 |",
            "W303",
            "Y580",
        ),
        # Gasch 2001 paper.md:28 as the file holds it: U+0003 where a delta prints.
        (
            "| Y581 | MATa mec1\x03::HIS3 trp1::GAP-RNR1-TRP1 can1-100, ade2-1, "
            "his3-11,15, leu2-3,12, trp1-1, ura3-1 | Desany et al., 1998 |",
            "W303",
            "Y581",
        ),
        # Gasch 2000 paper.md:21 cells and Gasch 2001 paper.md:33.
        ("<td>DBY8768</td><td>ura3-52/ura3-52 GAL2/GAL2</td>", "S288C", "DBY8768"),
        ("<td>DBY9434</td><td>MATa ura3-52 yap1:KANMX4 GAL2</td>", "S288C", "DBY9434"),
        ("| DBY9518 | MATa ura3-52 GAL2 pTS3 | Tae Bum Shin |", "S288C", "DBY9518"),
        # Kaplan 2009 paper.md:157.
        (
            "genomic DNA was purified from strain YLC8 (MATa ura3D leu2D his3D met15D)",
            "S288C",
            "YLC8",
        ),
        # Sadhu 2016 si/si1.md:241.
        (
            "| YLK2442 | MATa leu2Δ his3Δ::NatMX ura3Δho::HygMX AMN1_BY | RM parent | "
            "Amy Caudy |",
            "RM11-1a",
            "YLK2442",
        ),
        # Lutz 2019 paper.md:59.
        ("a wine strain (RM11a, “RM”)", "RM11-1a", "RM11a"),
    ],
)
def test_hosts_named_a_ruled_name_in_its_source_line(
    text: str, host: str, written: str
) -> None:
    """The source's own line names the ruled host, read as the source writes it,
    including Gasch 2001's row whose delta the OCR holds as a control character.
    """
    row = yeast_row(why=text, seq_basis="reference-only", citation="c", genotypes="g")
    assert gates.hosts_named(row) == (host,)
    assert gates.written_name(token_named(host), text) == written


def test_dby8725_stays_unresolved(tier: Path) -> None:
    """DBY8725 is held out by the 2026-12-11 ruling: Spellman 1998 gives strain #31
    only as a genotype from Schneider et al. 1996, with no background. No token of
    any organism matches it, in its source lines or stated alone, so a row stating it
    blocks with no assembly set and no placement.
    """
    lines = (
        # spellmanComprehensiveIdentificationCell1998/paper.md:54 and :96.
        "| #31 | MATa leu2 ura3 cln1::HIS3 cln2::TRP1 cdc34-2<sup>ts</sup> "
        "ura3-GAL-CLN3 | Schneider et al., 1996 |",
        "For the Cln3 experiment strain 31 (DBY8725) was grown",
        "DBY8725",
    )
    for text in lines:
        assert not any(
            re.search(h.pattern, text, re.IGNORECASE) for h in gates.HOSTS
        ), text
    assert gates.named_token("DBY8725", "S. cerevisiae") is None
    host = gates.probe_named("DBY8725", "S. cerevisiae", str(tier), ISOLATES)
    assert (host.assembly_set, host.written_as, host.placement) == (None, None, None)


@pytest.mark.parametrize(
    ("stated", "reference", "edits"),
    [
        ("DBY7286", "S288C", True),
        ("DBY9439", "S288C", True),
        ("DBY9435", "S288C", True),
        ("YMS196", "S288C", True),
        ("BY4741", "S288C", False),
        ("W303a", "W303", True),
        ("W303", "W303", False),
        ("RM11-1a", "RM11-1a", False),
        ("RM11-1A", "RM11-1a", False),
        ("RM11", "RM11-1a", False),
    ],
)
def test_names_resolved_before_the_rulings_resolve_as_before(
    tier: Path, stated: str, reference: str, edits: bool
) -> None:
    """The rulings add names and spellings; every name placed before resolves to the
    same reference with the same edits and declares no placement.
    """
    host = gates.probe_named(stated, "S. cerevisiae", str(tier), ISOLATES)
    assert (host.name, host.written_as, host.edits_on_reference, host.placement) == (
        reference,
        stated,
        edits,
        None,
    )


def test_every_placement_covers_a_name_its_token_matches() -> None:
    """A placement's names are names the token's pattern matches; an entry that
    could never apply would hide a ruling behind a typo.
    """
    examples = {
        "DBY8768": "DBY8768",
        "DBY9434": "DBY9434",
        "DBY9518": "DBY9518",
        "YLC8": "YLC8",
        "Y300": "Y300",
        "Y580": "Y580",
        "Y581": "Y581",
        "Y578": "Y578",
        "Y577": "Y577",
        "YLK2442": "YLK2442",
        "RM-11a|RM11a": "RM-11a",
    }
    placed = [(t, p) for t in gates.HOSTS for p in t.placements]
    assert sorted(p.names for _, p in placed) == sorted(examples)
    for token, placement in placed:
        name = examples[placement.names]
        assert re.fullmatch(placement.names, name)
        assert gates.named_token(name, token.organism) == token


# --------------------------------------------------------------------------- #
# Defects observed in the host sweep of 2026-12-09
# --------------------------------------------------------------------------- #
PEETERS_TEXT = (
    "Peeters B, Reijbroek F, Verbaet J, et al., Jarosz DF, Verstrepen KJ. 2021. "
    "PMID 34727964.\n1,125 sequenced segregants"
)


def test_g2_restating_a_passing_records_own_host_names_still_passes(tier: Path) -> None:
    """Peeters 2021: the stored G2 holds ``Peter 2018 isolates``, a token's name.

    No token pattern matches that name (the pattern is ``1,011``), and the row's text
    names no host, so the re-evaluation is handed the name back; it must reach the
    token it came from and pass as before.
    """
    row = yeast_row(
        name="Peeters 2021 (fermentation-trait QTL atlas)",
        citation=PEETERS_TEXT,
        why="The only large sequenced panel with direct isobutanol titers.",
    )
    assert gates.hosts_named(row) == ()
    first = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("1,011", "RM11-1a"),
        isolates=ISOLATES,
    )
    assert first.result.outcome == "pass"
    assert first.record is not None
    # A verdict written before the gate recorded the written name holds none.
    stored = first.record.model_copy(
        update={
            "hosts": tuple(
                h.model_copy(update={"written_as": None, "edits_on_reference": None})
                for h in first.record.hosts
            )
        }
    )
    restated = gates.restated_hosts(stored, row)
    assert restated == ("Peter 2018 isolates", "RM11-1a")
    again = gates.evaluate_g2(
        row, str(tier), source_kind="primary", stated_hosts=restated, isolates=ISOLATES
    )
    assert (again.result.outcome, again.result.blocked_kind) == ("pass", None)
    assert again.result.reason == (
        "haplotype_mosaic: Peter 2018 isolates -> peter2018_1011_assemblies resolves "
        "and reads; RM11-1a -> peter2018_1011_assemblies resolves and reads"
    )


def test_every_host_tokens_own_name_denotes_that_token() -> None:
    """The invariant a re-evaluation rests on: a stored host name finds its token."""
    for token in gates.HOSTS:
        assert gates.named_token(token.name, token.organism) is token, token.name


def _spore(name: str, parent: str, *, public: bool) -> gates.HostToken:
    """The token of a name the host stage placed on a parent that has no set."""
    return gates.HostToken(
        name=name,
        organism="S. cerevisiae",
        pattern=rf"(?<!\w){name}(?!\w)",
        assembly_set=None,
        public_assembly=public,
        reference_spellings=gates.NO_REFERENCE_SPELLING,
        reference=parent,
        origin=f"database/host_tokens/scerevisiae/{name}.json",
    )


@pytest.mark.parametrize(
    "stated",
    [("MTF2621", "MTF2622", "4CAR1", "T73"), ("4CAR1", "T73", "MTF2621", "MTF2622")],
)
def test_g2_a_spore_and_the_strain_it_came_from_are_one_mosaic_parent(
    tier: Path, monkeypatch: pytest.MonkeyPatch, stated: tuple[str, ...]
) -> None:
    """Eder 2020: MTF2621 is a spore of 4CAR1 and MTF2622 a spore of T73.

    The sweep counted "4 parent(s) named (MTF2621, MTF2622, 4CAR1, T73)". The cross
    has two parents, and each is named by its reference.
    """
    monkeypatch.setattr(
        gates,
        "HOSTS",
        (
            *gates.HAND_HOSTS,
            _spore("MTF2621", "4CAR1", public=False),
            _spore("MTF2622", "T73", public=True),
        ),
    )
    row = yeast_row(name="Eder 2020 (flux QTL)", why="modelled fluxes")
    run = gates.evaluate_g2(
        row, str(tier), source_kind="primary", stated_hosts=stated, isolates=ISOLATES
    )
    assert run.record is not None
    assert sorted(h.name for h in run.record.hosts) == ["4CAR1", "T73"]
    assert "parent(s) named" not in run.result.reason
    assert run.record.outcome == "absent_no_public_genome"
    assert "4CAR1 has no public genome (refused: FASTA and GFF required)" in (
        run.result.reason
    )
    assert "T73 has no assembly set (genomes-tier deposit PR first)" in (
        run.result.reason
    )


def test_g2_two_spores_alone_are_two_parents_named_as_written(
    tier: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gates,
        "HOSTS",
        (
            *gates.HAND_HOSTS,
            _spore("MTF2621", "4CAR1", public=False),
            _spore("MTF2622", "T73", public=True),
        ),
    )
    row = yeast_row(name="Eder 2020 (flux QTL)", why="modelled fluxes")
    run = gates.evaluate_g2(
        row,
        str(tier),
        source_kind="primary",
        stated_hosts=("MTF2621", "MTF2622"),
        isolates=ISOLATES,
    )
    assert run.record is not None
    assert [h.name for h in run.record.hosts] == ["MTF2621", "MTF2622"]


# --------------------------------------------------------------------------- #
# G1 + G3: an article table as the release (owner, 2026-12-17)
# --------------------------------------------------------------------------- #
ARTICLE_KEY = "fongShaped2005"
ARTICLE_SCRIPT = "experiments/database/scripts/fixture_table1.py"
ARTICLE_PAPER = (
    b"# In silico design\n"
    b"\n"
    b"Table I. Phenotype measurements for individual strains.\n"
    b"\n"
    b"| Strain | Max GR (1/h) |\n"
    b"| --- | --- |\n"
    b"| Unevolved wild-type | 0.48 |\n"
    b"| pta-adhE 1 | 0.25 |\n"
    b"| pta-pfk 1 | 0.26 |\n"
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


def article_fixture(
    tmp_path: Path, *, supplement: bool
) -> tuple[str, Path, Path, gates.ArticleTableExtraction]:
    """A Fong-shaped mirror, a repo with the script committed, and its extraction."""
    data_root = tmp_path / "data"
    files: dict[str, bytes | None] = {"paper.md": ARTICLE_PAPER}
    if supplement:
        files["si/s1.csv"] = b"strain,gr\n"
    write_mirror(data_root, "torchcell-library", ARTICLE_KEY, files)
    repo = tmp_path / "repo"
    (repo / ARTICLE_SCRIPT).parent.mkdir(parents=True)
    (repo / ARTICLE_SCRIPT).write_text("# extracts Table I\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ARTICLE_SCRIPT)
    _git(repo, "commit", "-q", "-m", "script")
    extraction = gates.extract_article_table(
        ARTICLE_KEY,
        str(data_root),
        label="Table I",
        caption=r"Table I\.",
        rows=r"\| (Unevolved wild-type|pta-)",
        script=ARTICLE_SCRIPT,
        repo=repo,
    )
    return str(data_root), repo, tmp_path / "article_tables", extraction


def admission_of(
    data_root: str, repo: Path, store: Path, extraction: gates.ArticleTableExtraction
) -> tuple[InventoryRecord | None, gates.ArticleTableAdmission | None]:
    """Write the extraction, then inventory and admit as the CLI does."""
    gates.write_article_table(extraction, store)
    record = gates.inventory(ARTICLE_KEY, data_root)
    return record, gates.article_table_admission(
        ARTICLE_KEY, data_root, record, store_dir=store, repo=repo
    )


def article_verdict(g1: G1Run, g3: GateRun) -> str:
    """The verdict outcome with G2, G4 and G5 passing, so G1 and G3 decide it."""
    passing = GateRun(
        result=GateResult(gate="G5", outcome="pass", reason="x"),
        record=G5Record(phenotype_class="ProductTiterPhenotype", class_exists=True),
    )
    verdict = gates.compose_verdict(
        row=bacteria_row(accession_confirmed=False),
        citation_key=ARTICLE_KEY,
        g1=g1,
        runs={"G3": g3, "G5": passing},
        zotero="present",
        decided_at="2026-12-17",
        torchcell_commit=COMMIT,
    )
    return verdict.outcome


def test_article_table_extraction_keeps_lines_verbatim(tmp_path: Path) -> None:
    """The caption and every row are paper.md lines, by number, hash-pinned."""
    _, _, _, extraction = article_fixture(tmp_path, supplement=False)
    assert (extraction.caption.line, extraction.caption.text) == (
        3,
        "Table I. Phenotype measurements for individual strains.",
    )
    assert [(r.line, r.text) for r in extraction.rows] == [
        (7, "| Unevolved wild-type | 0.48 |"),
        (8, "| pta-adhE 1 | 0.25 |"),
        (9, "| pta-pfk 1 | 0.26 |"),
    ]
    assert extraction.source_sha256 == sha(ARTICLE_PAPER)
    assert extraction.script_sha256 == sha(b"# extracts Table I\n")


def test_article_table_admitted_passes_g1_and_g3(tmp_path: Path) -> None:
    """No supplement, a committed script, a pinned extraction: G1 and G3 pass on it."""
    data_root, repo, store, extraction = article_fixture(tmp_path, supplement=False)
    record, admission = admission_of(data_root, repo, store, extraction)
    assert admission is not None
    reason = (
        f"Table I of paper.md (sha256 {sha(ARTICLE_PAPER)}), 3 row(s) extracted by "
        f"{ARTICLE_SCRIPT}; the mirror holds no supplement"
    )
    assert (admission.admitted, admission.failed, admission.reason) == (
        True,
        None,
        reason,
    )
    g1 = gates.evaluate_g1(bacteria_row(accession_confirmed=False), None, admission)
    assert (g1.result.outcome, g1.source_kind, g1.result.reason) == (
        "pass",
        "primary",
        f"primary: article table: {reason}",
    )
    (quoted,) = g1.result.evidence
    assert (quoted.value, quoted.quote) == (
        "Table I",
        "Table I. Phenotype measurements for individual strains.",
    )
    assert (quoted.provenance.source_uri, quoted.provenance.sha256) == (
        "paper.md",
        sha(ARTICLE_PAPER),
    )
    g3 = gates.evaluate_g3(record, admission)
    assert (g3.result.outcome, g3.result.reason) == ("pass", f"article table: {reason}")
    (only,) = g3.record.files
    assert (only.tree, only.path, only.sha256_disk, only.intact) == (
        "library",
        "paper.md",
        sha(ARTICLE_PAPER),
        True,
    )
    assert article_verdict(g1, g3) == "pending"  # G2 and G4 not run here
    assert gates.evaluate_g3(record).result.outcome == "unmeasured"


def test_article_table_route_not_used_when_a_supplement_exists(tmp_path: Path) -> None:
    """A supplement in the mirror is the release: G3 reads it as before, G1 waits."""
    data_root, repo, store, extraction = article_fixture(tmp_path, supplement=True)
    record, admission = admission_of(data_root, repo, store, extraction)
    assert admission is not None
    assert (admission.admitted, admission.failed, admission.reason) == (
        False,
        "no_supplement",
        "the mirror holds a supplement (library:si/s1.csv)",
    )
    g3 = gates.evaluate_g3(record, admission)
    assert g3 == gates.evaluate_g3(record)
    assert (g3.result.outcome, g3.result.reason) == (
        "pass",
        "1 file(s) in library, 0 worksheet row(s) counted; all intact",
    )
    g1 = gates.evaluate_g1(bacteria_row(accession_confirmed=False), None, admission)
    assert (g1.result.outcome, g1.source_kind, g1.result.reason) == (
        "unmeasured",
        None,
        "accession_confirmed=False: whether the values sit in a deposited artifact "
        "is not established; article-table route not used, no_supplement failed: "
        "the mirror holds a supplement (library:si/s1.csv)",
    )


def test_article_table_sha256_not_the_manifest_blocks(tmp_path: Path) -> None:
    """An extraction pinned to other bytes than the manifest's leaves G1, G3 unmeasured."""
    data_root, repo, store, extraction = article_fixture(tmp_path, supplement=False)
    stale = extraction.model_copy(update={"source_sha256": "0" * 64})
    record, admission = admission_of(data_root, repo, store, stale)
    assert admission is not None
    why = (
        f"pinned_to_article failed: the extraction pins paper.md at {'0' * 64}, the "
        f"manifest at {sha(ARTICLE_PAPER)}"
    )
    assert (admission.admitted, admission.failed) == (False, "pinned_to_article")
    g1 = gates.evaluate_g1(bacteria_row(accession_confirmed=False), None, admission)
    assert (g1.result.outcome, g1.source_kind, g1.result.reason) == (
        "unmeasured",
        None,
        "accession_confirmed=False: whether the values sit in a deposited artifact "
        f"is not established; article-table route not used, {why}",
    )
    g3 = gates.evaluate_g3(record, admission)
    assert (g3.result.outcome, g3.record, g3.result.reason) == (
        "unmeasured",
        None,
        f"the manifests in ('library',) list nothing under si/ or data/; "
        f"article-table route not used, {why}",
    )
    assert article_verdict(g1, g3) == "pending"


def test_article_table_script_must_be_committed_as_run(tmp_path: Path) -> None:
    """A script edited after the extraction, or never committed, fails the route."""
    data_root, repo, store, extraction = article_fixture(tmp_path, supplement=False)
    (repo / ARTICLE_SCRIPT).write_text("# edited\n")
    _git(repo, "commit", "-q", "-am", "edit")
    _, edited = admission_of(data_root, repo, store, extraction)
    assert edited is not None
    at_head, as_run = sha(b"# edited\n"), sha(b"# extracts Table I\n")
    assert (edited.failed, edited.reason) == (
        "committed_script",
        f"{ARTICLE_SCRIPT} at HEAD hashes {at_head}, the extraction was made by "
        f"{as_run}: re-run the script and commit its output",
    )
    uncommitted = extraction.model_copy(update={"script": "experiments/new.py"})
    _, absent = admission_of(data_root, repo, store, uncommitted)
    assert absent is not None
    assert (absent.failed, absent.reason) == (
        "committed_script",
        "experiments/new.py is not committed at HEAD",
    )


def test_article_table_line_not_in_paper_fails_the_pin(tmp_path: Path) -> None:
    """A row whose text is not that line of paper.md (typed, not extracted) fails."""
    data_root, repo, store, extraction = article_fixture(tmp_path, supplement=False)
    typed = gates.ArticleTableLine(line=8, text="| pta-adhE 1 | 0.27 |")
    edited = extraction.model_copy(update={"rows": (typed,)})
    _, admission = admission_of(data_root, repo, store, edited)
    assert admission is not None
    assert (admission.failed, admission.reason) == (
        "pinned_to_article",
        "line 8 of paper.md is not the extracted text '| pta-adhE 1 | 0.27 |'",
    )


def test_no_article_table_extraction_is_none(tmp_path: Path) -> None:
    """Without a committed extraction the route is absent and G3 reads as before."""
    write_mirror(tmp_path, "torchcell-library", "paperonly", {"paper.md": b"x"})
    record = gates.inventory("paperonly", str(tmp_path))
    assert (
        gates.article_table_admission(
            "paperonly", str(tmp_path), record, store_dir=tmp_path / "none"
        )
        is None
    )
