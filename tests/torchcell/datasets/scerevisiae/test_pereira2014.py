# tests/torchcell/datasets/scerevisiae/test_pereira2014.py
# [[tests.torchcell.datasets.scerevisiae.test_pereira2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_pereira2014.py
"""Pereira 2014 hydrolysate screen: one record per scored row, grades as released.

The synthetic sheets copy the layout of the released ones: two blank rows, a title in
A3, the header in row 7 with ``Gene/ORF name`` in column A and ``Susceptibility level``
in column K, category headings with no grade, and trailing blank rows.

    sheet    row                      expected
    WSH      "Stress response"        category heading, counted, not stored
    WSH      GSH2  -                  record 0, released symbol, rank 1 reduced
    WSH      YDL009c  -               record 1, released (lower-case strand) token
    WSH      "Unknown"                category heading
    WSH      YAL001C  --              record 2, systematic, rank 2 severely_reduced
    WSH      PPT2  -  (sheet row 14)  record 3
    WSH      PPT2  -  (sheet row 15)  printed twice: no record, ledgered against row 14
    WSH      THI3  --  (sheet row 16) record 4; Table 1 reprints it (no record)
    SH       " FAR11"  --             record 5, whitespace stripped
    SH       "YDR048C "  --           record 6, systematic after strip
    SH       " " (no grade)           whitespace only, neither heading nor record
    SH       PEX6  --  (sheet row 13) record 7; Table 1 reprints it (no record)
    SH       SOD2  -                  record 8; Table 1 prints (n.i) (a disagreement)

The paper's Table 1 is inline in the loader, so every build also stores its cells
after the sheets, less the two that reprint a sheet row (THI3 on WSH, PEX6 on SH):
records 9-36 are its WSH column, 37-64 its SH column, in table order. ``_TABLE_1_ROWS`` below is typed from the printed page (J Ind Microbiol
Biotechnol 41:1758), not from the parser.

The real-mirror test (``--data``) pins the released counts: 241 WSH + 216 SH = 457
scored rows, the two released PPT2 pairs equal in every cell A:W (one measurement
printed twice, so 2 rows build no record), plus the 12 of 58 Table 1 cells that
reprint no kept sheet row (46 reprints build no record, RPL13B matched to Table S2's
RPL13b ignoring case) = 467 records.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import RawSha256MismatchError
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    ComponentDefinition,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    MediaComponentRole,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.scerevisiae import pereira2014 as m
from torchcell.provenance.build_manifest import ContentIdCollisions, walk_store
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.sourced import SourcedValue

Row = tuple[str | None, str | None]

_ROWS: dict[str, list[Row]] = {
    "WSH": [
        ("Stress response", None),
        ("GSH2", "-"),
        ("YDL009c", "-"),
        ("Unknown", None),
        ("YAL001C", "--"),
        ("PPT2", "-"),
        ("PPT2", "-"),
        ("THI3", "--"),
    ],
    "SH": [
        ("Stress response", None),
        (" FAR11", "--"),
        ("YDR048C ", "--"),
        (" ", None),
        ("PEX6", "--"),
        ("SOD2", "-"),
    ],
}

#: The paper's Table 1 as printed (gene name, WSH, SH), ``(n.i)`` written ``n.i``.
_TABLE_1_ROWS: list[tuple[str, str, str]] = [
    ("PAN6", "-", "n.i"),
    ("THI2", "--", "n.i"),
    ("THI3", "--", "-"),
    ("FZO1", "-", "n.i"),
    ("MRPL3", "-", "n.i"),
    ("MRPL32", "-", "-"),
    ("MRPS35", "-", "-"),
    ("PET20", "-", "-"),
    ("PPT2", "n.i", "-"),
    ("SSQ1", "n.i", "-"),
    ("PEX6", "-", "--"),
    ("PEX7", "-", "-"),
    ("PEX34", "-", "-"),
    ("SOD1", "-", "-"),
    ("SOD2", "--", "n.i"),
    ("ARX1", "-", "-"),
    ("BUD21", "-", "n.i"),
    ("DBP7", "n.i", "-"),
    ("RPL13a", "-", "-"),
    ("RPL13B", "-", "-"),
    ("RPL20b", "-", "-"),
    ("RPL9b", "-", "-"),
    ("RPS16a", "-", "-"),
    ("RPS16b", "-", "-"),
    ("SFP1", "-", "-"),
    ("SRO9", "-", "--"),
    ("LOC1", "-", "n.i"),
    ("REI1", "-", "n.i"),
    ("RML2", "-", "n.i"),
]
_TABLE_1_KIND = "gene name, as the paper's Table 1 lists it"


def _write_sheet(
    path: Path,
    rows: list[Row],
    *,
    gene_header: str = "Gene/ORF name",
    score_header: str = "Susceptibility level",
) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet["A3"] = "Table S. List of the most representative biological functions"
    sheet["A7"] = gene_header
    sheet["B7"] = "Cellular function"
    sheet["K7"] = score_header
    for offset, (token, score) in enumerate(rows):
        sheet.cell(row=9 + offset, column=1, value=token)
        if score is not None:
            sheet.cell(row=9 + offset, column=2, value="synthetic description")
            sheet.cell(row=9 + offset, column=11, value=score)
    workbook.save(path)


def _write_sheets(raw: Path) -> None:
    raw.mkdir(parents=True)
    for spec in m._TABLE_SPECS:
        _write_sheet(raw / spec["filename"], _ROWS[spec["medium"]])


@pytest.fixture
def built(tmp_path: Path) -> m.EnvChemgenPereira2014Dataset:
    """A tiny end-to-end build over the synthetic spreadsheets."""
    root = tmp_path / "env_chemgen_pereira2014"
    _write_sheets(root / "raw")
    return m.EnvChemgenPereira2014Dataset(root=str(root))


def _ph() -> EnvironmentPhysicalPerturbation:
    return EnvironmentPhysicalPerturbation(
        factor=PhysicalFactor.ph,
        magnitude=Concentration(value=4.5, unit=ConcentrationUnit.ph),
        agent=resolved_compound("sodium hydroxide"),
    )


def _inhibitor(name: str, millimolar: float) -> SmallMoleculePerturbation:
    return SmallMoleculePerturbation(
        compound=resolved_compound(name),
        concentration=Concentration(
            value=millimolar, unit=ConcentrationUnit.millimolar
        ),
    )


def _plate(medium: str) -> Environment:
    perturbations: list[Any] = (
        [_ph()]
        if medium == "WSH"
        else [
            _inhibitor("acetic acid", 30.0),
            _inhibitor("furfural", 4.5),
            _inhibitor("5-hydroxymethylfurfural", 0.67),
        ]
    )
    return Environment(
        media=m.PEREIRA_WSH_AGAR if medium == "WSH" else m.PEREIRA_MM4_AGAR,
        temperature=Temperature(value=30.0),
        perturbations=perturbations,
        aerobicity="aerobic",
        duration_hours=72.0,
    )


def _ordinal(
    rank: float, category: ResponseCategory, label: str
) -> EnvironmentResponsePhenotype:
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.ordinal,
        assay_type=AssayType.spot_dilution,
        environment_response=rank,
        category=category,
        category_label=label,
        n_samples=2,
        sample_unit=SampleUnit.biological_replicate,
        units=m.MEASUREMENT_UNITS,
    )


def _released(
    token: str, kind: str = "gene or ORF name, as the table lists it"
) -> ReleasedIdentifierPerturbation:
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=token,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=token,
        identifier_kind=kind,
        released_kind=ReleasedKind.deletion,
        cassette="KanMX",
    )


def _placed(token: str) -> KanMxDeletionPerturbation:
    return KanMxDeletionPerturbation(
        systematic_gene_name=token, perturbed_gene_name=token
    )


_REDUCED = (1.0, ResponseCategory.reduced, "-")
_SEVERE = (2.0, ResponseCategory.severely_reduced, "--")
_NO_INHIBITION = (0.0, ResponseCategory.no_change, "n.i")
_GRADE = {"-": _REDUCED, "--": _SEVERE, "n.i": _NO_INHIBITION}

#: (medium, perturbation, grade) of every record the synthetic build stores, in order.
_EXPECTED: list[tuple[str, Any, tuple[float, ResponseCategory, str]]] = [
    ("WSH", _released("GSH2"), _REDUCED),
    ("WSH", _released("YDL009c"), _REDUCED),
    ("WSH", _placed("YAL001C"), _SEVERE),
    ("WSH", _released("PPT2"), _REDUCED),
    ("WSH", _released("THI3"), _SEVERE),
    ("SH", _released("FAR11"), _SEVERE),
    ("SH", _placed("YDR048C"), _SEVERE),
    ("SH", _released("PEX6"), _SEVERE),
    ("SH", _released("SOD2"), _REDUCED),
] + [
    (medium, _released(token, _TABLE_1_KIND), _GRADE[row[column]])
    for column, medium in ((1, "WSH"), (2, "SH"))
    for row in _TABLE_1_ROWS
    for token in (row[0],)
    if (medium, token) not in {("WSH", "THI3"), ("SH", "PEX6")}
]


def _expected_record(
    medium: str, perturbation: Any, grade: tuple[float, ResponseCategory, str]
) -> dict[str, Any]:
    name = "EnvChemgenPereira2014Dataset"
    environment = _plate(medium)
    return {
        "experiment": EnvironmentResponseExperiment(
            dataset_name=name,
            genotype=Genotype(perturbations=[perturbation]),
            environment=environment,
            phenotype=_ordinal(*grade),
        ).model_dump(),
        "reference": EnvironmentResponseExperimentReference(
            dataset_name=name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="BY4741",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment,
            phenotype_reference=_ordinal(0.0, ResponseCategory.no_change, "n.i"),
        ).model_dump(),
        "publication": Publication(
            doi="10.1007/s10295-014-1519-z",
            doi_url="https://doi.org/10.1007/s10295-014-1519-z",
        ).model_dump(),
    }


def test_every_scored_row_is_one_record_equal_to_the_hand_built_one(
    built: m.EnvChemgenPereira2014Dataset,
) -> None:
    """Ten scored rows give nine records (the second PPT2 row repeats the first), in
    sheet order, WSH before SH, then the 56 Table 1 cells that reprint no sheet row (its WSH column, then its SH column); each equals the experiment,
    reference and publication built by hand from the sourced values (rank, call,
    symbol, n = 2, the plate and its perturbations).
    """
    assert len(built) == 65
    for index, (medium, perturbation, grade) in enumerate(_EXPECTED):
        stored = built[index]
        expected = _expected_record(medium, perturbation, grade)
        assert stored["experiment"] == expected["experiment"], index
        assert stored["reference"] == expected["reference"], index
        assert stored["publication"] == expected["publication"], index


def _expected_disagreements() -> list[dict[str, Any]]:
    """Table 1 against the synthetic sheets, row by row, WSH before SH.

    The sheets list only GSH2, YDL009c, YAL001C, PPT2 (twice) and THI3 on WSH and
    FAR11, YDR048C, PEX6 and SOD2 on SH. So every Table 1 grade is a disagreement
    (``si_grades`` empty) except THI3 on WSH and PEX6 on SH, which repeat a sheet row,
    and every ``n.i`` agrees except PPT2 on WSH and SOD2 on SH, which a sheet lists.
    """
    listed = {("WSH", "PPT2"): ["-", "-"], ("SH", "SOD2"): ["-"]}
    repeats = {("WSH", "THI3"), ("SH", "PEX6")}
    expected = []
    for token, wsh, sh in _TABLE_1_ROWS:
        for medium, grade in (("WSH", wsh), ("SH", sh)):
            key = (medium, token)
            if key in repeats or (grade == "n.i" and key not in listed):
                continue
            expected.append(
                {
                    "medium": medium,
                    "token": token,
                    "table_1_grade": grade,
                    "si_grades": listed.get(key, []),
                }
            )
    return expected


def test_the_ledger_counts_rows_headings_and_the_repeated_token(
    built: m.EnvChemgenPereira2014Dataset,
) -> None:
    ledger = json.loads((Path(built.root) / "dropped_records.json").read_text())
    disagreements = _expected_disagreements()
    assert len(disagreements) == 46
    assert disagreements[0] == {
        "medium": "WSH",
        "token": "PAN6",
        "table_1_grade": "-",
        "si_grades": [],
    }
    assert ledger == {
        "dataset": "EnvChemgenPereira2014Dataset",
        "rule": m.RETENTION_RULE,
        "n_raw_rows": 68,
        "n_kept_records": 65,
        "n_dropped_records": 3,
        "n_under_systematic_name": 2,
        "n_under_released_symbol": 63,
        "tables": [
            {
                "medium": "WSH",
                "filename": "si1.xlsx",
                "n_scored_rows": 6,
                "n_records": 5,
                "n_category_header_rows": 2,
                "n_by_grade": {"-": 4, "--": 2},
            },
            {
                "medium": "SH",
                "filename": "si2.xlsx",
                "n_scored_rows": 4,
                "n_records": 4,
                "n_category_header_rows": 1,
                "n_by_grade": {"-": 1, "--": 3},
            },
            {
                "medium": "WSH",
                "filename": "paper.md",
                "n_scored_rows": 29,
                "n_records": 28,
                "n_category_header_rows": 5,
                "n_by_grade": {"-": 23, "--": 3, "n.i": 3},
            },
            {
                "medium": "SH",
                "filename": "paper.md",
                "n_scored_rows": 29,
                "n_records": 28,
                "n_category_header_rows": 5,
                "n_by_grade": {"-": 18, "--": 2, "n.i": 9},
            },
        ],
        "printed_twice": [
            {
                "table": "Table S1",
                "medium": "WSH",
                "filename": "si1.xlsx",
                "row": 15,
                "token": "PPT2",
                "grade": "-",
                "heading": "Unknown",
                "duplicates_table": "Table S1",
                "duplicates_sheet_row": 14,
                "duplicates_heading": "Unknown",
                "reason": m.PRINTED_TWICE_REASON,
            },
            {
                "table": "Table 1",
                "medium": "WSH",
                "filename": "paper.md",
                "row": 3,
                "token": "THI3",
                "grade": "--",
                "heading": "Vitamin metabolism",
                "duplicates_table": "Table S1",
                "duplicates_sheet_row": 16,
                "duplicates_heading": "Unknown",
                "reason": m.TABLE_1_REPRINT_REASON,
            },
            {
                "table": "Table 1",
                "medium": "SH",
                "filename": "paper.md",
                "row": 11,
                "token": "PEX6",
                "grade": "--",
                "heading": "Peroxisomal function",
                "duplicates_table": "Table S2",
                "duplicates_sheet_row": 13,
                "duplicates_heading": "Stress response",
                "reason": m.TABLE_1_REPRINT_REASON,
            },
        ],
        "repeated": [{"medium": "WSH", "token": "PPT2", "scores": ["-", "-"]}],
        "table_1_disagreements": disagreements,
        "n_table_1_repeats": 2,
    }


def test_the_store_holds_no_two_records_with_one_content_id(
    built: m.EnvChemgenPereira2014Dataset,
) -> None:
    """The PPT2 row printed twice is stored once and Table 1's THI3 and PEX6 reprints
    build no record, so no two records share an ``Experiment`` content id.
    """
    walk = walk_store(built.root)
    assert walk.content_id_collisions == ContentIdCollisions(
        n_records=65, n_distinct=65, n_groups=0, n_records_lost=0
    )


def test_split_printed_twice_drops_a_later_equal_row_and_keeps_a_new_grade() -> None:
    """Token and grade decide; the heading does not. The first printing is kept, an
    equal later row is ledgered against it, and the same token under another grade is
    a second record.
    """

    def row(token: str, grade: str, sheet_row: int, heading: str) -> m.ScoredRow:
        return m.ScoredRow(
            token=token, grade=grade, sheet_row=sheet_row, heading=heading
        )

    rows = [
        row("PPT2", "-", 117, "Mitochondrial function"),
        row("RNR4", "-", 120, "Mitochondrial function"),
        row("PPT2", "-", 141, "Intracellular traficking and protein sorting"),
        row("RNR4", "--", 150, "Unknown"),
    ]
    kept, dropped = m.split_printed_twice(rows, "Table S1", "WSH", "si1.xlsx")
    assert kept == [rows[0], rows[1], rows[3]]
    assert dropped == [
        m.PrintedTwice(
            table="Table S1",
            medium="WSH",
            filename="si1.xlsx",
            row=141,
            token="PPT2",
            grade="-",
            heading="Intracellular traficking and protein sorting",
            duplicates_table="Table S1",
            duplicates_sheet_row=117,
            duplicates_heading="Mitochondrial function",
            reason=m.PRINTED_TWICE_REASON,
        )
    ]


def test_split_table_1_reprints_matches_token_ignoring_case_and_grade() -> None:
    """A Table 1 call is a reprint when a kept sheet row of its medium prints the same
    token, ignoring letter case, with the same grade. A case-only match (RPL13B against
    the sheet's RPL13b) is ledgered with a reason naming both spellings and the owner
    ruling; a different grade, another spelling and an ``n.i`` call stay records.
    """
    sheet = [
        m.ScoredRow(token="THI3", grade="--", sheet_row=20, heading="Vitamins"),
        m.ScoredRow(token="RPL13b", grade="-", sheet_row=21, heading="Ribosome"),
        m.ScoredRow(token="SOD2", grade="-", sheet_row=22, heading="ROS"),
        m.ScoredRow(token="PPT2", grade="-", sheet_row=23, heading="Mitochondrial"),
        m.ScoredRow(token="FZO1", grade="-", sheet_row=24, heading="Mitochondrial"),
    ]
    table_1 = [
        m.Table1Row(token="THI3", wsh="--", sh="--", table_row=1, heading="Vit"),
        m.Table1Row(token="RPL13B", wsh="-", sh="-", table_row=2, heading="Rib"),
        m.Table1Row(token="SOD2", wsh="--", sh="--", table_row=3, heading="ROS"),
        m.Table1Row(token="PPT2", wsh="n.i", sh="n.i", table_row=4, heading="Mit"),
        m.Table1Row(token="FZO-1", wsh="-", sh="-", table_row=5, heading="Mit"),
    ]
    kept, dropped = m.split_table_1_reprints(table_1, "SH", sheet, "Table S2")
    assert kept == [("SOD2", "--"), ("PPT2", "n.i"), ("FZO-1", "-")]
    assert dropped == [
        m.PrintedTwice(
            table="Table 1",
            medium="SH",
            filename="paper.md",
            row=1,
            token="THI3",
            grade="--",
            heading="Vit",
            duplicates_table="Table S2",
            duplicates_sheet_row=20,
            duplicates_heading="Vitamins",
            reason=m.TABLE_1_REPRINT_REASON,
        ),
        m.PrintedTwice(
            table="Table 1",
            medium="SH",
            filename="paper.md",
            row=2,
            token="RPL13B",
            grade="-",
            heading="Rib",
            duplicates_table="Table S2",
            duplicates_sheet_row=21,
            duplicates_heading="Ribosome",
            reason=m.TABLE_1_REPRINT_REASON
            + "; matched ignoring letter case: Table 1 prints RPL13B, Table S2 row 21 "
            "prints RPL13b; assumed one mutant, owner ruling 2026-12-17",
        ),
    ]


def test_split_table_1_reprints_refuses_two_sheet_rows_differing_only_in_case() -> None:
    sheet = [
        m.ScoredRow(token="RPL13b", grade="-", sheet_row=21, heading="Ribosome"),
        m.ScoredRow(token="RPL13B", grade="-", sheet_row=22, heading="Ribosome"),
    ]
    table_1 = [m.Table1Row(token="RPL13B", wsh="-", sh="-", table_row=1, heading="R")]
    with pytest.raises(RuntimeError, match=r"rows \[21, 22\] print 'rpl13b' '-'"):
        m.split_table_1_reprints(table_1, "SH", sheet, "Table S2")


def test_dataset_declares_its_organism_classes_and_raw_files(
    built: m.EnvChemgenPereira2014Dataset,
) -> None:
    assert m.EnvChemgenPereira2014Dataset.organism.value == "scerevisiae"
    assert built.experiment_class is EnvironmentResponseExperiment
    assert built.reference_class is EnvironmentResponseExperimentReference
    assert built.raw_file_names == ["si1.xlsx", "si2.xlsx"]
    assert m.CITATION_KEY == "pereiraGenomewideScreeningSaccharomyces2014"


def test_inline_construction_hooks_are_inert(
    built: m.EnvChemgenPereira2014Dataset,
) -> None:
    marker = object()
    assert built.preprocess_raw(marker) is marker
    with pytest.raises(NotImplementedError):
        built.create_experiment()


def test_the_wsh_medium_states_the_liquor_supplements_agar_and_inhibitors() -> None:
    """The liquor is one undefined component with no amount; every other row carries
    the paper's number. mg/L is stored as the identical unit ug/mL.
    """
    media = m.PEREIRA_WSH_AGAR
    assert (media.state, media.is_synthetic, media.base_medium) == (
        "solid",
        False,
        "WSH_AGAR_PEREIRA2014",
    )
    rows = [
        (
            c.compound.name,
            c.role,
            None if c.concentration is None else c.concentration.value,
            None if c.concentration is None else c.concentration.unit,
        )
        for c in media.components
    ]
    ug_ml = ConcentrationUnit.ug_per_ml
    millimolar = ConcentrationUnit.millimolar
    assert rows == [
        (
            "wheat straw autohydrolysis hemicellulosic liquor",
            MediaComponentRole.complex_ingredient,
            None,
            None,
        ),
        (
            "D-glucose",
            MediaComponentRole.carbon_source,
            20.0,
            ConcentrationUnit.g_per_l,
        ),
        ("L-methionine", MediaComponentRole.amino_acid, 20.0, ug_ml),
        ("L-histidine", MediaComponentRole.amino_acid, 20.0, ug_ml),
        ("L-leucine", MediaComponentRole.amino_acid, 60.0, ug_ml),
        ("uracil", MediaComponentRole.nucleobase, 20.0, ug_ml),
        ("agar", MediaComponentRole.gelling_agent, 2.0, ConcentrationUnit.percent_w_v),
        ("furfural", MediaComponentRole.other, 4.5, millimolar),
        ("acetic acid", MediaComponentRole.other, 30.0, millimolar),
        ("5-(hydroxymethyl)furfural", MediaComponentRole.other, 0.67, millimolar),
    ]
    assert media.components[0].definition is ComponentDefinition.intrinsically_undefined


def test_the_mm4_medium_is_the_stated_recipe_plus_agar() -> None:
    media = m.PEREIRA_MM4_AGAR
    assert (media.state, media.is_synthetic) == ("solid", True)
    assert [
        (c.compound.name, None if c.concentration is None else c.concentration.value)
        for c in media.components
    ] == [
        ("yeast nitrogen base (w/o amino acids and ammonium sulfate)", 1.7),
        ("ammonium sulfate", 2.65),
        ("D-glucose", 20.0),
        ("L-methionine", 20.0),
        ("L-histidine", 20.0),
        ("L-leucine", 60.0),
        ("uracil", 20.0),
        ("agar", 2.0),
    ]
    assert media.components[0].definition is ComponentDefinition.composition_deferred


def test_sourced_values_carry_the_pinned_paper_and_the_stated_numbers() -> None:
    sourced = {
        name: value
        for name, value in vars(m).items()
        if isinstance(value, SourcedValue)
    }
    assert len(sourced) == 17
    for name, value in sourced.items():
        assert value.provenance.sha256 == m._PAPER_MD_SHA256, name
        assert value.provenance.source_uri == "paper.md", name
        assert value.provenance.citation_key == m.CITATION_KEY, name
    assert m._REPLICATES.value == 2
    assert m._DURATION.value == 72.0
    assert m._TEMPERATURE.value == 30.0
    assert m._SCORING.value == {
        "-": ResponseCategory.reduced,
        "--": ResponseCategory.severely_reduced,
    }
    assert m._RANK == {"n.i": 0.0, "-": 1.0, "--": 2.0}


# ---- Refusals: a row never vanishes uncounted ------------------------------------ #


def test_parse_counts_headings_and_strips_tokens(tmp_path: Path) -> None:
    path = tmp_path / "si2.xlsx"
    _write_sheet(path, _ROWS["SH"])
    assert m.parse_table(str(path)) == (
        [("FAR11", "--"), ("YDR048C", "--"), ("PEX6", "--"), ("SOD2", "-")],
        1,
    )


def test_parse_table_rows_carries_the_sheet_row_and_heading(tmp_path: Path) -> None:
    path = tmp_path / "si1.xlsx"
    _write_sheet(path, _ROWS["WSH"])
    rows, n_category = m.parse_table_rows(str(path))
    assert n_category == 2
    assert [(r.token, r.grade, r.sheet_row, r.heading) for r in rows] == [
        ("GSH2", "-", 10, "Stress response"),
        ("YDL009c", "-", 11, "Stress response"),
        ("YAL001C", "--", 13, "Unknown"),
        ("PPT2", "-", 14, "Unknown"),
        ("PPT2", "-", 15, "Unknown"),
        ("THI3", "--", 16, "Unknown"),
    ]


# ---- The paper's Table 1 ----------------------------------------------------------- #


def test_table_1_parses_to_the_printed_page() -> None:
    """The inline quote parses to the 29 rows typed from the printed page, with the
    five functional-category headings counted.
    """
    assert m.parse_paper_table_1(m._TABLE_1_HTML) == (_TABLE_1_ROWS, 5)
    assert m._TABLE_1.value == _TABLE_1_ROWS
    assert m._TABLE_1.quote == m._TABLE_1_HTML


def _table(*rows: str) -> str:
    header = "<tr><td>Gene name</td><td>Description</td><td>WSH</td><td>SH</td></tr>"
    return "<table>" + header + "".join(rows) + "</table>"


def test_table_1_refuses_a_wrong_header() -> None:
    with pytest.raises(RuntimeError) as info:
        m.parse_paper_table_1("<table><tr><td>Gene</td><td>WSH</td></tr></table>")
    assert str(info.value) == "Table 1: unexpected header row [['Gene', 'WSH']]"


def test_table_1_refuses_an_unknown_cell_naming_token_and_symbols() -> None:
    html = _table("<tr><td>PAN6</td><td>d</td><td>+</td><td>-</td></tr>")
    with pytest.raises(RuntimeError) as info:
        m.parse_paper_table_1(html)
    assert str(info.value) == (
        "Table 1: cell '+' for 'PAN6' is not one of ['(n.i)', '-', '--']"
    )


def test_table_1_refuses_a_row_of_the_wrong_width() -> None:
    html = _table("<tr><td>PAN6</td><td>-</td></tr>")
    with pytest.raises(RuntimeError) as info:
        m.parse_paper_table_1(html)
    assert str(info.value) == "Table 1: a row with 2 cells: ['PAN6', '-']"


def test_table_1_rows_carry_their_position_and_heading() -> None:
    rows, _ = m.parse_paper_table_1_rows(m._TABLE_1_HTML)
    assert [(r.table_row, r.token, r.heading) for r in rows[:4]] == [
        (1, "PAN6", "Vitamin metabolism"),
        (2, "THI2", "Vitamin metabolism"),
        (3, "THI3", "Vitamin metabolism"),
        (4, "FZO1", "Mitochondrial function"),
    ]
    assert (rows[-1].table_row, rows[-1].token) == (29, "RML2")


def test_table_1_maps_n_i_and_skips_headings() -> None:
    html = _table(
        '<tr><td colspan="4">Vitamin metabolism</td></tr>',
        "<tr><td> PAN6 </td><td>d</td><td>--</td><td>(n.i)</td></tr>",
    )
    assert m.parse_paper_table_1(html) == ([("PAN6", "--", "n.i")], 1)


def test_a_sheet_without_the_header_row_refuses_naming_the_file(tmp_path: Path) -> None:
    path = tmp_path / "si1.xlsx"
    _write_sheet(path, _ROWS["WSH"], score_header="Growth inhibition")
    with pytest.raises(RuntimeError) as info:
        m.parse_table(str(path))
    assert str(info.value) == (
        "si1.xlsx: no row carries the 'Gene/ORF name' header in column A and "
        "'Susceptibility level' in column K of the first sheet"
    )


def test_an_unknown_grade_symbol_refuses_naming_file_symbol_and_token(
    tmp_path: Path,
) -> None:
    path = tmp_path / "si1.xlsx"
    _write_sheet(path, [("GSH2", "-"), ("MSN2", "+")])
    with pytest.raises(RuntimeError) as info:
        m.parse_table(str(path))
    assert str(info.value) == (
        "si1.xlsx: grade '+' for 'MSN2' is not one of the symbols ['-', '--']"
    )


def test_a_grade_with_no_token_refuses(tmp_path: Path) -> None:
    path = tmp_path / "si1.xlsx"
    _write_sheet(path, [("GSH2", "-"), (None, "--")])
    with pytest.raises(RuntimeError) as info:
        m.parse_table(str(path))
    assert str(info.value) == "si1.xlsx: a grade '--' sits on a row with no token"


def test_a_refused_sheet_leaves_no_store(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    (root / "raw").mkdir(parents=True)
    _write_sheet(root / "raw" / "si1.xlsx", _ROWS["WSH"])
    _write_sheet(root / "raw" / "si2.xlsx", [("MSN2", "+")])
    with pytest.raises(RuntimeError, match="grade '\\+' for 'MSN2'"):
        m.EnvChemgenPereira2014Dataset(root=str(root))
    assert not (root / "processed" / "lmdb").exists()
    assert not (root / "dropped_records.json").exists()


# ---- Retrieval and pins ----------------------------------------------------------- #

_PAYLOADS = {"WSH": b"wsh-sheet-bytes", "SH": b"sh-sheet-bytes"}


def _pinned_specs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The two specs with each pin replaced by its synthetic payload's digest."""
    specs = [
        {**spec, "sha256": hashlib.sha256(_PAYLOADS[spec["medium"]]).hexdigest()}
        for spec in m._TABLE_SPECS
    ]
    monkeypatch.setattr(m, "_TABLE_SPECS", specs)
    return specs


class _Response:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def _bare(root: Path) -> m.EnvChemgenPereira2014Dataset:
    dataset = m.EnvChemgenPereira2014Dataset.__new__(m.EnvChemgenPereira2014Dataset)
    dataset.root = str(root)
    return dataset


def test_download_takes_the_mirror_first_then_the_esm_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Table S1 is in the mirror (copied, no request); Table S2 is not, so ``MOESM2``
    is fetched from the Springer ESM CDN; a second call finds both and requests nothing.
    """
    specs = _pinned_specs(monkeypatch)
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    si = data_root / "torchcell-raw" / m.CITATION_KEY / "si"
    si.mkdir(parents=True)
    (si / "si1.xlsx").write_bytes(_PAYLOADS["WSH"])
    calls: list[tuple[str, str | None, int]] = []

    def urlopen(req: Any, timeout: int) -> _Response:
        calls.append((req.full_url, req.get_header("User-agent"), timeout))
        return _Response(_PAYLOADS["SH"])

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    dataset = _bare(tmp_path / "ds")
    dataset.download()
    dataset.download()
    assert calls == [
        (
            "https://static-content.springer.com/esm/art%3A10.1007%2Fs10295-014-1519-z"
            "/MediaObjects/10295_2014_1519_MOESM2_ESM.xlsx",
            "Mozilla/5.0",
            180,
        )
    ]
    raw = tmp_path / "ds" / "raw"
    assert {
        spec["medium"]: (raw / spec["filename"]).read_bytes() for spec in specs
    } == _PAYLOADS


def test_download_refuses_an_esm_payload_off_the_pin_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pinned_specs(monkeypatch)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda req, timeout: _Response(b"not the sheet")
    )
    dataset = _bare(tmp_path / "ds")
    with pytest.raises(RawSha256MismatchError):
        dataset.download()
    assert list((tmp_path / "ds" / "raw").iterdir()) == []


def test_a_raw_file_off_the_pin_is_refused_at_build_time(
    off_pin_raw: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    staged = off_pin_raw(m, [spec["filename"] for spec in m._TABLE_SPECS])
    raw = staged.root / "raw" / "si1.xlsx"
    with pytest.raises(RawSha256MismatchError) as info:
        m.EnvChemgenPereira2014Dataset(root=str(staged.root))
    assert str(info.value) == (
        f"sha256 mismatch for {raw}: expected "
        "c2f9673aa36a97735599b7dd193c3605b3fc7a503bc78dcc5439a219743f6eee, "
        f"observed {staged.observed}"
    )
    assert list((staged.root / "processed").iterdir()) == []


def test_raw_mirror_dir_prefers_the_argument_then_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_ROOT", "/env/root")
    key = "pereiraGenomewideScreeningSaccharomyces2014"
    assert m.raw_mirror_dir("/given") == f"/given/torchcell-raw/{key}"
    assert m.raw_mirror_dir() == f"/env/root/torchcell-raw/{key}"


# ---- The released files (run with --data) ----------------------------------------- #


@pytest.mark.data
def test_released_tables_hold_457_rows_and_table_1_58_cells() -> None:
    """The pinned sheets: 241 WSH + 216 SH scored rows, 20 and 19 headings, and the
    grades the paper's Fig. 1 and Table 1 print for named mutants (VPS16 ``--``; GIM3
    and ALF1 ``-`` on WSH; PAN6 ``-`` and THI2 ``--`` on WSH only; THI3 ``--`` on WSH
    and ``-`` on SH).
    """
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    tables: dict[str, list[tuple[str, str]]] = {}
    for spec in m._TABLE_SPECS:
        path = Path(m.raw_mirror_dir(data_root)) / "si" / spec["filename"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
        scored, n_category = m.parse_table(str(path))
        assert n_category == {"WSH": 20, "SH": 19}[spec["medium"]]
        tables[spec["medium"]] = scored
    wsh, sh = tables["WSH"], tables["SH"]
    assert (len(wsh), len(sh)) == (241, 216)
    assert [sum(s == g for _, s in wsh) for g in ("-", "--")] == [199, 42]
    assert [sum(s == g for _, s in sh) for g in ("-", "--")] == [183, 33]
    assert (len({t for t, _ in wsh}), len({t for t, _ in sh})) == (240, 215)
    assert wsh[0] == ("GSH2", "-") and wsh[-1] == ("YAF9", "-")
    assert sh[0] == ("HSP12", "-") and sh[-1] == ("YPR099c", "-")
    wsh_grades = dict(wsh)
    sh_grades = dict(sh)
    assert [wsh_grades[g] for g in ("VPS16", "GIM3", "ALF1", "PAN6", "THI2")] == [
        "--",
        "-",
        "-",
        "-",
        "--",
    ]
    assert (wsh_grades["THI3"], sh_grades["THI3"]) == ("--", "-")
    assert "PAN6" not in sh_grades and "THI2" not in sh_grades
    assert [s for t, s in wsh if t == "PPT2"] == ["-", "-"]
    assert [s for t, s in sh if t == "PPT2"] == ["-", "-"]
    assert sum(bool(m._SYSTEMATIC_RE.match(t)) for t, _ in wsh + sh) == 13
    paper = Path(data_root) / "torchcell-library" / m.CITATION_KEY / "paper.md"
    text = paper.read_text()
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == m._PAPER_MD_SHA256
    for name, value in vars(m).items():
        if isinstance(value, SourcedValue):
            assert value.quote is not None and value.quote in text, name
    # Table 1 against the released sheets: 45 cells repeat a sheet row, 9 n.i calls
    # name a mutant the sheet does not list, and four cells disagree.
    sheets = {"WSH": wsh, "SH": sh}
    repeats, absent_n_i, disagree = 0, 0, []
    for token, *grades in _TABLE_1_ROWS:
        for medium, grade in zip(("WSH", "SH"), grades, strict=True):
            listed = [s for t, s in sheets[medium] if t == token]
            if grade == "n.i" and not listed:
                absent_n_i += 1
            elif listed and set(listed) == {grade}:
                repeats += 1
            else:
                disagree.append((medium, token, grade, listed))
    assert (repeats, absent_n_i) == (45, 9)
    assert disagree == [
        ("WSH", "PPT2", "n.i", ["-", "-"]),
        ("WSH", "SSQ1", "n.i", ["-"]),
        ("SH", "BUD21", "n.i", ["-"]),
        ("SH", "RPL13B", "-", []),
    ]


@pytest.mark.data
def test_the_released_ppt2_pairs_are_equal_in_every_cell_but_the_heading() -> None:
    """The evidence behind the declared count of 2 (``EXPECTED_CONTENT_ID_COLLISIONS``).

    Across both pinned sheets, the scored rows that are equal in EVERY cell A:W form
    exactly two pairs, both PPT2: Table S1 rows 117 and 141, Table S2 rows 110 and 134.
    No cell outside A, B and K holds a value anywhere. The pairs differ only in the
    category heading above them, which the paper assigns to the gene after the screen
    and counts PPT2 under twice ("intracellular trafficking (34 genes)").
    """
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    pairs: dict[str, list[tuple[int, str]]] = {}
    trafficking_rows = {}
    for spec in m._TABLE_SPECS:
        path = Path(m.raw_mirror_dir(data_root)) / "si" / spec["filename"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
        workbook = openpyxl.load_workbook(path, read_only=True)
        sheet = workbook[workbook.sheetnames[0]]
        rows = [
            (number, tuple(row) + (None,) * (23 - len(row)))
            for number, row in enumerate(sheet.iter_rows(values_only=True), start=1)
        ]
        workbook.close()
        assert all(
            value is None
            for _, row in rows
            for column, value in enumerate(row)
            if column not in (0, 1, m._SCORE_COL)
        )
        header = next(n for n, row in rows if row[0] == m._GENE_HEADER)
        heading = ""
        by_cells: dict[tuple[Any, ...], list[tuple[int, str]]] = {}
        per_heading: dict[str, int] = {}
        for number, row in rows[header:]:
            if row[0] is not None and row[m._SCORE_COL] is None:
                heading = str(row[0])
                continue
            if row[m._SCORE_COL] is None:
                continue
            by_cells.setdefault(row, []).append((number, heading))
            per_heading[heading] = per_heading.get(heading, 0) + 1
        repeated = [group for group in by_cells.values() if len(group) > 1]
        assert len(repeated) == 1
        (pair,) = repeated
        (cells,) = [row for row, group in by_cells.items() if group is pair]
        assert cells[0] == "PPT2" and cells[m._SCORE_COL] == "-"
        pairs[spec["medium"]] = pair
        trafficking_rows[spec["medium"]] = per_heading[
            "Intracellular traficking and protein sorting"
        ]
    headings = [
        "Mitochondrial function",
        "Intracellular traficking and protein sorting",
    ]
    assert pairs == {
        "WSH": list(zip([117, 141], headings, strict=True)),
        "SH": list(zip([110, 134], headings, strict=True)),
    }
    # One extra stored record per pair: the number the build preflight declares.
    assert sum(len(pair) - 1 for pair in pairs.values()) == 2
    text = (
        Path(data_root) / "torchcell-library" / m.CITATION_KEY / "paper.md"
    ).read_text()
    for quote in (
        "were assigned to determined functional groups using the GOToolBox tool",
        "Table S1 (Additional File 1, Supplementary Material) was put together, in "
        "which the 242 genes were grouped according to their biological functions",
        "intracellular trafficking (34 genes)",
    ):
        assert quote in text
    assert trafficking_rows["WSH"] == 34
    assert [row[0] for row in _TABLE_1_ROWS].count("PPT2") == 1


@pytest.mark.data
def test_the_rule_drops_exactly_the_two_released_ppt2_reprints() -> None:
    """``split_printed_twice`` over the pinned sheets drops Table S1 row 141 and Table
    S2 row 134 (PPT2 ``-`` under "Intracellular traficking and protein sorting"),
    each against its "Mitochondrial function" printing: 457 scored rows, 455 records.
    ``split_table_1_reprints`` then drops 45 of Table 1's 58 cells (26 WSH, 19 SH) and
    keeps the twelve ``n.i`` calls. Ignoring letter case adds exactly one match that exact
    comparison misses (RPL13B ``-`` on SH against Table S2 row 156, ``RPL13b``). 467
    records.
    """
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    dropped: list[m.PrintedTwice] = []
    n_kept = 0
    kept_by_medium = {}
    for spec in m._TABLE_SPECS:
        path = Path(m.raw_mirror_dir(data_root)) / "si" / spec["filename"]
        rows, _ = m.parse_table_rows(str(path))
        kept, gone = m.split_printed_twice(
            rows, spec["table"], spec["medium"], spec["filename"]
        )
        n_kept += len(kept)
        dropped.extend(gone)
        kept_by_medium[spec["medium"]] = (spec["table"], kept)
    assert n_kept == 455
    assert [
        (d.filename, d.row, d.token, d.grade, d.heading, d.duplicates_sheet_row)
        for d in dropped
    ] == [
        ("si1.xlsx", 141, "PPT2", "-", _TRAFFICKING, 117),
        ("si2.xlsx", 134, "PPT2", "-", _TRAFFICKING, 110),
    ]
    assert {d.duplicates_heading for d in dropped} == {"Mitochondrial function"}
    table_1, _ = m.parse_paper_table_1_rows(m._TABLE_1_HTML)
    table_1_kept: list[tuple[str, str, str]] = []
    n_reprints = {}
    table_1_reprints: list[m.PrintedTwice] = []
    for medium in ("WSH", "SH"):
        sheet_table, kept = kept_by_medium[medium]
        column, reprints = m.split_table_1_reprints(table_1, medium, kept, sheet_table)
        table_1_kept.extend((medium, token, grade) for token, grade in column)
        n_reprints[medium] = len(reprints)
        table_1_reprints.extend(reprints)
    assert n_reprints == {"WSH": 26, "SH": 20}
    assert [c for c in table_1_kept if c[2] != "n.i"] == []
    assert len(table_1_kept) == 12
    assert [
        (r.medium, r.token, r.duplicates_sheet_row)
        for r in table_1_reprints
        if "letter case" in r.reason
    ] == [("SH", "RPL13B", 156)]
    assert n_kept + len(table_1_kept) == 467


_TRAFFICKING = "Intracellular traficking and protein sorting"
