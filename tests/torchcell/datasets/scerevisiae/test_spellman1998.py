# tests/torchcell/datasets/scerevisiae/test_spellman1998.py
# [[tests.torchcell.datasets.scerevisiae.test_spellman1998]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_spellman1998.py
"""Spellman 1998 loader: SOFT reader, title parsing, schema objects, build and pins.

The build tests run on synthetic family SOFT files that carry the 60 released sample
accessions, titles, platforms and channel names verbatim over four spots; the data
tests read the real pinned mirror.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import pytest

import torchcell.datasets.scerevisiae.spellman1998 as sp
from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    EnvironmentPhysicalPerturbation,
    EukaryoticStrainBackground,
    MarkerDeletionPerturbation,
    MatingType,
    NamedAllelePerturbation,
    PhysicalFactor,
    StrainReferenceGenome,
    Temperature,
)
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason

#: Every released array: accession, title, platform, channel 1, channel 2 and the
#: count of non-empty VALUE cells in the pinned file, in release order.
_SAMPLES: dict[sp.SeriesKey, tuple[tuple[str, str, str, str, str, int], ...]] = {
    "alpha_factor": (
        (
            "GSM852",
            "alpha factor release sample026",
            "GPL60",
            "asynchrnous control (prep3)",
            "26",
            6958,
        ),
        (
            "GSM853",
            "alpha factor release sample024",
            "GPL60",
            "asynchronous",
            "control",
            7037,
        ),
        (
            "GSM858",
            "alpha factor release sample020",
            "GPL59",
            "asynchrnous control (prep3)",
            "20",
            6921,
        ),
        (
            "GSM859",
            "alpha factor release sample030",
            "GPL59",
            "asynchronous control",
            "30",
            7006,
        ),
        (
            "GSM860",
            "alpha factor release sample028",
            "GPL59",
            "asynchronous control",
            "28",
            6990,
        ),
        (
            "GSM861",
            "alpha factor release sample023",
            "GPL59",
            "asynchronous control",
            "23",
            7298,
        ),
        (
            "GSM862",
            "alpha factor release sample025",
            "GPL59",
            "asynchronous control",
            "25",
            7431,
        ),
        (
            "GSM863",
            "alpha factor release sample014",
            "GPL59",
            "asynchronous control",
            "14",
            7317,
        ),
        (
            "GSM902",
            "alpha factor release sample021",
            "GPL59",
            "asynchronous control",
            "21",
            7189,
        ),
        (
            "GSM920",
            "alpha factor release sample016",
            "GPL59",
            "asynchronous control (prep3)",
            "16",
            7222,
        ),
        (
            "GSM921",
            "alpha factor release sample015",
            "GPL59",
            "asynchronous control",
            "15",
            7263,
        ),
        (
            "GSM922",
            "alpha factor release sample018",
            "GPL59",
            "asynchronous control (prep3)",
            "18",
            7260,
        ),
        (
            "GSM923",
            "alpha factor release sample027",
            "GPL59",
            "asynchronous control",
            "27",
            7163,
        ),
        (
            "GSM924",
            "alpha factor release sample029",
            "GPL59",
            "asynchronous control (prep3)",
            "29",
            7301,
        ),
        (
            "GSM931",
            "alpha factor release sample022",
            "GPL59",
            "asynchrnous control (prep3)",
            "22",
            6891,
        ),
        (
            "GSM980",
            "alpha factor release sample013",
            "GPL59",
            "asynchronous control",
            "13",
            7325,
        ),
        (
            "GSM988",
            "alpha factor release sample017",
            "GPL59",
            "asynchronous control",
            "17",
            7336,
        ),
        (
            "GSM989",
            "alpha factor release sample019",
            "GPL59",
            "asynchronous control",
            "19",
            7468,
        ),
    ),
    "cdc15": (
        ("GSM896", "cdc15 030 min", "GPL62", "asynchronous", "030 min", 7495),
        ("GSM897", "cdc15 170 min", "GPL62", "asynchronous", "170 min", 7136),
        ("GSM898", "cdc15 150 min", "GPL62", "asynchronous", "150 min", 6621),
        ("GSM900", "cdc15 130 min", "GPL62", "asynchronous", "130 min", 7333),
        ("GSM901", "cdc15 290 min", "GPL62", "Asynchronous Control", "290 min", 7416),
        ("GSM909", "cdc15 210 min", "GPL62", "asynchronous", "210 min", 7252),
        ("GSM911", "cdc15 110 min", "GPL62", "asynchronous", "110 min", 7242),
        ("GSM1026", "cdc 15 010 min", "GPL62", "asynchronous", "010 min", 7267),
        ("GSM1028", "cdc15 050 min", "GPL62", "asynchronous", "050 min", 7549),
        ("GSM1031", "cdc15 070 min", "GPL62", "asynchronous", "070 min", 7424),
        ("GSM1036", "cdc15 090 min", "GPL62", "asynchronous", "090 min", 7481),
        ("GSM1056", "cdc15 160 min repeat", "GPL62", "asynchronous", "160 min", 5816),
        ("GSM1062", "cdc15 190 min", "GPL62", "asynchronous", "190 min", 7353),
        ("GSM1072", "cdc15 250 min", "GPL62", "asynchronous", "250 min", 7529),
        ("GSM1079", "cdc15 270 min", "GPL62", "asynchronous", "270 min", 7705),
        ("GSM1086", "cdc15 100 min", "GPL62", "asynchronous", "100 min", 7525),
        ("GSM1091", "cdc15 120 min", "GPL62", "asynchronous", "120 min", 7368),
        ("GSM1092", "cdc15 140 min", "GPL62", "asynchronous", "140 min", 7530),
        ("GSM1095", "cdc15 160 min", "GPL62", "asynchronous", "160 min", 7590),
        ("GSM1096", "cdc15 180 min", "GPL62", "asynchronous", "180 min", 7386),
        ("GSM1097", "cdc15 200 min", "GPL62", "asynchronous", "200 min", 7181),
        ("GSM1098", "cdc15 230 min", "GPL62", "asynchronous", "230 min", 7373),
        ("GSM1099", "cdc15 240 min", "GPL62", "asynchronous", "240 min", 7044),
        ("GSM1108", "cdc15 080 min", "GPL62", "Asynchronous", "80 minutes", 8688),
        ("GSM1109", "cdc15 220 min", "GPL62", "Asynchromous", "220 minutes", 8792),
    ),
    "elutriation": (
        (
            "GSM903",
            "Elutriation2:Sample2:Time5.5hrs",
            "GPL59",
            "Ref Pool",
            "2.2.12",
            7426,
        ),
        (
            "GSM906",
            "Elutriation2:Sample2:Time6.0hrs",
            "GPL59",
            "Ref Pool",
            "2.2.13",
            7343,
        ),
        (
            "GSM910",
            "Elutriation2:Sample2:Time1.0hrs",
            "GPL59",
            "Ref Pool",
            "2.2.3",
            7387,
        ),
        (
            "GSM940",
            "Elutriation2:Sample2:Time0.0hrs",
            "GPL59",
            "Ref Pool",
            "2.2.1",
            7425,
        ),
        (
            "GSM942",
            "Elutriation2:Sample2:Time0.5hrs",
            "GPL59",
            "Ref Pool",
            "2.2.2",
            7401,
        ),
        (
            "GSM969",
            "Elutriation2:Sample2:Time1.5hrs",
            "GPL59",
            "Ref Pool",
            "2.2.4",
            7414,
        ),
        (
            "GSM970",
            "Elutriation2:Sample2:Time2.0hrs",
            "GPL59",
            "Ref Pool",
            "2.2.5",
            7476,
        ),
        (
            "GSM973",
            "Elutriation2:Sample2:Time2.5hrs",
            "GPL59",
            "Ref Pool",
            "2.2.6",
            7440,
        ),
        (
            "GSM974",
            "Elutriation2:Sample2:Time3.0hrs",
            "GPL59",
            "Ref Pool",
            "2.2.7",
            7464,
        ),
        (
            "GSM975",
            "Elutriation2:Sample2:Time3.5hrs",
            "GPL59",
            "Ref Pool",
            "2.2.8",
            7474,
        ),
        (
            "GSM976",
            "Elutriation2:Sample2:Time4.0hrs",
            "GPL59",
            "Ref Pool",
            "2.2.9",
            7413,
        ),
        (
            "GSM977",
            "Elutriation2:Sample2:Time5.0hrs",
            "GPL59",
            "Ref Pool",
            "2.2.11",
            7462,
        ),
        (
            "GSM984",
            "Elutriation2:Sample2:Time4.5hrs",
            "GPL59",
            "Ref Pool",
            "2.2.10",
            7474,
        ),
        (
            "GSM985",
            "Elutriation2:Sample2:Time6.5hrs",
            "GPL59",
            "Ref Pool",
            "2.2.14",
            7468,
        ),
    ),
    "cyclin": (
        ("GSM899", "CLN3 induction 40 minutes", "GPL61", "CLN3 0", "CLN3 40", 6623),
        (
            "GSM1110",
            "CLB2 induction 40minutes (possible against CLB5 0min)",
            "GPL61",
            "T0",
            "CLB2 40 min",
            7744,
        ),
        ("GSM1111", "CLN3 induction 30 minutes", "GPL61", "CLN3 T0", "CLN3 T30", 7744),
    ),
}

_SERIES_META: dict[sp.SeriesKey, tuple[str, str]] = {
    "alpha_factor": ("GSE22", "Alpha-factor block-release"),
    "cdc15": ("GSE23", "cdc15 block-release"),
    "elutriation": ("GSE24", "Elutriation time course"),
    "cyclin": ("GSE25", "Cyclin overexpression"),
}
_PLATFORM_TITLES = {
    "GPL59": "y744",
    "GPL60": "y744-empties",
    "GPL61": "y80-Paul",
    "GPL62": "y802",
}
_FILTERED = "same as UNF_VALUE but with flagged values removed"
_UNFILTERED = "aka LOG_RAT2N_MEAN, or log2 of ratio of CH2DN_MEAN and CH1DN_MEAN"
#: The three released tables with no UNF_VALUE column.
_NO_UNF_VALUE = {"GSM852", "GSM853", "GSM1110"}
_PLATFORM_ROWS = ("1\tYAL001C\t", "2\tYAL001C\t", "3\t\t3XSSC", "4\tYPR204W\t")
_SYNTHETIC_VALUES: dict[sp.SeriesKey, int] = {
    "alpha_factor": 38,
    "cdc15": 50,
    "elutriation": 28,
    "cyclin": 7,
}


def _first(j: int) -> str:
    """The synthetic VALUE of spot 1 on the ``j``-th released array."""
    return f"{j * 0.01 - 0.5:.2f}"


def _sample_block(j: int, row: tuple[str, str, str, str, str, int]) -> list[str]:
    """One synthetic sample: spot 2 flagged, spot 4 a short row with no value."""
    accession, title, platform, ch1, ch2, _ = row
    lines = [
        f"^SAMPLE = {accession}",
        f"!Sample_title = {title}",
        f"!Sample_source_name_ch1 = {ch1}",
        f"!Sample_source_name_ch2 = {ch2}",
        f"!Sample_platform_id = {platform}",
        "#ID_REF = reference identifier",
    ]
    first = _first(j)
    if accession in _NO_UNF_VALUE:
        lines += [
            f"#VALUE = {_UNFILTERED}",
            "!sample_table_begin",
            "ID_REF\tFLAG\tVALUE",
            f"1\t0\t{first}",
            "2\t-100\t.25",
            "3\t0\t-1.5",
        ]
    else:
        lines += [
            f"#VALUE = {_FILTERED}",
            f"#UNF_VALUE = {_UNFILTERED}",
            "!sample_table_begin",
            "ID_REF\tFLAG\tVALUE\tUNF_VALUE",
            f"1\t0\t{first}\t{first}",
            "2\t-100\t\t.25",
            "3\t0\t-1.5\t-1.5",
        ]
    return [*lines, "4\t0", "!sample_table_end"]


def _series_text(series: sp.SeriesKey, extra: tuple[str, ...] = ()) -> str:
    accession, title = _SERIES_META[series]
    offset = 0
    for key in _SAMPLES:
        if key == series:
            break
        offset += len(_SAMPLES[key])
    lines = [
        "^DATABASE = GeoMiame",
        "!Database_name = Gene Expression Omnibus (GEO)",
        f"^SERIES = {accession}",
        f"!Series_title = {title}",
        f"!Series_geo_accession = {accession}",
        "!Series_summary = Keywords: time-course",
    ]
    for platform in sorted({row[2] for row in _SAMPLES[series]}):
        lines += [
            f"^PLATFORM = {platform}",
            f"!Platform_title = {_PLATFORM_TITLES[platform]}",
            "#ID = unique spot identifier",
            "!platform_table_begin",
            "ID\tORF\tSPOT_ID",
            *_PLATFORM_ROWS,
            "!platform_table_end",
        ]
    for j, row in enumerate(_SAMPLES[series]):
        lines += _sample_block(offset + j, row)
    return "\n".join([*lines, *extra]) + "\n"


def _write_gz(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding=sp.SOFT_ENCODING) as handle:
        handle.write(text)
    return path


def _write_raw(raw: Path) -> None:
    for series, file in sp.SERIES_FILES.items():
        _write_gz(raw / file.name, _series_text(series))


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Size the release-shape constants to the synthetic four-spot release."""
    monkeypatch.setattr(sp, "VALUES_BY_SERIES", _SYNTHETIC_VALUES)
    monkeypatch.setattr(sp, "N_HELD_OUT_VALUES", 7)


def _release(tmp_path: Path) -> dict[sp.SeriesKey, sp.SoftSeries]:
    _write_raw(tmp_path / "raw")
    return sp.read_release(tmp_path / "raw")


# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
def test_the_pinned_shape_adds_up() -> None:
    assert {k: len(v) for k, v in _SAMPLES.items()} == sp.ARRAYS_BY_SERIES
    assert sp.ARRAYS_BY_SERIES == {
        "alpha_factor": 18,
        "cdc15": 25,
        "elutriation": 14,
        "cyclin": 3,
    }
    assert {
        k: sum(row[5] for row in rows) for k, rows in _SAMPLES.items()
    } == sp.VALUES_BY_SERIES
    assert sp.VALUES_BY_SERIES == {
        "alpha_factor": 129_376,
        "cdc15": 185_096,
        "elutriation": 104_067,
        "cyclin": 22_111,
    }
    assert (sp.N_ARRAYS, sp.N_HELD_OUT, sp.N_STORED) == (60, 3, 57)
    assert (sp.N_VALUES, sp.N_HELD_OUT_VALUES, sp.N_STORED_VALUES) == (
        440_650,
        22_111,
        418_539,
    )
    assert [raw.name for raw in sp.RAW_FILES] == [
        "GSE22_family.soft.gz",
        "GSE23_family.soft.gz",
        "GSE24_family.soft.gz",
        "GSE25_family.soft.gz",
    ]
    assert sp.SERIES_FILES["cdc15"].source_url == (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSEnnn/GSE23/soft/GSE23_family.soft.gz"
    )
    assert len(sp.SOURCED_VALUES) == 31


# --------------------------------------------------------------------------- #
# reader
# --------------------------------------------------------------------------- #
def test_read_soft_keeps_every_value_under_its_released_spot(tmp_path: Path) -> None:
    release = _release(tmp_path)
    alpha = release["alpha_factor"]
    assert (alpha.accession, alpha.title) == ("GSE22", "Alpha-factor block-release")
    assert sorted(alpha.platforms) == ["GPL59", "GPL60"]
    platform = alpha.platforms["GPL60"]
    assert platform.title == "y744-empties"
    assert platform.header == ("ID", "ORF", "SPOT_ID")
    assert platform.rows[2] == ("3", "", "3XSSC")
    assert platform.ids == frozenset({"1", "2", "3", "4"})
    assert [s.accession for s in alpha.samples] == [
        r[0] for r in _SAMPLES["alpha_factor"]
    ]

    unfiltered = alpha.samples[0]
    assert unfiltered.model_dump() == {
        "accession": "GSM852",
        "title": "alpha factor release sample026",
        "platform": "GPL60",
        "source_ch1": "asynchrnous control (prep3)",
        "source_ch2": "26",
        "value_definition": _UNFILTERED,
        "n_rows": 4,
        "n_flagged": 1,
        "n_unfiltered_only": 0,
        "values": {"1": -0.5, "2": 0.25, "3": -1.5},
    }
    filtered = alpha.samples[2]
    assert (filtered.accession, filtered.value_definition) == ("GSM858", _FILTERED)
    assert filtered.values == {"1": -0.48, "3": -1.5}
    assert (filtered.n_rows, filtered.n_flagged, filtered.n_unfiltered_only) == (
        4,
        1,
        1,
    )
    assert {
        key: sum(len(s.values) for s in series.samples)
        for key, series in release.items()
    } == _SYNTHETIC_VALUES


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            (
                "^SAMPLE = GSM1",
                "!Sample_title = t",
                "!sample_table_begin",
                "ID_REF\tFLAG\tVALUE",
                "1\t0\t.1",
                "1\t0\t.2",
                "!sample_table_end",
            ),
            "GSM1: ID_REF 1 is released twice",
        ),
        (
            (
                "^SAMPLE = GSM2",
                "!sample_table_begin",
                "ID_REF\tVALUE",
                "1\t.1",
                "!sample_table_end",
            ),
            r"GSM2: sample table header is \['ID_REF', 'VALUE'\]",
        ),
        (
            (
                "^SAMPLE = GSM3",
                "!sample_table_begin",
                "ID_REF\tFLAG\tVALUE",
                "1\t0\t.1",
                "!sample_table_end",
            ),
            r"GSM3: expected one !Sample_title, found \[\]",
        ),
    ],
)
def test_read_soft_refuses_a_table_off_its_shape(
    tmp_path: Path, extra: tuple[str, ...], message: str
) -> None:
    path = _write_gz(tmp_path / "x.soft.gz", _series_text("cyclin", extra))
    with pytest.raises(sp.ReleaseShapeError, match=message):
        sp.read_soft(path)


# --------------------------------------------------------------------------- #
# titles and hold-outs
# --------------------------------------------------------------------------- #
def _sample(accession: str, title: str, platform: str = "GPL59") -> sp.Sample:
    return sp.Sample(
        accession=accession,
        title=title,
        platform=platform,
        source_ch1="asynchronous control",
        source_ch2="x",
        value_definition=_FILTERED,
        n_rows=2,
        n_flagged=0,
        n_unfiltered_only=0,
        values={"1": 0.5, "7": -1.25},
    )


def test_parse_sample_reads_what_the_released_title_states() -> None:
    alpha = sp.parse_sample(
        "alpha_factor", _sample("GSM852", "alpha factor release sample026")
    )
    assert alpha.model_dump() == {
        "series": "alpha_factor",
        "accession": "GSM852",
        "title": "alpha factor release sample026",
        "strain": "DBY8724",
        "hours": None,
        "sample_number": 26,
        "repeat": False,
    }
    spaced = sp.parse_sample("cdc15", _sample("GSM1026", "cdc 15 010 min"))
    assert (spaced.strain, spaced.repeat) == ("cdc15-2", False)
    assert spaced.hours == pytest.approx(10 / 60)
    repeat = sp.parse_sample("cdc15", _sample("GSM1056", "cdc15 160 min repeat"))
    assert repeat.repeat is True
    assert repeat.hours == pytest.approx(160 / 60)
    elutriation = sp.parse_sample(
        "elutriation", _sample("GSM985", "Elutriation2:Sample2:Time6.5hrs")
    )
    assert (elutriation.strain, elutriation.hours, elutriation.sample_number) == (
        "DBY7286",
        6.5,
        None,
    )
    # a title is read only by its own series' rule
    with pytest.raises(
        sp.ReleaseShapeError,
        match="GSM896: no rule reads the alpha_factor title 'cdc15 030 min'",
    ):
        sp.parse_sample("alpha_factor", _sample("GSM896", "cdc15 030 min"))
    with pytest.raises(sp.ReleaseShapeError, match="no rule reads the cyclin title"):
        sp.parse_sample("cyclin", _sample("GSM899", "CLN3 induction 40 minutes"))


def test_every_released_array_is_stored_or_held_out_once() -> None:
    stored = 0
    held: list[str] = []
    for series, rows in _SAMPLES.items():
        for accession, title, platform, _, _, _ in rows:
            sample = _sample(accession, title, platform)
            rule = sp.held_out(sample)
            if rule is None:
                assert sp.parse_sample(series, sample).accession == accession
                stored += 1
            else:
                assert series == "cyclin"
                held.append(accession)
    assert (stored, held) == (57, ["GSM899", "GSM1110", "GSM1111"])
    assert [rule.accession for rule in sp.HELD_OUT] == ["GSM899", "GSM1111", "GSM1110"]
    cln3, _, clb2 = sp.HELD_OUT
    assert cln3.source is sp.STRAIN_31
    assert "state no strain background" in cln3.reason
    assert clb2.source.quote == (
        "!Sample_title = CLB2 induction 40minutes (possible against CLB5 0min)"
    )
    assert "does not state the identity of the reference channel" in clb2.reason
    # a hold-out is tied to the released title, not to the accession alone
    with pytest.raises(
        sp.ReleaseShapeError,
        match="GSM899: held out as 'CLN3 induction 40 minutes', released as 'other'",
    ):
        sp.held_out(_sample("GSM899", "other"))


# --------------------------------------------------------------------------- #
# schema objects
# --------------------------------------------------------------------------- #
def test_environment_of_each_series() -> None:
    alpha = sp.environment("alpha_factor", None)
    assert alpha.media.name == YPD_LIQUID.name
    assert alpha.media.provenance[-2:] == [sp.YEP, sp.ALPHA_CULTURE]
    assert (alpha.temperature, alpha.duration_hours) == (None, None)
    assert [(gap.field, gap.reason) for gap in alpha.provenance_gaps] == [
        ("temperature", ProvenanceGapReason.not_reported_by_primary),
        ("duration_hours", ProvenanceGapReason.deferred_pending_source_review),
    ]
    assert "www.molbiolcell.org" in str(alpha.provenance_gaps[1].note)
    (ph,) = alpha.perturbations
    assert isinstance(ph, EnvironmentPhysicalPerturbation)
    assert ph.factor is PhysicalFactor.ph
    assert ph.magnitude == Concentration(value=5.5, unit=ConcentrationUnit.ph)

    cdc15 = sp.environment("cdc15", 0.5)
    assert cdc15.media.components == YPD_LIQUID.components
    assert cdc15.media.provenance[-1] is sp.CDC15_CULTURE
    assert (cdc15.temperature, cdc15.duration_hours) == (Temperature(value=23.0), 0.5)
    assert (cdc15.perturbations, cdc15.provenance_gaps) == ([], [])
    assert sp.environment("cdc15", None).duration_hours is None

    elutriation = sp.environment("elutriation", 6.5)
    assert elutriation.media.name == "YEP + 2% (v/v) ethanol, liquid"
    assert (elutriation.media.state, elutriation.media.base_medium) == ("liquid", "YP")
    carbon = elutriation.media.components[-1]
    assert (carbon.compound.name, carbon.role.value) == ("ethanol", "carbon_source")
    assert carbon.concentration == Concentration(
        value=2.0, unit=ConcentrationUnit.percent_v_v
    )
    assert len(elutriation.media.components) == len(YPD_LIQUID.components)
    assert elutriation.temperature == Temperature(value=25.0)
    assert elutriation.duration_hours == 6.5
    assert elutriation.aerobicity == "aerobic"

    with pytest.raises(KeyError, match="no environment for series 'cyclin'"):
        sp.environment("cyclin", None)


def test_genotype_and_reference_genome_of_each_strain() -> None:
    assert sp.genotype("DBY7286").perturbations == []
    (bar1,) = sp.genotype("DBY8724").perturbations
    assert isinstance(bar1, MarkerDeletionPerturbation)
    assert (
        bar1.systematic_gene_name,
        bar1.perturbed_gene_name,
        bar1.marker,
        bar1.strain_id,
    ) == ("YIL015W", "BAR1", "URA3", "DBY8724")
    (cdc15,) = sp.genotype("cdc15-2").perturbations
    assert isinstance(cdc15, NamedAllelePerturbation)
    assert (
        cdc15.systematic_gene_name,
        cdc15.perturbed_gene_name,
        cdc15.allele_name,
        cdc15.strain_id,
    ) == ("YAR019C", "CDC15", "cdc15-2", "W303a")
    with pytest.raises(KeyError, match="no genotype mapping for strain 'DBY8725'"):
        sp.genotype("DBY8725")  # type: ignore[arg-type]

    dby8724 = sp.genome_reference("DBY8724")
    assert isinstance(dby8724, StrainReferenceGenome)
    background = dby8724.background
    assert isinstance(background, EukaryoticStrainBackground)
    assert (
        dby8724.strain,
        dby8724.ploidy,
        dby8724.assembly_set,
        dby8724.assembly_accession,
    ) == ("DBY8724", "haploid", "sgd_S288C_R64-4-1_20230830", "GCA_000146045.2")
    assert (
        background.reference_strain,
        background.genotype_statement,
        background.mating_type,
        background.alleles,
    ) == ("S288C", "MATa GAL2 ura3 bar1::URA3", MatingType.a, [])
    assert background.provenance == [sp.STRAIN_DBY8724, sp.BACKGROUNDS]

    dby7286 = sp.genome_reference("DBY7286")
    assert isinstance(dby7286, StrainReferenceGenome)
    assert dby7286.background.genotype_statement == "MATa GAL2 ura3"
    assert dby7286.background.provenance == [
        sp.STRAIN_DBY7286,
        sp.BACKGROUNDS,
        sp.DBY7286_S288C,
    ]

    w303 = sp.genome_reference("cdc15-2")
    assert not isinstance(w303, StrainReferenceGenome)
    assert (w303.species, w303.strain, w303.ploidy, w303.assembly_set) == (
        "Saccharomyces cerevisiae",
        "W303a",
        "haploid",
        "sgd_S288C_R64-4-1_20230830",
    )
    paper = sp.publication()
    assert (paper.doi, paper.doi_url) == (
        "10.1091/mbc.9.12.3273",
        "https://doi.org/10.1091/mbc.9.12.3273",
    )


def test_phenotype_holds_the_release_and_the_reference_the_neutral_zero() -> None:
    sample = _sample("GSM896", "cdc15 030 min", "GPL62")
    spec = sp.parse_sample("cdc15", sample)
    platform = sp.Platform(
        accession="GPL62", title="y802", header=("ID",), rows=(("1",), ("7",))
    )
    measured = sp.phenotype(sample, spec, platform)
    assert dict(measured.expression_log2_ratio) == {"1": 0.5, "7": -1.25}
    assert dict(measured.n_replicates or {}) == {"1": 1, "7": 1}
    assert measured.provenance_gaps == []
    assert measured.measurement_type == (
        "scanalyze_log_rat2n_mean_normalized_log2_ratio_flagged_values_removed"
    )
    assert measured.array_platform == ("y802 (GPL62), spotted yeast ORF DNA microarray")
    assert measured.reference_basis == (
        "asynchronous culture of the same strain, part of the same original culture "
        "grown at 23 C (Cy3); the sample is the culture after a 3.5 h hold at 37 C "
        "and the shift back to 23 C [released GSM896: title 'cdc15 030 min', channel "
        "1 'asynchronous control', channel 2 'x']"
    )
    reference = sp.phenotype(sample, spec, platform, reference=True)
    assert dict(reference.expression_log2_ratio) == {"1": 0.0, "7": 0.0}
    assert reference.reference_basis == measured.reference_basis
    assert sp.MEASUREMENT_TYPES[_UNFILTERED] == (
        "scanalyze_log_rat2n_mean_normalized_log2_ratio"
    )


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _build(root: Path) -> sp.MicroarrayRatioSpellman1998Dataset:
    return sp.MicroarrayRatioSpellman1998Dataset(root=str(root))


def test_process_stores_one_record_per_stored_array(
    synthetic: None, tmp_path: Path, raw_pin_calls: list[Any]
) -> None:
    root = tmp_path / "microarray_ratio_spellman1998"
    _write_raw(root / "raw")
    dataset = _build(root)
    assert len(dataset) == 57
    assert raw_pin_calls[-1] == (
        "spellman1998",
        str(root / "raw"),
        {raw.name: raw.sha256 for raw in sp.RAW_FILES},
    )
    assert dataset.experiment_class.__name__ == "MicroarrayExpressionRatioExperiment"
    assert (
        dataset.reference_class.__name__
        == "MicroarrayExpressionRatioExperimentReference"
    )
    assert dataset.organism.value == "scerevisiae"
    assert dataset.preprocess_raw(None) is None
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()

    records = [dataset[i] for i in range(57)]
    # record 0: GSM852, the alpha-factor table with no UNF_VALUE column
    first = records[0]["experiment"]
    assert [
        (p["systematic_gene_name"], p["marker"])
        for p in first["genotype"]["perturbations"]
    ] == [("YIL015W", "URA3")]
    assert first["environment"]["temperature"] is None
    assert first["environment"]["duration_hours"] is None
    assert [
        (g["field"], g["reason"]) for g in first["environment"]["provenance_gaps"]
    ] == [
        ("temperature", "not_reported_by_primary"),
        ("duration_hours", "deferred_pending_source_review"),
    ]
    assert first["phenotype"]["expression_log2_ratio"] == {
        "1": -0.5,
        "2": 0.25,
        "3": -1.5,
    }
    assert first["phenotype"]["n_replicates"] == {"1": 1, "2": 1, "3": 1}
    assert first["phenotype"]["measurement_type"] == (
        "scanalyze_log_rat2n_mean_normalized_log2_ratio"
    )
    assert first["phenotype"]["array_platform"] == (
        "y744-empties (GPL60), spotted yeast ORF DNA microarray"
    )
    assert first["phenotype"]["reference_basis"].endswith(
        "[released GSM852: title 'alpha factor release sample026', channel 1 "
        "'asynchrnous control (prep3)', channel 2 '26']"
    )
    reference = records[0]["reference"]
    assert reference["genome_reference"]["strain"] == "DBY8724"
    assert reference["genome_reference"]["background"]["genotype_statement"] == (
        "MATa GAL2 ura3 bar1::URA3"
    )
    assert reference["phenotype_reference"]["expression_log2_ratio"] == {
        "1": 0.0,
        "2": 0.0,
        "3": 0.0,
    }
    # record 18: GSM896, the first cdc15 array, 30 min after the shift to 23 C
    cdc15 = records[18]
    assert [
        (p["systematic_gene_name"], p["allele_name"])
        for p in cdc15["experiment"]["genotype"]["perturbations"]
    ] == [("YAR019C", "cdc15-2")]
    assert cdc15["experiment"]["environment"]["temperature"]["value"] == 23.0
    assert cdc15["experiment"]["environment"]["duration_hours"] == 0.5
    assert cdc15["experiment"]["phenotype"]["expression_log2_ratio"] == {
        "1": -0.32,
        "3": -1.5,
    }
    assert cdc15["reference"]["genome_reference"]["strain"] == "W303a"
    assert "background" not in cdc15["reference"]["genome_reference"]
    assert cdc15["reference"]["environment_reference"]["duration_hours"] is None
    assert cdc15["reference"]["environment_reference"]["temperature"]["value"] == 23.0
    # record 56: GSM985, the last elutriation array
    last = records[56]
    assert last["experiment"]["genotype"]["perturbations"] == []
    assert last["experiment"]["environment"]["media"]["name"] == (
        "YEP + 2% (v/v) ethanol, liquid"
    )
    assert last["experiment"]["environment"]["duration_hours"] == 6.5
    assert last["experiment"]["phenotype"]["expression_log2_ratio"] == {
        "1": 0.06,
        "3": -1.5,
    }
    assert last["reference"]["genome_reference"]["strain"] == "DBY7286"
    assert all(r["publication"]["doi"] == "10.1091/mbc.9.12.3273" for r in records)
    # the two cdc15 160 min arrays are two records
    twins = [
        r["experiment"]["phenotype"]["reference_basis"]
        for r in records
        if r["experiment"]["environment"]["duration_hours"] == pytest.approx(160 / 60)
    ]
    assert len(twins) == 2 and len(set(twins)) == 2

    accounting = json.loads(
        (root / "preprocess" / "release_accounting.json").read_text()
    )
    arrays = accounting.pop("arrays")
    held = accounting.pop("held_out")
    assert accounting == {
        "citation_key": sp.CITATION_KEY,
        "release": {raw.relpath: raw.sha256 for raw in sp.RAW_FILES},
        "arrays_released": 60,
        "spot_rows_released": 240,
        "values_released": 123,
        "records_stored": 57,
        "values_stored": 116,
        "arrays_held_out": 3,
        "values_held_out": 7,
        "flagged_spots": 60,
        "unfiltered_values_without_a_value": 57,
        "flag_removal_quote": sp.FLAG_REMOVAL.quote,
        "arrays_by_series": sp.ARRAYS_BY_SERIES,
    }
    assert [(h["accession"], h["values"]) for h in held] == [
        ("GSM899", 2),
        ("GSM1110", 3),
        ("GSM1111", 2),
    ]
    assert held[1]["quote"] == sp.GEO_CLB2_TITLE.quote
    assert [a["record"] for a in arrays] == list(range(57))
    assert arrays[0] == {
        "record": 0,
        "platform": "GPL60",
        "spot_rows": 4,
        "values": 3,
        "flagged_spots": 1,
        "unfiltered_values_without_a_value": 0,
        "channel_1": "asynchrnous control (prep3)",
        "channel_2": "26",
        "value_definition": _UNFILTERED,
        "series": "alpha_factor",
        "accession": "GSM852",
        "title": "alpha factor release sample026",
        "strain": "DBY8724",
        "hours": None,
        "sample_number": 26,
        "repeat": False,
    }
    assert sorted(p.name for p in (root / "preprocess").glob("platform_*.tsv")) == [
        "platform_GPL59.tsv",
        "platform_GPL60.tsv",
        "platform_GPL61.tsv",
        "platform_GPL62.tsv",
    ]
    assert (root / "preprocess" / "platform_GPL62.tsv").read_text() == (
        "ID\tORF\tSPOT_ID\n" + "\n".join(_PLATFORM_ROWS) + "\n"
    )


def test_check_shape_refuses_a_release_off_the_pinned_counts(
    synthetic: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _release(tmp_path)
    sp.check_shape(release)

    cyclin = release["cyclin"]
    empty = cyclin.samples[1].model_copy(update={"values": {}})
    unknown = cyclin.samples[1].model_copy(
        update={"values": {"1": 0.1, "3": 0.2, "9": 0.3}}
    )
    for swapped, message in (
        (empty, "release shape .* is off: .*'values by series'.*'held-out values'"),
        (unknown, "GSM1110: 1 ID_REF not on GPL61"),
    ):
        samples = (cyclin.samples[0], swapped, cyclin.samples[2])
        broken = {**release, "cyclin": cyclin.model_copy(update={"samples": samples})}
        with pytest.raises(sp.ReleaseShapeError, match=message):
            sp.check_shape(broken)

    # an array with no value at all is refused even when the totals are sized to it
    monkeypatch.setattr(sp, "VALUES_BY_SERIES", {**_SYNTHETIC_VALUES, "cyclin": 4})
    monkeypatch.setattr(sp, "N_HELD_OUT_VALUES", 4)
    samples = (cyclin.samples[0], empty, cyclin.samples[2])
    broken = {**release, "cyclin": cyclin.model_copy(update={"samples": samples})}
    with pytest.raises(sp.ReleaseShapeError, match="GSM1110: no released value"):
        sp.check_shape(broken)

    monkeypatch.setattr(sp, "ARRAYS_BY_SERIES", {**sp.ARRAYS_BY_SERIES, "cdc15": 24})
    with pytest.raises(sp.ReleaseShapeError, match="'arrays by series'"):
        sp.check_shape(release)


# --------------------------------------------------------------------------- #
# raw mirror
# --------------------------------------------------------------------------- #
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _staged_mirror(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic raw mirror with its manifest, and the module pins moved onto it."""
    mirror = data_root / sp.RAW_DIR_REL
    _write_raw(mirror / "data")
    staged = {
        series: raw.model_copy(update={"sha256": _sha(mirror / raw.relpath)})
        for series, raw in sp.SERIES_FILES.items()
    }
    monkeypatch.setattr(sp, "SERIES_FILES", staged)
    monkeypatch.setattr(sp, "RAW_FILES", tuple(staged.values()))
    manifest = Manifest(
        citation_key=sp.CITATION_KEY,
        doi=sp.DOI,
        title=sp.TITLE,
        files=[
            ArtifactRecord(
                path=raw.relpath,
                role=raw.role,
                bytes=(mirror / raw.relpath).stat().st_size,
                sha256=raw.sha256,
                source=raw.source_url,
            )
            for raw in staged.values()
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))


def test_download_links_the_pinned_files_and_refuses_a_manifest_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _staged_mirror(data_root, monkeypatch)
    assert sp.raw_mirror_dir() == data_root / sp.RAW_DIR_REL
    with pytest.raises(KeyError, match="data/absent.gz is not in the raw-mirror"):
        sp.manifest_sha256(sp.load_manifest(), "data/absent.gz")

    cls = sp.MicroarrayRatioSpellman1998Dataset
    dataset = cls.__new__(cls)
    dataset.root = str(tmp_path / "store")
    assert dataset.raw_file_names == [
        "GSE22_family.soft.gz",
        "GSE23_family.soft.gz",
        "GSE24_family.soft.gz",
        "GSE25_family.soft.gz",
    ]
    cls.download(dataset)
    raw = tmp_path / "store" / "raw"
    assert sorted(os.listdir(raw)) == dataset.raw_file_names
    first = sp.RAW_FILES[0]
    assert os.readlink(raw / first.name) == str(
        data_root / sp.RAW_DIR_REL / first.relpath
    )

    last = sp.RAW_FILES[-1]
    (data_root / sp.RAW_DIR_REL / last.relpath).rename(tmp_path / "moved.gz")
    (raw / last.name).unlink()
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        cls.download(dataset)

    monkeypatch.setattr(
        sp, "RAW_FILES", (first.model_copy(update={"sha256": "0" * 64}),)
    )
    with pytest.raises(ManifestPinMismatchError):
        cls.download(dataset)


def test_main_builds_under_data_root_and_prints_the_accounting(
    synthetic: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    _write_raw(tmp_path / sp.DATASET_ROOT / "raw")
    sp.main()
    out = capsys.readouterr().out
    assert "len = 57" in out
    assert "'records_stored': 57" in out
    assert "'arrays_held_out': 3" in out


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def _staged_quotes(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic paper.md and Hose 2015 paper.md, and one quote pinned onto each
    and onto a staged family SOFT file.
    """
    library = data_root / sp.LIBRARY_ROOT_REL
    paper = library / sp.CITATION_KEY / sp.PAPER_MD
    hose = library / sp.HOSE2015 / sp.PAPER_MD
    for path, text in (
        (paper, "| DBY7286 | MATa GAL2 ura3 | This study |\n"),
        (hose, "the S288c-derived DBY7286\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    soft = sp.SERIES_FILES["cdc15"]
    monkeypatch.setattr(
        sp,
        "SOURCED_VALUES",
        (
            sp._sv("DBY7286", "| DBY7286 |", sha=_sha(paper)),
            sp._sv("S288C", "S288c-derived", sha=_sha(hose), key=sp.HOSE2015),
            sp._sv(
                1,
                "#ID = unique spot identifier",
                uri=f"{sp.RAW_DIR_REL}/{soft.relpath}",
                sha=soft.sha256,
            ),
        ),
    )
    return paper


def test_verify_build_rereads_the_release_and_the_quotes(
    synthetic: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    _staged_mirror(data_root, monkeypatch)
    paper = _staged_quotes(data_root, monkeypatch)
    root = data_root / sp.DATASET_ROOT
    _write_raw(root / "raw")
    assert len(_build(root)) == 57

    monkeypatch.setenv("DATA_ROOT", str(data_root))
    report = sp.verify_build(str(root))
    assert report.dataset_name == "microarray_ratio_spellman1998"
    assert report.provenance == sp.VERIFICATION_PROVENANCE
    assert [(r.name, r.passed) for r in report.results] == [
        ("structural", True),
        ("count", True),
        ("ratio_finite", True),
        ("reference_keys_match_experiment", True),
        ("reference_ratio_zero", True),
        ("released_ratio_fidelity", True),
        ("sourced_value_audit", True),
    ]
    by_name = {r.name: r for r in report.results}
    assert by_name["released_ratio_fidelity"].details == {
        "n_released_arrays": 57,
        "n_released_values": 116,
        "n_stored_records": 57,
        "released_not_stored": 0,
        "stored_not_released": 0,
    }
    assert by_name["sourced_value_audit"].details == {"n_sourced": 3, "failed": []}

    # a quote that is not in its pinned file fails the audit, by value
    monkeypatch.setattr(
        sp,
        "SOURCED_VALUES",
        (*sp.SOURCED_VALUES, sp._sv("W303", "derived from W303", sha=_sha(paper))),
    )
    audit = sp.verify_build(str(root), str(data_root)).results[-1]
    assert (audit.passed, audit.details) == (
        False,
        {"n_sourced": 4, "failed": ["W303"]},
    )
    assert audit.message == "1/4 quotes not in their file"

    # a quoted file off its pin is refused
    paper.write_text("edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="paper.md: sha256 .* pinned"):
        sp.verify_build(str(root), str(data_root))

    # so is a family SOFT file off its pin
    monkeypatch.setattr(
        sp, "RAW_FILES", (sp.RAW_FILES[0].model_copy(update={"sha256": "0" * 64}),)
    )
    with pytest.raises(ValueError, match="data/GSE22_family.soft.gz: sha256"):
        sp.verify_build(str(root), str(data_root))


# --------------------------------------------------------------------------- #
# the real mirrors
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_RAW = osp.join(_data_root(), sp.RAW_DIR_REL)
_LIBRARY = osp.join(_data_root(), sp.LIBRARY_ROOT_REL, sp.CITATION_KEY)


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_RAW, "manifest.json")),
    reason="Spellman 1998 raw mirror not on disk",
)
def test_the_release_is_the_pinned_family_soft_files() -> None:
    manifest = sp.load_manifest(_data_root())
    for raw in sp.RAW_FILES:
        assert sp.manifest_sha256(manifest, raw.relpath) == raw.sha256
        assert _sha(Path(_RAW) / raw.relpath) == raw.sha256
    release = sp.read_release(Path(_RAW) / "data")
    sp.check_shape(release)
    assert {
        key: (series.accession, series.title) for key, series in release.items()
    } == _SERIES_META
    assert {
        key: tuple(
            (
                s.accession,
                s.title,
                s.platform,
                s.source_ch1,
                s.source_ch2,
                len(s.values),
            )
            for s in series.samples
        )
        for key, series in release.items()
    } == _SAMPLES
    assert {
        (p.accession, p.title, len(p.rows))
        for series in release.values()
        for p in series.platforms.values()
    } == {
        ("GPL59", "y744", 7680),
        ("GPL60", "y744-empties", 7680),
        ("GPL61", "y80-Paul", 7744),
        ("GPL62", "y802", 8832),
    }
    samples = [s for series in release.values() for s in series.samples]
    assert sum(s.n_rows for s in samples) == 489_792
    assert sum(len(s.values) for s in samples) == sp.N_VALUES == 440_650
    assert sum(s.n_flagged for s in samples) == 7_690
    assert sum(s.n_unfiltered_only for s in samples) == 5_788
    assert {s.accession for s in samples if s.value_definition == _UNFILTERED} == (
        _NO_UNF_VALUE
    )
    stored = sp.stored_arrays(release)
    assert len(stored) == sp.N_STORED == 57
    assert sum(len(s.values) for s, _, _ in stored) == sp.N_STORED_VALUES == 418_539
    # named records, against the released bytes
    by_accession = {s.accession: s for s in samples}
    first = by_accession["GSM852"]
    assert (first.values["1"], first.values["2"], first.values["7727"]) == (
        0.523,
        0.35,
        0.113,
    )
    assert (first.n_rows, first.n_flagged) == (7680, 117)
    assert "1" not in by_accession["GSM989"].values
    # CLN2 (YPL256C) is spot 1665 of GPL62 and rises through the cdc15 release
    gpl62 = release["cdc15"].platforms["GPL62"]
    orf = gpl62.header.index("ORF")
    assert [row[0] for row in gpl62.rows if row[orf] == "YPL256C"] == ["1665"]
    assert [
        by_accession[a].values["1665"] for a in ("GSM1026", "GSM1031", "GSM1095")
    ] == [-0.472, 0.5, 1.947]
    assert by_accession["GSM1056"].values["1665"] == 5.318
    assert by_accession["GSM985"].values["1497"] == 0.789
    times = sorted(
        round(spec.hours * 60)
        for _, spec, _ in stored
        if spec.series == "cdc15" and spec.hours is not None
    )
    assert times == [
        10, 30, 50, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 160, 170, 180,
        190, 200, 210, 220, 230, 240, 250, 270, 290,
    ]  # fmt: skip
    assert sorted(
        spec.sample_number for _, spec, _ in stored if spec.sample_number is not None
    ) == list(range(13, 31))


@pytest.mark.data
@pytest.mark.skipif(
    not (osp.isdir(_LIBRARY) and osp.isfile(osp.join(_RAW, "manifest.json"))),
    reason="Spellman 1998 mirrors not on disk",
)
def test_every_quote_reads_from_its_pinned_mirror_file() -> None:
    assert _sha(Path(_LIBRARY, sp.PAPER_MD)) == sp.PAPER_MD_SHA256
    assert "250 –300 rpm" in sp.SHAKING.quote
    for sv in sp.SOURCED_VALUES:
        assert sv.quote in sp.sourced_value_text(sv, _data_root()), sv.quote
