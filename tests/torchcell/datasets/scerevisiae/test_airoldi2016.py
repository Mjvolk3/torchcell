# tests/torchcell/datasets/scerevisiae/test_airoldi2016.py
# [[tests.torchcell.datasets.scerevisiae.test_airoldi2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_airoldi2016.py
"""Airoldi 2016 loader: readers, title parsing, schema objects, build and pins.

The build tests run on a five-array synthetic GSE57293 (one array per condition kind
and per platform, three IDs each); the ``data`` tests read the real pinned mirror.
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

import torchcell.datasets.scerevisiae.airoldi2016 as a
from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.schema import (
    ComponentDefinition,
    ConcentrationUnit,
    EndpointRule,
    EukaryoticStrainBackground,
    MatingType,
    SmallMoleculePerturbation,
)
from torchcell.literature.manifest import ArtifactRecord, Manifest

_IDS = ("A_06_P1001", "A_06_P1002", "A_06_P1003")
_ORF_IDS = ("Q0010", "Q0017", "Q0045")
_CH2 = "Ammonium limited chemostat D=0.12"
_CH2_CHARS = ("nutrient limitation: ammonium", "steady-state or pulse: steady-state")
_BATCH_CH2_CHARS = ("nutrient limitation: proline", "steady-state or pulse: pulse")

#: gsm, title, ch1 nutrient characteristic, ch1 mode, ch2 source, values
_Row = tuple[str, str, str, str, str, tuple[float, float, float]]
_SYNTHETIC: dict[str, list[_Row]] = {
    "GPL7293": [
        # the released characteristic is the previous block's (Arginine), as on
        # GSM1378709
        (
            "GSM1",
            "Proline D=0.06",
            "Arginine",
            "steady-state",
            _CH2,
            (-0.31, 0.03, 0.57),
        ),
        (
            "GSM2",
            "400uM Glutamine Pulse t=5 min",
            "400uM Glutamine",
            "pulse",
            _CH2,
            (1.57, 1.81, 1.82),
        ),
    ],
    "GPL9294": [
        (
            "GSM3",
            "20uM Glutamine, 40uM Proline Pulse t=180min",
            "20uM Glutamine + 40uM Proline",
            "pulse",
            _CH2,
            (0.5, -0.25, 0.0),
        )
    ],
    "GPL11382": [
        (
            "GSM4",
            "40uM Glutamine Pulse t= 170 seconds",
            "40uM Glutamine",
            "pulse",
            _CH2,
            (-0.52, 0.06, 0.88),
        )
    ],
    "GPL16244": [
        (
            "GSM5",
            "Batch 400uM Gln pulse t=1 min",
            "Batch 400uM Gln",
            "batch pulse",
            "Proline batch media",
            (-0.037687274, 0.103311964, 1.048068314),
        )
    ],
}
_TITLES = {
    "GPL7293": "Agilent-013384 Yeast Oligo Microarray (V2) G4140B (Probe Name version)",
    "GPL9294": "Agilent-015072 Yeast Oligo Microarray 4x44K G2519F (Probe Name version)",
    "GPL11382": "Agilent Yeast Microarray",
    "GPL16244": "Agilent-016322 Yeast (V2) Gene Expression 8x15K Microarray",
}
_VALUE = a.Q_GEO_VALUE


def _ids(platform: str) -> tuple[str, ...]:
    return _ORF_IDS if platform == "GPL11382" else _IDS


def _q(cells: list[str]) -> str:
    return "\t".join(f'"{cell}"' for cell in cells)


def _matrix_text(platform: str, rows: list[_Row]) -> str:
    batch = platform == "GPL16244"
    ch2_chars = _BATCH_CH2_CHARS if batch else _CH2_CHARS
    lines = [
        '!Series_title\t"synthetic"',
        "!Sample_title\t" + _q([r[1] for r in rows]),
        "!Sample_geo_accession\t" + _q([r[0] for r in rows]),
        "!Sample_characteristics_ch1\t"
        + _q([f"nutrient limitation or pulse: {r[2]}" for r in rows]),
        "!Sample_characteristics_ch1\t"
        + _q([f"steady-state or pulse: {r[3]}" for r in rows]),
        "!Sample_source_name_ch2\t" + _q([r[4] for r in rows]),
        "!Sample_characteristics_ch2\t" + _q([ch2_chars[0] for _ in rows]),
        "!Sample_characteristics_ch2\t" + _q([ch2_chars[1] for _ in rows]),
        "!Sample_platform_id\t" + _q([platform for _ in rows]),
        "!series_matrix_table_begin",
        _q(["ID_REF", *[r[0] for r in rows]]),
    ]
    for i, probe in enumerate(_ids(platform)):
        lines.append("\t".join([f'"{probe}"', *[repr(r[5][i]) for r in rows]]))
    lines += ["!series_matrix_table_end", ""]
    return "\n".join(lines)


def _soft_text() -> str:
    lines = ["^DATABASE = GeoMiame", f"^SERIES = {a.GEO_SERIES}"]
    for platform, title in _TITLES.items():
        lines += [
            f"^PLATFORM = {platform}",
            f"!Platform_title = {title}",
            "#ID = probe",
            "!platform_table_begin",
            "ID\tORF",
            *[f"{probe}\tORF{i}" for i, probe in enumerate(_ids(platform))],
            "CONTROL\t",
            "!platform_table_end",
        ]
    for rows in _SYNTHETIC.values():
        for row in rows:
            lines += [f"^SAMPLE = {row[0]}", "#ID_REF = ", _VALUE]
    return "\n".join(lines) + "\n"


def _gz(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    return path


def _write_raw(raw: Path) -> None:
    for platform, rows in _SYNTHETIC.items():
        _gz(raw / a.MATRICES[platform].name, _matrix_text(platform, rows))
    _gz(raw / a.SOFT.name, _soft_text())


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Size the release-shape constants to the synthetic five-array release."""
    monkeypatch.setattr(a, "N_ARRAYS", 5)
    monkeypatch.setattr(a, "N_IDS_PER_ARRAY", 3)
    monkeypatch.setattr(
        a, "ARRAYS_BY_PLATFORM", {k: len(v) for k, v in _SYNTHETIC.items()}
    )


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def test_read_series_matrix_keeps_every_value_under_its_released_id(
    tmp_path: Path,
) -> None:
    path = _gz(tmp_path / "m.gz", _matrix_text("GPL7293", _SYNTHETIC["GPL7293"]))
    first, second = a.read_series_matrix(path)
    assert (first.gsm, first.title, first.platform) == (
        "GSM1",
        "Proline D=0.06",
        "GPL7293",
    )
    assert first.characteristics_ch1 == (
        "nutrient limitation or pulse: Arginine",
        "steady-state or pulse: steady-state",
    )
    assert first.source_name_ch2 == _CH2
    assert first.characteristics_ch2 == _CH2_CHARS
    assert first.values == {"A_06_P1001": -0.31, "A_06_P1002": 0.03, "A_06_P1003": 0.57}
    assert second.values == {"A_06_P1001": 1.57, "A_06_P1002": 1.81, "A_06_P1003": 1.82}


def test_read_series_matrix_refuses_a_table_off_its_header(tmp_path: Path) -> None:
    text = _matrix_text("GPL7293", _SYNTHETIC["GPL7293"])
    wrong = _gz(tmp_path / "h.gz", text.replace('"ID_REF"\t"GSM1"', '"ID_REF"\t"GSMX"'))
    with pytest.raises(a.ReleaseShapeError, match="not the sample accessions"):
        a.read_series_matrix(wrong)
    ragged = _gz(tmp_path / "r.gz", text.replace("\t0.57\t1.82", "\t0.57"))
    with pytest.raises(a.ReleaseShapeError, match="A_06_P1003.* is not 2 wide"):
        a.read_series_matrix(ragged)
    null = _gz(tmp_path / "n.gz", text.replace("\t0.57\t", "\tnull\t"))
    with pytest.raises(ValueError, match="could not convert"):
        a.read_series_matrix(null)


def test_read_soft_reads_the_platform_tables_and_the_value_definition(
    tmp_path: Path,
) -> None:
    soft = a.read_soft(_gz(tmp_path / "s.gz", _soft_text()))
    assert list(soft.platforms) == ["GPL7293", "GPL9294", "GPL11382", "GPL16244"]
    gpl = soft.platforms["GPL11382"]
    assert (gpl.accession, gpl.title) == ("GPL11382", "Agilent Yeast Microarray")
    assert gpl.header == ("ID", "ORF")
    assert gpl.rows == (
        ("Q0010", "ORF0"),
        ("Q0017", "ORF1"),
        ("Q0045", "ORF2"),
        ("CONTROL", ""),
    )
    assert gpl.ids == {"Q0010", "Q0017", "Q0045", "CONTROL"}
    assert soft.value_definitions == (_VALUE,)
    assert a.array_platform(gpl) == "GEO GPL11382: Agilent Yeast Microarray"


# --------------------------------------------------------------------------- #
# titles
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Allantoin D=0.06", ("steady_state", "Allantoin", 0.06, [], None)),
        ("Glutamate D=0.168", ("steady_state", "Glutamate", 0.168, [], None)),
        ("Urea D=0.2", ("steady_state", "Urea", 0.2, [], None)),
        (
            "400uM Glutamine Pulse t=420 min",
            ("chemostat_pulse", "Ammonium", 0.12, [("Glutamine", 400.0)], 25200.0),
        ),
        (
            "80uM Proline Pulse t=26 seconds",
            ("chemostat_pulse", "Ammonium", 0.12, [("Proline", 80.0)], 26.0),
        ),
        (
            "40uM Glutamine Pulse t= 248 seconds",
            ("chemostat_pulse", "Ammonium", 0.12, [("Glutamine", 40.0)], 248.0),
        ),
        (
            "20uM Glutamine, 40uM Proline Pulse t=2 min",
            (
                "chemostat_pulse",
                "Ammonium",
                0.12,
                [("Glutamine", 20.0), ("Proline", 40.0)],
                120.0,
            ),
        ),
        (
            "20uM Glutamine, 40uM Proline Pulse t=180min",
            (
                "chemostat_pulse",
                "Ammonium",
                0.12,
                [("Glutamine", 20.0), ("Proline", 40.0)],
                10800.0,
            ),
        ),
        (
            "Batch 400uM Gln pulse t=15 min",
            ("batch_pulse", "Proline", None, [("Gln", 400.0)], 900.0),
        ),
    ],
)
def test_parse_title_reads_the_condition_the_title_states(
    title: str, expected: tuple[str, str, float | None, list[Any], float | None]
) -> None:
    c = a.parse_title(title)
    assert (
        c.kind,
        c.nitrogen_source,
        c.dilution_rate_per_hour,
        [(p.token, p.micromolar) for p in c.pulses],
        c.seconds,
    ) == expected


def test_parse_title_refuses_a_title_it_does_not_read() -> None:
    with pytest.raises(a.ReleaseShapeError, match="not understood: 'Ammonium D=0.12'"):
        a.parse_title("Ammonium D=0.12")


def test_the_shifted_nutrient_characteristic_is_reported_not_used(
    tmp_path: Path,
) -> None:
    assert a.title_limitation("Allantoin D=0.06") == "Allantoin"
    assert (
        a.title_limitation("20uM Glutamine, 40uM Proline Pulse t=0 min")
        == "20uM Glutamine + 40uM Proline"
    )
    assert a.title_limitation("Batch 400uM Gln pulse t=1 min") == "Batch 400uM Gln"
    path = _gz(tmp_path / "m.gz", _matrix_text("GPL7293", _SYNTHETIC["GPL7293"]))
    shifted, agreeing = a.read_series_matrix(path)
    assert a.characteristic_disagrees(shifted) is True
    assert a.characteristic_disagrees(agreeing) is False
    # the stored medium follows the title (proline), not the characteristic
    assert a.parse_title(shifted.title).nitrogen_source == "Proline"


# --------------------------------------------------------------------------- #
# schema objects
# --------------------------------------------------------------------------- #
def test_the_medium_is_the_geo_recipe_with_the_titled_nitrogen_source() -> None:
    medium = a.nitrogen_medium("Glutamate")
    assert medium.name == (
        "nitrogen-limited minimal medium, glutamate at 800 uM nitrogen (Airoldi "
        "2016), liquid"
    )
    amounts = [
        (
            c.compound.name,
            c.role.value,
            None if c.concentration is None else c.concentration.value,
            None if c.concentration is None else c.concentration.unit,
        )
        for c in medium.components
    ]
    g_per_l = ConcentrationUnit.g_per_l
    assert amounts == [
        ("L-glutamic acid", "nitrogen_source", None, None),
        ("D-glucose", "carbon_source", 2.0, ConcentrationUnit.percent),
        ("calcium chloride dihydrate", "bulk_salt", 1.0, g_per_l),
        ("sodium chloride", "bulk_salt", 1.0, g_per_l),
        ("magnesium sulfate heptahydrate", "bulk_salt", 5.0, g_per_l),
        ("potassium dihydrogen phosphate", "bulk_salt", 10.0, g_per_l),
        ("trace metals and vitamins (Airoldi 2016)", "other", None, None),
    ]
    deferred = medium.components[-1]
    assert deferred.definition is ComponentDefinition.composition_deferred
    assert deferred.defers_to == [a.BRAUER2008, a.BOER2010]
    assert [
        a.nitrogen_medium(s).components[0].compound.name for s in a.NITROGEN_COMPOUND
    ] == [
        "allantoin",
        "L-arginine",
        "L-proline",
        "L-glutamine",
        "L-glutamine",
        "urea",
        "L-glutamic acid",
        "ammonium sulfate",
    ]


def test_environment_of_each_condition_kind() -> None:
    steady = a.environment(a.parse_title("Urea D=0.13"))
    assert steady.media.components[0].compound.name == "urea"
    assert steady.temperature is not None and steady.temperature.value == 30.0
    assert (steady.dilution_rate_per_hour, steady.duration_hours) == (0.13, None)
    assert steady.perturbations == []
    assert steady.culture_format is not None
    assert steady.culture_format.working_volume_ul == 300_000.0
    assert steady.culture_format.shaking_rpm == 400.0
    assert steady.culture_format.endpoint is None

    pulse = a.environment(a.parse_title("20uM Glutamine, 40uM Proline Pulse t=30 min"))
    assert pulse.media.components[0].compound.name == "ammonium sulfate"
    assert (pulse.dilution_rate_per_hour, pulse.duration_hours) == (0.12, 0.5)
    pulsed = [
        p for p in pulse.perturbations if isinstance(p, SmallMoleculePerturbation)
    ]
    assert [
        (p.compound.name, p.concentration.value, p.concentration.unit) for p in pulsed
    ] == [
        ("L-glutamine", 20.0, ConcentrationUnit.micromolar),
        ("L-proline", 40.0, ConcentrationUnit.micromolar),
    ]
    assert pulse.perturbations[0].provenance_gaps[0].field == "solvent"
    assert pulse.culture_format is not None
    assert pulse.culture_format.endpoint is EndpointRule.fixed_duration

    zero = a.environment(a.parse_title("40uM Glutamine Pulse t=0 seconds"))
    assert zero.duration_hours == 0.0
    assert len(zero.perturbations) == 1

    batch = a.environment(a.parse_title("Batch 400uM Gln pulse t=3 min"))
    assert batch.media.components[0].compound.name == "L-proline"
    assert (batch.dilution_rate_per_hour, batch.duration_hours) == (None, 0.05)
    assert batch.culture_format is not None
    assert batch.culture_format.working_volume_ul == 100_000.0
    assert batch.culture_format.shaking_rpm is None
    assert batch.culture_format.endpoint is EndpointRule.fixed_duration


def _sample(source_name_ch2: str) -> a.MatrixSample:
    return a.MatrixSample(
        gsm="GSM9",
        title="Allantoin D=0.06",
        platform="GPL7293",
        characteristics_ch1=("nutrient limitation or pulse: Allantoin",),
        source_name_ch2=source_name_ch2,
        characteristics_ch2=_CH2_CHARS,
        values={"A_06_P1001": -0.31, "A_06_P1002": 0.03},
    )


def test_the_reference_is_channel_two_as_the_sample_names_it() -> None:
    chemostat = a.reference_environment(_sample(_CH2))
    assert chemostat.media.components[0].compound.name == "ammonium sulfate"
    assert chemostat.dilution_rate_per_hour == 0.12
    assert chemostat.perturbations == []
    batch = a.reference_environment(_sample("Proline batch media"))
    assert batch.media.components[0].compound.name == "L-proline"
    assert batch.dilution_rate_per_hour is None
    assert batch.culture_format is not None and batch.culture_format.endpoint is None
    with pytest.raises(a.ReleaseShapeError, match="GSM9: unknown reference channel"):
        a.reference_environment(_sample("Glucose batch"))
    assert a.reference_basis(_sample(_CH2)) == (
        "Ammonium limited chemostat D=0.12 (GEO channel 2, Cy3; nutrient limitation: "
        "ammonium; steady-state or pulse: steady-state)"
    )


def test_phenotype_holds_the_release_and_the_reference_the_neutral_zero() -> None:
    platform = a.Platform(
        accession="GPL7293", title="T", header=("ID",), rows=(("A_06_P1001",),)
    )
    sample = _sample(_CH2)
    measured = a.phenotype(sample, platform)
    assert dict(measured.expression_log2_ratio) == {
        "A_06_P1001": -0.31,
        "A_06_P1002": 0.03,
    }
    assert measured.measurement_type == a.MEASUREMENT_TYPE
    assert measured.array_platform == "GEO GPL7293: T"
    assert measured.n_replicates is None
    assert [g.field for g in measured.provenance_gaps] == ["n_replicates"]
    neutral = a.phenotype(sample, platform, reference=True)
    assert dict(neutral.expression_log2_ratio) == {"A_06_P1001": 0.0, "A_06_P1002": 0.0}


def test_the_background_is_fy4_on_s288c_and_the_paper_is_named() -> None:
    genome = a.genome_reference()
    assert (genome.strain, genome.ploidy) == ("FY4", "haploid")
    assert isinstance(genome.background, EukaryoticStrainBackground)
    assert genome.background.name == "FY4"
    assert genome.background.reference_strain == "S288C"
    assert genome.background.mating_type is MatingType.a
    assert genome.background.alleles == []
    paper = a.publication()
    assert (paper.doi, paper.doi_url) == (
        "10.1091/mbc.e14-05-1013",
        "https://doi.org/10.1091/mbc.e14-05-1013",
    )
    assert len(a.SOURCED_VALUES) == 14
    assert all(len(sv.provenance.sha256 or "") == 64 for sv in a.SOURCED_VALUES)


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _build(root: Path) -> a.MicroarrayRatioAiroldi2016Dataset:
    return a.MicroarrayRatioAiroldi2016Dataset(root=str(root))


def test_process_stores_one_record_per_released_array(
    synthetic: None, tmp_path: Path, raw_pin_calls: list[Any]
) -> None:
    root = tmp_path / "microarray_ratio_airoldi2016"
    _write_raw(root / "raw")
    dataset = _build(root)
    assert len(dataset) == 5
    assert raw_pin_calls[-1] == (
        "airoldi2016",
        str(root / "raw"),
        {raw.name: raw.sha256 for raw in a.RAW_FILES},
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

    records = [dataset[i] for i in range(5)]
    first = records[0]["experiment"]
    assert first["genotype"]["perturbations"] == []
    assert first["environment"]["media"]["components"][0]["compound"]["name"] == (
        "L-proline"
    )
    assert first["environment"]["dilution_rate_per_hour"] == 0.06
    assert first["phenotype"]["expression_log2_ratio"] == {
        "A_06_P1001": -0.31,
        "A_06_P1002": 0.03,
        "A_06_P1003": 0.57,
    }
    assert first["phenotype"]["array_platform"] == f"GEO GPL7293: {_TITLES['GPL7293']}"
    reference = records[0]["reference"]
    assert reference["genome_reference"]["strain"] == "FY4"
    assert reference["environment_reference"]["dilution_rate_per_hour"] == 0.12
    assert reference["phenotype_reference"]["expression_log2_ratio"] == {
        "A_06_P1001": 0.0,
        "A_06_P1002": 0.0,
        "A_06_P1003": 0.0,
    }
    # GPL11382 releases ORF names in ID_REF, and they are the keys
    seconds = records[3]["experiment"]
    assert seconds["phenotype"]["expression_log2_ratio"] == {
        "Q0010": -0.52,
        "Q0017": 0.06,
        "Q0045": 0.88,
    }
    assert seconds["environment"]["duration_hours"] == pytest.approx(170 / 3600)
    batch = records[4]
    assert batch["experiment"]["phenotype"]["expression_log2_ratio"]["A_06_P1001"] == (
        -0.037687274
    )
    assert batch["experiment"]["phenotype"]["reference_basis"].startswith(
        "Proline batch media (GEO channel 2, Cy3; "
    )
    assert batch["reference"]["environment_reference"]["media"]["components"][0][
        "compound"
    ]["name"] == ("L-proline")

    preprocess = root / "preprocess"
    accounting = json.loads((preprocess / "release_accounting.json").read_text())
    assert accounting["arrays_released"] == 5
    assert accounting["values_released"] == 15
    assert accounting["records_stored"] == 5
    assert accounting["arrays_not_stored"] == 0
    assert accounting["arrays_by_platform"] == {
        "GPL7293": 2,
        "GPL9294": 1,
        "GPL11382": 1,
        "GPL16244": 1,
    }
    assert accounting["arrays_by_kind"] == {
        "steady_state": 1,
        "chemostat_pulse": 3,
        "batch_pulse": 1,
    }
    assert accounting["value_definitions"] == [_VALUE]
    assert [d["gsm"] for d in accounting["title_characteristic_disagreements"]] == [
        "GSM1"
    ]
    assert accounting["samples"][2] == {
        "gsm": "GSM3",
        "title": "20uM Glutamine, 40uM Proline Pulse t=180min",
        "platform": "GPL9294",
        "reference": _CH2,
        "kind": "chemostat_pulse",
        "nitrogen_source": "Ammonium",
        "dilution_rate_per_hour": 0.12,
        "pulses": [
            {"token": "Glutamine", "micromolar": 20.0},
            {"token": "Proline", "micromolar": 40.0},
        ],
        "seconds": 10800.0,
    }
    assert (preprocess / "platform_GPL11382.tsv").read_text() == (
        "ID\tORF\nQ0010\tORF0\nQ0017\tORF1\nQ0045\tORF2\nCONTROL\t\n"
    )


def test_process_refuses_a_release_with_another_array_count(
    synthetic: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(a, "N_ARRAYS", 6)
    root = tmp_path / "microarray_ratio_airoldi2016"
    _write_raw(root / "raw")
    with pytest.raises(a.ReleaseShapeError, match="5 arrays released, not 6"):
        _build(root)


def test_check_platform_refuses_each_way_a_matrix_can_be_off(
    synthetic: None, tmp_path: Path
) -> None:
    soft = a.read_soft(_gz(tmp_path / "s.gz", _soft_text()))
    check = a.MicroarrayRatioAiroldi2016Dataset._check_platform
    good = a.MatrixSample(
        gsm="GSM4",
        title="40uM Glutamine Pulse t=0 seconds",
        platform="GPL11382",
        characteristics_ch1=(),
        source_name_ch2=_CH2,
        characteristics_ch2=(),
        values=dict.fromkeys(_ORF_IDS, 0.0),
    )
    check("GPL11382", [good], soft)
    with pytest.raises(a.ReleaseShapeError, match="GPL11382: 2 arrays, not 1"):
        check("GPL11382", [good, good], soft)
    with pytest.raises(a.ReleaseShapeError, match="GSM4 is on GPL9294"):
        check("GPL11382", [good.model_copy(update={"platform": "GPL9294"})], soft)
    with pytest.raises(a.ReleaseShapeError, match="GSM4: 2 values, not 3"):
        check(
            "GPL11382",
            [good.model_copy(update={"values": {"Q0010": 0.0, "Q0017": 0.0}})],
            soft,
        )
    with pytest.raises(a.ReleaseShapeError, match="not in the GPL11382 table"):
        check(
            "GPL11382",
            [good.model_copy(update={"values": dict.fromkeys(_IDS, 0.0)})],
            soft,
        )


# --------------------------------------------------------------------------- #
# raw mirror
# --------------------------------------------------------------------------- #
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _staged_mirror(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic raw mirror with its manifest, and the module pins moved onto it."""
    mirror = data_root / a.RAW_DIR_REL
    _write_raw(mirror / "data")
    staged = {
        raw.relpath: raw.model_copy(update={"sha256": _sha(mirror / raw.relpath)})
        for raw in a.RAW_FILES
    }
    monkeypatch.setattr(a, "RAW_FILES", tuple(staged.values()))
    manifest = Manifest(
        citation_key=a.CITATION_KEY,
        doi=a.DOI,
        title=a.TITLE,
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
    assert a.raw_mirror_dir() == data_root / a.RAW_DIR_REL
    with pytest.raises(KeyError, match="data/absent.gz is not in the raw-mirror"):
        a.manifest_sha256(a.load_manifest(), "data/absent.gz")

    dataset = a.MicroarrayRatioAiroldi2016Dataset.__new__(
        a.MicroarrayRatioAiroldi2016Dataset
    )
    dataset.root = str(tmp_path / "store")
    assert dataset.raw_file_names == [
        "GSE57293-GPL7293_series_matrix.txt.gz",
        "GSE57293-GPL9294_series_matrix.txt.gz",
        "GSE57293-GPL11382_series_matrix.txt.gz",
        "GSE57293-GPL16244_series_matrix.txt.gz",
        "GSE57293_family.soft.gz",
    ]
    a.MicroarrayRatioAiroldi2016Dataset.download(dataset)
    raw = tmp_path / "store" / "raw"
    assert sorted(os.listdir(raw)) == sorted(dataset.raw_file_names)
    assert os.readlink(raw / a.SOFT.name) == str(
        data_root / a.RAW_DIR_REL / a.SOFT.relpath
    )

    (data_root / a.RAW_DIR_REL / a.RAW_FILES[0].relpath).rename(tmp_path / "moved.gz")
    (raw / a.RAW_FILES[0].name).unlink()
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        a.MicroarrayRatioAiroldi2016Dataset.download(dataset)

    monkeypatch.setattr(
        a,
        "RAW_FILES",
        (a.RAW_FILES[0].model_copy(update={"sha256": "0" * 64}), *a.RAW_FILES[1:]),
    )
    with pytest.raises(ManifestPinMismatchError):
        a.MicroarrayRatioAiroldi2016Dataset.download(dataset)


def test_main_builds_under_data_root_and_prints_the_accounting(
    synthetic: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    _write_raw(tmp_path / a.DATASET_ROOT / "raw")
    a.main()
    out = capsys.readouterr().out
    assert "len = 5" in out
    assert "'records_stored': 5" in out


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def _staged_quotes(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic paper.md, and one paper quote plus one GEO quote pinned onto the
    staged files.
    """
    paper = data_root / a.LIBRARY_REL / a.PAPER_MD
    paper.parent.mkdir(parents=True)
    paper.write_text("We used the strain FY4 for all experiments.\n", encoding="utf-8")
    soft = next(raw for raw in a.RAW_FILES if raw.name == a.SOFT.name)
    monkeypatch.setattr(
        a,
        "SOURCED_VALUES",
        (
            a._sv("FY4", "We used the strain FY4", sha=_sha(paper)),
            a._geo_sv("log2 ratio", _VALUE, soft),
        ),
    )


def test_verify_build_rereads_the_release_and_the_quotes(
    synthetic: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    _staged_mirror(data_root, monkeypatch)
    monkeypatch.setattr(
        a,
        "MATRICES",
        {raw.relpath.split("-")[1].split("_")[0]: raw for raw in a.RAW_FILES[:4]},
    )
    _staged_quotes(data_root, monkeypatch)
    root = data_root / a.DATASET_ROOT
    _write_raw(root / "raw")
    assert len(_build(root)) == 5

    monkeypatch.setenv("DATA_ROOT", str(data_root))
    report = a.verify_build(str(root))
    assert report.dataset_name == "microarray_ratio_airoldi2016"
    assert report.provenance == a.VERIFICATION_PROVENANCE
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
        "n_released_arrays": 5,
        "n_released_values": 15,
        "n_stored_records": 5,
        "released_not_stored": 0,
        "stored_not_released": 0,
    }
    assert by_name["sourced_value_audit"].details == {"n_sourced": 2, "failed": []}

    # a quote that is not in its pinned file fails the audit, by value
    paper = data_root / a.LIBRARY_REL / a.PAPER_MD
    monkeypatch.setattr(
        a,
        "SOURCED_VALUES",
        (*a.SOURCED_VALUES, a._sv("S288c", "isogenic to S288c", sha=_sha(paper))),
    )
    audit = a.verify_build(str(root), str(data_root)).results[-1]
    assert (audit.passed, audit.details) == (
        False,
        {"n_sourced": 3, "failed": ["S288c"]},
    )
    assert audit.message == "1/3 quotes not in their file"

    # a quoted file off its pin is refused
    paper.write_text("edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="paper.md: sha256 .* pinned"):
        a.verify_build(str(root), str(data_root))

    # so is a series matrix off its pin
    first = a.MATRICES["GPL7293"]
    monkeypatch.setattr(
        a,
        "MATRICES",
        {**a.MATRICES, "GPL7293": first.model_copy(update={"sha256": "0" * 64})},
    )
    with pytest.raises(ValueError, match="GPL7293_series_matrix.txt.gz: sha256"):
        a.verify_build(str(root), str(data_root))


# --------------------------------------------------------------------------- #
# the real mirrors
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_RAW = osp.join(_data_root(), a.RAW_DIR_REL)
_LIBRARY = osp.join(_data_root(), "torchcell-library", a.CITATION_KEY)


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_RAW, "manifest.json")),
    reason="Airoldi 2016 raw mirror not on disk",
)
def test_the_release_is_the_pinned_gse57293() -> None:
    manifest = a.load_manifest(_data_root())
    for raw in a.RAW_FILES:
        assert a.manifest_sha256(manifest, raw.relpath) == raw.sha256
        assert _sha(Path(_RAW) / raw.relpath) == raw.sha256
    soft = a.read_soft(Path(_RAW) / a.SOFT.relpath)
    assert soft.value_definitions == (a.Q_GEO_VALUE,)
    assert {k: len(p.rows) for k, p in soft.platforms.items()} == {
        "GPL7293": 6320,
        "GPL9294": 6331,
        "GPL11382": 6256,
        "GPL16244": 6317,
    }
    samples = {
        s.gsm: s
        for gpl, raw in a.MATRICES.items()
        for s in a.read_series_matrix(Path(_RAW) / raw.relpath)
    }
    assert len(samples) == a.N_ARRAYS == 102
    assert sum(len(s.values) for s in samples.values()) == 638_112
    assert {len(s.values) for s in samples.values()} == {a.N_IDS_PER_ARRAY}
    for gpl, n in a.ARRAYS_BY_PLATFORM.items():
        of_platform = [s for s in samples.values() if s.platform == gpl]
        assert len(of_platform) == n
        a.MicroarrayRatioAiroldi2016Dataset._check_platform(gpl, of_platform, soft)
    kinds = [a.parse_title(s.title).kind for s in samples.values()]
    assert {k: kinds.count(k) for k in set(kinds)} == {
        "steady_state": 24,
        "chemostat_pulse": 72,
        "batch_pulse": 6,
    }
    # named records, against the released bytes
    assert samples["GSM1378701"].title == "Allantoin D=0.06"
    assert samples["GSM1378701"].values["A_06_P1001"] == -0.31
    assert samples["GSM1378701"].values["A_06_P7256"] == 0.14
    assert samples["GSM1378749"].title == "40uM Glutamine Pulse t=0 seconds"
    assert samples["GSM1378749"].values["Q0010"] == -0.25
    assert samples["GSM1378756"].values["YPR204W"] == -1.64
    assert samples["GSM1378797"].title == "Batch 400uM Gln pulse t=1 min"
    assert samples["GSM1378797"].values["A_06_P1003"] == 1.048068314
    assert samples["GSM1378797"].source_name_ch2 == "Proline batch media"
    assert sorted(g for g, s in samples.items() if a.characteristic_disagrees(s)) == [
        "GSM1378709",
        "GSM1378713",
        "GSM1378717",
        "GSM1378721",
        "GSM1378725",
    ]


@pytest.mark.data
@pytest.mark.skipif(
    not (osp.isdir(_LIBRARY) and osp.isfile(osp.join(_RAW, "manifest.json"))),
    reason="Airoldi 2016 mirrors not on disk",
)
def test_every_quote_reads_from_its_pinned_mirror_file() -> None:
    paper = Path(_LIBRARY, a.PAPER_MD)
    assert _sha(paper) == a.PAPER_MD_SHA256
    for sv in a.SOURCED_VALUES:
        uri = sv.provenance.source_uri
        if uri == a.PAPER_MD:
            text = paper.read_text(encoding="utf-8")
        else:
            path = Path(_data_root(), uri)
            assert _sha(path) == sv.provenance.sha256
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                text = handle.read()
        assert sv.quote in text, sv.quote
