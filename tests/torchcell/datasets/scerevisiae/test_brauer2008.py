# tests/torchcell/datasets/scerevisiae/test_brauer2008.py
# [[tests.torchcell.datasets.scerevisiae.test_brauer2008]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_brauer2008.py
"""Brauer 2008 chemostat transcriptomes: the GSE8825 reader, the records and the pins.

The synthetic release is a six-feature platform (two features named YAL001C, two
BrightCorner controls, one NegativeControl, one YEL021W) and four samples, one per
strain plus a second prototroph limitation, so every branch of the reader, the
feature-combining rule, the media table and the genotype table is exercised with
hand-computable numbers. The ``data`` tests read the real mirror and assert the
release's exact counts and named values.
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

from torchcell.data import ManifestPinMismatchError
from torchcell.data.experiment_dataset import RawSha256MismatchError
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    Genotype,
    MicroarrayExpressionExperiment,
    MicroarrayExpressionExperimentReference,
    NamedAllelePerturbation,
)
from torchcell.datasets.scerevisiae import brauer2008 as b
from torchcell.verification.runners import load_records
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

# (ID, NAME, CONTROL_TYPE)
_PLATFORM = [
    ("1", "BrightCorner", "pos"),
    ("2", "NegativeControl", "neg"),
    ("3", "YAL001C", "FALSE"),
    ("4", "YEL021W", "FALSE"),
    ("5", "YAL001C", "FALSE"),
    ("6", "BrightCorner", "pos"),
]
# per feature: VALUE, R_PROCESSED, G_PROCESSED, R_MEAN, G_MEAN
_ROWS_A: list[tuple[str, ...]] = [
    ("-6.644", "10", "1000", "30", "900"),
    ("0", "20", "20", "31", "32"),
    ("-.5", "100", "200", "50", "60"),
    ("1.25", "400", "100", "70", "80"),
    ("-1.5", "300", "600", "55", "65"),
    ("-6.644", "30", "3000", "33", "950"),
]
_ROWS_U: list[tuple[str, ...]] = [
    ("-6", "10", "1000", "30", "900"),
    ("0", "20", "20", "31", "32"),
    (".25", "150", "100", "50", "60"),
    ("-3.07", "12", "100", "70", "80"),
    (".75", "250", "100", "55", "65"),
    ("-6", "30", "3000", "33", "950"),
]
_SAMPLES: list[tuple[str, str, str, str, str, list[tuple[str, ...]]]] = [
    ("GSM1", "ClimD.05", "DBY10085", "glucose", "0.052", _ROWS_A),
    ("GSM2", "NlimD.1", "DBY10085", "nitrate", "0.1", _ROWS_A),
    ("GSM3", "UlimD.05", "DBY9492", "uracil", "0.051", _ROWS_U),
    ("GSM4", "LlimD.3", "DBY9497", "leucine", "0.336", _ROWS_A),
]


def _platform_lines(platform: list[tuple[str, str, str]] = _PLATFORM) -> list[str]:
    return [
        "^PLATFORM = GPL884",
        "!platform_table_begin",
        b.PLATFORM_HEADER,
        *(
            f"{i}\t1\t1\t{name}\tspot\t{control}\t\t\t\t"
            for i, name, control in platform
        ),
        "!platform_table_end",
    ]


def _sample_lines(
    gsm: str,
    title: str,
    strain: str,
    nutrient: str,
    rate: str,
    rows: list[tuple[str, ...]],
    edit: dict[str, str] | None = None,
) -> list[str]:
    header = {
        "!Sample_title": title,
        "!Sample_channel_count": "2",
        "!Sample_characteristics_ch1": "Strain Name : DBY10085",
        "!Sample_label_ch1": "Cy3",
        "!Sample_characteristics_ch2": f"Strain Name : {strain}",
        "!Sample_label_ch2": "Cy5",
        "!Sample_platform_id": "GPL884",
        "value_description": b.VALUE_DESCRIPTION,
        "table_header": b.SAMPLE_HEADER,
        "first_id": "1",
        **(edit or {}),
    }
    ids = [header["first_id"], *(str(i) for i in range(2, len(rows) + 1))]
    return [
        f"^SAMPLE = {gsm}",
        f"!Sample_title = {header['!Sample_title']}",
        f"!Sample_channel_count = {header['!Sample_channel_count']}",
        f"!Sample_characteristics_ch1 = {header['!Sample_characteristics_ch1']}",
        "!Sample_growth_protocol_ch1 = limiting nutrient : glucose",
        "!Sample_growth_protocol_ch1 = dilution rate : D=0.25",
        f"!Sample_label_ch1 = {header['!Sample_label_ch1']}",
        f"!Sample_characteristics_ch2 = {header['!Sample_characteristics_ch2']}",
        f"!Sample_growth_protocol_ch2 = limiting nutrient : {nutrient}",
        f"!Sample_growth_protocol_ch2 = dilution rate : D={rate}",
        f"!Sample_label_ch2 = {header['!Sample_label_ch2']}",
        f"!Sample_platform_id = {header['!Sample_platform_id']}",
        "#ID_REF = Uniquely identifies feature/spot in array layout.",
        f"#VALUE = {header['value_description']}",
        "!sample_table_begin",
        header["table_header"],
        *("\t".join((i, *row)) for i, row in zip(ids, rows)),
        "!sample_table_end",
    ]


def _soft_text(
    samples: list[tuple[str, str, str, str, str, list[tuple[str, ...]]]] | None = None,
    platform: list[tuple[str, str, str]] = _PLATFORM,
    gsm1_edit: dict[str, str] | None = None,
) -> str:
    lines = ["^SERIES = GSE8825", *_platform_lines(platform)]
    for position, sample in enumerate(_SAMPLES if samples is None else samples):
        gsm, title, strain, nutrient, rate, rows = sample
        edit = gsm1_edit if position == 0 else None
        lines += _sample_lines(gsm, title, strain, nutrient, rate, rows, edit)
    return "\n".join(lines) + "\n"


def _matrix_text(**cell: str) -> str:
    """The series matrix of the synthetic release; ``cell`` overrides ``GSM:ID``."""
    lines = [
        '!Series_geo_accession\t"GSE8825"',
        "!series_matrix_table_begin",
        "\t".join(['"ID_REF"', *(f'"{s[0]}"' for s in _SAMPLES)]),
    ]
    for position, (feature_id, _, _) in enumerate(_PLATFORM):
        values = [cell.get(f"{s[0]}_{feature_id}", s[5][position][0]) for s in _SAMPLES]
        lines.append("\t".join([cell.get(f"id_{feature_id}", feature_id), *values]))
    lines.append("!series_matrix_table_end")
    return "\n".join(lines) + "\n"


def _write_gz(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the module's release-size constants at the synthetic release."""
    monkeypatch.setattr(b, "N_ARRAY_FEATURES", len(_PLATFORM))
    monkeypatch.setattr(b, "N_GEO_SAMPLES", len(_SAMPLES))


def _release(tmp_path: Path, text: str | None = None) -> b.SoftRelease:
    return b.read_soft(_write_gz(tmp_path / "soft.gz", text or _soft_text()))


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def test_read_soft_keeps_every_feature_and_every_column(
    synthetic: None, tmp_path: Path
) -> None:
    release = _release(tmp_path)
    assert [(f.feature_id, f.name, f.control_type) for f in release.features] == (
        _PLATFORM
    )
    assert release.features_by_name == {
        "BrightCorner": [0, 5],
        "NegativeControl": [1],
        "YAL001C": [2, 4],
        "YEL021W": [3],
    }
    assert [
        (s.gsm, s.title, s.strain, s.geo_limiting_nutrient, s.limitation)
        for s in release.samples
    ] == [
        ("GSM1", "ClimD.05", "DBY10085", "glucose", "G"),
        ("GSM2", "NlimD.1", "DBY10085", "nitrate", "N"),
        ("GSM3", "UlimD.05", "DBY9492", "uracil", "U"),
        ("GSM4", "LlimD.3", "DBY9497", "leucine", "L"),
    ]
    assert [s.dilution_rate for s in release.samples] == [0.052, 0.1, 0.051, 0.336]
    gsm1 = release.samples[0]
    assert gsm1.value_text == ("-6.644", "0", "-.5", "1.25", "-1.5", "-6.644")
    assert gsm1.log2_ratio == (-6.644, 0.0, -0.5, 1.25, -1.5, -6.644)
    assert gsm1.sample_signal == (10.0, 20.0, 100.0, 400.0, 300.0, 30.0)
    assert gsm1.reference_signal == (1000.0, 20.0, 200.0, 100.0, 600.0, 3000.0)
    assert gsm1.sample_mean_signal == (30.0, 31.0, 50.0, 70.0, 55.0, 33.0)
    assert gsm1.reference_mean_signal == (900.0, 32.0, 60.0, 80.0, 65.0, 950.0)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            {"!Sample_label_ch1": "Cy5"},
            "GSM1: !Sample_label_ch1 is ['Cy5'], not ['Cy3']; the sample is off the "
            "series design",
        ),
        (
            {"!Sample_characteristics_ch1": "Strain Name : DBY9492"},
            "GSM1: !Sample_characteristics_ch1 is ['Strain Name : DBY9492'], not "
            "['Strain Name : DBY10085']; the sample is off the series design",
        ),
        (
            {"value_description": "log10 ratio"},
            "GSM1: VALUE is described as ['#VALUE = log10 ratio']",
        ),
        (
            {"table_header": "ID_REF\tVALUE"},
            "GSM1: sample table header is 'ID_REF\\tVALUE'",
        ),
        ({"first_id": "9"}, "GSM1: features differ from the GPL884 table"),
        (
            {"!Sample_characteristics_ch2": "Strain Name : DBY9497"},
            "GSM1: GEO names strain DBY9497 under glucose limitation; the paper "
            "assigns DBY10085",
        ),
        (
            {"!Sample_characteristics_ch2": "Genotype : wild type"},
            "GSM1: expected one 'Strain Name : ' line, found 0",
        ),
    ],
)
def test_read_soft_refuses_a_sample_off_the_series_design(
    synthetic: None, tmp_path: Path, edit: dict[str, str], message: str
) -> None:
    with pytest.raises(RuntimeError) as err:
        _release(tmp_path, _soft_text(gsm1_edit=edit))
    assert str(err.value) == message


def test_read_soft_refuses_a_release_of_the_wrong_size(
    synthetic: None, tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError) as err:
        _release(tmp_path, _soft_text(samples=_SAMPLES[:3]))
    assert str(err.value) == "GSE8825 holds 3 samples, not 4"
    duplicated = [*_PLATFORM[:5], ("5", "BrightCorner", "pos")]
    with pytest.raises(RuntimeError) as err:
        _release(tmp_path, _soft_text(platform=duplicated))
    assert str(err.value) == "GPL884 holds 6 features, not unique 6"
    with pytest.raises(RuntimeError) as err:
        _release(tmp_path, _soft_text().replace("\tNAME\t", "\tGENE\t"))
    assert str(err.value).startswith("GPL884 table header is 'ID\\tCOL\\tROW\\tGENE")


def test_read_soft_raises_on_a_cell_that_is_not_a_number(
    synthetic: None, tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        _release(tmp_path, _soft_text().replace("\t1.25\t", "\tnull\t"))


def test_series_matrix_agrees_with_the_soft_file_or_is_refused(
    synthetic: None, tmp_path: Path
) -> None:
    release = _release(tmp_path)
    matrix = b.read_series_matrix(_write_gz(tmp_path / "m.gz", _matrix_text()))
    assert sorted(matrix) == ["GSM1", "GSM2", "GSM3", "GSM4", "ID_REF"]
    assert matrix["GSM3"] == ("-6", "0", ".25", "-3.07", ".75", "-6")
    b.check_series_matrix(release, matrix)

    off = b.read_series_matrix(_write_gz(tmp_path / "m.gz", _matrix_text(GSM2_4="1.3")))
    with pytest.raises(RuntimeError) as err:
        b.check_series_matrix(release, off)
    assert str(err.value) == "GSM2: series matrix VALUE differs from the SOFT VALUE"

    rows = b.read_series_matrix(_write_gz(tmp_path / "m.gz", _matrix_text(id_3="7")))
    with pytest.raises(RuntimeError) as err:
        b.check_series_matrix(release, rows)
    assert str(err.value) == "series matrix rows differ from the SOFT platform table"

    fewer = {k: v for k, v in matrix.items() if k != "GSM4"}
    with pytest.raises(RuntimeError) as err:
        b.check_series_matrix(release, fewer)
    assert str(err.value) == "series matrix samples differ from the SOFT samples"

    headless = _matrix_text().replace('"ID_REF"', '"ID"')
    with pytest.raises(RuntimeError) as err:
        b.read_series_matrix(_write_gz(tmp_path / "m.gz", headless))
    assert str(err.value) == "series matrix header starts with 'ID'"


# --------------------------------------------------------------------------- #
# media, environment, genotype
# --------------------------------------------------------------------------- #
_BASE = {
    "calcium chloride dihydrate": 0.1,
    "sodium chloride": 0.1,
    "magnesium sulfate heptahydrate": 0.5,
    "potassium dihydrogen phosphate": 1.0,
    "ammonium sulfate": 5.0,
    "D-glucose": 5.0,
}
_VITAMINS = "vitamins and metals, Saldanha 2004 formulation"


def _without(*names: str, **extra: float | None) -> dict[str, float | None]:
    kept: dict[str, float | None] = {k: v for k, v in _BASE.items() if k not in names}
    return {**kept, **extra, _VITAMINS: None}


@pytest.mark.parametrize(
    ("limitation", "expected"),
    [
        ("G", {**_BASE, "D-glucose": 0.8, _VITAMINS: None}),
        (
            "N",
            _without(
                "ammonium sulfate",
                **{
                    "ammonium, growth-limiting; salt and amount not stated (Brauer "
                    "2008)": None
                },
            ),
        ),
        (
            "P",
            _without(
                "potassium dihydrogen phosphate",
                **{
                    "potassium chloride": 1.0,
                    "phosphate, growth-limiting; salt and amount not stated (Brauer "
                    "2008)": None,
                },
            ),
        ),
        (
            "S",
            _without(
                "magnesium sulfate heptahydrate",
                "ammonium sulfate",
                **{
                    "magnesium chloride hexahydrate": 0.412,
                    "ammonium chloride": 4.05,
                    "sulfate, growth-limiting; salt and amount not stated (Brauer "
                    "2008)": None,
                },
            ),
        ),
        ("L", _without(**{"L-leucine": 0.015})),
        ("U", _without(**{"uracil": 0.005})),
    ],
)
def test_media_is_the_table_1_column(
    limitation: str, expected: dict[str, float | None]
) -> None:
    media = b.MEDIA[limitation]
    assert {
        c.compound.name: (None if c.concentration is None else c.concentration.value)
        for c in media.components
    } == expected
    assert {
        c.concentration.unit for c in media.components if c.concentration is not None
    } == {ConcentrationUnit.g_per_l}
    assert (media.state, media.is_synthetic, media.base_medium) == (
        "liquid",
        True,
        None,
    )
    assert media.name == (
        f"{b.LIMITATION_NUTRIENT[limitation]}-limited minimal defined chemostat medium "
        "(Brauer 2008 Table 1), liquid"
    )
    deferred = [c for c in media.components if c.definition.value != "defined"]
    assert all(c.defers_to == [b.SALDANHA2004] for c in deferred)
    assert len(deferred) == (2 if limitation in "NPS" else 1)


def test_environment_is_the_chemostat_with_a_typed_temperature_gap() -> None:
    env = b.environment("S", 0.276)
    assert env.media == b.MEDIA["S"]
    assert (env.temperature, env.aerobicity, env.dilution_rate_per_hour) == (
        None,
        "aerobic",
        0.276,
    )
    assert [(g.field, g.reason.value) for g in env.provenance_gaps] == [
        ("temperature", "not_reported_by_primary")
    ]


def test_genotype_is_the_released_strain() -> None:
    assert b.genotype_of("DBY10085").perturbations == []
    (ura,) = b.genotype_of("DBY9492").perturbations
    assert ura.model_dump(exclude={"description"}) == {
        "systematic_gene_name": "YEL021W",
        "perturbed_gene_name": "ura3",
        "gene_namespace": "scerevisiae_s288c_sgd_systematic",
        "identifier_mapping": {"source_identifier": "ura3", "route": "gene_symbol"},
        "provenance": "engineered",
        "mechanism_so_id": "SO:0001060",
        "mechanism_so_name": "sequence_variant",
        "perturbation_type": "named_allele",
        "allele_name": "ura3-52",
        "strain_id": "DBY9492",
    }
    (leu,) = b.genotype_of("DBY9497").perturbations
    assert isinstance(leu, NamedAllelePerturbation)
    assert (leu.systematic_gene_name, leu.allele_name, leu.strain_id) == (
        "YCL018W",
        "leu2-3leu2-11",
        "DBY9497",
    )
    reference = b.genome_reference()
    assert (reference.strain, reference.assembly_set, reference.assembly_accession) == (
        "DBY10085",
        "scerevisiae_CENPK113-7D_ASM257140v2",
        "GCA_002571405.2",
    )


def test_phenotype_combines_the_features_of_one_name_by_their_mean(
    synthetic: None, tmp_path: Path
) -> None:
    release = _release(tmp_path)
    by_name = release.features_by_name
    phenotype = b.phenotype_of(release.samples[0], by_name)
    assert dict(phenotype.expression_log2_ratio) == {
        "BrightCorner": -6.644,
        "NegativeControl": 0.0,
        "YAL001C": -1.0,
        "YEL021W": 1.25,
    }
    assert dict(phenotype.expression) == {
        "BrightCorner": 20.0,
        "NegativeControl": 20.0,
        "YAL001C": 200.0,
        "YEL021W": 400.0,
    }
    assert dict(phenotype.n_replicates) == dict.fromkeys(by_name, 1)
    assert (
        phenotype.expression_log2_ratio_se,
        phenotype.expression_log2_ratio_variance,
        phenotype.replicate_id,
    ) == (None, None, None)
    assert [(g.field, g.reason.value) for g in phenotype.provenance_gaps] == [
        ("expression_log2_ratio_se", "not_applicable_single_measurement"),
        ("expression_log2_ratio_variance", "not_applicable_single_measurement"),
    ]
    reference = b.reference_phenotype(release.samples[0], by_name)
    assert set(reference.expression_log2_ratio.values()) == {0.0}
    assert dict(reference.expression) == {
        "BrightCorner": 2000.0,
        "NegativeControl": 20.0,
        "YAL001C": 400.0,
        "YEL021W": 100.0,
    }


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _raw_root(tmp_path: Path, soft: str, matrix: str) -> Path:
    root = tmp_path / "microarray_brauer2008"
    _write_gz(root / "raw" / b.SOFT.name, soft)
    _write_gz(root / "raw" / b.SERIES_MATRIX.name, matrix)
    return root


def test_process_writes_one_record_per_sample_and_the_two_ledgers(
    synthetic: None, tmp_path: Path, raw_pin_calls: list[Any]
) -> None:
    root = _raw_root(tmp_path, _soft_text(), _matrix_text())
    dataset = b.MicroarrayBrauer2008Dataset(root=str(root))
    assert len(dataset) == 4
    assert raw_pin_calls[-1] == (
        "brauer2008",
        str(root / "raw"),
        {
            "GSE8825_family.soft.gz": b.SOFT.sha256,
            "GSE8825_series_matrix.txt.gz": b.SERIES_MATRIX.sha256,
        },
    )
    assert dataset.experiment_class is MicroarrayExpressionExperiment
    assert dataset.reference_class is MicroarrayExpressionExperimentReference
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    dataset.close_lmdb()
    records = load_records(str(root))
    assert len(records) == 4
    by_rate = {
        r["experiment"]["environment"]["dilution_rate_per_hour"]: r for r in records
    }
    assert sorted(by_rate) == [0.051, 0.052, 0.1, 0.336]

    uracil = by_rate[0.051]
    experiment = uracil["experiment"]
    assert experiment["dataset_name"] == "MicroarrayBrauer2008Dataset"
    assert experiment["experiment_type"] == "microarray_expression"
    (allele,) = experiment["genotype"]["perturbations"]
    assert (allele["allele_name"], allele["systematic_gene_name"]) == (
        "ura3-52",
        "YEL021W",
    )
    assert experiment["environment"]["media"]["name"].startswith("uracil-limited")
    assert experiment["environment"]["temperature"] is None
    assert experiment["phenotype"]["expression_log2_ratio"] == {
        "BrightCorner": -6.0,
        "NegativeControl": 0.0,
        "YAL001C": 0.5,
        "YEL021W": -3.07,
    }
    assert experiment["phenotype"]["expression"]["YAL001C"] == 200.0
    reference = uracil["reference"]
    assert reference["genome_reference"]["strain"] == "DBY10085"
    assert reference["environment_reference"]["dilution_rate_per_hour"] == 0.25
    assert reference["environment_reference"]["media"]["name"].startswith(
        "glucose-limited"
    )
    assert reference["phenotype_reference"]["expression"]["YEL021W"] == 100.0
    assert set(reference["phenotype_reference"]["expression_log2_ratio"].values()) == {
        0.0
    }
    assert uracil["publication"]["pubmed_id"] == "17959824"
    assert by_rate[0.052]["experiment"]["genotype"]["perturbations"] == []
    assert by_rate[0.1]["experiment"]["environment"]["media"]["name"].startswith(
        "ammonium-limited"
    )

    samples = (root / "preprocess" / "samples.csv").read_text().splitlines()
    assert samples == [
        "record,gsm,title,strain,geo_limiting_nutrient,limitation,"
        "paper_limiting_nutrient,dilution_rate_per_hour",
        "0,GSM1,ClimD.05,DBY10085,glucose,G,glucose,0.052",
        "1,GSM2,NlimD.1,DBY10085,nitrate,N,ammonium,0.1",
        "2,GSM3,UlimD.05,DBY9492,uracil,U,uracil,0.051",
        "3,GSM4,LlimD.3,DBY9497,leucine,L,leucine,0.336",
    ]
    census = json.loads((root / "preprocess" / "array_features.json").read_text())
    assert census == {
        "source_records": 4,
        "stored_records": 4,
        "n_features": 6,
        "n_keys": 4,
        "features_per_key": {"1": 2, "2": 2},
        "control_features": {"BrightCorner": 2, "NegativeControl": 1},
        "released_cells_per_column": 24,
        "stored_values_per_layer": 16,
        "feature_values_combined_by_mean": 8,
        "columns_not_stored": ["R_MEAN_SIGNAL", "G_MEAN_SIGNAL"],
        "cells_not_stored": 48,
    }


# --------------------------------------------------------------------------- #
# verify_build
# --------------------------------------------------------------------------- #
def _verified_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mirror_soft: str | None = None
) -> tuple[Path, Path]:
    """A synthetic store plus a data root whose raw mirror holds ``mirror_soft``."""
    root = _raw_root(tmp_path, _soft_text(), _matrix_text())
    b.MicroarrayBrauer2008Dataset(root=str(root)).close_lmdb()
    data_root = tmp_path / "dr"
    soft = _write_gz(
        data_root / b.RAW_DIR_REL / b.SOFT.relpath, mirror_soft or _soft_text()
    )
    monkeypatch.setattr(b, "SOFT", b.SOFT.model_copy(update={"sha256": _sha(soft)}))
    monkeypatch.setattr(b, "SOURCED_VALUES", ())
    monkeypatch.setattr(
        "torchcell.verification.runners._sgd_gene_set",
        lambda data_root: {"YAL001C", "YBR001C"},
    )
    return root, data_root


def _rows(report: Any) -> dict[str, Any]:
    return {result.name: result for result in report.results}


def test_verify_build_passes_a_store_that_is_the_release(
    synthetic: None,
    tmp_path: Path,
    raw_pin_calls: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, data_root = _verified_store(tmp_path, monkeypatch)
    report = b.verify_build(str(root), str(data_root))
    assert report.dataset_name == "microarray_brauer2008"
    assert report.provenance.citation_key == b.CITATION_KEY
    assert report.passed is True
    rows = _rows(report)
    assert list(rows) == [
        "structural",
        "count",
        "name_completeness",
        "released_value_fidelity",
        "reference_log2_zero",
        "sourced_value_audit",
        "released_name_containment_sgd",
    ]
    assert rows["count"].details == {"observed": 4, "expected": 4}
    assert rows["name_completeness"].details == {
        "n_layers": 16,
        "n_name_sets": 1,
        "n_names": [4],
    }
    assert rows["released_value_fidelity"].details == {
        "n_stored": 4,
        "n_released": 4,
        "n_stored_not_released": 0,
        "n_released_not_stored": 0,
    }
    assert rows["reference_log2_zero"].message == (
        "0 of 16 reference log2 ratios are not 0"
    )
    assert rows["sourced_value_audit"].details == {"n_sourced": 0, "failed": []}
    containment = rows["released_name_containment_sgd"]
    assert containment.passed is True
    assert containment.message == (
        "finding: 1 of 4 released feature names are S288C gene ids"
    )
    assert containment.details == {
        "n_names": 4,
        "n_absent": 3,
        "absent_head": ["BrightCorner", "NegativeControl", "YEL021W"],
    }


def test_verify_build_fails_a_store_that_differs_from_the_mirror_release(
    synthetic: None,
    tmp_path: Path,
    raw_pin_calls: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One released VALUE changed in the mirror: the stored record of that sample is
    not in the release, and the released sample is not stored.
    """
    changed = _soft_text().replace("1.25", "1.5", 1)
    assert changed != _soft_text()
    root, data_root = _verified_store(tmp_path, monkeypatch, mirror_soft=changed)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    report = b.verify_build(str(root))
    assert report.passed is False
    fidelity = _rows(report)["released_value_fidelity"]
    assert fidelity.passed is False
    assert fidelity.details == {
        "n_stored": 4,
        "n_released": 4,
        "n_stored_not_released": 1,
        "n_released_not_stored": 1,
    }
    assert fidelity.message == (
        "1 stored records are not in the GSE8825 release and 1 released samples "
        "are not stored"
    )


def test_verify_build_refuses_a_mirror_file_off_its_pin(
    synthetic: None,
    tmp_path: Path,
    raw_pin_calls: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, data_root = _verified_store(tmp_path, monkeypatch)
    monkeypatch.setattr(b, "SOFT", b.SOFT.model_copy(update={"sha256": "0" * 64}))
    with pytest.raises(RawSha256MismatchError):
        b.verify_build(str(root), str(data_root))


def test_the_verification_rows_fail_on_what_they_guard() -> None:
    """Closed forms: a record short one name, a nonzero reference ratio, and a quote
    that is not in its file.
    """
    full = {"YAL001C": 0.0, "YEL021W": 0.0}
    short = {"YAL001C": 0.5}

    def record(log2: dict[str, float], reference: dict[str, float]) -> dict[str, Any]:
        return {
            "experiment": {
                "phenotype": {"expression_log2_ratio": log2, "expression": full}
            },
            "reference": {
                "phenotype_reference": {
                    "expression_log2_ratio": reference,
                    "expression": full,
                }
            },
        }

    completeness = b._l1_name_completeness([record(full, full), record(short, full)])
    assert completeness.passed is False
    assert completeness.details == {"n_layers": 8, "n_name_sets": 2, "n_names": [1, 2]}
    zero = b._l3_reference_zero([record(full, {"YAL001C": 0.0, "YEL021W": 0.25})])
    assert zero.passed is False
    assert zero.message == "1 of 2 reference log2 ratios are not 0"


def test_the_provenance_audit_names_a_quote_that_left_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = tmp_path / b.CITATION_KEY / b.PAPER_MD
    paper.parent.mkdir(parents=True)
    paper.write_text("grown in chemostats at six rates")
    monkeypatch.setattr(b, "PAPER_MD_SHA256", _sha(paper))
    held = b._paper(6, "at six rates", page="Methods")
    gone = b._paper(7, "at seven rates", page="Methods")
    monkeypatch.setattr(b, "SOURCED_VALUES", (held,))
    passed = b._l3_provenance_audit(str(tmp_path))
    assert (passed.passed, passed.message) == (
        True,
        "1 sourced values backed by verbatim quotes",
    )
    monkeypatch.setattr(b, "SOURCED_VALUES", (held, gone))
    failed = b._l3_provenance_audit(str(tmp_path))
    assert failed.passed is False
    assert failed.message == "1/2 sourced values failed the audit"
    assert failed.details["n_sourced"] == 2
    assert len(failed.details["failed"]) == 1


def test_process_refuses_a_series_matrix_that_disagrees(
    synthetic: None, tmp_path: Path
) -> None:
    root = _raw_root(tmp_path, _soft_text(), _matrix_text(GSM1_3="9"))
    with pytest.raises(RuntimeError) as err:
        b.MicroarrayBrauer2008Dataset(root=str(root))
    assert str(err.value) == "GSM1: series matrix VALUE differs from the SOFT VALUE"
    assert not (root / "processed" / "lmdb").exists()


def test_ledgers_refuse_a_record_count_off_the_release(
    synthetic: None, tmp_path: Path
) -> None:
    dataset = b.MicroarrayBrauer2008Dataset.__new__(b.MicroarrayBrauer2008Dataset)
    with pytest.raises(RuntimeError) as err:
        dataset._write_ledgers(_release(tmp_path), 3)
    assert str(err.value) == "wrote 3 records for 4 released samples"


def _staged_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A raw mirror of synthetic bytes with its manifest, the module pins repointed."""
    data_root = tmp_path / "dr"
    mirror = data_root / b.RAW_DIR_REL
    staged = []
    for raw in b.RAW_FILES:
        path = mirror / raw.relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"synthetic {raw.relpath}".encode())
        staged.append(raw.model_copy(update={"sha256": _sha(path)}))
    monkeypatch.setattr(b, "RAW_FILES", tuple(staged))
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": b.CITATION_KEY,
                "files": [
                    {
                        "path": raw.relpath,
                        "role": raw.role,
                        "bytes": 1,
                        "sha256": raw.sha256,
                    }
                    for raw in staged
                ],
            }
        )
    )
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    return data_root


def test_download_links_the_pinned_files_and_refuses_a_manifest_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = _staged_mirror(tmp_path, monkeypatch)
    assert b.raw_mirror_dir() == data_root / "torchcell-raw" / b.CITATION_KEY
    manifest = b.load_manifest()
    with pytest.raises(KeyError):
        b.manifest_sha256(manifest, "absent.txt")
    dataset = b.MicroarrayBrauer2008Dataset.__new__(b.MicroarrayBrauer2008Dataset)
    dataset.root = str(tmp_path / "store")
    assert dataset.raw_file_names == [
        "GSE8825_family.soft.gz",
        "GSE8825_series_matrix.txt.gz",
    ]
    b.MicroarrayBrauer2008Dataset.download(dataset)
    raw = tmp_path / "store" / "raw"
    assert sorted(os.listdir(raw)) == [
        "GSE8825_family.soft.gz",
        "GSE8825_series_matrix.txt.gz",
    ]
    assert os.readlink(raw / "GSE8825_family.soft.gz") == str(
        data_root / b.RAW_DIR_REL / "data/GSE8825_family.soft.gz"
    )
    (data_root / b.RAW_DIR_REL / b.RAW_FILES[1].relpath).rename(tmp_path / "moved")
    with pytest.raises(RuntimeError) as err:
        b.MicroarrayBrauer2008Dataset.download(dataset)
    assert str(err.value).startswith("required raw artifact missing from mirror: ")
    off = b.RAW_FILES[0].model_copy(update={"sha256": "0" * 64})
    monkeypatch.setattr(b, "RAW_FILES", (off, b.RAW_FILES[1]))
    with pytest.raises(ManifestPinMismatchError):
        b.MicroarrayBrauer2008Dataset.download(dataset)


def test_main_builds_under_the_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built: list[dict[str, Any]] = []

    class _Fake:
        name = "MicroarrayBrauer2008Dataset"

        def __init__(self, **kwargs: Any) -> None:
            built.append(kwargs)

        def __len__(self) -> int:
            return 36

    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(b, "MicroarrayBrauer2008Dataset", _Fake)
    b.main()
    assert built == [
        {
            "root": str(tmp_path / "data/torchcell/microarray_brauer2008"),
            "io_workers": 0,
        }
    ]
    assert capsys.readouterr().out == "MicroarrayBrauer2008Dataset: 36 records\n"


# --------------------------------------------------------------------------- #
# the real mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_RAW = osp.join(_data_root(), b.RAW_DIR_REL)
_LIBRARY = osp.join(_data_root(), "torchcell-library")


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_RAW, "manifest.json")),
    reason="Brauer 2008 raw mirror not on disk",
)
def test_the_release_is_the_pinned_gse8825() -> None:
    manifest = b.load_manifest(_data_root())
    for raw in b.RAW_FILES:
        assert b.manifest_sha256(manifest, raw.relpath) == raw.sha256
        assert _sha(Path(_RAW) / raw.relpath) == raw.sha256
        assert (Path(_RAW) / raw.relpath).stat().st_size == raw.bytes
    release = b.read_soft(Path(_RAW) / b.SOFT.relpath)
    b.check_series_matrix(
        release, b.read_series_matrix(Path(_RAW) / b.SERIES_MATRIX.relpath)
    )
    assert (len(release.samples), len(release.features)) == (36, 10807)
    assert sum(len(s.log2_ratio) for s in release.samples) == 389_052
    by_name = release.features_by_name
    assert len(by_name) == 6260
    sizes: dict[int, int] = {}
    for positions in by_name.values():
        sizes[len(positions)] = sizes.get(len(positions), 0) + 1
    assert sizes == {1: 2249, 2: 4007, 10: 1, 89: 1, 122: 1, 323: 1}
    assert {n: len(by_name[n]) for n in ("BrightCorner", "NegativeControl")} == {
        "BrightCorner": 10,
        "NegativeControl": 89,
    }
    strains: dict[str, int] = {}
    for sample in release.samples:
        strains[sample.strain] = strains.get(sample.strain, 0) + 1
    assert strains == {"DBY10085": 24, "DBY9497": 6, "DBY9492": 6}
    assert [s.dilution_rate for s in release.samples[:6]] == [
        0.052,
        0.109,
        0.168,
        0.224,
        0.268,
        0.338,
    ]

    records = list(b.build_records(release, "MicroarrayBrauer2008Dataset"))
    assert len(records) == 36
    first, first_reference = records[0]
    assert release.samples[0].gsm == "GSM219267"
    assert isinstance(first.genotype, Genotype)
    assert first.genotype.perturbations == []
    assert first.environment.dilution_rate_per_hour == 0.052
    assert first.environment.media == b.MEDIA["G"]
    # YDR456W: features 3 and 7636 (VALUE -.844 and -.791; R 2003.026 and 3075.194)
    assert first.phenotype.expression_log2_ratio["YDR456W"] == (-0.844 + -0.791) / 2
    assert first.phenotype.expression["YDR456W"] == (2003.026 + 3075.194) / 2
    assert first_reference.phenotype_reference.expression["YDR456W"] == (
        (3595.422 + 5320.868) / 2
    )
    assert len(first.phenotype.expression_log2_ratio) == 6260
    # the ura3-52 strain under uracil limitation reads its own URA3 features low
    uracil, _ = records[30]
    assert release.samples[30].gsm == "GSM219297"
    assert uracil.environment.dilution_rate_per_hour == 0.051
    assert isinstance(uracil.genotype, Genotype)
    (allele,) = uracil.genotype.perturbations
    assert isinstance(allele, NamedAllelePerturbation)
    assert allele.allele_name == "ura3-52"
    assert uracil.phenotype.expression_log2_ratio["YEL021W"] == (-2.93 + -3.21) / 2
    assert uracil.phenotype.expression_log2_ratio["YCL018W"] == 0.351
    assert sum(len(e.phenotype.expression_log2_ratio) for e, _ in records) == 225_360


def _every_sourced_value() -> list[SourcedValue]:
    values = list(b.SOURCED_VALUES)
    for media in b.MEDIA.values():
        values += media.provenance
        for component in media.components:
            values += component.provenance
    return values


def test_every_sourced_value_pins_the_paper() -> None:
    values = _every_sourced_value()
    assert len(values) == 83
    assert {v.provenance.sha256 for v in values} == {b.PAPER_MD_SHA256}
    assert {v.provenance.citation_key for v in values} == {b.CITATION_KEY}
    assert all(v.quote.strip() for v in values)


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, b.CITATION_KEY)),
    reason="Brauer 2008 library mirror not on disk",
)
def test_every_quote_reads_from_the_library_mirror() -> None:
    failed = [
        value.quote
        for value in _every_sourced_value()
        if not audit_sourced_value(value, _LIBRARY).passed
    ]
    assert failed == []
