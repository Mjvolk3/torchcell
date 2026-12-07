# tests/torchcell/datasets/scerevisiae/test_gibney2013.py
# [[tests.torchcell.datasets.scerevisiae.test_gibney2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_gibney2013.py
"""Tests for the Gibney 2013 heat-shock death-rate loader.

Synthetic fixture: a scratch build of two hand-written files, six rows for the 30-50 C
experiment and five for the 37-50 C one, chosen to hold every case the release has: a
row with a death rate and a p-value, one with a death rate and no p-value, one with no
death rate (held out), a lower-case ORF, an ORF listed under two names and an exact
duplicate row. The reader is exercised on those same bytes. The ``data`` tests read the
deposited files and the OCR mirrors.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.schema import (
    AssayType,
    BarcodedKanMxDeletionPerturbation,
    CultureEnvironment,
    EndpointRule,
    EukaryoticStrainBackground,
    Genotype,
    MatingType,
    MeasurementType,
    PreCulture,
    PreCultureSource,
    SampleUnit,
    StrainEnvironmentResponseExperiment,
    StrainEnvironmentResponseExperimentReference,
    Temperature,
)
from torchcell.datasets.scerevisiae import gibney2013 as g
from torchcell.verification.sourced import ProvenanceGapReason

NA = "n/a"


def _line(
    orf: str,
    name: str,
    tag: str,
    significant: str,
    rate: str,
    p_value: str,
    r_squared: str,
) -> str:
    counted = tag != NA
    cells = [
        orf,
        name,
        tag,
        significant,
        "211" if counted else NA,
        "64.81" if counted else NA,
        "6.00E-05" if counted else NA,
        "7.37E-05",
        "3.19E-06",
        NA,
        "1.82E-06",
        "4.61E-07",
        rate,
        p_value,
        r_squared,
    ]
    return "\t".join(cells)


S1_LINES = [
    _line("YGR240C", "PFK1", "DOWN", "YES", "-28.98", "0", "0.877"),
    _line("YEL027W", "TFP3", "DOWN", "YES", "-1.3", "0.413", "0.0879"),
    _line("YEL027W", "CUP5", "DOWN", "YES", "-1.3", "0.413", "0.0879"),
    _line("YDL227C", "HO", "UP", "YES", "0", "0.997", "0.000143"),
    _line("YBR001C", "NTH2", "UP", "NO", "2.5", NA, NA),
    _line("YPR132W", "RPS23B", NA, "NO", NA, NA, NA),
]
S2_LINES = [
    _line("YGR240C", "PFK1", "DN", "YES", "-29.39", "0", "0.875"),
    _line("YDL020C", "RPN4", "DN", "YES", "-4.14", "0.04", "0.786"),
    _line("YDL020C", "RPN4", "DN", "YES", "-4.14", "0.04", "0.786"),
    _line("YML009c", "MRPL39", "UP", "YES", "-0.77", "0.523", "0.357"),
    _line("YAL043C-a", "YAL043C-A", "UP", "NO", NA, NA, NA),
]


def _payload(lines: list[str]) -> bytes:
    return "\r".join(["\t".join(g.HEADER), *lines]).encode("ascii")


def _specs(tmp_path: Path) -> tuple[g.ExperimentSpec, g.ExperimentSpec]:
    """The two experiments re-pinned to the synthetic bytes and their counts."""
    out = []
    for spec, lines, counts in (
        (g.EXPERIMENTS[0], S1_LINES, (6, 5, 4, 4)),
        (g.EXPERIMENTS[1], S2_LINES, (5, 4, 4, 4)),
    ):
        payload = _payload(lines)
        raw = g.RawFile(
            filename=spec.raw.filename,
            sha256=hashlib.sha256(payload).hexdigest(),
            bytes=len(payload),
        )
        out.append(
            spec.model_copy(
                update={
                    "raw": raw,
                    "released_rows": counts[0],
                    "death_rates": counts[1],
                    "significant_yes": counts[2],
                    "p_values": counts[3],
                }
            )
        )
    return out[0], out[1]


def _build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real scratch build of the synthetic release (9 records of 11 rows)."""
    specs = _specs(tmp_path)
    monkeypatch.setattr(g, "EXPERIMENTS", specs)
    raw = tmp_path / "gibney" / "raw"
    raw.mkdir(parents=True)
    for spec, lines in zip(specs, (S1_LINES, S2_LINES), strict=True):
        (raw / spec.raw.filename).write_bytes(_payload(lines))
    return g.HeatShockSurvivalGibney2013Dataset(root=str(tmp_path / "gibney"))


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    dataset = _build(tmp_path, monkeypatch)
    yield dataset
    dataset.close_lmdb()


def _exp(dataset: Any, idx: int) -> StrainEnvironmentResponseExperiment:
    return StrainEnvironmentResponseExperiment.model_validate(
        dataset[idx]["experiment"]
    )


def _deletion(dataset: Any, idx: int) -> BarcodedKanMxDeletionPerturbation:
    genotype = _exp(dataset, idx).genotype
    assert isinstance(genotype, Genotype)
    (perturbation,) = genotype.perturbations
    assert isinstance(perturbation, BarcodedKanMxDeletionPerturbation)
    return perturbation


def _ref(dataset: Any, idx: int) -> StrainEnvironmentResponseExperimentReference:
    return StrainEnvironmentResponseExperimentReference.model_validate(
        dict(dataset[idx]["reference"])
    )


# --------------------------------------------------------------------------- #
# The build
# --------------------------------------------------------------------------- #
def test_ledger_accounts_every_released_row(built: Any) -> None:
    """11 released rows = 9 records + 2 rows whose death rate is n/a, each listed."""
    assert len(built) == 9
    log = json.loads(Path(built.preprocess_dir, "dropped_records.json").read_text())
    assert (
        log["source_records"],
        log["kept_records"],
        log["dropped_records"],
        log["unperturbed_records"],
    ) == (11, 9, 2, 0)
    (rule,) = log["rules"]
    assert rule["rule"] == "death_rate_not_released"
    assert rule["scope"] == "strain"
    assert rule["n_records"] == 2
    assert rule["items"] == [
        "Dataset S1 row 6: YPR132W RPS23B",
        "Dataset S2 row 5: YAL043C-a YAL043C-A",
    ]


def test_each_record_is_one_released_death_rate(built: Any) -> None:
    rates = [_exp(built, i).phenotype.environment_response for i in range(9)]
    assert rates == [-28.98, -1.3, -1.3, 0.0, 2.5, -29.39, -4.14, -4.14, -0.77]
    p_values = [_exp(built, i).phenotype.environment_response_p_value for i in range(9)]
    assert p_values == [0.0, 0.413, 0.413, 0.997, None, 0.0, 0.04, 0.04, 0.523]
    phenotype = _exp(built, 0).phenotype
    assert phenotype.measurement_type is MeasurementType.relative_fitness
    assert phenotype.assay_type is AssayType.pooled_survival_barcode
    assert (phenotype.n_samples, phenotype.sample_unit) == (
        1,
        SampleUnit.biological_replicate,
    )
    assert phenotype.units == g.UNITS
    assert phenotype.environment_response_se is None
    assert phenotype.gapped_fields() == {
        "environment_response_uncertainty",
        "environment_response_se",
    }
    assert {gap.reason for gap in phenotype.provenance_gaps} == {
        ProvenanceGapReason.not_released_by_primary
    }


def test_rows_sharing_an_orf_stay_distinct_by_their_position(built: Any) -> None:
    """The release's own duplicates are stored, each under its row in its file."""
    ids = [_exp(built, i).phenotype.replicate_id for i in range(9)]
    assert ids == [
        None,
        "Dataset S1 row 2",
        "Dataset S1 row 3",
        None,
        None,
        None,
        "Dataset S2 row 2",
        "Dataset S2 row 3",
        None,
    ]
    assert [_deletion(built, i).perturbed_gene_name for i in (1, 2)] == ["TFP3", "CUP5"]
    assert _exp(built, 6).phenotype != _exp(built, 7).phenotype


def test_every_strain_is_a_kanmx_deletion_named_as_released(built: Any) -> None:
    names = [
        (
            _deletion(built, i).systematic_gene_name,
            _deletion(built, i).perturbed_gene_name,
        )
        for i in range(9)
    ]
    assert names == [
        ("YGR240C", "PFK1"),
        ("YEL027W", "TFP3"),
        ("YEL027W", "CUP5"),
        ("YDL227C", "HO"),
        ("YBR001C", "NTH2"),
        ("YGR240C", "PFK1"),
        ("YDL020C", "RPN4"),
        ("YDL020C", "RPN4"),
        ("YML009C", "MRPL39"),
    ]
    deletion = _deletion(built, 5)
    assert deletion.collection == "prototrophic deletion collection"
    assert deletion.cassette == "kanMX"
    assert (deletion.barcode, deletion.downtag_barcode) == (None, None)
    assert deletion.gapped_fields() == {"barcode", "downtag_barcode"}
    notes = {gap.note for gap in deletion.provenance_gaps}
    assert notes == {
        "the release names the tag this strain was read by ('Barcode Used' = DN) and "
        "no barcode sequence"
    }
    assert g.stored_orf("YAL043C-a") == "YAL043C-A"


def test_the_two_experiments_differ_only_in_the_pre_culture(built: Any) -> None:
    first, second = _exp(built, 0).environment, _exp(built, 5).environment
    assert isinstance(first, CultureEnvironment)
    for environment in (first, second):
        assert environment.temperature == Temperature(value=50.0)
        assert environment.duration_hours == 0.25
        assert environment.perturbations == []
        assert environment.aerobicity is None
        assert environment.gapped_fields() == {"aerobicity"}
        assert environment.dilution_rate_per_hour is None
        culture = environment.culture_format
        assert culture is not None
        assert (
            culture.vessel,
            culture.working_volume_ul,
            culture.inoculum_cells,
            culture.endpoint,
        ) == ("microcentrifuge tube", 1000.0, 2e8, EndpointRule.fixed_duration)
    assert first.media == second.media
    steady, shifted = first.pre_culture, second.pre_culture
    assert steady is not None and shifted is not None
    assert (
        steady.source,
        steady.temperature,
        steady.duration_hours,
        steady.source_label,
    ) == (PreCultureSource.timed_culture, Temperature(value=30.0), 15.0, "30–50 °C")
    assert (
        shifted.source,
        shifted.temperature,
        shifted.duration_hours,
        shifted.source_label,
    ) == (PreCultureSource.timed_culture, Temperature(value=37.0), 1.0, "37–50 °C")
    assert steady.medium == shifted.medium == first.media
    assert first.model_copy(update={"pre_culture": None}) == second.model_copy(
        update={"pre_culture": None}
    )


def test_the_medium_is_table_s5(built: Any) -> None:
    media = _exp(built, 0).environment.media
    assert media.name == (
        "phosphate-limited chemostat medium (Gibney 2013 SI Table S5), liquid"
    )
    assert (media.state, media.is_synthetic) == ("liquid", True)
    amounts = {
        component.compound.name: (
            component.concentration.value if component.concentration else None,
            str(component.concentration.unit) if component.concentration else None,
            component.role.value,
        )
        for component in media.components
    }
    assert amounts == {
        "potassium dihydrogen phosphate": (0.01, "g/L", "bulk_salt"),
        "calcium chloride dihydrate": (0.1, "g/L", "bulk_salt"),
        "magnesium sulfate heptahydrate": (0.5, "g/L", "bulk_salt"),
        "potassium chloride": (0.1, "g/L", "bulk_salt"),
        "ammonium sulfate": (5.0, "g/L", "nitrogen_source"),
        "sodium chloride": (0.1, "g/L", "bulk_salt"),
        "D-glucose": (5.0, "g/L", "carbon_source"),
        "1000X vitamins (Gibney 2013 SI Table S5)": (0.1, "percent_v/v", "vitamin"),
        "1000X metals (Gibney 2013 SI Table S5)": (0.1, "percent_v/v", "trace_element"),
    }
    assert media.open_gaps == [
        "1000X vitamins (Gibney 2013 SI Table S5)",
        "1000X metals (Gibney 2013 SI Table S5)",
    ]


def test_one_reference_per_experiment_on_the_collection_background(built: Any) -> None:
    first, second = _ref(built, 0), _ref(built, 5)
    assert first != second
    assert first.environment_reference == _exp(built, 0).environment
    assert second.environment_reference == _exp(built, 5).environment
    phenotype = first.phenotype_reference
    assert phenotype.environment_response == 0.0
    assert phenotype.measurement_type is MeasurementType.relative_fitness
    assert phenotype.assay_type is AssayType.pooled_survival_barcode
    assert phenotype.units == g.UNITS_REFERENCE
    background = first.genome_reference.background
    assert isinstance(background, EukaryoticStrainBackground)
    assert background.name == "prototrophic deletion collection (Gibney 2013)"
    assert (background.mating_type, background.ploidy) == (MatingType.a, "haploid")
    assert [allele.allele_name for allele in background.alleles] == [
        "can1Δ::STE2pr-Sp_his5",
        "lyp1Δ",
        "his3Δ1",
    ]
    assert [allele.systematic_gene_name for allele in background.alleles] == [
        "YEL063C",
        "YNL268W",
        "YOR202W",
    ]
    assert all(allele.provenance for allele in background.alleles)
    assert first.genome_reference.assembly_set == "sgd_S288C_R64-4-1_20230830"
    publication = dict(built[0]["publication"])
    assert publication["doi"] == "10.1073/pnas.1318100110"


def test_inline_construction_hooks_are_inert(built: Any) -> None:
    assert built.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        built.create_experiment()
    assert built.raw_file_names == ["si2.txt", "si3.txt"]
    assert built.experiment_class is StrainEnvironmentResponseExperiment
    assert built.reference_class is StrainEnvironmentResponseExperimentReference
    assert built.organism.value == "scerevisiae"
    with pytest.raises(RuntimeError, match="3 released rows != 1 records"):
        built._drop_log(3, 1, ["one row"])


# --------------------------------------------------------------------------- #
# The reader and the release check
# --------------------------------------------------------------------------- #
def test_reader_keeps_every_cell_verbatim(tmp_path: Path) -> None:
    path = tmp_path / "s1.txt"
    path.write_bytes(_payload(S1_LINES))
    rows = g.read_release(path)
    assert [row.row for row in rows] == [1, 2, 3, 4, 5, 6]
    first, last = rows[0], rows[-1]
    assert first.cells == (
        "YGR240C",
        "PFK1",
        "DOWN",
        "YES",
        "211",
        "64.81",
        "6.00E-05",
        "7.37E-05",
        "3.19E-06",
        "n/a",
        "1.82E-06",
        "4.61E-07",
        "-28.98",
        "0",
        "0.877",
    )
    assert (first.orf, first.name, first.barcode_used, first.significant) == (
        "YGR240C",
        "PFK1",
        "DOWN",
        "YES",
    )
    assert (first.death_rate, first.p_value, first.has_death_rate) == (
        "-28.98",
        "0",
        True,
    )
    assert (last.death_rate, last.p_value, last.has_death_rate) == ("n/a", "n/a", False)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"ORF\tName\rYAL001C\tTFC3", "unexpected header"),
        (_payload(["YAL001C\tTFC3"]), "data row 1 is not 15 non-empty cells"),
        (
            _payload([_line("YAL001C", "", "UP", "YES", "1", "0.5", "0.1")]),
            "data row 1 is not 15 non-empty cells",
        ),
        (
            _payload([_line("YAL001C", "TFC3", "BOTH", "YES", "1", "0.5", "0.1")]),
            "unknown flag",
        ),
        (
            _payload([_line("YAL001C", "TFC3", "UP", "MAYBE", "1", "0.5", "0.1")]),
            "unknown flag",
        ),
        (
            _payload([_line("YAL001C", "TFC3", "UP", "YES", "fast", "0.5", "0.1")]),
            "could not convert string to float",
        ),
    ],
)
def test_reader_refuses_what_the_release_does_not_write(
    tmp_path: Path, payload: bytes, message: str
) -> None:
    path = tmp_path / "bad.txt"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match=message):
        g.read_release(path)


def test_check_release_holds_the_counts(tmp_path: Path) -> None:
    spec, _ = _specs(tmp_path)
    path = tmp_path / "s1.txt"
    path.write_bytes(_payload(S1_LINES))
    rows = g.read_release(path)
    g.check_release(spec, rows)
    with pytest.raises(
        RuntimeError, match=r"= \(5, 5, 4, 4\), expected \(6, 5, 4, 4\)"
    ):
        g.check_release(spec, rows[:5])
    orphan = rows[-1].model_copy(update={"p_value": "0.5"})
    loose = spec.model_copy(update={"p_values": 5})
    with pytest.raises(RuntimeError, match="a p-value without a death rate"):
        g.check_release(loose, [*rows[:5], orphan])


def test_module_counts_are_the_release_counts() -> None:
    assert (g.RELEASED_ROWS, g.EXPECTED_RECORDS, g.HELD_OUT_ROWS) == (7785, 7217, 568)
    assert [
        (spec.key, spec.dataset_label, spec.released_rows, spec.death_rates)
        for spec in g.EXPERIMENTS
    ] == [("30-50", "Dataset S1", 3875, 3548), ("37-50", "Dataset S2", 3910, 3669)]
    assert g.TABLE_S7_MAPPED.value == (3875, 3910)
    assert g.TABLE_S7_FILTERED.value == (2954, 3160)
    assert [spec.significant_yes for spec in g.EXPERIMENTS] == [2954, 3160]


# --------------------------------------------------------------------------- #
# The schema additions this loader rests on
# --------------------------------------------------------------------------- #
def test_pre_culture_temperature_is_left_out_of_the_dump_when_unstated() -> None:
    plain = PreCulture(source=PreCultureSource.overnight_culture)
    assert "temperature" not in plain.model_dump()
    stated = PreCulture(
        source=PreCultureSource.timed_culture, temperature=Temperature(value=37.0)
    )
    assert stated.model_dump()["temperature"]["value"] == 37.0
    assert PreCulture.model_validate(stated.model_dump()) == stated
    assert AssayType("pooled_survival_barcode") is AssayType.pooled_survival_barcode


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def test_download_links_both_files_and_refuses_a_bad_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = _specs(tmp_path)
    monkeypatch.setattr(g, "EXPERIMENTS", specs)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    cls = g.HeatShockSurvivalGibney2013Dataset
    dataset = cls.__new__(cls)
    raw_dir = tmp_path / "store" / "raw"
    monkeypatch.setattr(cls, "raw_dir", property(lambda self: str(raw_dir)))
    with pytest.raises(RuntimeError, match="raw mirror manifest missing"):
        dataset.download()

    mirror = g.raw_mirror_dir()
    assert mirror == tmp_path / "torchcell-raw" / "gibneyYeastMetabolicSignaling2013"
    (mirror / "si").mkdir(parents=True)
    records = [
        SimpleNamespace(path=spec.raw.raw_rel, sha256=spec.raw.sha256) for spec in specs
    ]
    manifest = SimpleNamespace(files=records)
    monkeypatch.setattr(g, "load_manifest", lambda root: manifest)
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        dataset.download()
    for spec, lines in zip(specs, (S1_LINES, S2_LINES), strict=True):
        (mirror / spec.raw.raw_rel).write_bytes(_payload(lines))
    dataset.download()
    assert (raw_dir / "si2.txt").read_bytes() == _payload(S1_LINES)
    assert (raw_dir / "si3.txt").read_bytes() == _payload(S2_LINES)

    assert g.manifest_sha256(manifest, "si/si3.txt") == specs[1].raw.sha256  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="si/si9.txt is not in the raw-mirror manifest"):
        g.manifest_sha256(manifest, "si/si9.txt")  # type: ignore[arg-type]
    records[0].sha256 = "f" * 64
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()


def _data_root() -> Path | None:
    root = os.environ.get("DATA_ROOT")
    return None if root is None else Path(root)


def _library_root() -> Path | None:
    root = _data_root()
    if root is None:
        return None
    library = root / "torchcell-library"
    return library if (library / g.CITATION_KEY / g.PAPER_MD).exists() else None


def _raw_present() -> bool:
    root = _data_root()
    return root is not None and all(
        (root / g.RAW_DIR_REL / spec.raw.raw_rel).exists() for spec in g.EXPERIMENTS
    )


@pytest.mark.data
@pytest.mark.skipif(_library_root() is None, reason="literature mirror not present")
def test_every_sourced_value_is_a_verbatim_quote_in_its_pinned_mirror() -> None:
    root = _library_root()
    assert root is not None
    assert len(g.SOURCED_VALUES) == 47
    for value in g.SOURCED_VALUES:
        payload = value.source_path(root).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == value.provenance.sha256
        assert value.quote in payload.decode("utf-8"), value.value


@pytest.mark.data
@pytest.mark.skipif(not _raw_present(), reason="raw mirror not present")
def test_the_deposited_release_reproduces_the_counts_and_table_2() -> None:
    root = _data_root()
    assert root is not None
    manifest = g.load_manifest(str(root))
    by_key: dict[str, dict[str, g.ReleaseRow]] = {}
    for spec in g.EXPERIMENTS:
        path = root / g.RAW_DIR_REL / spec.raw.raw_rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec.raw.sha256
        assert g.manifest_sha256(manifest, spec.raw.raw_rel) == spec.raw.sha256
        assert path.stat().st_size == spec.raw.bytes
        rows = g.read_release(path)
        g.check_release(spec, rows)
        by_key[spec.key] = {row.name: row for row in rows}
        # Rows with a death rate that share an ORF in their file: every one is stored,
        # each carrying a replicate_id (S1: YEL027W twice; S2: eight ORFs twice).
        rated = [row for row in rows if row.has_death_rate]
        occurrences = Counter(g.stored_orf(row.orf) for row in rated)
        shared = sum(1 for row in rated if occurrences[g.stored_orf(row.orf)] > 1)
        assert shared == {"30-50": 2, "37-50": 16}[spec.key]
    # The paper's Table 2 prints these death rates for the two experiments.
    table_2 = {
        "PFK1": ("-28.98", "-29.39"),
        "TPS2": ("-24.72", "-24.29"),
        "SET3": ("-8.05", "-11.07"),
        "HSP104": ("-14.82", "-9.21"),
    }
    for name, (first, second) in table_2.items():
        assert by_key["30-50"][name].death_rate == first
        assert by_key["37-50"][name].death_rate == second
    assert by_key["30-50"]["PFK1"].orf == "YGR240C"
    assert by_key["30-50"]["HO"].cells[4] == "1496549"
