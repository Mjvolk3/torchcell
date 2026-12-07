# tests/torchcell/datasets/scerevisiae/test_christiano2014.py
# [[tests.torchcell.datasets.scerevisiae.test_christiano2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_christiano2014.py
"""Christiano 2014 loader: the Table S1 reader, the key rule, the checks and one build.

Synthetic Table S1 (a real ``.xlsx`` written with openpyxl, eight data rows on worksheet
rows 2 to 9), one row per case the release holds:

====  ===========  ================  ==========================================
row   UNIPROT      ENSG              case
====  ===========  ================  ==========================================
2     Q04372       YMR028W           plain row (the released TAP42 values)
3     P1;P2        YKL163W;YKL164C   protein group, key is the cell verbatim
4     P38088-2     (empty)           no ORF: keyed by UNIPROT and row
5     P07263       YPR033C           ORF filed twice: keyed by ORF and row
6     P07263-2     YPR033C           the second filing, R2 below 0.9
7     P35999       YKL134C           "Gene name" is an Excel date
8     P00401       Q0045             n.d. / ">= 100": right-censored
9     P10127       YGL256W           n.d. / ">= 100": right-censored
====  ===========  ================  ==========================================

Numeric rows carry ``t1/2 (min) = ln 2 / rate`` and ``t1/2 (hours) = t1/2 (min) / 60``
exactly, so the two identity checks pass with zero error. The build is one record with
eight keys: 6 uncensored, 2 right-censored at 100 h = 6,000 min and a rate of
``ln 2 / 6000``.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import os.path as osp
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import ManifestPinMismatchError, Organism
from torchcell.datamodels.schema import (
    Censoring,
    ComponentDefinition,
    ConcentrationUnit,
    EukaryoticStrainBackground,
    Genotype,
    MatingType,
    MediaComponentRole,
    ProteinTurnoverExperiment,
    ProteinTurnoverExperimentReference,
    StrainReferenceGenome,
)
from torchcell.datasets.scerevisiae import christiano2014 as c
from torchcell.literature.manifest import ROLE_SI_DATA, ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason, audit_sourced_value

LN2 = math.log(2)
OCT1_DATE = dt.datetime(2014, 10, 1)
BOUND_RATE = LN2 / 6000.0


def _numeric(
    uniprot: str,
    ensg: str | None,
    rate: float,
    r2: float,
    cv: float,
    gene: Any,
    protein: str | None,
) -> tuple[Any, ...]:
    half_life = LN2 / rate
    return (uniprot, ensg, rate, r2, half_life, half_life / 60.0, cv, gene, protein)


def _censored(
    uniprot: str, ensg: str, r2: float, cv: float, gene: str
) -> tuple[Any, ...]:
    return (uniprot, ensg, "n.d.", r2, "n.d.", ">= 100", cv, gene, f"{gene} protein")


CELLS: list[tuple[Any, ...]] = [
    _numeric("Q04372", "YMR028W", 0.08453947, 0.9983482, 0.01077811, "TAP42", "Tap42"),
    _numeric("P1;P2", "YKL163W;YKL164C", 0.004, 0.95, 0.02, "PIR3;PIR1", "Pir"),
    _numeric("P38088-2", None, 0.008940263, 0.9355388, 0.03059147, None, None),
    _numeric("P07263", "YPR033C", 0.001588132, 0.9967345, 0.001172293, "HTS1", "HisRS"),
    _numeric("P07263-2", "YPR033C", 0.001230777, 0.85, 0.003122771, None, None),
    _numeric("P35999", "YKL134C", 0.001766186, 1, 0.001100509, OCT1_DATE, "Oct1"),
    _censored("P00401", "Q0045", 0.8273915, 0.04805905, "COX1"),
    _censored("P10127", "YGL256W", 0.866811, 0.00909802, "ADH4"),
]
KEYS = [
    "YMR028W",
    "YKL163W;YKL164C",
    "P38088-2 | Table S1 row 4",
    "YPR033C | Table S1 row 5",
    "YPR033C | Table S1 row 6",
    "YKL134C",
    "Q0045",
    "YGL256W",
]
RATES = [0.08453947, 0.004, 0.008940263, 0.001588132, 0.001230777, 0.001766186]


def _write_workbook(
    path: Path, cells: list[tuple[Any, ...]], header: Any = None
) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = c.TABLE_S1_SHEET
    sheet.append(list(header or c.HEADER))
    for row in cells:
        sheet.append(list(row))
    workbook.save(str(path))


def _rows() -> list[c.ReleaseRow]:
    return [c.parse_row(index, cells) for index, cells in enumerate(CELLS, 2)]


def _pin_synthetic_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic table's own counts in place of the pinned release's."""
    monkeypatch.setattr(c, "EXPECTED_ROWS", 8)
    monkeypatch.setattr(c, "EXPECTED_CENSORED", 2)
    monkeypatch.setattr(c, "EXPECTED_TWICE_FILED", 2)
    monkeypatch.setattr(c, "EXPECTED_WITHOUT_ORF", 1)
    monkeypatch.setattr(c, "EXPECTED_R2_AT_LEAST_FILTER", 5)


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real scratch build of the synthetic Table S1 (one record, eight keys)."""
    _pin_synthetic_counts(monkeypatch)
    root = tmp_path / "christiano"
    raw = root / "raw"
    raw.mkdir(parents=True)
    _write_workbook(raw / c.TABLE_S1_FILENAME, CELLS)
    dataset = c.ProteinTurnoverChristiano2014Dataset(root=str(root))
    yield dataset
    dataset.close_lmdb()


# --------------------------------------------------------------------------- #
# The reader
# --------------------------------------------------------------------------- #
def test_read_release_returns_every_row_cell_for_cell(tmp_path: Path) -> None:
    path = tmp_path / "table_s1.xlsx"
    _write_workbook(path, CELLS)
    rows = c.read_release(path)
    assert [row.row for row in rows] == [2, 3, 4, 5, 6, 7, 8, 9]
    first = rows[0]
    assert first == c.ReleaseRow(
        row=2,
        uniprot="Q04372",
        ensg="YMR028W",
        rate=0.08453947,
        r2=0.9983482,
        half_life_min=LN2 / 0.08453947,
        half_life_hours=LN2 / 0.08453947 / 60.0,
        bound_hours=None,
        cv_of_slope=0.01077811,
        gene_name="TAP42",
        protein_name="Tap42",
    )
    assert not first.censored
    assert (rows[2].ensg, rows[2].gene_name, rows[2].protein_name) == (None, None, None)
    # An integer R2 cell (the release has one) reads as a float.
    assert rows[5].r2 == 1.0
    # The Excel-mangled gene symbol is kept as the cell's ISO string.
    assert rows[5].gene_name == "2014-10-01T00:00:00"
    assert rows[6] == c.ReleaseRow(
        row=8,
        uniprot="P00401",
        ensg="Q0045",
        rate=None,
        r2=0.8273915,
        half_life_min=None,
        half_life_hours=None,
        bound_hours=100.0,
        cv_of_slope=0.04805905,
        gene_name="COX1",
        protein_name="COX1 protein",
    )
    assert [row.censored for row in rows] == [False] * 6 + [True, True]


def test_read_release_refuses_another_header(tmp_path: Path) -> None:
    path = tmp_path / "table_s1.xlsx"
    header = ("UNIPROT", "ORF", *c.HEADER[2:])
    _write_workbook(path, CELLS, header=header)
    with pytest.raises(c.SheetLayoutError, match="Table S1 header is"):
        c.read_release(path)


@pytest.mark.parametrize(
    ("cells", "message"),
    [
        (CELLS[0][:8], "row 2 has 8 cells"),
        ((None, *CELLS[0][1:]), "row 2 has no UNIPROT cell"),
        (("Q04372", 17, *CELLS[0][2:]), "row 2 'ENSG' is 17"),
        (("Q04372", "YMR028W", "fast", *CELLS[0][3:]), "'Degradation rates"),
        ((*CELLS[0][:3], True, *CELLS[0][4:]), "'R2 \\(quality of curve fitting\\)'"),
        ((*CELLS[0][:7], 12, "Tap42"), "row 2 'Gene name' is 12"),
        (
            ("P00401", "Q0045", "n.d.", 0.8, 9.0, ">= 100", 0.1, "COX1", None),
            "prints n.d. for the rate but 9.0 / '>= 100'",
        ),
        (
            ("P00401", "Q0045", "n.d.", 0.8, "n.d.", "> 100", 0.1, "COX1", None),
            "prints n.d. for the rate but 'n.d.' / '> 100'",
        ),
        (
            ("P00401", "Q0045", "n.d.", 0.8, "n.d.", 100.0, 0.1, "COX1", None),
            "prints n.d. for the rate but 'n.d.' / 100.0",
        ),
    ],
)
def test_parse_row_refuses_an_unexpected_cell(
    cells: tuple[Any, ...], message: str
) -> None:
    with pytest.raises(c.SheetLayoutError, match=message):
        c.parse_row(2, cells)


# --------------------------------------------------------------------------- #
# Keys and stored values
# --------------------------------------------------------------------------- #
def test_every_row_gets_its_own_key_under_its_released_identity() -> None:
    assert c.stored_keys(_rows()) == KEYS


def test_stored_keys_refuses_two_rows_on_one_key() -> None:
    rows = _rows()
    clash = rows[0].model_copy(update={"ensg": "P38088-2 | Table S1 row 4"})
    with pytest.raises(RuntimeError, match="two rows of Table S1 produce one record"):
        c.stored_keys([clash, *rows[1:]])


def test_a_censored_row_stores_its_bound_and_the_rate_the_bound_implies() -> None:
    rows = _rows()
    assert c.stored_half_life_min(rows[0]) == LN2 / 0.08453947
    assert c.stored_rate(rows[0]) == 0.08453947
    assert c.stored_half_life_min(rows[6]) == 6000.0
    assert c.stored_rate(rows[6]) == BOUND_RATE == pytest.approx(1.1552453e-4)


def test_a_row_with_neither_half_life_nor_bound_is_refused() -> None:
    broken = _rows()[0].model_copy(update={"half_life_min": None})
    with pytest.raises(RuntimeError, match="row 2 has neither a half-life nor a bound"):
        c.stored_half_life_min(broken)


def test_identity_errors_are_the_maximum_relative_departure() -> None:
    rows = _rows()
    assert c.half_life_identity_error(rows) == 0.0
    assert c.hours_identity_error(rows) == 0.0
    half_life = rows[1].half_life_min
    hours = rows[1].half_life_hours
    assert half_life is not None and hours is not None
    rows[1] = rows[1].model_copy(update={"half_life_min": half_life * 1.5})
    assert c.half_life_identity_error(rows) == pytest.approx(1 / 3)
    assert c.hours_identity_error(rows) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# check_release
# --------------------------------------------------------------------------- #
def test_check_release_returns_the_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    _pin_synthetic_counts(monkeypatch)
    book = c.check_release(_rows())
    assert book.model_dump() == {
        "dataset": "ProteinTurnoverChristiano2014Dataset",
        "release_rows": 8,
        "stored_keys": 8,
        "dropped_rows": 0,
        "censored_keys": 2,
        "uncensored_keys": 6,
        "twice_filed_rows": 2,
        "rows_without_orf": 1,
        "row_keyed": [KEYS[2], KEYS[3], KEYS[4]],
        "protein_group_rows": 1,
        "rows_r2_at_least_filter": 5,
        "half_life_identity_max_relative_error": 0.0,
        "hours_identity_max_relative_error": 0.0,
        "held_out_s_pombe_table_s2_rows": 3075,
        "held_out_hrd1_table_s5_rows": 50,
    }


def test_check_release_holds_the_table_to_the_pinned_counts() -> None:
    """Without the synthetic pins the eight rows are not the 3,772-row release."""
    with pytest.raises(RuntimeError, match="'release_rows': 8.*'release_rows': 3772"):
        c.check_release(_rows())


def _replaced(index: int, **update: Any) -> list[c.ReleaseRow]:
    rows = _rows()
    rows[index] = rows[index].model_copy(update=update)
    return rows


def test_check_release_refuses_a_repeated_uniprot_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_synthetic_counts(monkeypatch)
    with pytest.raises(RuntimeError, match="repeats a UNIPROT cell"):
        c.check_release(_replaced(1, uniprot="Q04372"))


def test_check_release_refuses_a_half_life_that_is_not_ln2_over_the_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_synthetic_counts(monkeypatch)
    rows = _rows()
    half_life, hours = rows[1].half_life_min, rows[1].half_life_hours
    assert half_life is not None and hours is not None
    rows[1] = rows[1].model_copy(
        update={"half_life_min": half_life * 1.01, "half_life_hours": hours * 1.01}
    )
    with pytest.raises(RuntimeError, match="departs from ln 2 / rate by 9.90e-03"):
        c.check_release(rows)


def test_check_release_refuses_hours_that_are_not_minutes_over_sixty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_synthetic_counts(monkeypatch)
    hours = _rows()[1].half_life_hours
    assert hours is not None
    with pytest.raises(RuntimeError, match=r"departs from t1/2 \(min\) / 60 by"):
        c.check_release(_replaced(1, half_life_hours=hours * 2))


def test_check_release_refuses_a_non_positive_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_synthetic_counts(monkeypatch)
    monkeypatch.setattr(c, "HALF_LIFE_IDENTITY_TOLERANCE", math.inf)
    with pytest.raises(RuntimeError, match="row 3 has the rate -0.004"):
        c.check_release(_replaced(1, rate=-0.004))


# --------------------------------------------------------------------------- #
# The build
# --------------------------------------------------------------------------- #
def _experiment(dataset: Any) -> ProteinTurnoverExperiment:
    return ProteinTurnoverExperiment.model_validate(dataset[0]["experiment"])


def test_the_build_is_one_record_holding_every_row(built: Any) -> None:
    assert len(built) == 1
    assert built.organism is Organism.scerevisiae
    assert built.raw_file_names == ["si2.xlsx"]
    assert built.experiment_class is ProteinTurnoverExperiment
    assert built.reference_class is ProteinTurnoverExperimentReference
    experiment = _experiment(built)
    assert experiment.dataset_name == "ProteinTurnoverChristiano2014Dataset"
    phenotype = experiment.phenotype
    assert list(phenotype.degradation_rate) == KEYS
    assert phenotype.degradation_rate == dict(
        zip(KEYS, [*RATES, BOUND_RATE, BOUND_RATE], strict=True)
    )
    assert phenotype.half_life == dict(
        zip(KEYS, [*(LN2 / rate for rate in RATES), 6000.0, 6000.0], strict=True)
    )
    assert phenotype.censoring == dict(
        zip(KEYS, [Censoring.uncensored] * 6 + [Censoring.right] * 2, strict=True)
    )
    assert phenotype.n_replicates == dict.fromkeys(KEYS, 1)
    assert phenotype.measurement_type == (
        "pulse_silac_heavy_lysine_chase_dilution_corrected_degradation_rate_per_minute"
    )
    assert phenotype.degradation_rate_se is None
    assert phenotype.synthesis_rate is None
    assert phenotype.replicate_id is None
    (gap,) = phenotype.provenance_gaps
    assert gap.field == "degradation_rate_se"
    assert gap.reason is ProvenanceGapReason.not_reported_by_primary
    assert gap.looked_in is not None
    assert gap.looked_in.sha256 == c.SI_MD_SHA256


def test_the_record_is_the_unperturbed_wild_type_in_the_chase_medium(
    built: Any,
) -> None:
    experiment = _experiment(built)
    assert isinstance(experiment.genotype, Genotype)
    assert experiment.genotype.perturbations == []
    assert built.gene_set == set()
    environment = experiment.environment
    assert environment.temperature is None
    (gap,) = environment.provenance_gaps
    assert gap.field == "temperature"
    assert gap.reason is ProvenanceGapReason.not_reported_by_primary
    media = environment.media
    assert media.state == "liquid"
    assert media.is_synthetic is True
    assert media.dropouts == []
    assert [
        (
            component.compound.name,
            component.role,
            component.concentration.value if component.concentration else None,
            component.concentration.unit if component.concentration else None,
            component.definition,
        )
        for component in media.components
    ] == [
        (
            "yeast nitrogen base",
            MediaComponentRole.other,
            6.7,
            ConcentrationUnit.g_per_l,
            ComponentDefinition.composition_deferred,
        ),
        (
            "drop-out mix without lysine (US Biological)",
            MediaComponentRole.other,
            2.0,
            ConcentrationUnit.g_per_l,
            ComponentDefinition.composition_deferred,
        ),
        (
            "D-glucose",
            MediaComponentRole.carbon_source,
            2.0,
            ConcentrationUnit.percent_w_v,
            ComponentDefinition.defined,
        ),
        (
            "L-lysine",
            MediaComponentRole.amino_acid,
            None,
            None,
            ComponentDefinition.defined,
        ),
    ]


def test_the_record_is_its_own_reference_on_by4742(built: Any) -> None:
    record = built[0]
    reference = ProteinTurnoverExperimentReference.model_validate(
        dict(record["reference"])
    )
    experiment = _experiment(built)
    assert reference.dataset_name == "ProteinTurnoverChristiano2014Dataset"
    assert reference.phenotype_reference == experiment.phenotype
    assert reference.environment_reference == experiment.environment
    genome = reference.genome_reference
    assert isinstance(genome, StrainReferenceGenome)
    assert (genome.species, genome.strain) == ("Saccharomyces cerevisiae", "BY4742")
    background = genome.background
    assert isinstance(background, EukaryoticStrainBackground)
    assert background.mating_type is MatingType.alpha
    assert background.ploidy == "haploid"
    assert [allele.allele_name for allele in background.alleles] == [
        "his3Δ1",
        "leu2Δ0",
        "lys2Δ0",
        "ura3Δ0",
    ]
    assert background.provenance == [
        c.SOURCED_VALUES["strain"],
        c.SOURCED_VALUES["strain_genotype"],
    ]
    assert record["publication"] == {
        **record["publication"],
        "pubmed_id": "25466257",
        "doi": "10.1016/j.celrep.2014.10.065",
        "doi_url": "https://doi.org/10.1016/j.celrep.2014.10.065",
    }


def test_the_sidecar_carries_every_released_cell_beside_its_key(built: Any) -> None:
    path = Path(built.preprocess_dir, "table_s1_rows.csv")
    with open(path, newline="", encoding="utf-8") as handle:
        lines = list(csv.reader(handle))
    assert lines[0] == list(c.SIDECAR_COLUMNS)
    assert len(lines) == 9
    assert lines[1][:6] == [
        "2",
        "YMR028W",
        "Q04372",
        "YMR028W",
        "0.08453947",
        "0.9983482",
    ]
    assert lines[1][9:] == ["0.01077811", "TAP42", "Tap42"]
    # No ORF cell: empty in the sidecar, keyed by accession and row in the record.
    assert lines[3][:4] == ["4", "P38088-2 | Table S1 row 4", "P38088-2", ""]
    assert lines[5][1:6] == [
        "YPR033C | Table S1 row 6",
        "P07263-2",
        "YPR033C",
        "0.001230777",
        "0.85",
    ]
    assert lines[6][10] == "2014-10-01T00:00:00"
    # A censored row: no rate and no half-life cell, the printed bound, R2 and Cv.
    assert lines[7] == [
        "8",
        "Q0045",
        "P00401",
        "Q0045",
        "",
        "0.8273915",
        "",
        "",
        "100.0",
        "0.04805905",
        "COX1",
        "COX1 protein",
    ]


def test_the_ledger_accounts_for_every_released_row(built: Any) -> None:
    book = json.loads(
        Path(built.preprocess_dir, "christiano2014_ledger.json").read_text()
    )
    assert (
        book["dataset"],
        book["release_rows"],
        book["stored_keys"],
        book["dropped_rows"],
        book["censored_keys"],
        book["uncensored_keys"],
    ) == ("ProteinTurnoverChristiano2014Dataset", 8, 8, 0, 2, 6)
    assert book["row_keyed"] == [KEYS[2], KEYS[3], KEYS[4]]


def test_the_unused_hooks(built: Any) -> None:
    assert built.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError, match="built inside process"):
        built.create_experiment()


# --------------------------------------------------------------------------- #
# The raw mirror
# --------------------------------------------------------------------------- #
def _mirror(data_root: Path, recorded_sha256: str | None = None) -> str:
    """A raw mirror holding the synthetic Table S1 and its manifest; the file's digest."""
    mirror = data_root / c.RAW_DIR_REL
    (mirror / "si").mkdir(parents=True)
    table = mirror / c.TABLE_S1_REL
    _write_workbook(table, CELLS)
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    manifest = Manifest(
        citation_key=c.CITATION_KEY,
        doi=c.DOI,
        title=c.TITLE,
        files=[
            ArtifactRecord(
                path=c.TABLE_S1_REL,
                role=ROLE_SI_DATA,
                bytes=table.stat().st_size,
                sha256=recorded_sha256 or digest,
                source=c.TABLE_S1_URL,
            )
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return digest


def test_download_links_the_verified_table_and_the_build_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    digest = _mirror(data_root)
    _pin_synthetic_counts(monkeypatch)
    monkeypatch.setattr(c, "_data_root", lambda: str(data_root))
    monkeypatch.setattr(c, "TABLE_S1_SHA256", digest)
    dataset = c.ProteinTurnoverChristiano2014Dataset(root=str(tmp_path / "store"))
    try:
        linked = Path(dataset.raw_dir, c.TABLE_S1_FILENAME)
        assert linked.is_symlink()
        assert (
            linked.resolve() == (data_root / c.RAW_DIR_REL / c.TABLE_S1_REL).resolve()
        )
        assert len(dataset) == 1
        assert list(_experiment(dataset).phenotype.degradation_rate) == KEYS
    finally:
        dataset.close_lmdb()


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    digest = _mirror(data_root, recorded_sha256="f" * 64)
    monkeypatch.setattr(c, "_data_root", lambda: str(data_root))
    monkeypatch.setattr(c, "TABLE_S1_SHA256", digest)
    with pytest.raises(ManifestPinMismatchError):
        c.ProteinTurnoverChristiano2014Dataset(root=str(tmp_path / "store"))


def test_manifest_helpers_resolve_under_the_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _mirror(tmp_path)
    assert c.raw_mirror_dir(str(tmp_path)) == tmp_path / (
        "torchcell-raw/christianoGlobalProteomeTurnover2014"
    )
    manifest = c.load_manifest(str(tmp_path))
    assert c.manifest_sha256(manifest, "si/si2.xlsx") == digest
    with pytest.raises(KeyError, match="si/si3.xlsx is not in the raw-mirror manifest"):
        c.manifest_sha256(manifest, "si/si3.xlsx")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    assert c._data_root() == str(tmp_path)
    assert c.raw_mirror_dir() == tmp_path / c.RAW_DIR_REL


def test_main_builds_under_the_dev_tree_and_prints_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    roots: list[str] = []

    class Fake:
        def __init__(self, root: str) -> None:
            roots.append(root)

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> dict[str, Any]:
            return {"experiment": {"phenotype": {"measurement_type": "the type"}}}

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(c, "ProteinTurnoverChristiano2014Dataset", Fake)
    c.main()
    assert roots == [f"{tmp_path}/data/torchcell/protein_turnover_christiano2014"]
    assert capsys.readouterr().out == "len = 1\nthe type\n"


# --------------------------------------------------------------------------- #
# Constants and the real mirrors
# --------------------------------------------------------------------------- #
def test_the_stated_design_values() -> None:
    values = {key: value.value for key, value in c.SOURCED_VALUES.items()}
    assert values["strain"] == "BY4742"
    assert values["biological_duplicates"] == 2
    assert values["technical_duplicates"] == 2
    assert values["minimum_time_points"] == 2
    assert values["time_points_min"] == [0, 5, 15, 30, 60, 120, 180]
    assert values["dilution_correction"] == 2.5
    assert values["r2_filter"] == 0.9
    assert values["high_confidence_proteins"] == 3676
    assert values["preculture"] == 30.0
    for sourced in c.SOURCED_VALUES.values():
        assert sourced.provenance.citation_key == c.CITATION_KEY
        assert sourced.provenance.sha256 in (c.PAPER_MD_SHA256, c.SI_MD_SHA256)


_DATA_ROOT = os.environ.get("DATA_ROOT", "")
_LIBRARY = osp.join(_DATA_ROOT, "torchcell-library")
_needs_library = pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, c.CITATION_KEY)),
    reason="requires the Christiano 2014 library mirror at $DATA_ROOT",
)
_TABLE_S1 = osp.join(_DATA_ROOT, c.RAW_DIR_REL, c.TABLE_S1_REL)
_needs_raw = pytest.mark.skipif(
    not osp.isfile(_TABLE_S1), reason="requires the Christiano 2014 raw mirror"
)


@pytest.mark.data
@_needs_library
@pytest.mark.parametrize("key", sorted(c.SOURCED_VALUES))
def test_every_sourced_value_audits_against_the_mirror(key: str) -> None:
    """Each quote is a verbatim substring of its mirrored file at the pinned sha256."""
    result = audit_sourced_value(c.SOURCED_VALUES[key], _LIBRARY)
    assert result.passed, result.message


@pytest.mark.data
@_needs_raw
def test_the_mirrored_table_s1_parses_to_the_pinned_release() -> None:
    """3,772 rows, 55 censored, six row-keyed, 3,676 at R2 >= 0.9 (the paper's count),
    and the named rows carry the released cells.
    """
    assert hashlib.sha256(Path(_TABLE_S1).read_bytes()).hexdigest() == c.TABLE_S1_SHA256
    rows = c.read_release(_TABLE_S1)
    book = c.check_release(rows)
    assert (book.release_rows, book.stored_keys, book.dropped_rows) == (3772, 3772, 0)
    assert (book.censored_keys, book.uncensored_keys) == (55, 3717)
    assert book.rows_r2_at_least_filter == 3676
    assert book.protein_group_rows == 68
    assert book.row_keyed == [
        "P38088-2 | Table S1 row 95",
        "YPR033C | Table S1 row 1187",
        "P0C2I7 | Table S1 row 2029",
        "YER168C | Table S1 row 2209",
        "YPR033C | Table S1 row 2218",
        "YER168C | Table S1 row 3426",
    ]
    by_key = dict(zip(c.stored_keys(rows), rows, strict=True))
    tap42 = by_key["YMR028W"]
    assert (tap42.row, tap42.rate, tap42.half_life_min, tap42.half_life_hours) == (
        2,
        0.08453947,
        8.199095,
        0.1366516,
    )
    erg1 = by_key["YGR175C"]
    assert (erg1.row, erg1.rate, erg1.r2, erg1.cv_of_slope) == (
        100,
        0.008325245,
        0.9970995,
        0.005889599,
    )
    adh4 = by_key["YGL256W"]
    assert (adh4.rate, adh4.bound_hours, adh4.r2) == (None, 100.0, 0.866811)
    assert by_key["YKL134C"].gene_name == "2014-10-01T00:00:00"
    measured = c.phenotype(rows, list(by_key))
    assert len(measured.degradation_rate) == 3772
    assert measured.degradation_rate["YGL256W"] == BOUND_RATE
    assert measured.half_life is not None
    assert measured.half_life["YML075C"] == 865.8558


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
SGD = {"YMR028W", "YPR033C", "YKL134C", "Q0045", "YGL256W"}
RULES = [
    "structural",
    "count",
    "every_released_row_is_one_key",
    "wild_type_has_no_perturbation",
    "value_fidelity",
    "stored_values_equal_table_s1",
    "half_life_is_ln2_over_rate",
    "censored_half_lives_are_the_printed_bound",
    "record_is_its_own_reference",
    "measurement_type_is_the_stated_assay",
    "gene_containment_sgd",
]


@pytest.fixture
def gate(built: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """The built synthetic store, its workbook pinned, and a five-name S288C set."""
    from torchcell.verification import runners

    workbook = Path(built.raw_dir, c.TABLE_S1_FILENAME)
    monkeypatch.setattr(
        c, "TABLE_S1_SHA256", hashlib.sha256(workbook.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda root: set(SGD))
    built.close_lmdb()
    return str(built.root)


def _records(root: str) -> list[dict[str, Any]]:
    from torchcell.verification.runners import load_records

    return load_records(root)


def test_verify_build_passes_the_synthetic_store(gate: str) -> None:
    report = c.verify_build(gate, data_root="unused")
    assert [r.name for r in report.results] == RULES
    # Four of the eight keys (a protein group and three row-keyed rows) are not S288C
    # names; that L4 rule is a finding about the genome reference and gates nothing.
    assert [r.name for r in report.results if not r.passed] == ["gene_containment_sgd"]
    assert report.passed
    assert report.dataset_name == "protein_turnover_christiano2014"
    assert report.provenance.sha256 == c.TABLE_S1_SHA256
    by_name = {r.name: r for r in report.results}
    assert by_name["gene_containment_sgd"].details["n_inside"] == 4
    assert by_name["gene_containment_sgd"].details["outside"] == [
        "P38088-2 | Table S1 row 4",
        "YKL163W;YKL164C",
        "YPR033C | Table S1 row 5",
        "YPR033C | Table S1 row 6",
    ]
    assert by_name["value_fidelity"].details["n_values"] == 16
    assert by_name["stored_values_equal_table_s1"].message.startswith("0 of 8 ")
    assert by_name["censored_half_lives_are_the_printed_bound"].message.startswith(
        "2 right-censored keys"
    )


def test_verify_build_reads_the_data_root_from_the_environment(
    gate: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    from torchcell.verification import runners

    monkeypatch.setattr(c, "_data_root", lambda: "from-env")

    def universe(root: str) -> set[str]:
        seen.append(root)
        return set(SGD)

    monkeypatch.setattr(runners, "_sgd_gene_set", universe)
    assert c.verify_build(gate).passed
    assert seen == ["from-env"]


def test_the_checks_catch_a_changed_store(gate: str) -> None:
    rows = _rows()
    record = _records(gate)[0]
    assert c.check_values_match_release([record], rows).passed

    changed = json.loads(json.dumps(record, default=lambda v: v.value))
    changed["experiment"]["phenotype"]["degradation_rate"]["YMR028W"] = 0.5
    result = c.check_values_match_release([changed], rows)
    assert not result.passed
    assert result.message.startswith("1 of 8 ")
    assert not c.check_half_life_identity([changed]).passed
    assert not c.check_own_reference([changed]).passed

    censored = json.loads(json.dumps(record, default=lambda v: v.value))
    censored["experiment"]["phenotype"]["degradation_rate"]["Q0045"] = 1.0
    result = c.check_censoring([censored])
    assert not result.passed
    assert "1 whose rate is not ln 2 over the stored bound" in result.message

    missing = json.loads(json.dumps(record, default=lambda v: v.value))
    del missing["experiment"]["phenotype"]["half_life"]["YGL256W"]
    result = c.check_keys([missing], rows)
    assert not result.passed
    assert "1 of 8 stored maps depart" in result.message

    perturbed = json.loads(json.dumps(record, default=lambda v: v.value))
    perturbed["experiment"]["genotype"]["perturbations"] = [{"x": 1}]
    assert not c.check_unperturbed([perturbed]).passed
    assert c.check_unperturbed([record]).passed


def test_verify_build_refuses_a_workbook_that_is_not_the_pinned_one(
    gate: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.data import RawSha256MismatchError
    from torchcell.data.experiment_dataset import verify_raw_files

    monkeypatch.setattr(c, "verify_raw_files", verify_raw_files)
    monkeypatch.setattr(c, "TABLE_S1_SHA256", "0" * 64)
    with pytest.raises(RawSha256MismatchError):
        c.verify_build(gate, data_root="unused")
