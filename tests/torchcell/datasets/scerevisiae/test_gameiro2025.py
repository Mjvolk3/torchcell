# tests/torchcell/datasets/scerevisiae/test_gameiro2025.py
# [[tests.torchcell.datasets.scerevisiae.test_gameiro2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_gameiro2025.py
"""Gameiro 2025 CGI loader: the Table S4 reader, the strain, and one build.

``read_release`` runs on a synthetic openpyxl workbook shaped exactly like Table S4
(the header at row 13, the three CGI blocks), and the build stubs ``_read_release`` with
parsed rows so everything downstream (the degron genotype, the IAA + GA environment, the
CGI phenotype, the interning) runs for real. The four synthetic rows copy the real
release's (score, p-value) cells for these ORFs, and the data-gated tests at the end read
the real Table S4 from the raw mirror and assert the same cells:

- YAL005C / SSA1, the first data row: MMS CGI 0.00410185075010494, p 0.673942291668709.
- YBL033C / RIB1, an MMS hit: CGI -0.206604892307804, p 0.0233813684836157.
- YDR141C / DOP1, the one HU p.value the release carries as '#NUM!': stored as a typed
  gap, the HU CGI score (released as the integer 0) kept as 0.0.
- YAL016C-B, a row whose standard.name is absent: ``perturbed_gene_name`` falls back to
  the ORF, stored verbatim.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    DegronPerturbation,
    GeneInteractionExperiment,
    GeneInteractionExperimentReference,
    SampleUnit,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import gameiro2025 as g
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason

# --------------------------------------------------------------------------- #
# Synthetic Table S4 rows (systematic, standard, then the 22 printed columns)
# --------------------------------------------------------------------------- #
#: (systematic, standard, MMS score, MMS p, HU score, HU p, CPT score, CPT p)
_ROWS: list[tuple[str, str | None, float, float, float, Any, float, float]] = [
    (
        "YAL005C",
        "SSA1",
        0.00410185075010494,
        0.673942291668709,
        0.0799679918697174,
        0.192427485695348,
        0.0236195908102714,
        0.290682987595981,
    ),
    (
        "YBL033C",
        "RIB1",
        -0.206604892307804,
        0.0233813684836157,
        -0.078903360871011,
        0.150685803905042,
        0.0165863949987002,
        0.781607073450304,
    ),
    (
        "YDR141C",
        "DOP1",
        0.0657070602632903,
        7.05477171376561e-05,
        0,
        "#NUM!",
        0.0649393734947575,
        0.000615147109777679,
    ),
    (
        "YAL016C-B",
        None,
        0.0351361226719518,
        0.0788895905218139,
        0.0141096474001189,
        0.0980968383171072,
        0.0171475829342176,
        0.10662192255135,
    ),
]


def _write_workbook(path: Path, rows: list[tuple[Any, ...]]) -> None:
    """Write a workbook shaped like Table S4: 13 preamble rows, header, then data."""
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet.title = g.SHEET_NAME
    for _ in range(g.HEADER_ROW):
        worksheet.append(["preamble"])
    header: list[Any] = [None] * 22
    header[0] = "systematic.name"
    header[1] = "standard.name"
    for col, name in (
        (9, "CGI.score"),
        (10, "p.value"),
        (14, "CGI.score"),
        (15, "p.value"),
        (19, "CGI.score"),
        (20, "p.value"),
    ):
        header[col] = name
    worksheet.append(header)
    for systematic, standard, mms_s, mms_p, hu_s, hu_p, cpt_s, cpt_p in rows:
        line: list[Any] = [None] * 22
        line[0] = systematic
        line[1] = standard
        line[9], line[10] = mms_s, mms_p
        line[14], line[15] = hu_s, hu_p
        line[19], line[20] = cpt_s, cpt_p
        worksheet.append(line)
    workbook.save(path)


@pytest.fixture
def release_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[g.ReleaseRow]:
    """Parse the synthetic workbook (row-count check relaxed to four rows)."""
    path = tmp_path / "si5.xlsx"
    _write_workbook(path, _ROWS)
    monkeypatch.setattr(g, "EXPECTED_DATA_ROWS", len(_ROWS))
    return g.read_release(path)


@pytest.fixture
def built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release_rows: list[g.ReleaseRow]
) -> Any:
    """A built store over the four synthetic rows (12 CGI records)."""
    cls = g.DegronChemicalInteractionGameiro2025Dataset
    monkeypatch.setattr(cls, "_read_release", lambda self: list(release_rows))
    monkeypatch.setattr(g, "verify_raw_files", lambda raw_dir, pins: None)
    _synthetic_mirror(tmp_path, monkeypatch, b"table s4 bytes")
    return cls(root=str(tmp_path / "ds"))


# --------------------------------------------------------------------------- #
# Reader
# --------------------------------------------------------------------------- #
def test_read_release_parses_every_cgi_block(release_rows: list[g.ReleaseRow]) -> None:
    assert len(release_rows) == 4
    first = release_rows[0]
    assert first.systematic_name == "YAL005C"
    assert first.standard_name == "SSA1"
    assert first.scores == {
        "MMS": 0.00410185075010494,
        "HU": 0.0799679918697174,
        "CPT": 0.0236195908102714,
    }
    assert first.p_values == {
        "MMS": 0.673942291668709,
        "HU": 0.192427485695348,
        "CPT": 0.290682987595981,
    }


def test_read_release_stores_num_error_pvalue_as_none(
    release_rows: list[g.ReleaseRow],
) -> None:
    dop1 = next(r for r in release_rows if r.systematic_name == "YDR141C")
    assert dop1.p_values["HU"] is None
    assert dop1.scores["HU"] == 0.0


def test_read_release_refuses_a_wrong_header(tmp_path: Path) -> None:
    bad = list(_ROWS)
    path = tmp_path / "bad.xlsx"
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet.title = g.SHEET_NAME
    for _ in range(g.HEADER_ROW):
        worksheet.append(["x"])
    header: list[Any] = [None] * 22
    header[0] = "WRONG"
    worksheet.append(header)
    workbook.save(path)
    with pytest.raises(RuntimeError, match="header column 0"):
        g.read_release(path)
    assert bad  # keep the synthetic rows referenced


def test_read_release_enforces_the_row_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "short.xlsx"
    _write_workbook(path, _ROWS)
    # EXPECTED_DATA_ROWS is the real 5620 here, so four rows fail the checksum.
    with pytest.raises(RuntimeError, match="row-count checksum"):
        g.read_release(path)


def test_read_release_refuses_a_non_numeric_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [("YAL005C", "SSA1", "NaN", 0.1, 0.1, 0.1, 0.1, 0.1)]
    path = tmp_path / "txt.xlsx"
    _write_workbook(path, rows)
    monkeypatch.setattr(g, "EXPECTED_DATA_ROWS", 1)
    with pytest.raises(RuntimeError, match="numeric cell"):
        g.read_release(path)


# --------------------------------------------------------------------------- #
# Genotype / environment / phenotype
# --------------------------------------------------------------------------- #
def test_genotype_is_a_c_terminal_aid_degron(release_rows: list[g.ReleaseRow]) -> None:
    perturbation = g.genotype(release_rows[0]).perturbations[0]
    assert isinstance(perturbation, DegronPerturbation)
    assert perturbation.systematic_gene_name == "YAL005C"
    assert perturbation.perturbed_gene_name == "SSA1"
    assert perturbation.gene_namespace == "scerevisiae_s288c_sgd_systematic"
    assert perturbation.degron == "AID*-3myc"
    assert perturbation.terminus == "C"
    assert perturbation.adaptor == "OsTIR1(F74G)"


def test_genotype_names_the_orf_when_standard_name_is_absent(
    release_rows: list[g.ReleaseRow],
) -> None:
    noname = next(r for r in release_rows if r.systematic_name == "YAL016C-B")
    perturbation = g.genotype(noname).perturbations[0]
    assert perturbation.systematic_gene_name == "YAL016C-B"
    assert perturbation.perturbed_gene_name == "YAL016C-B"


def test_environment_carries_iaa_and_the_agent_at_its_dose() -> None:
    mms, hu, cpt = g.GENOTOXIC_AGENTS
    env = g.environment(mms)
    assert env.media.name == "YP Raf/Gal"
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.duration_hours is None
    (duration_gap,) = env.provenance_gaps
    assert duration_gap.field == "duration_hours"
    assert duration_gap.reason == ProvenanceGapReason.not_reported_by_primary
    iaa, agent = env.perturbations
    assert isinstance(iaa, SmallMoleculePerturbation)
    assert iaa.compound.name == "5-Ph-IAA"
    assert iaa.concentration.value == 1.0
    assert iaa.concentration.unit == ConcentrationUnit.micromolar
    assert isinstance(agent, SmallMoleculePerturbation)
    assert agent.compound.name == "methyl methanesulfonate"
    assert agent.concentration.value == 0.02
    assert agent.concentration.unit == ConcentrationUnit.percent_v_v
    hu_agent = g.environment(hu).perturbations[1]
    cpt_agent = g.environment(cpt).perturbations[1]
    assert isinstance(hu_agent, SmallMoleculePerturbation)
    assert isinstance(cpt_agent, SmallMoleculePerturbation)
    assert hu_agent.concentration.unit == ConcentrationUnit.millimolar
    assert cpt_agent.concentration.value == 250.0


def test_iaa_compound_carries_a_typed_inchikey_gap() -> None:
    iaa = g.environment(g.GENOTOXIC_AGENTS[0]).perturbations[0]
    assert isinstance(iaa, SmallMoleculePerturbation)
    gaps = iaa.compound.provenance_gaps
    assert [gap.field for gap in gaps] == ["inchikey"]


def test_phenotype_stores_the_released_cgi_and_pvalue(
    release_rows: list[g.ReleaseRow],
) -> None:
    mms = g.GENOTOXIC_AGENTS[0]
    pheno = g.phenotype(mms, release_rows[0])
    assert pheno.gene_interaction == 0.00410185075010494
    assert pheno.gene_interaction_p_value == 0.673942291668709
    assert pheno.screen_id == "MMS"
    assert pheno.n_samples == 4
    assert pheno.sample_unit == SampleUnit.colony
    assert pheno.provenance_gaps == []


def test_phenotype_gaps_a_num_error_pvalue(release_rows: list[g.ReleaseRow]) -> None:
    hu = g.GENOTOXIC_AGENTS[1]
    dop1 = next(r for r in release_rows if r.systematic_name == "YDR141C")
    pheno = g.phenotype(hu, dop1)
    assert pheno.gene_interaction == 0.0
    assert pheno.gene_interaction_p_value is None
    (gap,) = pheno.provenance_gaps
    assert gap.field == "gene_interaction_p_value"
    assert gap.reason == ProvenanceGapReason.not_released_by_primary


def test_reference_is_a_zero_interaction(release_rows: list[g.ReleaseRow]) -> None:
    ref = g.reference(g.GENOTOXIC_AGENTS[0], "degron_cgi_gameiro2025")
    assert isinstance(ref, GeneInteractionExperimentReference)
    assert ref.phenotype_reference.gene_interaction == 0.0
    assert ref.genome_reference.strain == "S288C"


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def test_build_stores_three_records_per_orf(built: Any) -> None:
    assert len(built) == len(_ROWS) * len(g.GENOTOXIC_AGENTS)
    assert len(built) == 12


def test_build_keeps_every_released_cgi_cell(built: Any) -> None:
    by_key: dict[tuple[str, str], float] = {}
    for index in range(len(built)):
        record = built[index]
        experiment = record["experiment"]
        (perturbation,) = experiment["genotype"]["perturbations"]
        orf = perturbation["systematic_gene_name"]
        screen = experiment["phenotype"]["screen_id"]
        by_key[(orf, screen)] = experiment["phenotype"]["gene_interaction"]
    assert by_key[("YAL005C", "MMS")] == 0.00410185075010494
    assert by_key[("YBL033C", "MMS")] == -0.206604892307804
    assert by_key[("YDR141C", "HU")] == 0.0
    assert by_key[("YAL016C-B", "CPT")] == 0.0171475829342176
    assert len(by_key) == 12


def test_build_experiment_class(built: Any) -> None:
    assert built.experiment_class is GeneInteractionExperiment
    record = built[0]["experiment"]
    assert record["experiment_type"] == "gene interaction"


# --------------------------------------------------------------------------- #
# Raw mirror / download
# --------------------------------------------------------------------------- #
def _synthetic_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> str:
    """A synthetic raw mirror with Table S4 and a manifest, under a tmp DATA_ROOT."""
    digest = hashlib.sha256(payload).hexdigest()
    mirror = tmp_path / "torchcell-raw" / g.CITATION_KEY
    (mirror / "si").mkdir(parents=True)
    (mirror / g.S4_REL).write_bytes(payload)
    manifest = Manifest(
        citation_key=g.CITATION_KEY,
        doi=g.DOI,
        files=[
            ArtifactRecord(
                path=g.S4_REL, role="si_data", bytes=len(payload), sha256=digest
            )
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(g, "S4_SHA256", digest)
    return digest


def test_manifest_helpers_read_the_recorded_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _synthetic_mirror(tmp_path, monkeypatch, b"table s4 bytes")
    assert g.raw_mirror_dir() == tmp_path / g.RAW_DIR_REL
    manifest = g.load_manifest()
    assert g.manifest_sha256(manifest, g.S4_REL) == digest
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        g.manifest_sha256(manifest, "si/other.xlsx")
    assert g._sha256(tmp_path / g.RAW_DIR_REL / g.S4_REL) == digest


def test_load_manifest_refuses_a_missing_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError, match="raw mirror manifest missing"):
        g.load_manifest()


def _fresh_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release_rows: list[g.ReleaseRow]
) -> Any:
    """A dataset whose auto-download pulls the synthetic Table S4 from the mirror."""
    cls = g.DegronChemicalInteractionGameiro2025Dataset
    monkeypatch.setattr(cls, "_read_release", lambda self: list(release_rows))
    monkeypatch.setattr(g, "verify_raw_files", lambda raw_dir, pins: None)
    return cls(root=str(tmp_path / "ds"))


def test_download_links_the_verified_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release_rows: list[g.ReleaseRow]
) -> None:
    _synthetic_mirror(tmp_path, monkeypatch, b"table s4 bytes")
    dataset = _fresh_dataset(tmp_path, monkeypatch, release_rows)
    linked = Path(dataset.raw_dir) / g.S4_NAME
    assert linked.exists()
    assert linked.read_bytes() == b"table s4 bytes"


def test_download_refuses_a_manifest_digest_that_is_not_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release_rows: list[g.ReleaseRow]
) -> None:
    _synthetic_mirror(tmp_path, monkeypatch, b"table s4 bytes")
    monkeypatch.setattr(g, "S4_SHA256", "0" * 64)  # the module pin now disagrees
    with pytest.raises(ManifestPinMismatchError):
        _fresh_dataset(tmp_path, monkeypatch, release_rows)


def test_verify_build_runs_the_registry_entry_for_the_registered_root_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification import runners

    calls: list[tuple[str, str]] = []

    def entry(name: str, data_root: str) -> str:
        calls.append((name, data_root))
        return "report"

    monkeypatch.setattr(runners, "verify_gene_interaction_entry", entry)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    root = tmp_path / "data" / "torchcell" / "degron_cgi_gameiro2025"
    assert g.verify_build(str(root)) == "report"
    assert g.verify_build(f"{root}/", data_root=str(tmp_path)) == "report"
    assert calls == [("degron_cgi_gameiro2025", str(tmp_path))] * 2
    with pytest.raises(ValueError, match="is not the registered store root"):
        g.verify_build(str(tmp_path / "elsewhere"), data_root=str(tmp_path))
    assert len(calls) == 2
    spec = runners.GENE_INTERACTION_DATASETS[g.REGISTRY_NAME]
    assert spec["root"] == g.DATASET_ROOT_REL
    assert spec["expected_count"] == g.EXPECTED_RECORDS
    (released,) = spec["released_files"]
    assert (released.name, released.sha256) == (g.S4_NAME, g.S4_SHA256)
    columns = spec["workbook_columns"]
    assert columns.header_row == g.HEADER_ROW
    assert columns.failed_p_value == g.GA_P_VALUE_NAN_TOKEN
    assert columns.column_pairs == tuple(
        (a.score_col, a.p_value_col) for a in g.GENOTOXIC_AGENTS
    )
    assert spec["sourced_values_module"] == g.__name__


# --------------------------------------------------------------------------- #
# Data-gated: the real Table S4 from the raw mirror (absent in CI)
# --------------------------------------------------------------------------- #
_REAL_S4 = Path(os.environ.get("DATA_ROOT", "")) / g.RAW_DIR_REL / g.S4_REL
_needs_mirror = pytest.mark.skipif(
    not _REAL_S4.is_file(), reason="requires the Gameiro 2025 raw mirror at $DATA_ROOT"
)


@pytest.mark.data
@_needs_mirror
def test_real_release_reads_every_orf_and_every_cgi_cell() -> None:
    assert g._sha256(_REAL_S4) == g.S4_SHA256
    rows = g.read_release(_REAL_S4)
    assert len(rows) == 5620
    assert len({r.systematic_name for r in rows}) == 5620
    assert sum(r.standard_name is None for r in rows) == 884
    assert sum(len(r.scores) for r in rows) == g.EXPECTED_RECORDS == 16860
    gapped = [
        (r.systematic_name, label)
        for r in rows
        for label, p in r.p_values.items()
        if p is None
    ]
    assert gapped == [("YDR141C", "HU")]
    by_orf = {r.systematic_name: r for r in rows}
    for systematic, standard, mms_s, mms_p, hu_s, hu_p, cpt_s, cpt_p in _ROWS:
        row = by_orf[systematic]
        assert row.standard_name == standard
        assert row.scores == {"MMS": mms_s, "HU": hu_s, "CPT": cpt_s}
        assert row.p_values == {
            "MMS": mms_p,
            "HU": None if hu_p == "#NUM!" else hu_p,
            "CPT": cpt_p,
        }
