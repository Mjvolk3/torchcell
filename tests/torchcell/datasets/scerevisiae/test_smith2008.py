# tests/torchcell/datasets/scerevisiae/test_smith2008
# [[tests.torchcell.datasets.scerevisiae.test_smith2008]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_smith2008
"""Smith 2008 parental-array loader, built end to end on synthetic raw files.

The genotype half reuses the Caudal 2024 synthetic Peter tier
(``test_caudal2024_synthetic``), whose isolate AAA is the id RM11-1a has in the Peter
panel. The three paper workbooks are written here in the release's own layout.

Dataset S1 (four arrays, three transcripts)::

    Name       BY1E     BY1g     RM1E     RM1g
    Strain     BY       BY       RM       RM
    Cond       ethanol  glucose  ethanol  glucose
    Replicate  1        1        1        1
    Dye        Cy3      Cy5      Cy3      Cy5
    YAL001C    0.5      -0.25    1.5      2.0
    YBR001W    -1.0     0.0      0.125    -0.5
    Q0010      0.75     0.3      -2.0     1.0

Dataset S2 (two probes, two segregants in each condition, one blank cell): held out,
counted as four arrays, seven numeric cells and one blank.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

from tests.torchcell.datasets.scerevisiae.test_caudal2024_synthetic import (
    _WORKBOOK,
    _absent,
    _descriptor,
    _present,
    _raw_bytes,
    _variant,
    _write_peter_tier,
    _write_sgd_tier,
)
from torchcell.data import ManifestPinMismatchError, Organism, RawSha256MismatchError
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    DeletionPerturbation,
    Genotype,
    MicroarrayExpressionRatioExperiment,
    MicroarrayExpressionRatioExperimentReference,
    MicroarrayExpressionRatioPhenotype,
)
from torchcell.datasets.scerevisiae import smith2008 as m
from torchcell.datasets.scerevisiae.bloom2019 import PARENT_PETER_ID
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.sequence import natural_isolate as ni
from torchcell.verification.report import Level, LevelResult
from torchcell.verification.sourced import (
    ProvenanceGapReason,
    SourcedValue,
    audit_sourced_value,
)

PARENTAL_ROWS: list[list[Any]] = [
    ["Name", "BY1E", "BY1g", "RM1E", "RM1g"],
    ["Strain", "BY", "BY", "RM", "RM"],
    ["Cond", "ethanol", "glucose", "ethanol", "glucose"],
    ["Replicate", 1.0, 1.0, 1.0, 1.0],
    ["Dye", "Cy3", "Cy5", "Cy3", "Cy5"],
    ["YAL001C", 0.5, -0.25, 1.5, 2.0],
    ["YBR001W", -1.0, 0.0, 0.125, -0.5],
    ["Q0010", 0.75, 0.3, -2.0, 1.0],
]
SEGREGANT_ROWS: list[list[Any]] = [
    [
        "Agilent_Probe",
        "NAME",
        "1E 1_1_a ethanol",
        "2E 1_2_b ethanol",
        "1g 1_1_a glucose",
        "2g 1_2_b glucose",
    ],
    ["A_06_P1", "TFC3 || x || YAL001C || 1", 0.1, 0.2, 0.3, 0.4],
    ["A_06_P2", "     || x || YBR001W || 2", -0.1, None, -0.3, -0.4],
]
STRAIN_ROWS: list[list[Any]] = [
    ["Strain", "Description", "Genotype", "Reference"],
    ["BY4716", "", "MATalpha lys2D0", "(Brachmann et al. 1998)"],
    ["BY4724", "", "MATa lys2D0 ura3D0", "(Brachmann et al. 1998)"],
    ["RM11-1a", "", "MATa leu2D0 ura3D0", "(Brem and Kruglyak  2005)"],
    ["YLK749", "RM11-1a ira2D::URA3", "MATa leu2D0 ura3D0 ira2D::URA3", "this paper"],
]
SYNTHETIC_SHAPE = {
    "N_PARENTAL_ARRAYS": 4,
    "N_PARENTAL_TRANSCRIPTS": 3,
    "N_SEGREGANT_ARRAYS": 4,
    "N_SEGREGANTS": 2,
    "N_SEGREGANT_PROBES": 2,
    "N_SEGREGANT_VALUES": 7,
    "N_SEGREGANT_BLANKS": 1,
}


def _workbook(sheet: str, rows: list[list[Any]]) -> bytes:
    wb = openpyxl.Workbook()
    assert wb.active is not None
    wb.remove(wb.active)
    ws = wb.create_sheet(sheet)
    for row in rows:
        ws.append(row)
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def _paper_files(
    parental: list[list[Any]] | None = None,
    segregant: list[list[Any]] | None = None,
    strains: list[list[Any]] | None = None,
) -> dict[str, bytes]:
    return {
        m.PARENTAL_NAME: _workbook(m.PARENTAL_SHEET, parental or PARENTAL_ROWS),
        m.SEGREGANT_NAME: _workbook(m.SEGREGANT_SHEET, segregant or SEGREGANT_ROWS),
        m.STRAINS_NAME: _workbook(m.STRAINS_SHEET, strains or STRAIN_ROWS),
    }


def _write_raw(raw: Path, files: dict[str, bytes] | None = None) -> None:
    raw.mkdir(parents=True)
    for name, data in (files or _paper_files()).items():
        (raw / name).write_bytes(data)
    peter = _raw_bytes()
    for name in ni.GENOTYPE_FILES:
        (raw / name).write_bytes(peter[name])


def _book(tmp_path: Path, sheet: str, rows: list[list[Any]]) -> Path:
    path = tmp_path / f"{hashlib.sha256(repr(rows).encode()).hexdigest()[:12]}.xls"
    path.write_bytes(_workbook(sheet, rows))
    return path


@pytest.fixture
def shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic release's counts in place of the real release's."""
    for name, value in SYNTHETIC_SHAPE.items():
        monkeypatch.setattr(m, name, value)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    _write_sgd_tier(root)
    _write_peter_tier(root)
    return root


@pytest.fixture
def dataset(
    data_root: Path, tmp_path: Path, shape: None
) -> m.MicroarrayRatioSmith2008Dataset:
    root = tmp_path / "smith2008"
    _write_raw(root / "raw")
    return m.MicroarrayRatioSmith2008Dataset(root=str(root))


_RM_GENOTYPE = Genotype(
    perturbations=[
        _variant("AAA", "Q0010", "COX1", "AAA_Q0010_COX1"),
        _present("AAA", "2-EC1118_1F14_0012g", 2.5),
        _absent("AAA", "YAL005C", "3-YAL005C_NumOfGenes_3"),
    ],
    natural_isolate=_descriptor("AAA"),
)


def _experiment(
    strain: str, condition: str, ratios: dict[str, float]
) -> MicroarrayExpressionRatioExperiment:
    return MicroarrayExpressionRatioExperiment(
        dataset_name="MicroarrayRatioSmith2008Dataset",
        genotype=m.by_genotype() if strain == "BY" else _RM_GENOTYPE,
        environment=m.environment(condition),
        phenotype=m.phenotype(ratios),
    )


# --------------------------------------------------------------------------- #
# the build
# --------------------------------------------------------------------------- #
def test_build_stores_one_record_per_parental_array_in_column_order(
    dataset: m.MicroarrayRatioSmith2008Dataset,
) -> None:
    assert len(dataset) == 4
    expected = [
        _experiment("BY", "ethanol", {"YAL001C": 0.5, "YBR001W": -1.0, "Q0010": 0.75}),
        _experiment("BY", "glucose", {"YAL001C": -0.25, "YBR001W": 0.0, "Q0010": 0.3}),
        _experiment("RM", "ethanol", {"YAL001C": 1.5, "YBR001W": 0.125, "Q0010": -2.0}),
        _experiment("RM", "glucose", {"YAL001C": 2.0, "YBR001W": -0.5, "Q0010": 1.0}),
    ]
    reference = m.reference(
        "MicroarrayRatioSmith2008Dataset", ["Q0010", "YAL001C", "YBR001W"]
    )
    for i, experiment in enumerate(expected):
        record = dataset[i]
        assert record["experiment"] == experiment.model_dump()
        assert record["reference"] == reference.model_dump()
        assert record["publication"] == m.publication().model_dump()
    assert dataset.experiment_class is MicroarrayExpressionRatioExperiment
    assert dataset.reference_class is MicroarrayExpressionRatioExperimentReference
    assert m.MicroarrayRatioSmith2008Dataset.organism is Organism.scerevisiae


def test_the_reference_is_the_pooled_rna_at_log2_ratio_zero() -> None:
    reference = m.reference("d", ["YAL001C", "Q0010"])
    assert reference.phenotype_reference.expression_log2_ratio == {
        "Q0010": 0.0,
        "YAL001C": 0.0,
    }
    assert reference.genome_reference.strain == "S288C"
    medium = reference.environment_reference.media
    assert "pooled" in medium.stated_name
    assert not [c for c in medium.components if c.role.value == "carbon_source"]
    assert reference.environment_reference.temperature is not None
    assert reference.environment_reference.temperature.value == 30.0


def test_by_genotype_is_the_lys2_deletion_both_table_rows_state() -> None:
    genotype = m.by_genotype()
    assert len(genotype.perturbations) == 1
    deletion = genotype.perturbations[0]
    assert isinstance(deletion, DeletionPerturbation)
    assert deletion.systematic_gene_name == "YBR115C"
    assert deletion.perturbed_gene_name == "LYS2"
    assert genotype.natural_isolate is None
    assert all("lys2D0" in m.TABLE_S2_GENOTYPES[s] for s in m.BY_TABLE_STRAINS)


def test_rm_is_the_peter_isolate_the_bloom_release_names() -> None:
    assert m.RM_PETER_ID == PARENT_PETER_ID["RMx"] == "AAA"


def test_phenotype_states_the_statistic_the_reference_and_a_typed_count_gap() -> None:
    phenotype = m.phenotype({"YAL001C": 0.5})
    assert isinstance(phenotype, MicroarrayExpressionRatioPhenotype)
    assert phenotype.measurement_type == (
        "agilent_feature_extraction_dye_corrected_log2_ratio"
    )
    assert phenotype.reference_basis == m.REFERENCE_BASIS
    assert phenotype.array_platform == m.ARRAY_PLATFORM
    assert phenotype.n_replicates is None
    (gap,) = phenotype.provenance_gaps
    assert gap.field == "n_replicates"
    assert gap.reason is ProvenanceGapReason.not_reported_by_primary


def test_media_carry_the_printed_recipe_and_one_carbon_source_each() -> None:
    glucose, ethanol = m.media("glucose"), m.media("ethanol")
    by_name = {c.compound.name: c for c in glucose.components}
    assert sorted(by_name) == [
        "D-glucose",
        "L-leucine",
        "L-lysine",
        "Yeast Nitrogen Base (Sigma Y0626)",
        "uracil",
    ]
    amounts = {
        name: (c.concentration.value, c.concentration.unit)
        for name, c in by_name.items()
        if c.concentration is not None
    }
    assert amounts == {
        "D-glucose": (2.0, ConcentrationUnit.percent_w_v),
        "L-leucine": (100.0, ConcentrationUnit.ug_per_ml),
        "L-lysine": (100.0, ConcentrationUnit.ug_per_ml),
        "Yeast Nitrogen Base (Sigma Y0626)": (6.7, ConcentrationUnit.g_per_l),
        "uracil": (20.0, ConcentrationUnit.ug_per_ml),
    }
    carbon = ethanol.components[-1]
    assert carbon.compound.name == "ethanol"
    assert carbon.concentration is not None
    assert (carbon.concentration.value, carbon.concentration.unit) == (
        1.0,
        ConcentrationUnit.percent_v_v,
    )
    assert glucose.is_synthetic is True and glucose.state == "liquid"
    assert glucose.stated_name != ethanol.stated_name


def test_ledger_accounts_for_every_released_array_and_value(
    dataset: m.MicroarrayRatioSmith2008Dataset,
) -> None:
    path = Path(dataset.preprocess_dir) / m.LEDGER_NAME
    ledger = m.ReleaseLedger.model_validate_json(path.read_text())
    assert ledger.n_released_arrays == 8
    assert ledger.n_stored_records == 4
    assert ledger.n_held_out_arrays == 4
    assert ledger.n_released_values == 19
    assert ledger.n_stored_values == 12
    assert ledger.n_held_out_values == 7
    assert ledger.held_out.n_blank_cells == 1
    assert ledger.held_out.n_segregants == 2
    assert ledger.held_out_reason == "genotype_not_in_release"
    assert ledger.held_out_quote.quote == m.Q_GENOTYPES_DEFERRED
    assert [a.header for a in ledger.held_out.arrays] == SEGREGANT_ROWS[0][2:]
    assert ledger.held_out.arrays[1] == m.SegregantArray(
        header="2E 1_2_b ethanol", array_id="2E", segregant="1_2_b", condition="ethanol"
    )
    assert ledger.by_table_rows == {
        "BY4716": "MATalpha lys2D0",
        "BY4724": "MATa lys2D0 ura3D0",
    }
    assert ledger.stored[3] == m.StoredArray(
        index=3,
        array_id="RM1g",
        strain="RM",
        condition="glucose",
        replicate=1,
        dye="Cy5",
        n_transcripts=3,
    )
    frame = pd.read_csv(Path(dataset.preprocess_dir) / "data.csv")
    assert list(frame["array_id"]) == ["BY1E", "BY1g", "RM1E", "RM1g"]
    assert list(frame["dye"]) == ["Cy3", "Cy5", "Cy3", "Cy5"]
    genotype_ledger = json.loads(
        (Path(dataset.preprocess_dir) / m.GENOTYPE_LEDGER).read_text()
    )
    assert genotype_ledger


def test_ledger_refuses_counts_that_do_not_add_up() -> None:
    held = m.HeldOutSegregants(
        arrays=[], n_probes=0, n_segregants=0, n_numeric_cells=0, n_blank_cells=0
    )

    def ledger(**changes: int) -> m.ReleaseLedger:
        counts = {
            "n_released_arrays": 0,
            "n_stored_records": 0,
            "n_held_out_arrays": 0,
            "n_released_values": 0,
            "n_stored_values": 0,
            "n_held_out_values": 0,
            **changes,
        }
        return m.ReleaseLedger.model_validate(
            {"stored": [], "held_out": held, "by_table_rows": {}, **counts}
        )

    assert ledger().n_released_arrays == 0
    with pytest.raises(ValueError, match="released arrays != stored"):
        ledger(n_released_arrays=1)
    with pytest.raises(ValueError, match="released values != stored"):
        ledger(n_released_values=1)
    with pytest.raises(ValueError, match="ledger lists disagree"):
        ledger(n_released_arrays=1, n_stored_records=1)


# --------------------------------------------------------------------------- #
# pins
# --------------------------------------------------------------------------- #
def test_build_verifies_its_nine_raw_files_before_reading(
    dataset: m.MicroarrayRatioSmith2008Dataset,
    data_root: Path,
    raw_pin_calls: list[Any],
) -> None:
    from torchcell.sequence.genome.registry import PETER2018_1011, load_genome_manifest

    calls = [c for c in raw_pin_calls if c[1] == dataset.raw_dir]
    assert len(calls) == 1
    pins = calls[0][2]
    assert sorted(pins) == sorted(m.RAW_FILES)
    assert len(pins) == 9
    for name, sha in m.RAW_SHA256.items():
        assert pins[name] == sha
    tier = load_genome_manifest(PETER2018_1011, str(data_root))
    for name in ni.GENOTYPE_FILES:
        assert pins[name] == tier.record(name).sha256


def test_an_off_pin_workbook_is_refused_before_any_record(
    data_root: Path, tmp_path: Path, shape: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.data.experiment_dataset import verify_raw_files

    monkeypatch.setattr(m, "verify_raw_files", verify_raw_files)
    root = tmp_path / "offpin"
    _write_raw(root / "raw")
    with pytest.raises(RawSha256MismatchError, match=m.PARENTAL_NAME):
        m.MicroarrayRatioSmith2008Dataset(root=str(root))
    assert not (root / "processed" / "lmdb").exists()


def test_module_pins_are_the_release_digests() -> None:
    assert m.RAW_SHA256 == {
        "si1.xls": "af693c6842ccdc3b0721fdbc70e21a801987b1f5cf647dd87d56007d1ea9b16b",
        "si2.xls": "f9e409ff040d7df091ce6a0153efd1d7c5176826010e519d60e6f97c0014a1dd",
        "si10.xls": "ce20c172ffda9ed768883df4c4d2d94f8d348f0375648e7487a618cfff3a94a0",
    }
    assert m.RAW_RELPATHS == {n: f"si/{n}" for n in m.RAW_SHA256}
    assert m.RAW_FILES == [*m.RAW_SHA256, *ni.GENOTYPE_FILES]
    assert (m.N_PARENTAL_ARRAYS, m.N_PARENTAL_TRANSCRIPTS) == (24, 4342)
    assert m.N_PARENTAL_VALUES == 104_208
    assert (m.N_SEGREGANT_ARRAYS, m.N_SEGREGANTS, m.N_SEGREGANT_PROBES) == (
        218,
        109,
        4482,
    )
    assert m.N_SEGREGANT_VALUES + m.N_SEGREGANT_BLANKS == 218 * 4482


def _mirror(data_root: Path, files: dict[str, bytes]) -> None:
    mirror = m.raw_mirror_dir(str(data_root))
    (mirror / "si").mkdir(parents=True)
    records = []
    for name, data in files.items():
        (mirror / m.RAW_RELPATHS[name]).write_bytes(data)
        records.append(
            ArtifactRecord(
                path=m.RAW_RELPATHS[name],
                role="si_data",
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    manifest = Manifest(citation_key=m.CITATION_KEY, files=records)
    (mirror / "manifest.json").write_text(manifest.model_dump_json())


def test_download_links_the_mirror_files_and_the_peter_files(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = _paper_files()
    _mirror(data_root, files)
    monkeypatch.setattr(
        m, "RAW_SHA256", {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}
    )
    dataset = m.MicroarrayRatioSmith2008Dataset.__new__(
        m.MicroarrayRatioSmith2008Dataset
    )
    dataset.root = str(tmp_path / "dl")
    dataset.download()
    raw = Path(dataset.raw_dir)
    assert sorted(p.name for p in raw.iterdir()) == sorted(m.RAW_FILES)
    assert (raw / m.PARENTAL_NAME).read_bytes() == files[m.PARENTAL_NAME]
    tier = data_root / "torchcell-genomes" / "peter2018_1011_assemblies"
    assert os.readlink(raw / ni.PRESENCE_NAME) == str(tier / ni.PRESENCE_NAME)
    assert dataset._data_root() == str(data_root)


def test_download_refuses_a_manifest_that_records_another_digest(
    data_root: Path, tmp_path: Path
) -> None:
    _mirror(data_root, _paper_files())
    dataset = m.MicroarrayRatioSmith2008Dataset.__new__(
        m.MicroarrayRatioSmith2008Dataset
    )
    dataset.root = str(tmp_path / "dl")
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        m.manifest_sha256(m.load_manifest(str(data_root)), "si/absent.xls")


def test_the_unused_base_hooks_say_so(
    dataset: m.MicroarrayRatioSmith2008Dataset,
) -> None:
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError, match="inside process"):
        dataset.create_experiment()


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def _edited(rows: list[list[Any]], r: int, c: int, value: Any) -> list[list[Any]]:
    out = [list(row) for row in rows]
    out[r][c] = value
    return out


def test_read_parental_reads_the_five_header_rows_and_every_value(
    tmp_path: Path, shape: None
) -> None:
    arrays, values = m.read_parental(_book(tmp_path, m.PARENTAL_SHEET, PARENTAL_ROWS))
    assert arrays[1] == m.ParentalArray(
        array_id="BY1g", strain="BY", condition="glucose", replicate=1, dye="Cy5"
    )
    assert values["RM1E"] == {"YAL001C": 1.5, "YBR001W": 0.125, "Q0010": -2.0}


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (_edited(PARENTAL_ROWS, 4, 0, "Label"), "header rows are"),
        (_edited(PARENTAL_ROWS, 0, 2, "BY1E"), "4 array columns"),
        (_edited(PARENTAL_ROWS, 1, 1, "YJM"), "unknown strain or condition"),
        (_edited(PARENTAL_ROWS, 2, 1, "galactose"), "unknown strain or condition"),
        (_edited(PARENTAL_ROWS, 5, 2, "NA"), "is not a number"),
        (_edited(PARENTAL_ROWS, 6, 3, None), "is not a number"),
        (_edited(PARENTAL_ROWS, 7, 0, "YAL001C"), "3 transcript rows, 2 distinct"),
        (PARENTAL_ROWS[:-1], "2 transcript rows"),
        ([row[:-1] for row in PARENTAL_ROWS], "3 array columns"),
    ],
)
def test_read_parental_refuses_another_layout(
    tmp_path: Path, shape: None, rows: list[list[Any]], message: str
) -> None:
    with pytest.raises(m.ReleaseShapeError, match=message):
        m.read_parental(_book(tmp_path, m.PARENTAL_SHEET, rows))


def test_a_workbook_without_the_named_sheet_is_refused(tmp_path: Path) -> None:
    with pytest.raises(m.ReleaseShapeError, match="no sheet named"):
        m.read_parental(_book(tmp_path, "Other", PARENTAL_ROWS))


def test_read_segregants_counts_arrays_cells_and_blanks(
    tmp_path: Path, shape: None
) -> None:
    held = m.read_segregants(_book(tmp_path, m.SEGREGANT_SHEET, SEGREGANT_ROWS))
    assert len(held.arrays) == 4
    assert (held.n_probes, held.n_segregants) == (2, 2)
    assert (held.n_numeric_cells, held.n_blank_cells) == (7, 1)
    assert held.arrays[2].array_id == "1g"
    assert held.arrays[2].segregant == "1_1_a"
    blank_text = _edited(SEGREGANT_ROWS, 2, 3, "")
    again = m.read_segregants(_book(tmp_path, m.SEGREGANT_SHEET, blank_text))
    assert again.n_blank_cells == 1


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (_edited(SEGREGANT_ROWS, 0, 0, "Probe"), "header starts"),
        (_edited(SEGREGANT_ROWS, 0, 2, "1E 1_1_a"), "is not parsed"),
        (_edited(SEGREGANT_ROWS, 0, 2, "1E 1_1_a glucose"), "disagrees"),
        (_edited(SEGREGANT_ROWS, 1, 2, "NA"), "unexpected 'NA'"),
        (_edited(SEGREGANT_ROWS, 1, 2, None), "Dataset S2 counts"),
        (_edited(SEGREGANT_ROWS, 2, 0, "A_06_P1"), "Dataset S2 counts"),
        (_edited(SEGREGANT_ROWS, 0, 4, "1g 1_3_c glucose"), "Dataset S2 counts"),
    ],
)
def test_read_segregants_refuses_another_layout_or_count(
    tmp_path: Path, shape: None, rows: list[list[Any]], message: str
) -> None:
    with pytest.raises(m.ReleaseShapeError, match=message):
        m.read_segregants(_book(tmp_path, m.SEGREGANT_SHEET, rows))


def test_read_strain_table_returns_the_genotype_cells(tmp_path: Path) -> None:
    table = m.read_strain_table(_book(tmp_path, m.STRAINS_SHEET, STRAIN_ROWS))
    assert table["BY4716"] == "MATalpha lys2D0"
    assert table["RM11-1a"] == "MATa leu2D0 ura3D0"
    assert table["YLK749"] == "MATa leu2D0 ura3D0 ira2D::URA3"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (_edited(STRAIN_ROWS, 0, 2, "Alleles"), "Table S2 header"),
        (_edited(STRAIN_ROWS, 1, 2, "MATalpha"), "Table S2 BY4716"),
        (STRAIN_ROWS[:3], "Table S2 RM11-1a"),
        ([*STRAIN_ROWS, ["RM11-1b", "", "MATalpha", "x"]], "Table S2 lists RM"),
        ([*STRAIN_ROWS, ["BY4741", "", "MATa", "x"]], "Table S2 lists RM"),
    ],
)
def test_read_strain_table_refuses_a_table_it_does_not_quote(
    tmp_path: Path, rows: list[list[Any]], message: str
) -> None:
    with pytest.raises(m.ReleaseShapeError, match=message):
        m.read_strain_table(_book(tmp_path, m.STRAINS_SHEET, rows))


def test_main_builds_under_the_data_root(
    data_root: Path, shape: None, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_raw(data_root / "data/torchcell/microarray_ratio_smith2008" / "raw")
    m.main()
    assert "MicroarrayRatioSmith2008Dataset(4) 4" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# verification of a built store
# --------------------------------------------------------------------------- #
def _verifiable(
    dataset: m.MicroarrayRatioSmith2008Dataset,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release the store's LMDB and stand in for the mirrors a synthetic root lacks.

    The Peter workbook goes into the library mirror at its own digest; the SGD
    universe is two of the three released names; the paper quotes are audited against
    the mirror by the mirror-backed test below, so a stand-in passes each here.
    """
    dataset.close_lmdb()
    path = data_root / "torchcell-library" / ni.CITATION_KEY / ni.LIBRARY_TABLES_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_WORKBOOK)
    monkeypatch.setattr(ni, "TABLES_SHA256", hashlib.sha256(_WORKBOOK).hexdigest())
    monkeypatch.setattr(m, "_sgd_genes", lambda root: {"YAL001C", "Q0010"})
    monkeypatch.setattr(m, "audit_sourced_value", _quote_audit(set()))


def _quote_audit(failing: set[str]) -> Any:
    """A stand-in for the mirror audit that fails the quotes named in ``failing``."""

    def audit(sv: SourcedValue, library_root: str) -> LevelResult:
        return LevelResult(
            level=Level.L3,
            name="sourced_value",
            passed=sv.quote not in failing,
            message="stub",
            details={"source": sv.quote},
        )

    return audit


def _by_name(report: Any) -> dict[str, Any]:
    return {r.name: r for r in report.results}


def test_verify_build_passes_the_synthetic_store_and_reports_the_genome_finding(
    dataset: m.MicroarrayRatioSmith2008Dataset,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _verifiable(dataset, data_root, monkeypatch)
    report = m.verify_build(dataset.root, data_root=str(data_root))
    results = _by_name(report)
    assert report.dataset_name == "microarray_ratio_smith2008"
    assert report.provenance.sha256 == m.PARENTAL_SHA256
    assert [r.name for r in report.gate_results if not r.passed] == []
    assert report.passed is True
    assert results["count"].details == {"observed": 4, "expected": 4}
    assert results["arrays_per_strain_and_condition"].details["stored"] == {
        "BY|ethanol": 1,
        "BY|glucose": 1,
        "RM|ethanol": 1,
        "RM|glucose": 1,
    }
    assert results["released_value_fidelity"].details == {"n_missing": 0, "n_extra": 0}
    assert results["measurement_type_consistent"].details["statistics"] == [
        [m.MEASUREMENT_TYPE, m.REFERENCE_BASIS, m.ARRAY_PLATFORM]
    ]
    containment = results["feature_containment"]
    assert containment.passed is False
    assert containment.details["n_outside"] == 1
    assert containment.details["examples"] == ["YBR001W"]
    assert containment.details["share"] == pytest.approx(2 / 3)
    assert [r.name for r in report.open_findings] == ["feature_containment"]


def test_verify_build_fails_a_store_whose_values_left_the_release(
    dataset: m.MicroarrayRatioSmith2008Dataset,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One edited value, one foreign environment and one foreign reference each fail
    their own rule; the edited workbook cell fails fidelity from the release side.
    """
    import pickle

    import lmdb

    def _must(raw: bytes | None) -> bytes:
        assert raw is not None
        return raw

    _verifiable(dataset, data_root, monkeypatch)
    env = lmdb.open(osp.join(dataset.processed_dir, "lmdb"), map_size=int(1e9))
    with env.begin(write=True) as txn:
        first = pickle.loads(_must(txn.get(b"0")))
        first["experiment"]["phenotype"]["expression_log2_ratio"]["YAL001C"] = 9.0
        txn.put(b"0", pickle.dumps(first))
        second = pickle.loads(_must(txn.get(b"1")))
        second["experiment"]["environment"]["temperature"]["value"] = 37.0
        txn.put(b"1", pickle.dumps(second))
        third = pickle.loads(_must(txn.get(b"2")))
        third["reference"]["phenotype_reference"]["expression_log2_ratio"]["Q0010"] = (
            1.0
        )
        txn.put(b"2", pickle.dumps(third))
        txn.delete(b"3")
    env.close()
    report = m.verify_build(dataset.root, data_root=str(data_root))
    results = _by_name(report)
    assert report.passed is False
    assert results["count"].details == {"observed": 3, "expected": 4}
    assert results["strain_and_condition_placed"].details == {"indices": [1]}
    assert results["released_value_fidelity"].details == {"n_missing": 3, "n_extra": 1}
    assert results["reference_is_the_pooled_rna_at_zero"].details == {"indices": [2]}
    assert results["arrays_per_strain_and_condition"].passed is False
    assert results["sourced_quotes_are_verbatim"].passed is True
    monkeypatch.setattr(m, "audit_sourced_value", _quote_audit({m.Q_MEDIA}))
    failed = _by_name(m.verify_build(dataset.root, data_root=str(data_root)))
    assert failed["sourced_quotes_are_verbatim"].details == {"failed": [m.Q_MEDIA]}
    assert failed["sourced_quotes_are_verbatim"].passed is False


def test_verify_build_reads_the_data_root_from_the_environment(
    dataset: m.MicroarrayRatioSmith2008Dataset,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _verifiable(dataset, data_root, monkeypatch)
    assert m.verify_build(dataset.root).passed is True


# --------------------------------------------------------------------------- #
# the real release (mirror-backed; run with --data)
# --------------------------------------------------------------------------- #
_DATA_ROOT = os.environ.get("DATA_ROOT", "")
_LIBRARY = osp.join(_DATA_ROOT, "torchcell-library")
_needs_library = pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, m.CITATION_KEY)),
    reason="requires the Smith 2008 library mirror at $DATA_ROOT",
)
_needs_raw = pytest.mark.skipif(
    not osp.isdir(osp.join(_DATA_ROOT, m.RAW_DIR_REL)),
    reason="requires the Smith 2008 raw mirror at $DATA_ROOT",
)


@pytest.mark.data
@_needs_library
@pytest.mark.parametrize("key", sorted(m.SOURCED_VALUES))
def test_every_sourced_value_audits_against_the_mirror(key: str) -> None:
    """Each quote is a verbatim substring of its mirrored file at the pinned sha256."""
    result = audit_sourced_value(m.SOURCED_VALUES[key], _LIBRARY)
    assert result.passed, result.message


@pytest.mark.data
@_needs_raw
def test_the_released_workbooks_parse_to_the_measured_counts() -> None:
    """Dataset S1: 24 arrays x 4,342 ORFs, all numeric; Dataset S2: 218 arrays of 109
    segregants x 4,482 probes with 973,116 numeric and 3,960 blank cells.
    """
    mirror = m.raw_mirror_dir(_DATA_ROOT)
    for name, relpath in m.RAW_RELPATHS.items():
        digest = hashlib.sha256((mirror / relpath).read_bytes()).hexdigest()
        assert digest == m.RAW_SHA256[name]
    arrays, values = m.read_parental(mirror / m.PARENTAL_REL)
    assert len(arrays) == 24
    assert sum(len(v) for v in values.values()) == 104_208
    counts: dict[tuple[str, str], int] = {}
    for array in arrays:
        counts[(array.strain, array.condition)] = (
            counts.get((array.strain, array.condition), 0) + 1
        )
    assert counts == {
        ("BY", "ethanol"): 6,
        ("BY", "glucose"): 6,
        ("RM", "ethanol"): 6,
        ("RM", "glucose"): 6,
    }
    assert arrays[0] == m.ParentalArray(
        array_id="BY1E", strain="BY", condition="ethanol", replicate=1, dye="Cy3"
    )
    assert arrays[23] == m.ParentalArray(
        array_id="RM11g", strain="RM", condition="glucose", replicate=6, dye="Cy5"
    )
    assert values["BY1E"]["YJR107W"] == 0.280416667
    assert values["BY3E"]["YJR107W"] == 0.200416667
    assert values["BY1g"]["YJR107W"] == -0.179583333
    assert values["BY1E"]["YBR242W"] == -0.083333333
    held = m.read_segregants(mirror / m.SEGREGANT_REL)
    assert len(held.arrays) == 218
    assert (held.n_probes, held.n_segregants) == (4482, 109)
    assert (held.n_numeric_cells, held.n_blank_cells) == (973_116, 3960)
    assert held.arrays[0].header == "100E 20_4_c ethanol"
    assert held.arrays[-1].header == "9g 2_4_a glucose"
    table = m.read_strain_table(mirror / m.STRAINS_REL)
    assert len(table) == 10
