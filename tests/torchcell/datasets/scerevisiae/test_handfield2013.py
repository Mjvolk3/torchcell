# tests/torchcell/datasets/scerevisiae/test_handfield2013
# [[tests.torchcell.datasets.scerevisiae.test_handfield2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_handfield2013
"""Handfield 2013 per-object image features: release layout, records and counts.

The build tests run on a synthetic archive in the released layout (one tab-separated
file per well inside ``./tocomp/``, an AppleDouble fork beside one of them, and a
``Table_Summary.txt``). The real-release tests read the pinned mirror files and skip
where the mirror is not mounted.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickle
import tarfile
from pathlib import Path
from typing import Any, cast

import lmdb
import pytest
from pydantic import ValidationError

import torchcell.datasets.scerevisiae.handfield2013 as m
from torchcell.datamodels.morphology_features import (
    CAMPOS2018_MORPHOLOGY_ASSAY,
    HANDFIELD2013_OBJECT_ASSAY,
    MORPHOLOGY_ASSAYS,
    MorphologyFeatureGroup,
    MorphologyStatistic,
)
from torchcell.datamodels.schema import MorphologyPhenotype, SampleUnit
from torchcell.verification.sourced import audit_sourced_value

N_COLUMNS = 103


# --------------------------------------------------------------------------- #
# Synthetic release
# --------------------------------------------------------------------------- #
def _row(frame: int, cell: int, kind: str, **cells: str) -> str:
    """One object row: column ``i`` holds ``frame + cell + i / 1000`` unless overridden."""
    values = [f"{frame + cell + i / 1000:.6f}" for i in range(N_COLUMNS)]
    values[0], values[1], values[m.CLASS_INDEX] = str(frame), str(cell), kind
    for column, value in cells.items():
        values[m.RELEASED_HEADER.index(column)] = value
    return "\t".join(values)


def _well_text(rows: list[str]) -> str:
    return "\n".join(["\t".join(m.RELEASED_HEADER), *rows]) + "\n"


#: ``{PlateId: rows}``: a named well with a mother-bud pair, a lone cell and an
#: artifact; a second named well with a daughter; a well the summary does not name.
WELLS: dict[str, list[str]] = {
    "01_001003": [
        _row(0, 1, "a", Red_STDV="nan", Green_STDV="nan", G_BUDN_DST_MEAN="nan"),
        _row(0, 2, "m", Rel_Cell_ID="3", Width="30.020358"),
        _row(0, 3, "b", Rel_Cell_ID="2", Cell_prob="0.483052"),
        _row(3, 1, "l", Rel_Cell_ID="-1", N_EDGE_DST_STDV="inf", Red_SKEW="-inf"),
    ],
    "03_014002": [_row(1, 7, "d", Rel_Cell_ID="-1")],
    "11_014002": [_row(0, 1, "l"), _row(0, 2, "a")],
}
SUMMARY_ROWS: list[tuple[str, ...]] = [
    ("01_001003", "YNL088W", "TOP2", "1", "1", "0", "1"),
    ("03_014002", "YBR163W", "DEM1", "0", "0", "1", "0"),
    ("11_014002", m.UNNAMED, m.UNNAMED, "0", "1", "0", "1"),
]
N_STORED = 5
N_HELD_OUT = 2


def _summary_text(rows: list[tuple[str, ...]] | None = None) -> str:
    lines = ["\t".join(m.SUMMARY_HEADER)]
    lines += ["\t".join(row) for row in (SUMMARY_ROWS if rows is None else rows)]
    return "\n".join(lines) + "\n"


def _add(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def _archive(
    path: Path,
    wells: dict[str, list[str]] | None = None,
    extra: dict[str, bytes] | None = None,
) -> None:
    with tarfile.open(path, "w:gz") as tar:
        directory = tarfile.TarInfo("./tocomp/")
        directory.type = tarfile.DIRTYPE
        tar.addfile(directory)
        for plate_id, rows in (WELLS if wells is None else wells).items():
            name = f"./tocomp/HOwt_plate{plate_id}_feat_dataA.txt"
            _add(tar, name, _well_text(rows).encode())
        _add(tar, "./tocomp/._HOwt_plate01_001003_feat_dataA.txt", b"\x00\x05\x16\x07")
        for name, payload in (extra or {}).items():
            _add(tar, name, payload)


def _raw(root: Path) -> Path:
    raw = root / "raw"
    raw.mkdir(parents=True)
    _archive(raw / m.FEATURES_NAME)
    (raw / m.SUMMARY_NAME).write_text(_summary_text())
    return raw


def _records(root: Path) -> list[dict[str, Any]]:
    env = lmdb.open(str(root / "processed" / "lmdb"), readonly=True, lock=False)
    with env.begin() as txn:
        n = txn.stat()["entries"]
        out = [pickle.loads(cast(bytes, txn.get(f"{i}".encode()))) for i in range(n)]
    env.close()
    return out


def _build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[m.ObjectFeaturesHandfield2013Dataset, list[dict[str, Any]]]:
    root = tmp_path / "store"
    _raw(root)
    cls = m.ObjectFeaturesHandfield2013Dataset
    monkeypatch.setattr(cls, "expected_records", N_STORED)
    monkeypatch.setattr(cls, "expected_held_out", N_HELD_OUT)
    monkeypatch.setattr(cls, "commit_every", 2)
    dataset = cls(root=str(root))
    return dataset, _records(root)


# --------------------------------------------------------------------------- #
# Layout constants
# --------------------------------------------------------------------------- #
def test_released_header_is_the_103_columns_in_released_order() -> None:
    header = m.RELEASED_HEADER
    assert len(header) == N_COLUMNS
    assert header[:3] == ("FrameID", "CellID", "Guess_Center_x")
    assert header[18:23] == (
        "Ramanujan",
        "Red_Intensity_LogFold_Error",
        "Red_Green_Correlation",
        "Cell_type",
        "MassCenter_x",
    )
    assert header[33:36] == (
        "Rel_contour_pixels",
        "Ramanujan",
        "Rel_Red_Intensity_LogFold_Error",
    )
    assert header[42] == "Rel_Cell_ID"
    assert header[-4:] == (
        "NR_MASC_DST_MEAN",
        "NR_MASC_DST_STDV",
        "NR_MASC_DST_SKEW",
        "NR_MASC_DST_KURT",
    )
    assert m.CLASS_INDEX == 21
    assert len(m.FEATURE_COLUMNS) == 100
    assert m.FEATURE_COLUMNS[0] == (2, "Guess_Center_x")
    assert (34, "Ramanujan.1") in m.FEATURE_COLUMNS
    assert m.FEATURE_COLUMNS[-1] == (102, "NR_MASC_DST_KURT")


def test_released_counts_and_pins() -> None:
    cls = m.ObjectFeaturesHandfield2013Dataset
    assert cls.raw_pins == {
        "HOwtdata.tar.gz": (
            "188ae630984ac24296392e0787d8e9d604ef983c808cfe2e610c2b458624e03b"
        ),
        "Table_Summary.txt": (
            "19a73af232078768082d82995cbfee4ea1eb82e55f82ae3730a6c168b616ac97"
        ),
    }
    assert (m.RELEASED_WELLS, m.RELEASED_OBJECTS) == (4015, 1818979)
    assert (m.HELD_OUT_WELLS, m.HELD_OUT_OBJECTS) == (9, 3128)
    assert (cls.expected_records, cls.expected_held_out) == (1815851, 3128)
    assert cls.organism.value == "scerevisiae"
    assert m.CITATION_KEY == "handfieldUnsupervisedClusteringSubcellular2013"


# --------------------------------------------------------------------------- #
# The assay vocabulary and the schema additions it uses
# --------------------------------------------------------------------------- #
def test_assay_declares_100_per_object_features_and_five_object_classes() -> None:
    assay = HANDFIELD2013_OBJECT_ASSAY
    assert MORPHOLOGY_ASSAYS[assay.name] is assay
    assert assay.name == "handfield2013_gfp_collection_object_features"
    assert len(assay.features) == 100
    assert {f.statistic for f in assay.features} == {
        MorphologyStatistic.per_object_value
    }
    assert not assay.coefficient_of_variation_symbols
    assert len(assay.value_symbols) == 100
    groups = {
        group: len(assay.symbols_of_group(group)) for group in MorphologyFeatureGroup
    }
    assert groups == {
        MorphologyFeatureGroup.morphological: 20,
        MorphologyFeatureGroup.cell_cycle: 0,
        # Kofoed 2015's group (main); no Handfield 2013 column falls in it
        MorphologyFeatureGroup.subcellular_structure: 0,
        MorphologyFeatureGroup.cell_confidence: 16,
        MorphologyFeatureGroup.protein_expression: 64,
    }
    assert assay.by_symbol["Ramanujan.1"].name == "Ramanujan"
    assert assay.by_symbol["Ramanujan"].group is MorphologyFeatureGroup.cell_confidence
    assert "-1 where the object has none" in str(assay.by_symbol["Rel_Cell_ID"].note)
    assert sorted(assay.object_classes) == ["a", "b", "d", "l", "m"]
    assert CAMPOS2018_MORPHOLOGY_ASSAY.object_classes == {}


def test_phenotype_states_one_object_and_its_class() -> None:
    phenotype = MorphologyPhenotype(
        assay=m.ASSAY.name,
        morphology={"Area": 588.221267},
        n_samples=1,
        sample_unit=SampleUnit.cell,
        replicate_id="01_001003:0:2",
        object_class="m",
    )
    assert phenotype.object_class == "m"
    assert phenotype.morphology == {"Area": 588.221267}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"object_class": None}, "is released per object"),
        ({"object_class": "x"}, "is released per object"),
        ({"morphology": {}}, "cannot be empty"),
        ({"morphology": {"<L>": 1.0}}, "Invalid handfield2013"),
        ({"morphology": None}, "carries no ProvenanceGap"),
    ],
)
def test_phenotype_refuses(changes: dict[str, Any], message: str) -> None:
    fields: dict[str, Any] = {
        "assay": m.ASSAY.name,
        "morphology": {"Area": 1.0},
        "object_class": "l",
    }
    with pytest.raises(ValidationError, match=message):
        MorphologyPhenotype(**{**fields, **changes})


def test_a_per_strain_assay_names_no_object_class() -> None:
    with pytest.raises(ValidationError, match="declares no object classes"):
        MorphologyPhenotype(
            assay=CAMPOS2018_MORPHOLOGY_ASSAY.name,
            morphology={"<L>": 2.5},
            object_class="m",
        )


def test_reference_phenotype_is_a_typed_gap() -> None:
    reference = m.reference_phenotype()
    assert reference.morphology is None
    assert reference.object_class is None
    assert reference.gapped_fields() == {"morphology"}
    assert reference.provenance_gaps[0].reason.value == "not_reported_by_primary"
    with pytest.raises(ValidationError, match="declared unmeasured"):
        MorphologyPhenotype(
            assay=m.ASSAY.name,
            morphology=None,
            object_class="m",
            provenance_gaps=[m.REFERENCE_PHENOTYPE_GAP],
        )


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
def test_read_summary_keeps_every_well_and_its_counts(tmp_path: Path) -> None:
    path = tmp_path / "summary.txt"
    path.write_text(_summary_text())
    wells = m.read_summary(path)
    assert list(wells) == ["01_001003", "03_014002", "11_014002"]
    top2 = wells["01_001003"]
    assert (top2.orf, top2.name, top2.named) == ("YNL088W", "TOP2", True)
    assert top2.class_counts == {"m": 1, "b": 1, "l": 1, "d": 0, "a": 1}
    assert top2.n_objects == 4
    assert not wells["11_014002"].named


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("PlateId\tORF\n", "summary header"),
        (_summary_text([("01_001003", "YNL088W", "TOP2", "1")]), "has 4 cells"),
        (_summary_text([SUMMARY_ROWS[0], SUMMARY_ROWS[0]]), "repeats well"),
        (
            _summary_text([("01_001003", m.UNNAMED, "TOP2", "1", "1", "0", "1")]),
            "names half a strain",
        ),
    ],
)
def test_read_summary_refuses_a_changed_layout(
    tmp_path: Path, text: str, message: str
) -> None:
    path = tmp_path / "summary.txt"
    path.write_text(text)
    with pytest.raises(m.ReleaseFormatError, match=message):
        m.read_summary(path)


def _well(plate_id: str = "01_001003") -> m.Well:
    row = next(r for r in SUMMARY_ROWS if r[0] == plate_id)
    return m.Well(
        plate_id=row[0],
        orf=row[1],
        name=row[2],
        mother_bud_pairs=int(row[3]),
        lone_cells=int(row[4]),
        daughter_cells=int(row[5]),
        artifacts=int(row[6]),
    )


def test_parse_row_omits_undetermined_values_and_keeps_infinities() -> None:
    artifact, mother, _, lone = m.well_objects(_well(), _well_text(WELLS["01_001003"]))
    assert (artifact.frame_id, artifact.object_id, artifact.object_class) == (
        "0",
        "1",
        "a",
    )
    assert artifact.n_undetermined == 3
    assert len(artifact.values) == 97
    assert not {"Red_STDV", "Green_STDV", "G_BUDN_DST_MEAN"} & set(artifact.values)
    assert artifact.values["Guess_Center_x"] == 1.002
    assert mother.values["Width"] == 30.020358
    assert mother.values["Rel_Cell_ID"] == 3.0
    assert mother.values["Ramanujan"] == 2.018
    assert mother.values["Ramanujan.1"] == 2.034
    assert len(mother.values) == 100
    assert lone.values["N_EDGE_DST_STDV"] == math.inf
    assert lone.values["Red_SKEW"] == -math.inf
    assert m.replicate_id(lone) == "01_001003:3:1"


def test_well_objects_refuses_a_file_that_disagrees_with_its_summary_row() -> None:
    rows = WELLS["01_001003"]
    with pytest.raises(m.ReleaseFormatError, match="unexpected header"):
        m.well_objects(_well(), "FrameID\tCellID\n")
    with pytest.raises(m.ReleaseFormatError, match="the summary states"):
        m.well_objects(_well(), _well_text(rows[:3]))
    with pytest.raises(m.ReleaseFormatError, match="has 3 cells"):
        m.well_objects(_well(), _well_text(["0\t1\ta"]))
    repeated = [rows[0], rows[1], rows[2], _row(0, 1, "l")]
    with pytest.raises(m.ReleaseFormatError, match="pair repeats"):
        m.well_objects(_well(), _well_text(repeated))


def test_released_wells_refuses_an_archive_that_is_not_one_file_per_well(
    tmp_path: Path,
) -> None:
    summary = tmp_path / "summary.txt"
    summary.write_text(_summary_text())
    wells = m.read_summary(summary)

    stray = tmp_path / "stray.tar.gz"
    _archive(stray, extra={"./tocomp/notes.txt": b"x"})
    with pytest.raises(m.ReleaseFormatError, match="unexpected archive member"):
        list(m.released_wells(stray, wells))

    unknown = tmp_path / "unknown.tar.gz"
    _archive(unknown, wells={**WELLS, "12_001001": [_row(0, 1, "l")]})
    with pytest.raises(m.ReleaseFormatError, match="unknown or repeated"):
        list(m.released_wells(unknown, wells))

    missing = tmp_path / "missing.tar.gz"
    _archive(missing, wells={k: v for k, v in WELLS.items() if k != "03_014002"})
    with pytest.raises(m.ReleaseFormatError, match="1 summary wells have no file"):
        list(m.released_wells(missing, wells))

    whole = tmp_path / "whole.tar.gz"
    _archive(whole)
    read = list(m.released_wells(whole, wells))
    assert [(well.plate_id, len(objects)) for well, objects in read] == [
        ("01_001003", 4),
        ("03_014002", 1),
        ("11_014002", 2),
    ]


# --------------------------------------------------------------------------- #
# The built store
# --------------------------------------------------------------------------- #
def test_store_holds_every_object_of_a_named_well(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, records = _build(tmp_path, monkeypatch)
    assert len(dataset) == len(records) == N_STORED
    assert dataset.experiment_class.__name__ == "MorphologyExperiment"
    assert dataset.reference_class.__name__ == "MorphologyExperimentReference"
    assert dataset.raw_file_names == ["HOwtdata.tar.gz", "Table_Summary.txt"]

    labels = [r["experiment"]["phenotype"]["replicate_id"] for r in records]
    assert labels == [
        "01_001003:0:1",
        "01_001003:0:2",
        "01_001003:0:3",
        "01_001003:3:1",
        "03_014002:1:7",
    ]
    classes = [r["experiment"]["phenotype"]["object_class"] for r in records]
    assert classes == ["a", "m", "b", "l", "d"]

    bud = records[2]["experiment"]
    assert bud["experiment_type"] == "morphology"
    assert bud["dataset_name"] == dataset.name
    phenotype = bud["phenotype"]
    assert phenotype["assay"] == "handfield2013_gfp_collection_object_features"
    assert phenotype["morphology"]["Cell_prob"] == 0.483052
    assert phenotype["morphology"]["Rel_Cell_ID"] == 2.0
    assert phenotype["morphology"]["NR_MASC_DST_KURT"] == 3.102
    assert len(phenotype["morphology"]) == 100
    assert phenotype["morphology_coefficient_of_variation"] is None
    assert (phenotype["n_samples"], phenotype["sample_unit"]) == (1, "cell")
    assert len(records[0]["experiment"]["phenotype"]["morphology"]) == 97

    (allele,) = bud["genotype"]["perturbations"]
    assert allele["perturbation_type"] == "marked_allele"
    assert (allele["systematic_gene_name"], allele["perturbed_gene_name"]) == (
        "YNL088W",
        "TOP2",
    )
    assert (allele["tag"], allele["terminus"], allele["allele_effect"]) == (
        "GFP",
        None,
        "not_stated",
    )
    assert allele["collection"] == m.GFP_COLLECTION
    (dem1,) = records[4]["experiment"]["genotype"]["perturbations"]
    assert dem1["systematic_gene_name"] == "YBR163W"

    environment = bud["environment"]
    assert environment["temperature"] is None
    assert [g["field"] for g in environment["provenance_gaps"]] == ["temperature"]
    media = environment["media"]
    assert (media["name"], media["state"], media["is_synthetic"]) == (None, None, None)
    assert [g["field"] for g in media["provenance_gaps"]] == [
        "name",
        "state",
        "is_synthetic",
    ]

    reference = records[2]["reference"]
    assert all(r["reference"] == reference for r in records)
    assert reference["experiment_reference_type"] == "morphology"
    assert reference["genome_reference"]["strain"] == "S288C"
    assert reference["environment_reference"] == environment
    assert reference["phenotype_reference"]["morphology"] is None
    assert [
        g["field"] for g in reference["phenotype_reference"]["provenance_gaps"]
    ] == ["morphology"]
    assert records[2]["publication"]["doi"] == "10.1371/journal.pcbi.1003085"
    index = dataset.experiment_reference_index
    assert index is not None
    assert [list(entry.member_indices) for entry in index] == [[0, 1, 2, 3, 4]]


def test_accounting_states_what_was_held_out_and_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, _ = _build(tmp_path, monkeypatch)
    path = Path(dataset.preprocess_dir) / "dropped_records.json"
    accounting = json.loads(path.read_text())
    assert accounting["source_records"] == 7
    assert accounting["kept_records"] == 5
    assert accounting["dropped_records"] == 2
    assert (accounting["wells_released"], accounting["wells_stored"]) == (3, 2)
    assert accounting["held_out_wells"] == [
        {
            "plate_id": "11_014002",
            "released_orf": "-------",
            "released_name": "-------",
            "objects": 2,
        }
    ]
    assert accounting["objects_by_class"] == {"a": 1, "b": 1, "d": 1, "l": 1, "m": 1}
    assert accounting["feature_cells_stored"] == 497
    assert accounting["feature_cells_undetermined"] == 3
    assert accounting["feature_cells_non_finite"] == 2
    assert "does not state which protein is tagged" in accounting["rule"]


def test_the_count_oracle_raises_after_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "oracle"
    _raw(root)
    cls = m.ObjectFeaturesHandfield2013Dataset
    monkeypatch.setattr(cls, "expected_records", N_STORED + 1)
    monkeypatch.setattr(cls, "expected_held_out", N_HELD_OUT)
    with pytest.raises(RuntimeError, match="wrote 5 records and held out 2"):
        cls(root=str(root))


def test_download_copies_the_pinned_files_from_the_raw_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = tmp_path / "data_root" / m.RAW_DIR_REL / "data"
    mirror.mkdir(parents=True)
    _archive(mirror / m.FEATURES_NAME)
    (mirror / m.SUMMARY_NAME).write_text(_summary_text())
    pins = {
        name: hashlib.sha256((mirror / name).read_bytes()).hexdigest()
        for name in (m.FEATURES_NAME, m.SUMMARY_NAME)
    }
    cls = m.ObjectFeaturesHandfield2013Dataset
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setattr(cls, "raw_pins", pins)
    monkeypatch.setattr(cls, "expected_records", N_STORED)
    monkeypatch.setattr(cls, "expected_held_out", N_HELD_OUT)
    root = tmp_path / "store"
    dataset = cls(root=str(root))
    for name in pins:
        assert (root / "raw" / name).read_bytes() == (mirror / name).read_bytes()
    assert len(dataset) == N_STORED


def test_base_class_hooks() -> None:
    cls = m.ObjectFeaturesHandfield2013Dataset
    dataset = cls.__new__(cls)
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert dataset.preprocess_raw("frame") == "frame"


def test_main_builds_the_store_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    roots: list[str] = []

    class Fake:
        def __init__(self, root: str) -> None:
            roots.append(root)

        def __len__(self) -> int:
            return 5

    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(m, "ObjectFeaturesHandfield2013Dataset", Fake)
    m.main()
    assert roots == [
        os.path.join(str(tmp_path), "data/torchcell/object_features_handfield2013")
    ]
    assert "object_features_handfield2013: 5 records" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# The pinned release (skipped where the mirrors are not mounted)
# --------------------------------------------------------------------------- #
def _data_root() -> Path | None:
    root = os.environ.get("DATA_ROOT")
    if root is None or not (Path(root) / m.RAW_DIR_REL / "data").exists():
        return None
    return Path(root)


def test_real_summary_counts_and_first_well() -> None:
    data_root = _data_root()
    if data_root is None:
        pytest.skip("raw mirror not mounted")
    raw = data_root / m.RAW_DIR_REL / "data"
    wells = m.read_summary(raw / m.SUMMARY_NAME)
    assert len(wells) == m.RELEASED_WELLS
    assert sum(well.n_objects for well in wells.values()) == m.RELEASED_OBJECTS
    unnamed = [well for well in wells.values() if not well.named]
    assert len(unnamed) == m.HELD_OUT_WELLS
    assert sum(well.n_objects for well in unnamed) == m.HELD_OUT_OBJECTS
    assert len({well.orf for well in wells.values() if well.named}) == 4005
    assert sum(well.mother_bud_pairs for well in wells.values()) == 406351
    assert sum(well.lone_cells for well in wells.values()) == 298166
    assert sum(well.daughter_cells for well in wells.values()) == 197688
    assert sum(well.artifacts for well in wells.values()) == 510423

    well, objects = next(m.released_wells(raw / m.FEATURES_NAME, wells))
    assert (well.plate_id, well.orf, well.name) == ("01_001003", "YNL088W", "TOP2")
    assert len(objects) == 161 * 2 + 94 + 81 + 96
    mother, bud = objects[1], objects[2]
    assert (mother.frame_id, mother.object_id, mother.object_class) == ("0", "2", "m")
    assert mother.values["Width"] == 30.020358
    assert mother.values["Area"] == 588.221267
    assert mother.values["Rel_Cell_ID"] == 3.0
    assert mother.values["Cell_prob"] == 0.002474
    assert mother.values["Ramanujan"] == 1.185893
    assert mother.values["Ramanujan.1"] == 1.028708
    assert (bud.object_class, bud.values["Rel_Cell_ID"]) == ("b", 2.0)
    assert bud.values["Cell_prob"] == 0.483052
    assert objects[0].object_class == "a"
    assert "Red_STDV" not in objects[0].values


def test_every_sourced_quote_is_verbatim_in_its_pinned_file() -> None:
    data_root = _data_root()
    library = None if data_root is None else data_root / "torchcell-library"
    if data_root is None or library is None:
        pytest.skip("mirrors not mounted")
    if not (library / m.CITATION_KEY / m.PAPER_MD).exists():
        pytest.skip("library mirror not mounted")
    assert len(m.SOURCED_VALUES) == 7
    for sourced in m.SOURCED_VALUES:
        in_paper = sourced.provenance.source_uri == m.PAPER_MD
        root = library if in_paper else data_root / "torchcell-raw"
        assert audit_sourced_value(sourced, root).passed, sourced.quote
