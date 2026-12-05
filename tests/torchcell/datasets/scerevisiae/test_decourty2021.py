# tests/torchcell/datasets/scerevisiae/test_decourty2021.py
# [[tests.torchcell.datasets.scerevisiae.test_decourty2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_decourty2021.py
"""Decourty 2021 GIM loader on a synthetic supplementary zip, plus the real release.

The synthetic zip holds the three workbooks the loader reads, written with openpyxl:

S2 ``table`` (one row per replicate screen; label = ``Sample name`` minus the suffix):
    YMR184W_ADD37_DEL x2, YLR175W_CBF5_DAMP x3, YOR048C_RAT1_TETO2 x2, snR3_SNR3_DEL x2,
    YML058W-A_HUG1_DEL x2 (the matrices print this header as ``YML058W.A_HUG1_DEL``).

S3 ``raw_results`` / S5 ``table`` (3 targets x 5 screens = 15 cells):
    target            ADD37   CBF5    RAT1   snR3   HUG1
    YAL068C PAU8 DEL  -0.5    0.25    NA     1      0.125
    YAL041W CDC24 DAMP NA     -1.5    2.0    NA     0.0
    YLR175W CBF5 DAMP  0.75   -3.0    NA     0.5    NA
S5 holds each S3 value doubled, except the integer -25201 in (PAU8, snR3), the shape of
the one anomalous cell of the real release.

10 numeric cells are 10 records in row-then-column order; the 5 ``NA`` cells are not
records. The real-release tests read ``$DATA_ROOT`` and skip when it is not mounted.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import os.path as osp
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from torchcell.data import RawSha256MismatchError
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    BarcodedKanMxDeletionPerturbation,
    Concentration,
    ConcentrationUnit,
    ConditionalAlleleClass,
    ConditionalAllelePerturbation,
    DoseBasis,
    GeneInteractionExperiment,
    GeneInteractionExperimentReference,
    GeneInteractionPhenotype,
    GenePerturbationType,
    Genotype,
    NatMxDeletionPerturbation,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
)
from torchcell.datasets.scerevisiae import decourty2021 as d
from torchcell.verification.sourced import (
    ProvenanceGapReason,
    SourcedValue,
    audit_sourced_value,
)

_NA = "NA"
_HEADERS = [
    "YMR184W_ADD37_DEL",
    "YLR175W_CBF5_DAMP",
    "YOR048C_RAT1_TETO2",
    "snR3_SNR3_DEL",
    "YML058W.A_HUG1_DEL",
]
_TARGETS = [("YAL068C", "PAU8", "DEL"), ("YAL041W", "CDC24", "DAMP"), ("YLR175W", "CBF5", "DAMP")]  # fmt: skip
_S3_VALUES: list[list[Any]] = [
    [-0.5, 0.25, _NA, 1, 0.125],
    [_NA, -1.5, 2.0, _NA, 0.0],
    [0.75, -3.0, _NA, 0.5, _NA],
]
_S5_VALUES: list[list[Any]] = [
    [-1.0, 0.5, _NA, -25201, 0.25],
    [_NA, -3.0, 4.0, _NA, 0.0],
    [1.5, -6.0, _NA, 1.0, _NA],
]
#: (target row, screen column) of the 10 numeric cells, in stored order.
_CELLS = [(0, 0), (0, 1), (0, 3), (0, 4), (1, 1), (1, 2), (1, 4), (2, 0), (2, 1), (2, 3)]  # fmt: skip


def _s2() -> pd.DataFrame:
    rows = [
        ("ADD37", "YMR184W", "deletion", 2),
        ("CBF5", "YLR175W", "damp", 3),
        ("RAT1", "YOR048C", "tetO2", 2),
        ("SNR3", "snR3", "deletion", 2),
        ("HUG1", "YML058W-A", "deletion", 2),
    ]
    suffix = {"deletion": "DEL", "damp": "DAMP", "tetO2": "TETO2"}
    return pd.DataFrame(
        [
            {
                "Screen gene": gene,
                "Screen ORF": orf,
                "Mutation type": kind,
                "Replicate number": rep,
                "Sample name": f"{orf}_{gene}_{suffix[kind]}_{rep}",
            }
            for gene, orf, kind, n in rows
            for rep in range(1, n + 1)
        ]
    )


def _matrix(values: list[list[Any]], names: list[str], suffix: str) -> pd.DataFrame:
    frame = pd.DataFrame(
        [
            [orf, gene, kind, "annotation", *row]
            for (orf, gene, kind), row in zip(_TARGETS, values, strict=True)
        ],
        columns=[*names, *[f"{header}{suffix}" for header in _HEADERS]],
    )
    return frame.astype(object)


def _workbook(frame: pd.DataFrame, sheet: str) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"note": ["description"]}).to_excel(
            writer, sheet_name="description", index=False
        )
        frame.to_excel(writer, sheet_name=sheet, index=False)
    return buffer.getvalue()


def _zip_bytes(s3_values: list[list[Any]] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as container:
        container.writestr(d.S2_MEMBER, _workbook(_s2(), d.S2_SHEET))
        container.writestr(
            d.S3_MEMBER,
            _workbook(
                _matrix(
                    s3_values or _S3_VALUES, ["Name", "Gene", "DAMP", "Genpos"], "_mean"
                ),
                d.S3_SHEET,
            ),
        )
        container.writestr(
            d.S5_MEMBER,
            _workbook(
                _matrix(
                    _S5_VALUES,
                    [
                        "Systematic name",
                        "Gene name",
                        "Modification type",
                        "Description (SGD)",
                    ],
                    "",
                ),
                d.S5_SHEET,
            ),
        )
    return buffer.getvalue()


def _stage(root: Path, payload: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the zip in ``<root>/raw`` and repoint the module pin at its bytes."""
    raw = root / "raw"
    raw.mkdir(parents=True)
    (raw / d.ZIP_FILENAME).write_bytes(payload)
    monkeypatch.setattr(d, "ZIP_SHA256", hashlib.sha256(payload).hexdigest())


@pytest.fixture
def s3_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> d.DmiDecourty2021Dataset:
    _stage(tmp_path / "s3", _zip_bytes(), monkeypatch)
    return d.DmiDecourty2021Dataset(root=str(tmp_path / "s3"))


@pytest.fixture
def s5_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> d.DmiPleiotropyCorrectedDecourty2021Dataset:
    _stage(tmp_path / "s5", _zip_bytes(), monkeypatch)
    return d.DmiPleiotropyCorrectedDecourty2021Dataset(root=str(tmp_path / "s5"))


# --------------------------------------------------------------------------- #
# Expected records, written out independently of the loader's helpers
# --------------------------------------------------------------------------- #
_QUERIES: list[GenePerturbationType] = [
    NatMxDeletionPerturbation(
        systematic_gene_name="YMR184W", perturbed_gene_name="ADD37"
    ),
    ConditionalAllelePerturbation(
        systematic_gene_name="YLR175W",
        perturbed_gene_name="CBF5",
        allele_class=ConditionalAlleleClass.damp,
    ),
    ConditionalAllelePerturbation(
        systematic_gene_name="YOR048C",
        perturbed_gene_name="RAT1",
        allele_class=ConditionalAlleleClass.promoter_replacement,
        allele_name="tetO2",
    ),
    ReleasedIdentifierPerturbation(
        systematic_gene_name="snR3",
        perturbed_gene_name="SNR3",
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        identifier_kind="feature name as released (not an ORF systematic name)",
        strain_label="snR3_SNR3_DEL",
        released_kind=ReleasedKind.deletion,
    ),
    NatMxDeletionPerturbation(
        systematic_gene_name="YML058W-A", perturbed_gene_name="HUG1"
    ),
]
_TARGET_PERTURBATIONS: list[GenePerturbationType] = [
    BarcodedKanMxDeletionPerturbation(
        systematic_gene_name="YAL068C",
        perturbed_gene_name="PAU8",
        collection="gene deletion collection",
    ),
    ConditionalAllelePerturbation(
        systematic_gene_name="YAL041W",
        perturbed_gene_name="CDC24",
        allele_class=ConditionalAlleleClass.damp,
        collection="DAmP strains collection",
    ),
    ConditionalAllelePerturbation(
        systematic_gene_name="YLR175W",
        perturbed_gene_name="CBF5",
        allele_class=ConditionalAlleleClass.damp,
        collection="DAmP strains collection",
    ),
]


def _experiment(dataset_name: str, row: int, col: int, value: float) -> dict[str, Any]:
    kind = _HEADERS[col].rsplit("_", 1)[1]
    return GeneInteractionExperiment(
        dataset_name=dataset_name,
        genotype=Genotype(perturbations=[_QUERIES[col], _TARGET_PERTURBATIONS[row]]),
        environment=d.selection_environment(kind),
        phenotype=GeneInteractionPhenotype(
            gene_interaction=value,
            graph_level="edge",
            screen_id=_HEADERS[col],
            n_samples=2,
            sample_unit=SampleUnit.screen,
            provenance_gaps=d.PHENOTYPE_GAPS,
        ),
    ).model_dump()


def _check_store(dataset: Any, name: str, values: list[list[Any]]) -> None:
    assert len(dataset) == 10
    for i, (row, col) in enumerate(_CELLS):
        record = dataset[i]
        assert record["experiment"] == _experiment(
            name, row, col, float(values[row][col])
        )
        reference = record["reference"]
        kind = _HEADERS[col].rsplit("_", 1)[1]
        assert reference["dataset_name"] == name
        assert (
            reference["environment_reference"]
            == d.selection_environment(kind).model_dump()
        )
        assert reference["phenotype_reference"]["gene_interaction"] == 0.0
        assert reference["phenotype_reference"]["graph_level"] == "edge"
        assert reference["genome_reference"]["strain"] == "S288C"
    assert (
        dataset[0]["publication"]
        == Publication(
            pubmed_id="34358317",
            pubmed_url="https://pubmed.ncbi.nlm.nih.gov/34358317/",
            doi="10.1093/nar/gkab680",
            doi_url="https://doi.org/10.1093/nar/gkab680",
        ).model_dump()
    )


def test_s3_store_holds_the_ten_numeric_cells_as_released(
    s3_dataset: d.DmiDecourty2021Dataset,
) -> None:
    _check_store(s3_dataset, "DmiDecourty2021Dataset", _S3_VALUES)
    assert s3_dataset[2]["experiment"]["phenotype"]["gene_interaction"] == 1.0
    accounting = json.loads(
        (Path(s3_dataset.root) / "preprocess" / "release_accounting.json").read_text()
    )
    assert accounting == {
        "dataset": "DmiDecourty2021Dataset",
        "member": "S3_Table.xlsx",
        "sheet": "raw_results",
        "target_rows": 3,
        "screen_columns": 5,
        "cells": 15,
        "numeric_cells": 10,
        "missing_marker_cells": 5,
        "stored_records": 10,
    }


def test_s5_store_keeps_the_anomalous_integer_cell(
    s5_dataset: d.DmiPleiotropyCorrectedDecourty2021Dataset,
) -> None:
    _check_store(s5_dataset, "DmiPleiotropyCorrectedDecourty2021Dataset", _S5_VALUES)
    assert s5_dataset[2]["experiment"]["phenotype"]["gene_interaction"] == -25201.0
    accounting = json.loads(
        (Path(s5_dataset.root) / "preprocess" / "release_accounting.json").read_text()
    )
    assert (
        accounting["member"],
        accounting["sheet"],
        accounting["stored_records"],
    ) == ("S5_Table.xlsx", "table", 10)


def test_class_contract_and_side_files(s3_dataset: d.DmiDecourty2021Dataset) -> None:
    assert s3_dataset.raw_file_names == ["gkab680_supplemental_files.zip"]
    assert s3_dataset.experiment_class is GeneInteractionExperiment
    assert s3_dataset.reference_class is GeneInteractionExperimentReference
    assert d.DmiDecourty2021Dataset.organism.value == "scerevisiae"
    with pytest.raises(NotImplementedError):
        s3_dataset.create_experiment()
    frame = {"untouched": True}
    assert s3_dataset.preprocess_raw(frame) is frame
    preprocess = Path(s3_dataset.root) / "preprocess"
    index = json.loads((preprocess / "experiment_reference_index.json").read_text())
    # two references: the TETO2 screen's doxycycline culture and every other screen's
    assert sorted(entry["member_indices"] for entry in index) == [
        [0, 1, 2, 3, 4, 6, 7, 8, 9],
        [5],
    ]


def test_same_gene_query_and_target_stay_two_perturbations(
    s3_dataset: d.DmiDecourty2021Dataset,
) -> None:
    """CBF5 DAmP query x CBF5 DAmP target (record 8) is stored like any other cell."""
    perturbations = s3_dataset[8]["experiment"]["genotype"]["perturbations"]
    assert [p["systematic_gene_name"] for p in perturbations] == ["YLR175W", "YLR175W"]
    assert sorted(str(p["collection"]) for p in perturbations) == [
        "DAmP strains collection",
        "None",
    ]
    assert s3_dataset[8]["experiment"]["phenotype"]["gene_interaction"] == -3.0


def test_process_refuses_bytes_off_the_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    real_verify_raw_files: Callable[[str, Mapping[str, str]], None],
) -> None:
    """With the real build-time check, a zip off ``ZIP_SHA256`` never reaches a record."""
    payload = _zip_bytes()
    _stage(tmp_path / "bad", payload, monkeypatch)
    monkeypatch.setattr(d, "ZIP_SHA256", "0" * 64)
    monkeypatch.setattr(d, "verify_raw_files", real_verify_raw_files)
    with pytest.raises(RawSha256MismatchError) as err:
        d.DmiDecourty2021Dataset(root=str(tmp_path / "bad"))
    assert err.value.expected == "0" * 64
    assert err.value.observed == hashlib.sha256(payload).hexdigest()
    assert not (tmp_path / "bad" / "processed" / "lmdb").exists()


def test_download_links_the_verified_mirror_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _zip_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(d, "ZIP_SHA256", digest)
    data_root = tmp_path / "dr"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = d.raw_mirror_dir()
    assert mirror == data_root / "torchcell-raw" / d.CITATION_KEY
    (mirror / "data").mkdir(parents=True)
    manifest = {
        "citation_key": d.CITATION_KEY,
        "files": [
            {
                "path": d.ZIP_REL,
                "role": "raw_data",
                "bytes": len(payload),
                "sha256": digest,
            }
        ],
    }
    (mirror / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        d.manifest_sha256(d.load_manifest(), "data/absent.zip")
    dataset = d.DmiDecourty2021Dataset.__new__(d.DmiDecourty2021Dataset)
    dataset.root = str(tmp_path / "build")
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        dataset.download()
    (mirror / d.ZIP_REL).write_bytes(payload)
    dataset.download()
    linked = Path(dataset.raw_dir) / d.ZIP_FILENAME
    assert linked.read_bytes() == payload


def test_s2_queries_count_replicates_and_key_dots() -> None:
    queries = d.s2_queries(_s2())
    assert sorted(queries) == sorted(_HEADERS)
    assert {key: q.n_replicate_screens for key, q in queries.items()} == {
        "YMR184W_ADD37_DEL": 2,
        "YLR175W_CBF5_DAMP": 3,
        "YOR048C_RAT1_TETO2": 2,
        "snR3_SNR3_DEL": 2,
        "YML058W.A_HUG1_DEL": 2,
    }
    hug1 = queries["YML058W.A_HUG1_DEL"]
    assert (hug1.orf, hug1.gene, hug1.mutant_type) == ("YML058W-A", "HUG1", "DEL")


def test_a_screen_column_missing_from_s2_raises() -> None:
    table = _matrix(_S3_VALUES, ["Name", "Gene", "DAMP", "Genpos"], "_mean")
    queries = d.s2_queries(_s2())
    del queries["snR3_SNR3_DEL"]
    with pytest.raises(d.ScreenNotInS2Error, match="snR3_SNR3_DEL_mean"):
        d.screen_columns(table, queries)


def test_unknown_type_labels_raise_instead_of_being_guessed() -> None:
    with pytest.raises(d.UnknownMutantTypeError, match="'TS'"):
        d.target_perturbation("YAL001C", "TFC3", "TS")
    with pytest.raises(d.UnknownMutantTypeError, match="'TS'"):
        d.query_perturbation(
            d.QueryScreen(
                header="YAL001C_TFC3_TS",
                orf="YAL001C",
                gene="TFC3",
                mutant_type="TS",
                n_replicate_screens=2,
            )
        )
    with pytest.raises(d.UnknownMutantTypeError, match="non-ORF identifier 'snR3'"):
        d.target_perturbation("snR3", "SNR3", "DAMP")


def test_a_target_with_a_non_orf_name_is_stored_under_it() -> None:
    target = d.target_perturbation("snR3", "SNR3", "DEL")
    assert isinstance(target, ReleasedIdentifierPerturbation)
    assert (target.systematic_gene_name, target.strain_label) == ("snR3", "snR3")
    assert target.released_kind is ReleasedKind.deletion


def test_cell_value_reads_numbers_and_the_missing_marker_only() -> None:
    assert d.cell_value(-25201, "x") == -25201.0
    assert d.cell_value(0.5, "x") == 0.5
    assert d.cell_value("NA", "x") is None
    for bad in ("", "n/a", None, True):
        with pytest.raises(d.UnreadableCellError, match="row x col"):
            d.cell_value(bad, "row x col")


def test_selection_environment_states_the_paper_culture() -> None:
    base = d.selection_environment("DEL")
    tet = d.selection_environment("TETO2")
    assert base == d.selection_environment("DAMP")
    assert (base.temperature, base.aerobicity, base.duration_hours) == (
        None,
        None,
        45.0,
    )
    assert [(gap.field, gap.reason) for gap in base.provenance_gaps] == [
        ("temperature", ProvenanceGapReason.deferred_pending_source_review),
        ("aerobicity", ProvenanceGapReason.deferred_pending_source_review),
    ]
    g418 = Concentration(value=0.2, unit=ConcentrationUnit.g_per_l).model_dump()
    fixed = Concentration(basis=DoseBasis.fixed).model_dump()
    dox = Concentration(value=10.0, unit=ConcentrationUnit.ug_per_ml).model_dump()
    base_doses = [p.model_dump() for p in base.perturbations]
    tet_doses = [p.model_dump() for p in tet.perturbations]
    assert [(p["compound"]["name"], p["concentration"]) for p in base_doses] == [
        ("G418", g418),
        ("nourseothricin", fixed),
    ]
    assert tet.duration_hours == 16.0
    assert tet_doses[:2] == base_doses
    assert len(tet_doses) == 3
    assert tet_doses[2]["compound"]["inchikey"] == "SGKRLCUYIXIAHR-AKNGSSGZSA-N"
    assert tet_doses[2]["concentration"] == dox
    media = base.media.model_dump()
    assert (media["base_medium"], media["state"]) == ("YPD", "liquid")
    assert {
        c["compound"]["name"]: (c["concentration"]["value"], c["concentration"]["unit"])
        for c in media["components"]
    } == {
        "yeast extract": (1.0, ConcentrationUnit.percent_w_v),
        "peptone": (1.0, ConcentrationUnit.percent_w_v),
        "D-glucose": (2.0, ConcentrationUnit.percent_w_v),
    }
    assert base.media != YPD_LIQUID


def test_main_builds_both_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    payload = _zip_bytes()
    for folder in ("dmi_decourty2021", "dmi_pleiotropy_corrected_decourty2021"):
        _stage(tmp_path / "data/torchcell" / folder, payload, monkeypatch)
    d.main()
    out = capsys.readouterr().out
    assert "DmiDecourty2021Dataset: len = 10" in out
    assert "DmiPleiotropyCorrectedDecourty2021Dataset: len = 10" in out


# --------------------------------------------------------------------------- #
# The real release and the mirror (skip when $DATA_ROOT is not mounted)
# --------------------------------------------------------------------------- #
def _real_zip() -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    path = osp.join(data_root, d.RAW_DIR_REL, d.ZIP_REL)
    return path if osp.isfile(path) else None


def _library_root() -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    root = osp.join(data_root, "torchcell-library")
    return root if osp.isdir(osp.join(root, d.CITATION_KEY)) else None


def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    root = _library_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    values = [value for value in vars(d).values() if isinstance(value, SourcedValue)]
    assert len(values) == 15
    for value in values:
        result = audit_sourced_value(value, root)
        assert result.passed, f"{value.value!r}: {result.message}"


@pytest.mark.data
def test_real_release_cell_counts_and_named_values() -> None:
    """730,139 numeric and 49,563 ``NA`` cells per matrix; named cells as released."""
    path = _real_zip()
    if path is None:
        pytest.skip("Decourty 2021 raw mirror not mounted")
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == d.ZIP_SHA256
    queries = d.s2_queries(d.read_sheet(path, d.S2_MEMBER, d.S2_SHEET))
    assert len(queries) == 154
    assert sorted(q.n_replicate_screens for q in queries.values()) == (
        [2] * 139 + [3] * 12 + [4] * 3
    )
    named = {
        d.S3_MEMBER: {
            ("YAL068C", "YMR184W_ADD37_DEL"): -0.106025946115813,
            ("YDR155C", "YMR300C_ADE4_DEL"): 1.1831,
        },
        d.S5_MEMBER: {
            ("YAL066W", "YMR184W_ADD37_DEL"): -0.153482063384375,
            ("YDR155C", "YMR300C_ADE4_DEL"): -25201.0,
        },
    }
    for member, sheet in ((d.S3_MEMBER, d.S3_SHEET), (d.S5_MEMBER, d.S5_SHEET)):
        table = d.read_sheet(path, member, sheet)
        columns = d.screen_columns(table, queries)
        assert (len(table), len(columns)) == (5063, 154)
        assert [q.mutant_type for _, q in columns].count("TETO2") == 4
        kinds = [type(d.query_perturbation(q)).__name__ for _, q in columns]
        assert (
            kinds.count("NatMxDeletionPerturbation"),
            kinds.count("ConditionalAllelePerturbation"),
            kinds.count("ReleasedIdentifierPerturbation"),
        ) == (124, 15, 15)
        types = table.iloc[:, 2].tolist()
        assert (types.count("DEL"), types.count("DAMP")) == (4201, 862)
        cells = [
            d.cell_value(value, column)
            for column, _ in columns
            for value in table[column].tolist()
        ]
        assert len(cells) == 779702
        assert sum(value is None for value in cells) == 49563
        assert sum(value is not None for value in cells) == 730139
        by_name = table.set_index(table.columns[0])
        header_to_column = {q.header: column for column, q in columns}
        for (target, header), expected in named[member].items():
            got = d.cell_value(by_name.loc[target, header_to_column[header]], header)
            assert got == pytest.approx(expected, abs=1e-12)
