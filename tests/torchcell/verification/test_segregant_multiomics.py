# tests/torchcell/verification/test_segregant_multiomics
# [[tests.torchcell.verification.test_segregant_multiomics]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_segregant_multiomics.py
"""The segregant multi-omics verifier (Grossbach 2022) on synthetic and real stores.

Hermetic part: the loader tests' five-culture synthetic release (two BY4716 cultures,
segregant 1.1.a, RM11-1a, and 9.9.z with no genotype column, held out of the two
sheets that carry it) is built into all five stores, and each store passes every rule.
Then one thing at a time is made to disagree with the store, and the rule that owns
it fails: a released cell changed (``value_fidelity``), a genotype call flipped
(``mosaic_round_trip``), a ledger count edited (``ledger_balance``), the BY4716
culture's value moved (``reference_mean``), a parent ref that is not the tier's
(``parents_pinned``, a report rule, so the store still passes).

Real-data part (``data``): the five dev stores under ``$DATA_ROOT`` pass, when built.
"""

from __future__ import annotations

import json
import os
import os.path as osp
import shutil
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.scerevisiae.grossbach2022 as g
from tests.torchcell.datasets.scerevisiae import test_grossbach2022 as loader_tests
from torchcell.verification import runners
from torchcell.verification import segregant_multiomics as v
from torchcell.verification.report import FindingClass, Provenance, VerificationReport

synthetic = loader_tests.synthetic

_SGD = {"YAL001C", "YAL002W", "Q0085", "YAL003W", "YAL038W"}
_PROVENANCE = Provenance(source_uri="test://grossbach2022")


def _verify(
    dataset: Any, raw_dir: str | None = None, **kwargs: Any
) -> VerificationReport:
    root = dataset.root
    options: dict[str, Any] = {
        "library_root": None,
        "raw_root": None,
        "parent_refs": loader_tests._ASSEMBLIES,
        "sgd_genes": _SGD,
    }
    options.update(kwargs)
    return v.verify_segregant_multiomics_streaming(
        runners.stream_records(root),
        layer=dataset.layer,
        dataset_name=type(dataset).__name__,
        provenance=_PROVENANCE,
        raw_dir=raw_dir or osp.join(root, "raw"),
        preprocess_dir=osp.join(root, "preprocess"),
        **options,
    )


def _failed(report: VerificationReport) -> list[str]:
    return [r.name for r in report.results if not r.passed]


def _copy_raw(src: Path, dest: Path) -> Path:
    dest.mkdir(parents=True)
    for name in g.RELEASED_FILES:
        shutil.copy(src / name, dest / name)
    return dest


def _set_cell(path: Path, sheet: str, row: int, col: int, value: Any) -> None:
    book = openpyxl.load_workbook(path)
    book[sheet].cell(row=row, column=col, value=value)
    book.save(path)


@pytest.mark.parametrize("cls", g.DATASET_CLASSES, ids=lambda c: c.__name__)
def test_every_synthetic_store_passes_every_rule(
    cls: type[Any], synthetic: Path, tmp_path: Path
) -> None:
    """Four (or, with 9.9.z held out, four of five) records; every rule holds."""
    dataset = loader_tests._build(cls, tmp_path, synthetic)
    report = _verify(dataset)
    assert _failed(report) == []
    names = {r.name for r in report.results}
    assert {
        "structural",
        "count",
        "culture_uniqueness",
        "held_out_partition",
        "ledger_balance",
        "value_fidelity",
        "trait_identity",
        "mosaic_round_trip",
        "reference_mean",
        "measurement_typed",
        "parent_orientation",
        "parents_pinned",
        "gene_containment_sgd",
    } <= names
    held = next(r for r in report.results if r.name == "held_out_partition")
    expected = [["LG5", "9.9.z"]] if g.SHEETS[cls.layer].n_held_out_cultures else []
    assert [list(p) for p in held.details["not_stored"]] == expected


def test_a_changed_released_cell_fails_value_fidelity(
    synthetic: Path, tmp_path: Path
) -> None:
    """LG3's YAL001C is 9.0 in the store; a release saying 9.25 is a mismatch."""
    dataset = loader_tests._build(
        g.TranscriptomeGrossbach2022Dataset, tmp_path, synthetic
    )
    raw = _copy_raw(synthetic, tmp_path / "changed")
    _set_cell(raw / g.TRAITS_FILE, "transcriptome", row=2, col=4, value=9.25)
    report = _verify(dataset, raw_dir=str(raw))
    assert _failed(report) == ["value_fidelity"]
    result = next(r for r in report.results if r.name == "value_fidelity")
    assert result.details["examples"][0]["culture"] == "LG3"
    assert result.details["examples"][0]["differ"] == ["YAL001C"]


def test_a_released_na_the_store_holds_as_a_number_fails_value_fidelity(
    synthetic: Path, tmp_path: Path
) -> None:
    """A cell the store holds as a value but the release prints as NA."""
    dataset = loader_tests._build(
        g.ProteinResidualGrossbach2022Dataset, tmp_path, synthetic
    )
    raw = _copy_raw(synthetic, tmp_path / "changed")
    _set_cell(raw / g.TRAITS_FILE, "protein residuals", row=2, col=2, value="NA")
    report = _verify(dataset, raw_dir=str(raw))
    # LG1 is a BY4716 culture, so the reference mean moves with it
    assert _failed(report) == ["value_fidelity", "reference_mean"]


def test_a_flipped_genotype_call_fails_the_mosaic_round_trip(
    synthetic: Path, tmp_path: Path
) -> None:
    """1.1.a's chrII 60 call 1 -> 0: its stored blocks no longer re-expand."""
    dataset = loader_tests._build(
        g.TranscriptomeGrossbach2022Dataset, tmp_path, synthetic
    )
    raw = _copy_raw(synthetic, tmp_path / "flipped")
    _set_cell(raw / g.GENOTYPE_FILE, "fullGenotype", row=7, col=7, value=0)
    report = _verify(dataset, raw_dir=str(raw))
    assert _failed(report) == ["mosaic_round_trip"]
    result = next(r for r in report.results if r.name == "mosaic_round_trip")
    assert result.details["failures"] == [
        "1.1.a: blocks do not re-expand to its column"
    ]


def test_an_edited_ledger_fails_the_ledger_balance(
    synthetic: Path, tmp_path: Path
) -> None:
    dataset = loader_tests._build(g.ProteomeGrossbach2022Dataset, tmp_path, synthetic)
    path = Path(dataset.preprocess_dir, "ledger.json")
    ledger = json.loads(path.read_text())
    ledger["stored_values"] += 1
    path.write_text(json.dumps(ledger))
    assert _failed(_verify(dataset)) == ["ledger_balance"]


def test_a_parent_ref_off_the_tier_reports_and_does_not_gate(
    synthetic: Path, tmp_path: Path
) -> None:
    """``parents_pinned`` reads our genomes tier, so it is a report rule."""
    dataset = loader_tests._build(
        g.TranscriptomeGrossbach2022Dataset, tmp_path, synthetic
    )
    other = loader_tests._ASSEMBLIES.model_copy(
        update={
            "s288c": loader_tests._ASSEMBLIES.s288c.model_copy(
                update={"sha256": "3" * 64}
            )
        }
    )
    report = _verify(dataset, parent_refs=other)
    assert _failed(report) == ["parents_pinned"]
    result = next(r for r in report.results if r.name == "parents_pinned")
    assert result.finding_class is FindingClass.report
    assert report.passed


def test_containment_below_the_floor_reports(synthetic: Path, tmp_path: Path) -> None:
    """Q0085 outside the gene set: 1/2 proteome ids, under the floor, a report."""
    dataset = loader_tests._build(g.ProteomeGrossbach2022Dataset, tmp_path, synthetic)
    report = _verify(dataset, sgd_genes={"YAL001C"})
    result = next(r for r in report.results if r.name == "gene_containment_sgd")
    assert not result.passed and result.details["outside"] == ["Q0085"]
    assert result.finding_class is FindingClass.report
    assert report.passed


def test_blocks_reproduce_closed_forms() -> None:
    """1.1.a's called markers (chrI 100, 300, 400; chrII 50, 60) and its three blocks."""
    chroms = ["chrI", "chrI", "chrI", "chrII", "chrII"]
    positions = [100, 300, 400, 50, 60]
    calls = [0, 0, 1, 1, 1]
    blocks = [
        {"chromosome": "chrI", "start": 100, "end": 300, "parent": 1, "n_markers": 2},
        {"chromosome": "chrI", "start": 400, "end": 400, "parent": 2, "n_markers": 1},
        {"chromosome": "chrII", "start": 50, "end": 60, "parent": 2, "n_markers": 2},
    ]
    assert v.blocks_reproduce(blocks, chroms, positions, calls)
    assert not v.blocks_reproduce(blocks, chroms, positions, [0, 0, 1, 1, 0])
    assert not v.blocks_reproduce(blocks[:2], chroms, positions, calls)
    assert not v.blocks_reproduce(blocks, chroms, [100, 300, 400, 50, 61], calls)


def test_the_registry_names_every_store_its_class_and_the_release_pin() -> None:
    """One entry per dataset class, keyed by the store slug the build CLI uses."""
    assert {
        name: spec["dataset_class"]
        for name, spec in runners.SEGREGANT_MULTIOMICS_DATASETS.items()
    } == {osp.basename(cls.default_root): cls.__name__ for cls in g.DATASET_CLASSES}
    for spec in runners.SEGREGANT_MULTIOMICS_DATASETS.values():
        assert spec["provenance"].sha256 == g.TRAITS_SHA256
        assert spec["provenance"].citation_key == g.CITATION_KEY


def test_verify_build_refuses_a_root_that_is_not_a_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a Grossbach 2022 store root"):
        g.verify_build(str(tmp_path / "not_a_store"), data_root=str(tmp_path))
    elsewhere = tmp_path / "elsewhere" / "grossbach2022_proteome"
    with pytest.raises(
        ValueError, match="is not data/torchcell/grossbach2022_proteome"
    ):
        g.verify_build(str(elsewhere), data_root=str(tmp_path))


DATA_ROOT = os.environ.get("DATA_ROOT", "")


@pytest.mark.slow
@pytest.mark.data
@pytest.mark.parametrize("cls", g.DATASET_CLASSES, ids=lambda c: c.__name__)
def test_the_real_store_passes(cls: type[Any]) -> None:
    """The dev store, its raw mirror, the library, the genomes tier and SGD."""
    root = osp.join(DATA_ROOT, cls.default_root)
    if not osp.isdir(osp.join(root, "processed", "lmdb")):
        pytest.skip(f"store not built: {root}")
    from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs

    report = v.verify_segregant_multiomics_streaming(
        runners.stream_records(root),
        layer=cls.layer,
        dataset_name=cls.__name__,
        provenance=_PROVENANCE,
        raw_dir=osp.join(root, "raw"),
        preprocess_dir=osp.join(root, "preprocess"),
        library_root=osp.join(DATA_ROOT, "torchcell-library"),
        raw_root=osp.join(DATA_ROOT, "torchcell-raw"),
        parent_refs=ParentAssemblyRefs.from_tier(DATA_ROOT),
        sgd_genes=runners._sgd_gene_set(DATA_ROOT),
    )
    assert _failed(report) == []
    count = next(r for r in report.results if r.name == "count")
    assert count.details["n_records"] == g.SHEETS[cls.layer].n_records
