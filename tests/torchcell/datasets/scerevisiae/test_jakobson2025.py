# tests/torchcell/datasets/scerevisiae/test_jakobson2025.py
# [[tests.torchcell.datasets.scerevisiae.test_jakobson2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_jakobson2025.py
"""Tests for the Jakobson 2025 segregant proteome loader.

Hermetic part: four hand-sized files shaped like the release are written under
``<root>/raw/`` so PyG skips ``download()``; the genomes-tier parent refs are a
stand-in. Fixture, eleven runs in matrix column order:

    r01 QC pool          r02 F6_haploid_1     r03 F6_haploid_2    r04 F6_haploid_3
    r05 F6_haploid_4     r06 F6_haploid_5     r07 RM11            r08 RM11
    r09 YJM975           r10 Y55              r11 BLANK

    markers  chrI 100, 200, 200 (second allele set of one site), 300 | chrII 50 | chrmt 10
        F6 1    1  1  1 -1 | -1 |  1   -> stored: chrI 100-200 RM, 300 YJM, chrII YJM, chrmt RM
        F6 2   -1  0 -1 -1 |  1 |  0   -> stored: chrI 100-300 YJM (n 3), chrII RM
        F6 3    0  0  0  0 |  0 |  0   -> held out: no called marker
        F6 4    1  1 -1 -1 |  1 |  1   -> stored: chrI:200 called to both parents (site conflict)
        F6 5    1  1  1  1 |  1 |  1   -> held out: its matrix column is empty

Real-data part (``slow`` and ``data``): the store built from the pinned raw mirror,
887 records, every released run and cell partitioned into stored and held out, named
cells equal to the matrix, and every quote audited against its source.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import os.path as osp
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.io import savemat

import torchcell.datasets.scerevisiae.jakobson2025 as m
from torchcell.data import Organism
from torchcell.datamodels.schema import (
    ArtifactRef,
    ProteinAbundancePhenotype,
    SegregantGenotype,
)
from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs
from torchcell.datasets.scerevisiae.hale2024 import CalledMarkers
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import ProvenanceGapReason, SourcedValue

_TAR_SHA = "1" * 64
_ASSEMBLIES = ParentAssemblyRefs(
    index={
        "AAA": "GENOMES_ASSEMBLED/AAA_6.re.fa",
        "YBA": "GENOMES_ASSEMBLED/YBA.re.fa",
    },
    tarball=ArtifactRef(
        tier="genomes",
        key="peter2018_1011_assemblies",
        path="1011Assemblies.tar.gz",
        sha256=_TAR_SHA,
    ),
    s288c=ArtifactRef(
        tier="genomes",
        key="sgd_S288C_R64-4-1_20230830",
        path="S288C_reference_sequence_R64-4-1_20230830.fsa",
        sha256="2" * 64,
    ),
)

_STRAINS = [
    "1kSegregants.MSbatch1_P00_QC.002",
    "F6_haploid_1",
    "F6_haploid_2",
    "F6_haploid_3",
    "F6_haploid_4",
    "F6_haploid_5",
    "RM11_.YDJ6649._1_A_1",
    "RM11_.YDJ6649._1_D_2",
    "YJM975_.YDJ6635._1_B_3",
    "Y55_.YDJ6629._2_G_6",
    "BLANK_1_H_2",
]
_RUNS = [f"run{i:02d}.wiff" for i in range(1, len(_STRAINS) + 1)]
_GROUPS = ["P00330;P00331", "A5Z2X5", "Q0085"]
_NAN = ""
#: protein group -> one cell per run (``""`` is an empty cell)
_CELLS: list[list[Any]] = [
    [10, 100, 200, 300, 400, _NAN, 50, 70, 5, 6, _NAN],
    [11, 1.5, _NAN, 301, 401, _NAN, _NAN, 20, 5, 6, 1],
    [_NAN, 2.5, 3.5, _NAN, 402, _NAN, _NAN, _NAN, 5, _NAN, _NAN],
]
_MARKERS = [(1, 100), (1, 200), (1, 200), (1, 300), (2, 50), (17, 10)]
_CODES = [
    [1, 1, 1, -1, -1, 1],
    [-1, 0, -1, -1, 1, 0],
    [0, 0, 0, 0, 0, 0],
    [1, 1, -1, -1, 1, 1],
    [1, 1, 1, 1, 1, 1],
]
_HELD = {
    m.HeldOutReason.quality_control_pool: 1,
    m.HeldOutReason.blank: 1,
    m.HeldOutReason.parental_isolate: 3,
    m.HeldOutReason.wild_isolate: 1,
    m.HeldOutReason.segregant_without_genotype_call: 1,
    m.HeldOutReason.segregant_without_quantity: 1,
}
_SPEC = m.ReleaseCounts(
    n_protein_groups=3,
    n_runs=11,
    n_measured_cells=21,
    n_genotype_strains=5,
    n_markers=6,
    n_records=3,
    held_out_runs=_HELD,
)


def _write_metadata(path: Path, strains: list[str] = _STRAINS) -> None:
    lines = ["\t".join(m.METADATA_COLUMNS)]
    for run, strain in zip(_RUNS, strains, strict=True):
        lines.append(
            "\t".join(
                ["Saccharomyces cerevisiae", "not applicable", "SCIEX TripleTOF 6600"]
                + [run, "P01", "E06", "1kSegregants-MSbatch1", strain]
            )
        )
    path.write_text("\n".join(lines) + "\n")


def _write_matrix(
    path: Path,
    cells: list[list[Any]] = _CELLS,
    groups: list[str] = _GROUPS,
    header: tuple[str, ...] = m.PG_ID_COLUMNS,
    suffix: str = ".dia",
) -> None:
    lines = ["\t".join([*header, *(f"/s/Data/{run}{suffix}" for run in _RUNS)])]
    for group, row in zip(groups, cells, strict=True):
        lines.append(
            "\t".join([group, group, f"{group}_YEAST", "ADH1;ADH2", ""])
            + "\t"
            + "\t".join(str(v) for v in row)
        )
    path.write_text("\n".join(lines) + "\n")


def _write_variants(path: Path, markers: list[tuple[int, int]] = _MARKERS) -> None:
    lines = ["index,chr,pos,ref,alt"]
    lines += [f"{i},{c},{p},A,T" for i, (c, p) in enumerate(markers, start=1)]
    path.write_text("\n".join(lines) + "\n")


def _write_genotypes(path: Path, codes: list[list[int]] = _CODES) -> None:
    savemat(str(path), {"phasedGenotype": np.array(codes, dtype=np.int16)})


def _write_raw(raw: Path) -> None:
    raw.mkdir(parents=True)
    _write_metadata(raw / m.METADATA_FILE)
    _write_matrix(raw / m.PG_MATRIX_FILE)
    _write_variants(raw / m.VARIANT_FILE)
    _write_genotypes(raw / m.GENOTYPE_FILE)


@pytest.fixture
def synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The synthetic release counts, the stand-in parent refs and a raw dir."""
    monkeypatch.setattr(m, "RELEASE", _SPEC)
    monkeypatch.setattr(m, "parent_assembly_refs", lambda data_root=None: _ASSEMBLIES)
    raw = tmp_path / "raw_source"
    _write_raw(raw)
    return raw


def _build(tmp_path: Path, raw: Path) -> Any:
    root = tmp_path / "store"
    (root / "raw").mkdir(parents=True)
    for name in m.RELEASED_FILES:
        os.symlink(raw / name, root / "raw" / name)
    return m.ProteomeSegregantJakobson2025Dataset(root=str(root))


def _record(dataset: Any, strain: str) -> dict[str, Any]:
    for i in range(len(dataset)):
        record = dataset[i]
        if record["experiment"]["genotype"]["segregant_id"] == strain:
            return dict(record)
    raise KeyError(strain)


def _blocks(genotype: SegregantGenotype) -> list[tuple[str, int, int, int, int]]:
    return [
        (b.chromosome, b.start, b.end, b.parent, b.n_markers) for b in genotype.blocks
    ]


# --------------------------------------------------------------------------- #
# Hermetic build
# --------------------------------------------------------------------------- #
def test_build_stores_the_two_statable_segregant_runs(
    synthetic: Path, tmp_path: Path
) -> None:
    """Two records in column order, each with its released cells and its mosaic."""
    dataset = _build(tmp_path, synthetic)
    assert len(dataset) == 3
    assert dataset.organism is Organism.scerevisiae
    first = _record(dataset, "F6_haploid_1")["experiment"]
    assert first["experiment_type"] == "segregant_protein_abundance"
    phenotype = ProteinAbundancePhenotype.model_validate(first["phenotype"])
    assert phenotype.protein_abundance == {
        "P00330;P00331": 100.0,
        "A5Z2X5": 1.5,
        "Q0085": 2.5,
    }
    assert phenotype.n_replicates == {"P00330;P00331": 1, "A5Z2X5": 1, "Q0085": 1}
    assert phenotype.protein_abundance_se is None
    assert phenotype.replicate_id == "run02.wiff"
    assert phenotype.measurement_type == m.MEASUREMENT_TYPE
    assert [(g.field, g.reason) for g in phenotype.provenance_gaps] == [
        ("protein_abundance_se", ProvenanceGapReason.not_applicable_single_measurement)
    ]
    genotype = SegregantGenotype.model_validate(first["genotype"])
    assert genotype.cross == "RM11 x YJM975"
    assert genotype.marker_matrix_sha256 == m.GENOTYPE_SHA256
    assert _blocks(genotype) == [
        ("chrI", 100, 200, 1, 3),
        ("chrI", 300, 300, 2, 1),
        ("chrII", 50, 50, 2, 1),
        ("chrmt", 10, 10, 1, 1),
    ]
    assert (genotype.parent_1.name, genotype.parent_1.peter_strain_id) == (
        "RM11",
        "AAA",
    )
    assert (genotype.parent_2.name, genotype.parent_2.peter_strain_id) == (
        "YJM975",
        "YBA",
    )
    assert genotype.parent_2.assembly_ref.member == "GENOMES_ASSEMBLED/YBA.re.fa"
    assert genotype.parent_2.assembly_ref.sha256 == _TAR_SHA

    second = _record(dataset, "F6_haploid_2")["experiment"]
    phenotype = ProteinAbundancePhenotype.model_validate(second["phenotype"])
    assert phenotype.protein_abundance == {"P00330;P00331": 200.0, "Q0085": 3.5}
    gaps = {g.field: g for g in phenotype.provenance_gaps}
    assert gaps["protein_abundance"].keys == ["A5Z2X5"]
    assert (
        gaps["protein_abundance"].reason is ProvenanceGapReason.not_reported_by_primary
    )
    assert _blocks(SegregantGenotype.model_validate(second["genotype"])) == [
        ("chrI", 100, 300, 2, 3),
        ("chrII", 50, 50, 1, 1),
    ]
    environment = second["environment"]
    assert environment["temperature"]["value"] == 30.0
    assert environment["duration_hours"] == 8.0
    assert environment["aerobicity"] == "aerobic"
    assert sorted(dataset.gene_set) == ["A5Z2X5", "P00330;P00331", "Q0085"]


def test_reference_is_the_rm11_parental_mean(synthetic: Path, tmp_path: Path) -> None:
    """Mean, n and SE over the two RM11 runs; one value has no SE, none is a gap."""
    dataset = _build(tmp_path, synthetic)
    reference = dataset[0]["reference"]
    assert reference["experiment_reference_type"] == "segregant_protein_abundance"
    assert reference["genome_reference"]["strain"] == "S288C"
    phenotype = ProteinAbundancePhenotype.model_validate(
        reference["phenotype_reference"]
    )
    assert phenotype.protein_abundance == {"P00330;P00331": 60.0, "A5Z2X5": 20.0}
    assert phenotype.n_replicates == {"P00330;P00331": 2, "A5Z2X5": 1}
    assert phenotype.protein_abundance_se is not None
    assert list(phenotype.protein_abundance_se) == ["P00330;P00331"]
    assert math.isclose(phenotype.protein_abundance_se["P00330;P00331"], 10.0)
    assert phenotype.replicate_id is None
    gaps = {g.field: g.keys for g in phenotype.provenance_gaps}
    assert gaps == {"protein_abundance": ["Q0085"], "protein_abundance_se": ["A5Z2X5"]}


def test_ledger_counts_every_run_and_cell(synthetic: Path, tmp_path: Path) -> None:
    """Stored plus held out is the release, run by run and cell by cell."""
    dataset = _build(tmp_path, synthetic)
    ledger = json.loads(Path(dataset.preprocess_dir, "ledger.json").read_text())
    assert (ledger["released_runs"], ledger["released_cells"]) == (11, 33)
    assert (ledger["released_measured_cells"], ledger["released_empty_cells"]) == (
        21,
        12,
    )
    assert (ledger["stored_records"], ledger["held_out_runs"]) == (3, 8)
    assert (ledger["stored_values"], ledger["stored_empty_cell_gaps"]) == (8, 1)
    assert (ledger["held_out_measured_cells"], ledger["held_out_empty_cells"]) == (
        13,
        11,
    )
    assert {r: c["runs"] for r, c in ledger["held_out_by_reason"].items()} == {
        r.value: n for r, n in _HELD.items()
    }
    by_strain = {h["strain"]: h for h in ledger["held_out"]}
    assert by_strain["F6_haploid_3"]["reason"] == "segregant_without_genotype_call"
    assert by_strain["F6_haploid_5"]["reason"] == "segregant_without_quantity"
    assert "F6_haploid_4" not in by_strain
    assert set(ledger["held_out_reason_text"]) == {r.value for r in m.HeldOutReason}
    groups = Path(dataset.preprocess_dir, "protein_groups.csv").read_text()
    assert (
        groups.splitlines()[1]
        == "P00330;P00331,P00330;P00331,P00330;P00331_YEAST,ADH1;ADH2"
    )
    index = Path(dataset.preprocess_dir, "data.csv").read_text().splitlines()
    assert (
        index[0] == "run,strain,plate,position,batch,n_blocks,n_site_conflict_markers"
    )
    assert index[1] == "run02.wiff,F6_haploid_1,P01,E06,1kSegregants-MSbatch1,4,0"
    assert index[3] == "run05.wiff,F6_haploid_4,P01,E06,1kSegregants-MSbatch1,4,2"


def test_a_count_off_the_spec_refuses(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build whose records differ from the pinned count raises."""
    monkeypatch.setattr(m, "RELEASE", _SPEC.model_copy(update={"n_records": 2}))
    with pytest.raises(ValueError, match="expected"):
        _build(tmp_path, synthetic)


def test_dataset_hooks_that_do_not_apply(synthetic: Path, tmp_path: Path) -> None:
    """A mosaic has no gene perturbations and records are built in process()."""
    dataset = _build(tmp_path, synthetic)
    with pytest.raises(NotImplementedError):
        dataset.extract_systematic_gene_names({})
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert dataset.preprocess_raw("frame") == "frame"
    Path(dataset.preprocess_dir, "measured_genes.json").write_text("[]")
    with pytest.raises(ValueError, match="no protein group"):
        dataset.compute_gene_set()


def test_download_links_the_mirror_after_checking_each_pin(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``download()`` reads the manifest, checks each pin and links the mirror files."""
    data_root = tmp_path / "data_root"
    mirror = data_root / m.RAW_DIR_REL
    files = []
    for name, released in m.RELEASED_FILES.items():
        target = mirror / released.relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = (synthetic / name).read_bytes()
        target.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        monkeypatch.setitem(
            m.RELEASED_FILES, name, released.model_copy(update={"sha256": digest})
        )
        files.append(
            {
                "path": released.relpath,
                "role": "si_data",
                "bytes": len(payload),
                "sha256": digest,
            }
        )
    (mirror / "manifest.json").write_text(
        json.dumps({"citation_key": m.CITATION_KEY, "files": files})
    )
    monkeypatch.setattr(m, "_data_root", lambda: str(data_root))
    dataset = m.ProteomeSegregantJakobson2025Dataset(root=str(tmp_path / "linked"))
    assert len(dataset) == 3
    assert sorted(os.listdir(dataset.raw_dir)) == sorted(m.RELEASED_FILES)
    assert m.raw_mirror_dir(str(data_root)) == mirror
    with pytest.raises(KeyError):
        m.manifest_sha256(m.load_manifest(str(data_root)), "si/absent.tsv")
    os.remove(mirror / m.RELEASED_FILES[m.VARIANT_FILE].relpath)
    with pytest.raises(RuntimeError, match="missing from mirror"):
        m.ProteomeSegregantJakobson2025Dataset(root=str(tmp_path / "unlinked"))


# --------------------------------------------------------------------------- #
# Readers and helpers
# --------------------------------------------------------------------------- #
def test_run_kind_reads_each_label_shape() -> None:
    """Each released label shape has one kind; another shape raises."""
    kinds = [m.run_kind(s) for s in _STRAINS]
    assert kinds == [
        m.RunKind.quality_control_pool,
        *[m.RunKind.segregant] * 5,
        *[m.RunKind.parental_isolate] * 3,
        m.RunKind.wild_isolate,
        m.RunKind.blank,
    ]
    assert m.run_kind("UWOPS03.461.4_.YDJ6643._6_B_6") is m.RunKind.wild_isolate
    assert m.run_kind("YJM978_.YDJ6633._1_D_9") is m.RunKind.wild_isolate
    assert m.isolate_name("L_1528_.YDJ6640._1_G_1") == "L_1528"
    assert m.segregant_index("F6_haploid_1152") == 1152
    with pytest.raises(ValueError, match="no known shape"):
        m.run_kind("F6_diploid_3")
    with pytest.raises(ValueError, match="another YDJ id"):
        m.run_kind("RM11_.YDJ1._1_A_1")
    with pytest.raises(ValueError, match="not an isolate label"):
        m.isolate_name("BLANK_1_H_2")
    with pytest.raises(ValueError, match="not an F6 segregant"):
        m.segregant_index("BLANK_1_H_2")


def test_read_metadata_refuses_a_bad_table(tmp_path: Path) -> None:
    """Another header, or a repeated strain, raises."""
    path = tmp_path / "meta.tsv"
    path.write_text("Run\tstrain\nr1\tF6_haploid_1\n")
    with pytest.raises(ValueError, match="columns are"):
        m.read_metadata(path)
    _write_metadata(path, ["F6_haploid_1"] * len(_RUNS))
    with pytest.raises(ValueError, match="a strain repeats"):
        m.read_metadata(path)
    _write_metadata(path)
    runs = m.read_metadata(path)
    assert (runs[1].run, runs[1].strain, runs[1].kind) == (
        "run02.wiff",
        "F6_haploid_1",
        m.RunKind.segregant,
    )


def test_read_pg_matrix_refuses_a_bad_matrix(tmp_path: Path) -> None:
    """Header, run-column, protein-group and value checks each raise."""
    path = tmp_path / "pg.tsv"
    _write_matrix(path, header=("Protein.Group", "a", "b", "c", "d"))
    with pytest.raises(ValueError, match="first columns"):
        m.read_pg_matrix(path)
    _write_matrix(path, suffix=".raw")
    with pytest.raises(ValueError, match="not a .dia path"):
        m.read_pg_matrix(path)
    _write_matrix(path, groups=["A5Z2X5", "A5Z2X5", "Q0085"])
    with pytest.raises(ValueError, match="repeats"):
        m.read_pg_matrix(path)
    _write_matrix(path, cells=[[0] * 11, *_CELLS[1:]])
    with pytest.raises(ValueError, match="positive finite"):
        m.read_pg_matrix(path)
    _write_matrix(path)
    matrix = m.read_pg_matrix(path)
    assert matrix.runs == _RUNS
    assert matrix.genes == ["ADH1;ADH2"] * 3
    assert matrix.n_measured() == 21
    assert matrix.column(2) == [200.0, None, 3.5]


def test_read_genotypes_refuses_a_bad_release(tmp_path: Path) -> None:
    """Code, count, index, chromosome and position checks each raise."""
    mat, csv = tmp_path / "g.mat", tmp_path / "v.csv"
    _write_variants(csv)
    _write_genotypes(mat, [[2, 0, 0, 0, 0, 0]])
    with pytest.raises(ValueError, match="not a matrix of -1, 0, 1"):
        m.read_genotypes(mat, csv)
    _write_genotypes(mat)
    _write_variants(csv, _MARKERS[:5])
    with pytest.raises(ValueError, match="5 markers for 6 columns"):
        m.read_genotypes(mat, csv)
    csv.write_text("index,chr,pos\n" + "\n".join(f"1,{c},{p}" for c, p in _MARKERS))
    with pytest.raises(ValueError, match="does not count"):
        m.read_genotypes(mat, csv)
    _write_variants(csv, [*_MARKERS[:5], (18, 10)])
    with pytest.raises(ValueError, match="not 1..17"):
        m.read_genotypes(mat, csv)
    _write_variants(csv, [*_MARKERS[:5], (1, 400)])
    with pytest.raises(ValueError, match="chromosomes are not in order"):
        m.read_genotypes(mat, csv)
    _write_variants(csv, [(1, 100), (1, 200), (1, 150), *_MARKERS[3:]])
    with pytest.raises(ValueError, match="positions decrease"):
        m.read_genotypes(mat, csv)
    _write_variants(csv)
    release = m.read_genotypes(mat, csv)
    assert release.n_strains == 5
    assert release.chromosomes == ["chrI"] * 4 + ["chrII", "chrmt"]
    markers = release.called_markers(2)
    assert (markers.positions, markers.calls) == ([100, 200, 300, 50], [1, 1, 1, 0])
    kept, conflicts = m.split_site_conflicts(release.called_markers(4))
    assert (kept.positions, kept.calls) == ([100, 300, 50, 10], [0, 1, 0, 0])
    assert [
        (b.chromosome, b.start, b.end, b.parent, b.n_markers) for b in conflicts
    ] == [("chrI", 200, 200, 1, 1), ("chrI", 200, 200, 2, 1)]
    kept, conflicts = m.split_site_conflicts(release.called_markers(1))
    assert (kept.calls, conflicts) == ([0, 0, 0, 1, 1, 0], [])
    with pytest.raises(ValueError, match="outside 1..5"):
        release.called_markers(6)


def test_check_release_and_parents_refuse_a_mismatch(tmp_path: Path) -> None:
    """Run order, genotype shape and a missing parent assembly each raise."""
    _write_raw(tmp_path / "raw")
    matrix = m.read_pg_matrix(tmp_path / "raw" / m.PG_MATRIX_FILE)
    runs = m.read_metadata(tmp_path / "raw" / m.METADATA_FILE)
    release = m.read_genotypes(
        tmp_path / "raw" / m.GENOTYPE_FILE, tmp_path / "raw" / m.VARIANT_FILE
    )
    m.check_release(matrix, runs, release, _SPEC)
    with pytest.raises(ValueError, match="file order"):
        m.check_release(matrix, runs[::-1], release, _SPEC)
    with pytest.raises(ValueError, match="genotype matrix is"):
        m.check_release(matrix, runs, release, m.RELEASE)
    with pytest.raises(ValueError, match="do not partition"):
        m.release_ledger(
            matrix,
            [],
            10,
            _SPEC.model_copy(update={"n_records": 10, "held_out_runs": {}}),
        )
    with pytest.raises(ValueError, match="no RM11 parental run"):
        m.reference_phenotype(matrix, [])
    with pytest.raises(RuntimeError, match="YBA is not in the member index"):
        m.build_parents(_ASSEMBLIES.model_copy(update={"index": {"AAA": "a.fa"}}))
    parents = m.build_parents(_ASSEMBLIES)
    only_conflict = CalledMarkers(
        chromosomes=["chrI", "chrI"], positions=[5, 5], calls=[0, 1]
    )
    with pytest.raises(ValueError, match="at least one HaplotypeBlock"):
        m.segregant_genotype("F6_haploid_9", only_conflict, parents)


def test_site_conflicts_are_stated_beside_the_blocks(
    synthetic: Path, tmp_path: Path
) -> None:
    """F6_haploid_4: chrI:200 names both parents; its other markers are the blocks."""
    dataset = _build(tmp_path, synthetic)
    experiment = _record(dataset, "F6_haploid_4")["experiment"]
    genotype = SegregantGenotype.model_validate(experiment["genotype"])
    assert _blocks(genotype) == [
        ("chrI", 100, 100, 1, 1),
        ("chrI", 300, 300, 2, 1),
        ("chrII", 50, 50, 1, 1),
        ("chrmt", 10, 10, 1, 1),
    ]
    assert [
        (b.chromosome, b.start, b.end, b.parent, b.n_markers)
        for b in genotype.site_conflict_blocks
    ] == [("chrI", 200, 200, 1, 1), ("chrI", 200, 200, 2, 1)]
    assert experiment["phenotype"]["protein_abundance"] == {
        "P00330;P00331": 400.0,
        "A5Z2X5": 401.0,
        "Q0085": 402.0,
    }
    other = _record(dataset, "F6_haploid_1")["experiment"]["genotype"]
    assert other["site_conflict_blocks"] == []
    fields = genotype.model_dump()
    one = fields["site_conflict_blocks"][0]
    with pytest.raises(ValueError, match="name one parent"):
        SegregantGenotype.model_validate({**fields, "site_conflict_blocks": [one]})
    wide = {**one, "end": 250, "n_markers": 2}
    with pytest.raises(ValueError, match="not one marker at one position"):
        SegregantGenotype.model_validate({**fields, "site_conflict_blocks": [wide]})


def test_medium_and_sourced_values_state_the_recipe() -> None:
    """Three components at the stated doses; every sourced value carries a quote."""
    medium = m.jakobson_medium()
    assert [
        (c.compound.name, c.concentration.value, str(c.concentration.unit))
        for c in medium.components
        if c.concentration is not None
    ] == [
        ("yeast nitrogen base", 6.7, "g/L"),
        ("D-glucose", 20.0, "g/L"),
        ("uracil", 20.0, "ug/mL"),
    ]
    values = m.sourced_values()
    assert len(values) == len(m.SOURCED) == 21
    assert all(v.quote and len(v.provenance.sha256 or "") == 64 for v in values)
    assert m.SOURCED["rm_allele_code"].value == 1
    assert m.SOURCED["yjm_allele_code"].value == -1
    assert m.SOURCED["missing_call_code"].value == 0
    assert m.CALL_OF_CODE == {1: 0, -1: 1}
    assert set(m.HELD_OUT_TEXT) == set(m.HeldOutReason)
    assert sum(m.RELEASE.held_out_runs.values()) + m.RELEASE.n_records == 1269


# --------------------------------------------------------------------------- #
# Real data (the pinned raw mirror)
# --------------------------------------------------------------------------- #
_DATA_ROOT = os.environ.get("DATA_ROOT", "")
RAW = osp.join(_DATA_ROOT, m.RAW_DIR_REL)
LIBRARY = osp.join(_DATA_ROOT, "torchcell-library", m.CITATION_KEY)


@pytest.fixture(scope="module")
def real(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The store built from the pinned raw mirror."""
    if not _DATA_ROOT or not osp.isdir(RAW):
        pytest.skip(f"raw mirror not mounted: {RAW}")
    root = tmp_path_factory.mktemp("jakobson2025") / "store"
    return m.ProteomeSegregantJakobson2025Dataset(root=str(root))


@pytest.mark.slow
@pytest.mark.data
def test_real_counts_partition_every_released_run_and_cell(real: Any) -> None:
    """887 records; 382 held-out runs by reason; every cell stored or held out."""
    assert len(real) == 887
    ledger = json.loads(Path(real.preprocess_dir, "ledger.json").read_text())
    assert (ledger["released_protein_groups"], ledger["released_runs"]) == (2856, 1269)
    assert ledger["released_cells"] == 2856 * 1269 == 3624264
    assert ledger["released_measured_cells"] == 2719387
    assert (ledger["stored_values"], ledger["stored_empty_cell_gaps"]) == (
        1987581,
        545691,
    )
    assert (ledger["held_out_measured_cells"], ledger["held_out_empty_cells"]) == (
        731806,
        359186,
    )
    assert {r: c["runs"] for r, c in ledger["held_out_by_reason"].items()} == {
        "quality_control_pool": 117,
        "blank": 50,
        "parental_isolate": 77,
        "wild_isolate": 132,
        "segregant_without_genotype_call": 3,
        "segregant_without_quantity": 3,
    }
    assert ledger["stored_records"] + ledger["held_out_runs"] == 1269
    assert (
        ledger["stored_values"]
        + ledger["stored_empty_cell_gaps"]
        + ledger["held_out_measured_cells"]
        + ledger["held_out_empty_cells"]
        == 3624264
    )


@pytest.mark.slow
@pytest.mark.data
def test_real_named_record_equals_the_release(real: Any) -> None:
    """F6_haploid_54 (first segregant column): its cells, gaps, blocks and parents."""
    record = real[0]
    experiment = record["experiment"]
    genotype = SegregantGenotype.model_validate(experiment["genotype"])
    assert genotype.segregant_id == "F6_haploid_54"
    assert _blocks(genotype)[:2] == [
        ("chrI", 1025, 27498, 2, 8),
        ("chrI", 27816, 28975, 1, 8),
    ]
    assert genotype.n_blocks == 554
    assert genotype.parent_2.assembly_ref.member == "GENOMES_ASSEMBLED/YBA.re.fa"
    phenotype = ProteinAbundancePhenotype.model_validate(experiment["phenotype"])
    assert phenotype.replicate_id == (
        "20210723_TOF2_FA_009_50-0040_1kSegregants-MSbatch1_P01_E06.rawIdx.wiff"
    )
    assert phenotype.protein_abundance["A5Z2X5"] == 43826.6
    assert phenotype.protein_abundance["D6VTK4"] == 21370.5
    assert len(phenotype.protein_abundance) == 2497
    gaps = {g.field: g for g in phenotype.provenance_gaps}
    assert len(gaps["protein_abundance"].keys or []) == 359
    reference = ProteinAbundancePhenotype.model_validate(
        record["reference"]["phenotype_reference"]
    )
    assert len(reference.protein_abundance) == 2836
    conflicted = SegregantGenotype.model_validate(real[82]["experiment"]["genotype"])
    assert conflicted.segregant_id == "F6_haploid_100"
    assert conflicted.n_blocks == 546
    assert [(b.chromosome, b.start, b.parent) for b in conflicted.site_conflict_blocks][
        :2
    ] == [("chrV", 266246, 2), ("chrV", 266246, 1)]
    assert len(conflicted.site_conflict_blocks) == 8
    index = Path(real.preprocess_dir, "data.csv").read_text().splitlines()[1:]
    counts = [int(row.rsplit(",", 1)[1]) for row in index]
    assert (sum(n > 0 for n in counts), sum(counts)) == (51, 178)
    assert max(reference.n_replicates.values()) == 36


@pytest.mark.data
def test_quotes_are_verbatim_in_their_sources() -> None:
    """paper.md quotes in the library mirror; code quotes in the raw mirror."""
    if not _DATA_ROOT or not osp.isdir(LIBRARY) or not osp.isdir(RAW):
        pytest.skip("library or raw mirror not mounted")
    paper = Path(LIBRARY, m.PAPER_MD)
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == m.PAPER_MD_SHA256
    texts = {m.PAPER_MD: paper.read_text(encoding="utf-8")}
    for code in m.CODE_FILES.values():
        payload = Path(RAW, code.relpath).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == code.sha256
        texts[code.relpath] = payload.decode("utf-8")
    missing = [
        key
        for key, value in m.SOURCED.items()
        if value.quote not in texts[value.provenance.source_uri]
    ]
    assert missing == []


# --------------------------------------------------------------------------- #
# verify_build (hermetic)
# --------------------------------------------------------------------------- #
def _sourced_in(data_root: Path) -> dict[str, SourcedValue]:
    """One paper quote and one code quote, each in a pinned file under ``data_root``."""
    out: dict[str, SourcedValue] = {}
    for key, tree, relpath in (
        ("paper", "torchcell-library", m.PAPER_MD),
        ("code", "torchcell-raw", "code/plot_locus_effect.m"),
    ):
        path = data_root / tree / m.CITATION_KEY / relpath
        path.parent.mkdir(parents=True)
        path.write_text(f"before the {key} quote after")
        out[key] = SourcedValue(
            value=key,
            provenance=Provenance(
                source_uri=relpath,
                citation_key=m.CITATION_KEY,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ),
            quote=f"the {key} quote",
        )
    return out


def test_verify_build_passes_the_built_store_and_names_each_rule(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The synthetic store passes L0-L4; the report names every rule once."""
    dataset = _build(tmp_path, synthetic)
    data_root = tmp_path / "data_root"
    monkeypatch.setattr(m, "SOURCED", _sourced_in(data_root))
    report = m.verify_build(dataset.root, data_root=str(data_root))
    assert report.dataset_name == "proteome_segregant_jakobson2025"
    assert [(r.level.name, r.name, r.passed) for r in report.results] == [
        ("L0", "structural", True),
        ("L1", "count", True),
        ("L1", "run_uniqueness", True),
        ("L1", "release_partition", True),
        ("L2", "values_match_release", True),
        ("L2", "single_acquisition", True),
        ("L2", "genotypes_match_release", True),
        ("L3", "reference_is_rm11_parental_mean", True),
        ("L3", "measurement_type_consistent", True),
        ("L3", "sourced_quotes_verbatim", True),
        ("L4", "parents_on_genomes_tier", True),
    ]
    assert report.passed
    by_name = {r.name: r for r in report.results}
    assert by_name["values_match_release"].details["n_values"] == 8
    assert by_name["run_uniqueness"].details == {"n_runs": 3, "n_segregants": 3}


def test_verify_rules_fail_a_store_that_departs_from_the_release(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed value, mosaic, reference, parent, run label or quote fails its rule."""
    dataset = _build(tmp_path, synthetic)
    records = [copy.deepcopy(dict(dataset[i])) for i in range(len(dataset))]
    raw = Path(dataset.raw_dir)
    matrix = m.read_pg_matrix(raw / m.PG_MATRIX_FILE)
    runs = m.read_metadata(raw / m.METADATA_FILE)
    release = m.read_genotypes(raw / m.GENOTYPE_FILE, raw / m.VARIANT_FILE)
    ledger = json.loads(Path(dataset.preprocess_dir, "ledger.json").read_text())
    parents = m.build_parents(_ASSEMBLIES)

    phenotype = records[0]["experiment"]["phenotype"]
    key = next(iter(phenotype["protein_abundance"]))
    phenotype["protein_abundance"][key] += 1.0
    phenotype["n_replicates"][key] = 2
    values, single = m.check_values_match_release(records, matrix)
    assert not values.passed
    assert values.details["differing_runs"] == [phenotype["replicate_id"]]
    assert not single.passed and single.details == {"n_bad": 1}

    genotype = records[1]["experiment"]["genotype"]
    genotype["blocks"][0]["parent"] = 3 - genotype["blocks"][0]["parent"]
    mosaic = m.check_genotypes_match_release(records, release)
    assert not mosaic.passed
    assert mosaic.details["differing"] == [genotype["segregant_id"]]

    reference = records[2]["reference"]["phenotype_reference"]
    reference["protein_abundance"][next(iter(reference["protein_abundance"]))] += 1.0
    records[2]["experiment"]["phenotype"]["measurement_type"] = "other"
    shared, types = m.check_reference(records, matrix, runs)
    assert not shared.passed and shared.details["n_bad"] == 1
    assert not types.passed

    records[0]["experiment"]["genotype"]["parent_1"]["peter_strain_id"] = "ZZZ"
    assert m.check_parents(records, parents).details == {"n_bad": 1}

    phenotype["replicate_id"] = records[1]["experiment"]["phenotype"]["replicate_id"]
    unique, partition = m.check_runs(records[:2], ledger, _SPEC)
    assert not unique.passed and unique.details["n_runs"] == 1
    assert not partition.passed

    data_root = tmp_path / "data_root"
    sourced = _sourced_in(data_root)
    sourced["paper"] = sourced["paper"].model_copy(update={"quote": "not in the file"})
    monkeypatch.setattr(m, "SOURCED", sourced)
    quotes = m.check_sourced(
        str(data_root / "torchcell-library"), str(data_root / "torchcell-raw")
    )
    assert not quotes.passed and len(quotes.details["failed"]) == 1
