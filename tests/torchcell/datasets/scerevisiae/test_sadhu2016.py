# tests/torchcell/datasets/scerevisiae/test_sadhu2016
# [[tests.torchcell.datasets.scerevisiae.test_sadhu2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_sadhu2016
"""Sadhu 2016 loaders on a synthetic release, plus the pinned release when on disk.

Synthetic release (no R, and ``rdata`` cannot write dimnamed matrices), so
``rdata.read_rda`` is monkeypatched to hand back in-memory structures and every reader
line still runs. The diploid genotype matrices are built as ``xarray`` DataArrays with
the same ``dim_0`` (markers) / ``dim_1`` (lines) coordinates the real files carry.
"""

from __future__ import annotations

import hashlib
import os
import os.path as osp
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import rdata
import xarray as xr

from torchcell.data.experiment_dataset import Organism
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    DiploidMosaicBlock,
    DiploidMosaicGrowthExperiment,
    DiploidMosaicGrowthExperimentReference,
    EnvironmentPhysicalPerturbation,
    SegregantGrowthExperiment,
    SegregantGrowthExperimentReference,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import sadhu2016 as m
from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs
from torchcell.literature.manifest import ArtifactRecord
from torchcell.sequence.genome.registry import SGD_S288C_R64, GenomeManifest
from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome

_TAR_SHA = "53540d095958ae8c32509c04485f0d2d0948069c7647f828698d611899a9b4da"
_S288C_SHA = "dbf065ffc3f5bbaa7554ef53c6861399eecc597fe058df5f81ba557944e3f86b"


# --------------------------------------------------------------------------- #
# Synthetic release
# --------------------------------------------------------------------------- #
#: Five diploid markers over two chromosomes (``<chr>:<pos>_<ref>/<alt>``).
_DIPLOID_MARKERS = [
    "chrI:10_A/T",
    "chrI:20_C/G",
    "chrI:30_G/A",
    "chrII:10_T/C",
    "chrII:20_A/G",
]
#: Segregant markers in the Bloom 2019 five-field form.
_SEG_MARKERS = [
    "10_chrI_10_A_T",
    "20_chrI_20_C_G",
    "30_chrI_30_G_A",
    "1010_chrII_10_T_C",
    "1020_chrII_20_A_G",
]

_PANEL_LINES_LOWER = ["by-a2-1", "by-a2-2", "rm-g8-1"]
#: line -> its three-state call per marker (0 = BY/BY, 1 = het, 2 = RM/RM).
_PANEL_STATES = {
    "by-a2-1": [0, 0, 1, 1, 1],
    "by-a2-2": [0, 1, 1, 2, 2],
    "rm-g8-1": [2, 2, 2, 1, 1],
}
_PANEL_PHENOS = {
    "YPD;": {
        "BY-A2-1": [11.0, 12.0],
        "BY-A2-2": [13.0, np.nan],
        "RM-G8-1": [14.0],
        "BY-X9-9": [99.0],
    },
    "manganese_sulfate;10mM": {
        "BY-A2-1": [21.0],
        "BY-A2-2": [np.nan],
        "RM-G8-1": [23.0, 24.0],
        "BY-X9-9": [np.nan, 98.0],
    },
}
_PANEL_SHAPE = m.ReleaseShape(
    strains=4,
    markers=5,
    traits=2,
    slots=12,
    values=9,
    stored_strains=3,
    records=7,
    held_out_strains=1,
    held_out_values=2,
)

_FINE_LINES = ["by-1-a3-1-1", "by-1-a3-1-2"]
_FINE_STATES = {"by-1-a3-1-1": [0, 0, 1, 1, 1], "by-1-a3-1-2": [2, 2, 1, 0, 0]}
_FINE_PHENOS = {
    "YPD;": {
        "by-1-a3-1-1": [31.0, np.nan],
        "by-1-a3-1-2": [33.0],
        "by-noplasmid-1": [50.0],
    },
    "manganese_sulfate;10mM": {"by-1-a3-1-1": [41.0], "by-1-a3-1-2": [43.0, 44.0]},
}
_FINE_SHAPE = m.ReleaseShape(
    strains=3,
    markers=5,
    traits=2,
    slots=7,
    values=6,
    stored_strains=2,
    records=5,
    held_out_strains=1,
    held_out_values=1,
)

_SEG_LINES = ["A01_01", "A01_02"]
_SEG_CALLS = {"A01_01": [-1, -1, 1, 1, 1], "A01_02": [1, 1, -1, -1, -1]}
_SEG_PHENOS = {
    "YPD;": {"A01_01": [61.0, 62.0], "A01_02": [63.0], "A99_99": [70.0]},
    "calcium_chloride;92mM": {"A01_01": [71.0], "A01_02": [np.nan, 73.0]},
}
_SEG_SHAPE = m.ReleaseShape(
    strains=3,
    markers=5,
    traits=2,
    slots=7,
    values=6,
    stored_strains=2,
    records=5,
    held_out_strains=1,
    held_out_values=1,
)


def _diploid_array(markers: list[str], states: dict[str, list[int]]) -> xr.DataArray:
    lines = list(states)
    data = np.array([states[line] for line in lines], dtype=float).T
    return xr.DataArray(
        data, dims=["dim_0", "dim_1"], coords={"dim_0": markers, "dim_1": lines}
    )


def _seg_array(markers: list[str], calls: dict[str, list[int]]) -> xr.DataArray:
    lines = [f"{line}:01_01" for line in calls]
    data = np.array([calls[line] for line in calls], dtype=float)
    return xr.DataArray(
        data, dims=["dim_0", "dim_1"], coords={"dim_0": lines, "dim_1": markers}
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_genomes_tier(data_root: Path) -> None:
    created = "2026-12-05T00:00:00+00:00"
    tier = data_root / "torchcell-genomes" / "peter2018_1011_assemblies"
    tier.mkdir(parents=True, exist_ok=True)
    index = tier / "1011Assemblies.tar.gz.member_index.tsv"
    index.write_text("AAA\t1011Assemblies/AAA.re.fa\n")
    (tier / "manifest.json").write_text(
        GenomeManifest(
            assembly_set="peter2018_1011_assemblies",
            organism="Saccharomyces cerevisiae",
            strain_or_population="1,011 isolates",
            source="Peter et al. 2018",
            release="2018",
            files=[
                ArtifactRecord(
                    path="1011Assemblies.tar.gz",
                    role="container",
                    bytes=1,
                    sha256=_TAR_SHA,
                ),
                ArtifactRecord(
                    path=index.name,
                    role="index",
                    bytes=index.stat().st_size,
                    sha256=_sha256(index),
                ),
            ],
            provenance_complete=True,
            created_at=created,
        ).model_dump_json(indent=2)
    )
    sgd = data_root / "torchcell-genomes" / SGD_S288C_R64
    sgd.mkdir(parents=True, exist_ok=True)
    (sgd / "manifest.json").write_text(
        GenomeManifest(
            assembly_set=SGD_S288C_R64,
            organism="Saccharomyces cerevisiae",
            strain_or_population="S288C",
            source="SGD",
            release="R64-4-1_20230830",
            files=[
                ArtifactRecord(
                    path="S288C_reference_sequence_R64-4-1_20230830.fsa",
                    role="sequence",
                    bytes=2,
                    sha256=_S288C_SHA,
                )
            ],
            provenance_complete=True,
            created_at=created,
        ).model_dump_json(indent=2)
    )


class _Feature(SimpleNamespace):
    chrom: str
    start: int
    end: int


class _StubGenome:
    """``db`` and ``gene_set``: two genes overlap the marker spans, one does not."""

    gene_set = ["YAL001C", "YBR001C", "YCL001W"]
    db = {
        "YAL001C": _Feature(chrom="chrI", start=12, end=18),
        "YBR001C": _Feature(chrom="chrII", start=15, end=40),
        "YCL001W": _Feature(chrom="chrIII", start=5, end=10),
    }


def _genome() -> SCerevisiaeGenome:
    return cast(SCerevisiaeGenome, _StubGenome())


def _fake_read_rda(objects: dict[str, Any]) -> Any:
    """A ``rdata.read_rda`` that keys the in-memory object by the file basename."""

    def reader(path: str) -> dict[str, Any]:
        return {"obj": objects[osp.basename(str(path))]}

    return reader


def _build(
    cls: type[m._Sadhu2016Dataset],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    objects: dict[str, Any],
    release: m.ReleaseShape,
    genome: Any = "default",
) -> m._Sadhu2016Dataset:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(cls, "RELEASE_SHAPE", release)
    monkeypatch.setattr(rdata, "read_rda", _fake_read_rda(objects))
    monkeypatch.setattr(m, "verify_raw_files", lambda raw_dir, pins: None)
    _write_genomes_tier(data_root)
    root = tmp_path / cls.__name__
    raw = root / "raw"
    raw.mkdir(parents=True)
    for name in cls.RAW_FILES:
        (raw / name).write_bytes(b"synthetic")
    if "cut_sites.csv" in cls.RAW_FILES:
        (raw / "cut_sites.csv").write_text("100,BY-A2\n200,RM-G8\n")
    return cls(root=str(root), genome=_genome() if genome == "default" else genome)


def _stored(dataset: m._Sadhu2016Dataset) -> list[dict[str, Any]]:
    return [dataset[i] for i in range(len(dataset))]


# --------------------------------------------------------------------------- #
# Unit tests (no build)
# --------------------------------------------------------------------------- #
def test_build_traits_decodes_every_released_trait_string() -> None:
    traits = m.build_traits()
    assert len(traits) == 20
    neo = traits["neomycin;5 mg/ml"].perturbations[0]
    assert isinstance(neo, SmallMoleculePerturbation)
    assert neo.concentration.value == 5000.0
    assert neo.concentration.unit is ConcentrationUnit.ug_per_ml
    assert traits["YPD_15C;"].temperature_c == 15.0
    ph = traits["YNB_pH8;"].perturbations[0]
    assert isinstance(ph, EnvironmentPhysicalPerturbation)
    assert ph.magnitude is not None
    assert ph.magnitude.value == 8.0
    assert traits["lactate;"].media.base_medium == "YP"
    ca = traits["calcium_chloride;92mM"].perturbations[0]
    assert isinstance(ca, SmallMoleculePerturbation)
    assert ca.concentration.value == 92.0


def test_parse_diploid_marker_reads_four_fields_and_refuses_bad_chrom() -> None:
    marker = m.parse_diploid_marker("chrVII:187348_G/T", 3)
    assert (marker.chromosome, marker.position, marker.ref, marker.alt) == (
        "chrVII",
        187348,
        "G",
        "T",
    )
    assert marker.column == 3
    with pytest.raises(ValueError, match="unknown chromosome"):
        m.parse_diploid_marker("chrZ:1_A/T", 0)


def test_encode_and_expand_diploid_blocks_round_trip() -> None:
    markers = [
        m.parse_diploid_marker(name, i) for i, name in enumerate(_DIPLOID_MARKERS)
    ]
    calls = np.array(_PANEL_STATES["by-a2-2"], dtype=np.int8)
    blocks = m.encode_diploid_blocks(calls, markers)
    assert [b.parent_2_copies for b in blocks] == [0, 1, 2]
    assert blocks[0].chromosome == "chrI" and blocks[0].n_markers == 1
    assert np.array_equal(m.expand_diploid_blocks(blocks, markers), calls)


def test_expand_diploid_blocks_refuses_a_misaligned_block() -> None:
    markers = [
        m.parse_diploid_marker(name, i) for i, name in enumerate(_DIPLOID_MARKERS)
    ]
    bad = [
        DiploidMosaicBlock(
            chromosome="chrI", start=10, end=10, parent_2_copies=0, n_markers=1
        )
    ]
    with pytest.raises(ValueError, match="cover 1 of 5"):
        m.expand_diploid_blocks(bad, markers)


def test_read_cut_sites_reads_group_and_cut_parent(tmp_path: Path) -> None:
    path = tmp_path / "cut_sites.csv"
    path.write_text("115633,BY-A2\n182242,RM-G8\n")
    cuts = m.read_cut_sites(path)
    assert cuts["BY-A2"].position == 115633 and cuts["BY-A2"].cut_parent == 1
    assert cuts["RM-G8"].cut_parent == 2 and cuts["RM-G8"].chromosome == "chrVII"


def test_check_release_counts_and_refuses_a_wrong_shape() -> None:
    traits = m.build_traits()
    genotyped = {"BY-A2-1", "BY-A2-2", "RM-G8-1"}
    assert m.check_release(_PANEL_PHENOS, genotyped, traits, _PANEL_SHAPE) == 7
    with pytest.raises(ValueError, match="records, expected"):
        m.check_release(
            _PANEL_PHENOS,
            genotyped,
            traits,
            _PANEL_SHAPE.model_copy(update={"records": 8}),
        )


def test_check_release_refuses_an_unknown_trait() -> None:
    traits = m.build_traits()
    phenos = {"not_a_trait;": {"BY-A2-1": [1.0]}}
    with pytest.raises(ValueError, match="has no TraitSpec"):
        m.check_release(
            phenos, {"BY-A2-1"}, traits, _PANEL_SHAPE.model_copy(update={"traits": 1})
        )


# --------------------------------------------------------------------------- #
# Synthetic builds
# --------------------------------------------------------------------------- #
@pytest.fixture
def panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> m._Sadhu2016Dataset:
    objects = {
        m.PANEL_PHENO_NAME: {"Lpheno": _PANEL_PHENOS, "Spheno": _SEG_PHENOS},
        m.PANEL_GENO_NAME: _diploid_array(_DIPLOID_MARKERS, _PANEL_STATES),
    }
    return _build(
        m.DiploidMosaicGrowthSadhu2016Dataset,
        tmp_path,
        monkeypatch,
        objects=objects,
        release=_PANEL_SHAPE,
    )


@pytest.fixture
def fine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> m._Sadhu2016Dataset:
    objects = {
        m.FINE_PHENO_NAME: {"Lpheno": _FINE_PHENOS},
        m.FINE_GENO_NAME: _diploid_array(_DIPLOID_MARKERS, _FINE_STATES),
    }
    return _build(
        m.FineMappingMosaicGrowthSadhu2016Dataset,
        tmp_path,
        monkeypatch,
        objects=objects,
        release=_FINE_SHAPE,
    )


@pytest.fixture
def segregant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> m._Sadhu2016Dataset:
    objects = {
        m.PANEL_PHENO_NAME: {"Lpheno": _PANEL_PHENOS, "Spheno": _SEG_PHENOS},
        m.SEGREGANT_GENO_NAME: _seg_array(_SEG_MARKERS, _SEG_CALLS),
    }
    return _build(
        m.SegregantGrowthSadhu2016Dataset,
        tmp_path,
        monkeypatch,
        objects=objects,
        release=_SEG_SHAPE,
    )


def _by_line(
    records: list[dict[str, Any]], key: str
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        out.setdefault(record["experiment"]["genotype"][key], []).append(record)
    return out


def test_panel_build_stores_7_records_and_holds_out_the_ungenotyped_line(
    panel: m._Sadhu2016Dataset,
) -> None:
    records = _stored(panel)
    assert len(records) == 7
    by_line = _by_line(records, "line_id")
    assert set(by_line) == {"BY-A2-1", "BY-A2-2", "RM-G8-1"}
    assert "BY-X9-9" not in by_line  # held out: no released genotype


def test_panel_first_record_is_calcium_free_ypd_slot1_of_by_a2_1(
    panel: m._Sadhu2016Dataset,
) -> None:
    experiment = panel[0]["experiment"]
    genotype = experiment["genotype"]
    assert genotype["line_id"] == "BY-A2-1"
    assert genotype["cross"] == "BYxRM"
    assert genotype["blocks"][0]["parent_2_copies"] == 0
    assert genotype["directed_break"] == {
        "chromosome": "chrVII",
        "position": 100,
        "cut_parent": 1,
    }
    phenotype = experiment["phenotype"]
    assert phenotype["environment_response"] == 11.0
    assert phenotype["replicate_id"] == "1"
    assert phenotype["n_samples"] == 1
    assert experiment["environment"]["media"]["base_medium"] == "YPD"
    assert panel[0]["reference"]["phenotype_reference"]["environment_response"] == 0.0


def test_panel_by_a2_1_carries_both_ypd_replicates_and_one_manganese(
    panel: m._Sadhu2016Dataset,
) -> None:
    records = _by_line(_stored(panel), "line_id")["BY-A2-1"]
    responses = sorted(
        r["experiment"]["phenotype"]["environment_response"] for r in records
    )
    assert responses == [11.0, 12.0, 21.0]
    mn = [r for r in records if r["experiment"]["environment"]["perturbations"]]
    assert len(mn) == 1
    assert (
        mn[0]["experiment"]["environment"]["perturbations"][0]["compound"]["name"]
        == "manganese sulfate"
    )


def test_fine_build_has_no_directed_break_and_keeps_lower_case_ids(
    fine: m._Sadhu2016Dataset,
) -> None:
    records = _stored(fine)
    assert len(records) == 5
    by_line = _by_line(records, "line_id")
    assert set(by_line) == {"by-1-a3-1-1", "by-1-a3-1-2"}
    assert all(r["experiment"]["genotype"]["directed_break"] is None for r in records)


def test_segregant_build_stores_haploid_genotypes(
    segregant: m._Sadhu2016Dataset,
) -> None:
    records = _stored(segregant)
    assert len(records) == 5
    by_seg = _by_line(records, "segregant_id")
    assert set(by_seg) == {"A01_01", "A01_02"}
    first = by_seg["A01_01"][0]["experiment"]["genotype"]
    assert first["blocks"][0]["parent"] == 1  # -1 = BY = parent 1
    assert first["parent_1"]["name"] == "BY" and first["parent_2"]["name"] == "RM"


def test_each_class_declares_scerevisiae_and_its_experiment_classes() -> None:
    assert m.DiploidMosaicGrowthSadhu2016Dataset.organism is Organism.scerevisiae
    assert m.SegregantGrowthSadhu2016Dataset.organism is Organism.scerevisiae
    assert m.FineMappingMosaicGrowthSadhu2016Dataset.organism is Organism.scerevisiae
    panel = m.DiploidMosaicGrowthSadhu2016Dataset.__new__(
        m.DiploidMosaicGrowthSadhu2016Dataset
    )
    assert panel.experiment_class is DiploidMosaicGrowthExperiment
    assert panel.reference_class is DiploidMosaicGrowthExperimentReference
    seg = m.SegregantGrowthSadhu2016Dataset.__new__(m.SegregantGrowthSadhu2016Dataset)
    assert seg.experiment_class is SegregantGrowthExperiment
    assert seg.reference_class is SegregantGrowthExperimentReference


def test_compute_gene_set_keeps_genes_overlapping_the_marker_span(
    panel: m._Sadhu2016Dataset,
) -> None:
    assert set(panel.gene_set) == {"YAL001C", "YBR001C"}  # YCL001W (chrIII) is off-map


def test_compute_gene_set_needs_a_genome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = {
        m.PANEL_PHENO_NAME: {"Lpheno": _PANEL_PHENOS},
        m.PANEL_GENO_NAME: _diploid_array(_DIPLOID_MARKERS, _PANEL_STATES),
    }
    with pytest.raises(RuntimeError, match="requires a genome"):
        _build(
            m.DiploidMosaicGrowthSadhu2016Dataset,
            tmp_path,
            monkeypatch,
            objects=objects,
            release=_PANEL_SHAPE,
            genome=None,
        )


def test_build_parents_refuses_an_rm_id_absent_from_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    _write_genomes_tier(tmp_path / "data_root")
    refs = ParentAssemblyRefs.from_tier()
    refs.index.clear()
    with pytest.raises(RuntimeError, match="is not in the assembly member index"):
        m.build_parents(refs)


def test_download_links_each_file_from_the_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = data_root / m.RAW_DIR_REL
    for name, rel in m.RAW_RELPATHS.items():
        dest = mirror / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(name.encode())
    monkeypatch.setattr(m, "verify_sha256", lambda src, expected: None, raising=False)
    dataset = m.DiploidMosaicGrowthSadhu2016Dataset.__new__(
        m.DiploidMosaicGrowthSadhu2016Dataset
    )
    dataset.root = str(tmp_path / "ds")
    os.makedirs(dataset.raw_dir, exist_ok=True)

    def link(src: Any, dest: Any, expected: str) -> None:
        if not osp.lexists(dest):
            os.symlink(src, dest)

    monkeypatch.setattr(m, "link_verified", link)
    dataset.download()
    for name in m.PANEL_RAW_FILES:
        assert osp.lexists(osp.join(dataset.raw_dir, name))


def test_download_refuses_a_file_absent_from_the_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    dataset = m.DiploidMosaicGrowthSadhu2016Dataset.__new__(
        m.DiploidMosaicGrowthSadhu2016Dataset
    )
    dataset.root = str(tmp_path / "ds")
    with pytest.raises(RuntimeError, match="required raw artifact missing from mirror"):
        dataset.download()


# --------------------------------------------------------------------------- #
# Pinned release (only when the raw mirror is on disk)
# --------------------------------------------------------------------------- #
def _mirror() -> Path | None:
    from dotenv import load_dotenv

    load_dotenv()
    root = os.environ.get("DATA_ROOT")
    if root is None:
        return None
    path = Path(root) / m.RAW_DIR_REL
    return path if (path / m.RAW_RELPATHS[m.PANEL_PHENO_NAME]).exists() else None


@pytest.mark.skipif(_mirror() is None, reason="Sadhu 2016 raw mirror not on disk")
def test_release_row_and_value_counts_match_the_pins() -> None:
    mirror = _mirror()
    assert mirror is not None
    base = mirror / m.CODE_DIR_REL
    panel = m.read_phenos(base / "full_panel/data" / m.PANEL_PHENO_NAME, "Lpheno")
    seg = m.read_phenos(base / "full_panel/data" / m.PANEL_PHENO_NAME, "Spheno")
    fine = m.read_phenos(base / "fine_mapping/data" / m.FINE_PHENO_NAME, "Lpheno")
    _, panel_ids, _ = m.read_diploid_genotypes(
        base / "full_panel/data" / m.PANEL_GENO_NAME
    )
    _, seg_ids, _ = m.read_segregant_genotypes(
        base / "full_panel/data" / m.SEGREGANT_GENO_NAME
    )
    _, fine_ids, _ = m.read_diploid_genotypes(
        base / "fine_mapping/data" / m.FINE_GENO_NAME
    )
    traits = m.build_traits()
    assert (
        m.check_release(panel, {i.upper() for i in panel_ids}, traits, m.PANEL_RELEASE)
        == 11134
    )
    assert m.check_release(seg, set(seg_ids), traits, m.SEGREGANT_RELEASE) == 20124
    assert m.check_release(fine, set(fine_ids), traits, m.FINE_RELEASE) == 6261
    # The held-out strains by name: phenotyped, with no genotype in this release.
    assert sorted(m.phenos_strains(seg) - set(seg_ids)) == [
        "A01_78", "A03_96", "A05_32", "A05_46", "A05_51", "A05_52", "A05_58",
        "A06_74",
    ]  # fmt: skip
    fine_held = sorted(m.phenos_strains(fine) - set(fine_ids))
    assert len(fine_held) == 26
    assert fine_held[:3] == ["by-1-a3-1-7", "by-1-a3-1-8", "by-1-a3-2-13"]
    assert fine_held[-1] == "rm-3-g8-4-16"
    assert m.phenos_strains(panel) == {i.upper() for i in panel_ids}


def test_read_diploid_genotypes_refuses_out_of_order_and_bad_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_order = xr.DataArray(
        np.zeros((2, 1)),
        dims=["dim_0", "dim_1"],
        coords={"dim_0": ["chrI:20_C/G", "chrI:10_A/T"], "dim_1": ["L1"]},
    )
    monkeypatch.setattr(rdata, "read_rda", _fake_read_rda({"x": bad_order}))
    with pytest.raises(ValueError, match="out of order"):
        m.read_diploid_genotypes("x")
    bad_state = xr.DataArray(
        np.array([[3.0], [0.0]]),
        dims=["dim_0", "dim_1"],
        coords={"dim_0": ["chrI:10_A/T", "chrI:20_C/G"], "dim_1": ["L1"]},
    )
    monkeypatch.setattr(rdata, "read_rda", _fake_read_rda({"x": bad_state}))
    with pytest.raises(ValueError, match="diploid states outside"):
        m.read_diploid_genotypes("x")


def test_read_segregant_genotypes_refuses_bad_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = xr.DataArray(
        np.array([[2.0, -1.0]]),
        dims=["dim_0", "dim_1"],
        coords={"dim_0": ["A01_01:01_01"], "dim_1": _SEG_MARKERS[:2]},
    )
    monkeypatch.setattr(rdata, "read_rda", _fake_read_rda({"x": bad}))
    with pytest.raises(ValueError, match="segregant calls outside"):
        m.read_segregant_genotypes("x")


def test_diploid_matrix_shape_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = {
        m.PANEL_PHENO_NAME: {"Lpheno": _PANEL_PHENOS},
        m.PANEL_GENO_NAME: _diploid_array(_DIPLOID_MARKERS, _PANEL_STATES),
    }
    with pytest.raises(ValueError, match="genotype matrix is"):
        _build(
            m.DiploidMosaicGrowthSadhu2016Dataset,
            tmp_path,
            monkeypatch,
            objects=objects,
            release=_PANEL_SHAPE.model_copy(update={"markers": 999}),
        )


def test_segregant_marker_count_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = {
        m.PANEL_PHENO_NAME: {"Spheno": _SEG_PHENOS},
        m.SEGREGANT_GENO_NAME: _seg_array(_SEG_MARKERS, _SEG_CALLS),
    }
    with pytest.raises(ValueError, match="markers, expected"):
        _build(
            m.SegregantGrowthSadhu2016Dataset,
            tmp_path,
            monkeypatch,
            objects=objects,
            release=_SEG_SHAPE.model_copy(update={"markers": 999}),
        )


def test_abstract_overrides_raise_or_passthrough() -> None:
    panel = m.DiploidMosaicGrowthSadhu2016Dataset.__new__(
        m.DiploidMosaicGrowthSadhu2016Dataset
    )
    with pytest.raises(NotImplementedError, match="no gene perturbations"):
        panel.extract_systematic_gene_names({})
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        panel.create_experiment()
    frame = pd.DataFrame({"a": [1]})
    assert panel.preprocess_raw(frame) is frame


def test_phenos_strains_is_the_union_across_traits() -> None:
    assert m.phenos_strains(_PANEL_PHENOS) == {
        "BY-A2-1",
        "BY-A2-2",
        "RM-G8-1",
        "BY-X9-9",
    }
