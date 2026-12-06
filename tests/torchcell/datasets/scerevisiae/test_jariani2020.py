# tests/torchcell/datasets/scerevisiae/test_jariani2020.py
# [[tests.torchcell.datasets.scerevisiae.test_jariani2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_jariani2020.py
"""Jariani 2020 loader: every reader and refusal on a miniature release, the full build
on it, and (``data``-marked) the real raw mirror, the paper OCR and the built dev store.

The miniature (``_jariani2020_release.py``) has five tables, six features in the real
spellings and eleven cells, so every expected number below is countable by hand from
that module.
"""

from __future__ import annotations

import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from tests.torchcell.datasets.scerevisiae import _jariani2020_release as rel
from torchcell.datamodels.schema import (
    AlleleEdit,
    ConcentrationUnit,
    EndpointRule,
    Genotype,
    MatingType,
    PreCultureSource,
    PseudobulkUmiCountExperiment,
    PseudobulkUmiCountExperimentReference,
    Zygosity,
)
from torchcell.datasets.scerevisiae import jariani2020 as j
from torchcell.verification.sourced import ProvenanceGapReason


# --------------------------------------------------------------------------- #
# Pins and typed constants
# --------------------------------------------------------------------------- #
def test_the_sample_table_states_the_release() -> None:
    assert [s.label for s in j.SAMPLES] == [
        "glucose-6h",
        "glucose-12h",
        "lag-1h",
        "lag-3h",
        "mix-glucose-maltose",
    ]
    assert [s.gsm for s in j.SAMPLES] == [f"GSM42970{n}" for n in range(54, 59)]
    assert [s.paper_cells for s in j.SAMPLES] == [1695, 1096, 1172, 1469, 686]
    assert [s.barcode_suffix for s in j.SAMPLES] == ["-2", "-1", "-3", "-4", "-5"]
    assert sum(s.paper_cells for s in j.SAMPLES) == j.N_RELEASED_CELLS == 6118
    assert sum(s.released_umis for s in j.SAMPLES) == j.N_RELEASED_UMIS == 19651004
    assert j.SAMPLES[0].relpath == "data/GSM4297054_processed_counts_glu_6h.csv.gz"
    assert j.RAW_FILES == {s.file_name: s.sha256 for s in j.SAMPLES}
    assert j.CITATION_KEY == "jarianiNewProtocolSinglecell2020"
    assert len(set(j.PAPER_QUOTES)) == len(j.PAPER_QUOTES) == 21


def test_an63_is_by4742_with_mal63_sal1_and_mata() -> None:
    background = j.an63_background()
    assert (background.name, background.ploidy) == ("AN63", "haploid")
    assert background.mating_type is MatingType.a
    assert background.parents == ["AN62"]
    assert [a.allele_name for a in background.alleles] == [
        "his3Δ1",
        "leu2Δ0",
        "lys2Δ0",
        "ura3Δ0",
        "SAL1+",
    ]
    assert all(a.zygosity is Zygosity.haploid for a in background.alleles)
    sal1 = background.alleles[-1]
    assert (sal1.systematic_gene_name, sal1.gene_name) == ("YNL083W", "SAL1")
    assert (sal1.edit, sal1.functional) == (AlleleEdit.sequence_variant, True)
    assert background.functional_copies("YOR202W") == 0  # his3Δ1
    assert background.functional_copies("YNL083W") == 1
    (cassette,) = background.integrations
    assert cassette.name == "MAL13:: HygR-MAL63_c9"
    assert (cassette.locus, cassette.locus_systematic_gene_name) == ("MAL13", "YGR288W")
    assert (cassette.elements, cassette.marker) == (["HygR", "MAL63_c9"], "HygR")
    assert cassette.placement is None
    (gap,) = cassette.provenance_gaps
    assert (gap.field, gap.reason) == (
        "placement",
        ProvenanceGapReason.not_released_by_primary,
    )
    genome = j.reference_genome()
    assert (genome.strain, genome.ploidy) == ("AN63", "haploid")
    assert genome.assembly_set == "sgd_S288C_R64-4-1_20230830"
    assert genome.background == background


def test_the_two_media_are_yp_plus_one_sugar() -> None:
    glucose, maltose = j.YP_GLUCOSE_5, j.YP_MALTOSE_10
    assert (glucose.name, glucose.state) == ("YP + 5% glucose, liquid", "liquid")
    assert (maltose.name, maltose.base_medium) == ("YP + 10% maltose, liquid", "YP")
    assert glucose.is_synthetic is False
    assert [
        (c.compound.name, c.concentration.value, c.concentration.unit)
        for c in glucose.components
        if c.concentration is not None
    ] == [
        ("yeast extract", 1.0, ConcentrationUnit.percent_w_v),
        ("peptone", 2.0, ConcentrationUnit.percent_w_v),
        ("D-glucose", 5.0, ConcentrationUnit.percent_w_v),
    ]
    sugar = maltose.components[-1]
    assert sugar.concentration is not None
    assert (sugar.compound.name, sugar.concentration.value) == ("maltose", 10.0)
    assert sugar.compound.inchikey is not None
    assert sugar.provenance[0].quote == j.MEDIA_QUOTE
    assert glucose.components[0].provenance[-1].quote == j.MEDIA_QUOTE


def test_the_mix_medium_is_a_typed_gap_not_a_guess() -> None:
    assert j.MIX_MEDIUM.name is None
    assert (j.MIX_MEDIUM.state, j.MIX_MEDIUM.is_synthetic) == ("liquid", False)
    assert j.MIX_MEDIUM.components == []
    assert j.MIX_MEDIUM.base_medium is None
    (gap,) = j.MIX_MEDIUM.provenance_gaps
    assert (gap.field, gap.reason) == (
        "name",
        ProvenanceGapReason.not_released_by_primary,
    )
    assert j.MIX_MEDIUM.provenance[0].quote == j.MIX_QUOTE


@pytest.mark.parametrize(
    ("label", "medium", "hours", "pre_source", "pre_medium"),
    [
        ("glucose-6h", "YP + 5% glucose, liquid", 6.0, "overnight_culture", "maltose"),
        (
            "glucose-12h",
            "YP + 5% glucose, liquid",
            12.0,
            "overnight_culture",
            "maltose",
        ),
        ("lag-1h", "YP + 10% maltose, liquid", 1.0, "timed_culture", "glucose"),
        ("lag-3h", "YP + 10% maltose, liquid", 3.0, "timed_culture", "glucose"),
    ],
)
def test_a_time_point_states_its_medium_time_and_pre_culture(
    label: str, medium: str, hours: float, pre_source: str, pre_medium: str
) -> None:
    environment = j.sample_environment(label)
    assert environment.media.name == medium
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.duration_hours == hours
    assert environment.aerobicity is None
    assert [g.field for g in environment.provenance_gaps] == ["aerobicity"]
    assert environment.perturbations == []
    assert environment.pre_culture is not None
    assert environment.pre_culture.source is PreCultureSource(pre_source)
    assert environment.pre_culture.medium is not None
    assert pre_medium in str(environment.pre_culture.medium.name)
    assert environment.culture_format is not None
    assert environment.culture_format.endpoint is EndpointRule.fixed_duration


def test_the_glucose_culture_states_its_volume_and_the_lag_culture_its_origin() -> None:
    glucose = j.sample_environment("glucose-6h")
    assert glucose.culture_format is not None
    assert glucose.culture_format.working_volume_ul == 50_000.0
    assert glucose.culture_format.inoculum_cells == 500_000.0
    lag = j.sample_environment("lag-3h")
    assert lag.culture_format is not None
    assert lag.culture_format.working_volume_ul is None
    assert lag.pre_culture is not None
    assert lag.pre_culture.duration_hours == 12.0


def test_the_mix_environment_carries_no_time_or_pre_culture() -> None:
    environment = j.sample_environment("mix-glucose-maltose")
    assert environment.media == j.MIX_MEDIUM
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.duration_hours is None
    assert environment.pre_culture is None
    fmt = environment.culture_format
    assert fmt is not None
    assert (fmt.working_volume_ul, fmt.inoculum_cells, fmt.endpoint) == (
        None,
        None,
        None,
    )
    assert [(p.value, p.quote) for p in fmt.provenance] == [
        ("mix-glucose-maltose", j.MIX_QUOTE),
        (30.0, j.TEMPERATURE_QUOTE),
    ]
    with pytest.raises(KeyError, match="not a Jariani 2020 sample"):
        j.sample_environment("glucose-9h")


def test_the_five_environments_are_distinct() -> None:
    dumps = {
        json.dumps(j.sample_environment(s.label).model_dump(), default=str)
        for s in j.SAMPLES
    }
    assert len(dumps) == 5


def test_every_environment_sources_its_temperature() -> None:
    for sample in j.SAMPLES:
        fmt = j.sample_environment(sample.label).culture_format
        assert fmt is not None
        assert [p.value for p in fmt.provenance if p.quote == j.TEMPERATURE_QUOTE] == [
            30.0
        ]


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
def test_read_sample_reads_features_barcodes_and_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    sample = j.SAMPLE_BY_LABEL["glucose-6h"]
    counts = j.read_sample(root / "raw" / sample.file_name, sample)
    assert counts.features == rel.FEATURES
    assert counts.barcodes == ["AAAC-2", "AAAG-2", "AAAT-2"]
    assert counts.counts.shape == (6, 3)
    assert counts.counts[:, 2].tolist() == [0, 2, 30, 1, 0, 0]
    assert counts.cell_totals.tolist() == [81, 65, 33]


def _rewrite(
    root: Path, monkeypatch: pytest.MonkeyPatch, label: str, text: str, **update: Any
) -> tuple[Path, j.SampleSpec]:
    """Overwrite one miniature table and re-pin its sample."""
    sample = j.SAMPLE_BY_LABEL[label].model_copy(update=update)
    path = root / "raw" / sample.file_name
    rel.write_table(path, text)
    return path, sample


@pytest.mark.parametrize(
    ("counts", "update", "message"),
    [
        ({"AAAC-2": [0, 0, 80, 0, 0, 1]}, {}, "1 cells, the paper states 3"),
        (
            {"AAAC-2": [0, 0, 80, 0, 0, 1], "AAAG-9": [1, 0, 64, 0, 0, 0]},
            {"paper_cells": 2},
            "barcodes without the suffix '-2'",
        ),
        (
            {"AAAC-2": [0, 0, 80, 0, 0, 1], "AAAG-2": [1, 0, 64, 0, 0, 0]},
            {"paper_cells": 2},
            "counts sum to 146, pinned 179",
        ),
        ({"AAAC-2": [0, 0, -1, 0, 0, 1]}, {"paper_cells": 1}, "a negative count"),
    ],
)
def test_read_sample_refuses_a_table_off_its_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    counts: dict[str, list[int]],
    update: dict[str, Any],
    message: str,
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    path, sample = _rewrite(
        root, monkeypatch, "glucose-6h", rel.table_text("glucose-6h", counts), **update
    )
    with pytest.raises(j.ReleaseShapeError, match=message):
        j.read_sample(path, sample)


def test_read_sample_refuses_fractional_counts_and_repeated_or_missing_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    text = rel.table_text("lag-1h")
    path, sample = _rewrite(root, monkeypatch, "lag-1h", text.replace(",5,", ",5.5,"))
    with pytest.raises(j.ReleaseShapeError, match="non-integer counts"):
        j.read_sample(path, sample)
    path, sample = _rewrite(
        root, monkeypatch, "lag-1h", text.replace('"YDL247W-A"', '"COS7"')
    )
    with pytest.raises(j.ReleaseShapeError, match="a feature name repeats"):
        j.read_sample(path, sample)
    short = "\n".join(text.splitlines()[:-1]) + "\n"
    path, sample = _rewrite(root, monkeypatch, "lag-1h", short)
    with pytest.raises(j.ReleaseShapeError, match="5 features, expected 6"):
        j.read_sample(path, sample)


def test_read_release_keys_by_label_and_requires_one_feature_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    release = j.read_release(root / "raw")
    assert list(release) == [s.label for s in j.SAMPLES]
    assert sum(len(c.barcodes) for c in release.values()) == rel.N_CELLS == 11
    assert sum(int(c.counts.sum()) for c in release.values()) == rel.N_UMIS == 356
    lines = rel.table_text("lag-3h").splitlines()
    swapped = "\n".join([lines[0], lines[2], lines[1], *lines[3:]]) + "\n"
    _rewrite(root, monkeypatch, "lag-3h", swapped)
    with pytest.raises(j.ReleaseShapeError, match="lag-3h: feature names or order"):
        j.read_release(root / "raw")
    monkeypatch.setattr(j, "FEATURE_UNIVERSE_SHA256", "0" * 64)
    with pytest.raises(j.ReleaseShapeError, match="differ from the pinned set"):
        j.read_release(root / "raw")


def test_feature_universe_sha256_is_order_free() -> None:
    assert j.feature_universe_sha256(rel.FEATURES) == rel.UNIVERSE_SHA256
    assert j.feature_universe_sha256(rel.FEATURES[::-1]) == rel.UNIVERSE_SHA256


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def test_a_cell_phenotype_is_one_released_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    release = j.read_release(root / "raw")
    sample = j.SAMPLE_BY_LABEL["glucose-6h"]
    phenotype = j.cell_phenotype(sample, release["glucose-6h"], 2)
    assert dict(phenotype.umi_count) == {"MAL63": 1, "TDH3": 30, "YDL247W-A": 2}
    assert phenotype.total_umis == 33
    assert (phenotype.n_cells, phenotype.n_features) == (1, 6)
    assert phenotype.feature_universe_sha256 == rel.UNIVERSE_SHA256
    assert phenotype.cell_barcodes == ["AAAT-2"]
    assert phenotype.cell_libraries == ["glucose-6h"]
    assert phenotype.cell_total_umis == [33]
    assert phenotype.library_cell_counts == {"glucose-6h": 1}
    assert phenotype.marker_umi_count is None
    assert phenotype.cell_cycle_stage_counts is None
    assert phenotype.measurement_type == "scrnaseq_umi_count"
    gaps = {g.field: g for g in phenotype.provenance_gaps}
    assert set(gaps) == {"cell_cycle_stage_counts", "marker_umi_count"}
    looked_in = gaps["marker_umi_count"].looked_in
    assert looked_in is not None
    assert (looked_in.source_uri, looked_in.sha256) == (sample.relpath, sample.sha256)


def test_a_sample_reference_is_the_sum_of_its_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    release = j.read_release(root / "raw")
    sample = j.SAMPLE_BY_LABEL["glucose-6h"]
    reference = j.sample_reference_phenotype(sample, release["glucose-6h"])
    assert dict(reference.umi_count) == {
        "15S_rRNA": 1,
        "COS7": 1,
        "MAL63": 1,
        "TDH3": 174,
        "YDL247W-A": 2,
    }
    assert (reference.total_umis, reference.n_cells) == (179, 3)
    assert reference.cell_barcodes == ["AAAC-2", "AAAG-2", "AAAT-2"]
    assert reference.cell_total_umis == [81, 65, 33]
    assert reference.library_cell_counts == {"glucose-6h": 3}


def test_the_genotype_is_unperturbed_and_the_publication_is_the_elife_paper() -> None:
    assert j.wild_type_genotype().perturbations == []
    assert j.publication().doi == "10.7554/eLife.55320"
    assert j.publication().doi_url == "https://doi.org/10.7554/eLife.55320"


def test_release_ledger_refuses_an_unbalanced_account() -> None:
    cells = {"a": 2, "b": 1}
    kwargs: dict[str, Any] = {
        "geo_accession": "GSE144820",
        "container_sha256": "c" * 64,
        "table_sha256": {"a": "a" * 64, "b": "b" * 64},
        "n_features_released": 6,
        "feature_universe_sha256": "f" * 64,
        "cells_released": cells,
        "cells_stored": cells,
        "paper_cells": cells,
        "umis_released": {"a": 10, "b": 4},
        "umis_stored": {"a": 10, "b": 4},
        "n_cells_released": 3,
        "n_records": 3,
        "n_references": 2,
        "cells_on_unnamed_medium": 1,
        "refused": {},
    }
    assert j.ReleaseLedger(**kwargs).n_records == 3
    cases: list[tuple[dict[str, Any], str]] = [
        ({"n_records": 2}, "stored \\+ refused cells must equal released cells"),
        ({"cells_stored": {"a": 1, "b": 2}}, "another cell count than it releases"),
        ({"paper_cells": {"a": 2, "b": 2}}, "cell count is not the paper's"),
        ({"umis_stored": {"a": 10, "b": 3}}, "another UMI total than it releases"),
    ]
    for update, message in cases:
        with pytest.raises(ValidationError, match=message):
            j.ReleaseLedger(**{**kwargs, **update})
    assert j.ReleaseLedger(**{**kwargs, "n_records": 2, "refused": {"x": 1}}).refused


# --------------------------------------------------------------------------- #
# The build
# --------------------------------------------------------------------------- #
def test_process_builds_one_record_per_released_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    dataset = j.ScRnaSeqLagPhaseJariani2020Dataset(root=str(root))
    assert len(dataset) == rel.N_CELLS == 11
    assert dataset.has_gene_perturbations is False
    assert len(dataset.gene_set) == 0
    reference_index = dataset.experiment_reference_index
    assert reference_index is not None
    assert len(reference_index) == 5
    first = dataset[0]
    experiment = PseudobulkUmiCountExperiment.model_validate(first["experiment"])
    reference = PseudobulkUmiCountExperimentReference.model_validate(first["reference"])
    assert experiment.dataset_name == "ScRnaSeqLagPhaseJariani2020Dataset"
    assert isinstance(experiment.genotype, Genotype)
    assert experiment.genotype.perturbations == []
    assert experiment.phenotype.cell_barcodes == ["AAAC-2"]
    assert dict(experiment.phenotype.umi_count) == {"15S_rRNA": 1, "TDH3": 80}
    assert experiment.phenotype.total_umis == 81
    assert experiment.environment.media.name == "YP + 5% glucose, liquid"
    assert experiment.environment.duration_hours == 6.0
    assert reference.environment_reference == experiment.environment
    assert reference.genome_reference.strain == "AN63"
    assert (
        reference.phenotype_reference.n_cells,
        reference.phenotype_reference.total_umis,
    ) == (3, 179)
    last = PseudobulkUmiCountExperiment.model_validate(dataset[10]["experiment"])
    assert last.phenotype.cell_barcodes == ["ACGT-5"]
    assert dict(last.phenotype.umi_count) == {"15S_rRNA": 2, "MAL63": 8, "TDH3": 11}
    assert last.environment.media.name is None
    assert first["publication"]["doi"] == "10.7554/eLife.55320"
    rows = (root / "preprocess" / "data.csv").read_text().splitlines()
    assert rows[0] == "sample,gsm,cell_barcode,total_umis,n_detected_features"
    assert rows[1] == "glucose-6h,GSM4297054,AAAC-2,81,2"
    assert rows[11] == "mix-glucose-maltose,GSM4297058,ACGT-5,21,3"
    assert len(rows) == 12
    ledger = json.loads((root / "preprocess" / "release_ledger.json").read_text())
    assert ledger["n_records"] == ledger["n_cells_released"] == 11
    assert ledger["n_references"] == 5
    assert ledger["cells_stored"] == {
        "glucose-6h": 3,
        "glucose-12h": 2,
        "lag-1h": 2,
        "lag-3h": 2,
        "mix-glucose-maltose": 2,
    }
    assert ledger["umis_stored"] == {
        "glucose-6h": 179,
        "glucose-12h": 66,
        "lag-1h": 18,
        "lag-3h": 22,
        "mix-glucose-maltose": 71,
    }
    assert ledger["cells_on_unnamed_medium"] == 2
    assert ledger["refused"] == {}
    assert ledger["geo_accession"] == "GSE144820"


def test_the_dataset_declares_its_classes_and_builds_only_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    dataset = j.ScRnaSeqLagPhaseJariani2020Dataset(root=str(root))
    assert dataset.experiment_class is PseudobulkUmiCountExperiment
    assert dataset.reference_class is PseudobulkUmiCountExperimentReference
    assert dataset.raw_file_names == [s.file_name for s in j.SAMPLES]
    assert dataset.organism.value == "scerevisiae"
    frame = dataset.preprocess_raw(pd.DataFrame({"a": [1]}))
    assert frame["a"].tolist() == [1]
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        dataset.create_experiment()


def test_verify_build_hands_the_store_to_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.verification import runners

    calls: list[tuple[str, str, str | None]] = []

    def fake(name: str, data_root: str, abs_root: str | None = None) -> str:
        calls.append((name, data_root, abs_root))
        return "report"

    monkeypatch.setattr(runners, "verify_single_cell_umi_count_dataset", fake)
    assert j.verify_build("/store", data_root="/data") == "report"
    assert calls == [("scrnaseq_lag_phase_jariani2020", "/data", "/store")]


def test_download_links_the_mirror_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.literature.manifest import ArtifactRecord, Manifest

    data_root = tmp_path / "data"
    mirror = data_root / j.RAW_DIR_REL
    pins = rel.write_raw(mirror / "data")
    rel.pin_constants(monkeypatch, pins)
    records = [
        ArtifactRecord(path=relpath, role="raw_data", bytes=1, sha256=pins[name])
        for name, relpath in j.RAW_RELPATHS.items()
    ]
    (mirror / "manifest.json").write_text(
        Manifest(citation_key=j.CITATION_KEY, files=records).model_dump_json()
    )
    assert j.raw_mirror_dir(str(data_root)) == mirror
    manifest = j.load_manifest(str(data_root))
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        j.manifest_sha256(manifest, "data/absent.csv.gz")
    monkeypatch.setattr(j, "_data_root", lambda: str(data_root))
    dataset = j.ScRnaSeqLagPhaseJariani2020Dataset(root=str(tmp_path / "store"))
    assert len(dataset) == rel.N_CELLS
    linked = tmp_path / "store" / "raw" / j.SAMPLES[0].file_name
    assert linked.is_symlink()
    assert os.readlink(linked) == str(mirror / j.SAMPLES[0].relpath)


# --------------------------------------------------------------------------- #
# The real mirrors and the built store (``--data``)
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_MIRROR = osp.join(_data_root(), j.RAW_DIR_REL)
_PAPER = osp.join(_data_root(), "torchcell-library", j.CITATION_KEY, j.PAPER_MD)
_STORE = osp.join(_data_root(), "data/torchcell", j.DATASET_NAME)


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_MIRROR, "manifest.json")),
    reason="Jariani 2020 raw mirror not on disk",
)
def test_the_raw_mirror_holds_the_pinned_release() -> None:
    """Released rows: 6,118 cells x 7,105 features, 19,651,004 UMIs, nothing dropped."""
    manifest = j.load_manifest(_data_root())
    for name, relpath in j.RAW_RELPATHS.items():
        assert j.manifest_sha256(manifest, relpath) == j.RAW_FILES[name]
    release = j.read_release(Path(_MIRROR, "data"))
    assert {label: len(c.barcodes) for label, c in release.items()} == {
        "glucose-6h": 1695,
        "glucose-12h": 1096,
        "lag-1h": 1172,
        "lag-3h": 1469,
        "mix-glucose-maltose": 686,
    }
    features = release["glucose-6h"].features
    assert len(features) == 7105
    assert features[:3] == ["COS7", "YDL247W-A", "MPH2"]
    assert features[-4:] == ["MAL63", "YGR290W", "MAL12", "YGR294W"]
    assert "MAL13" not in features
    row = {name: i for i, name in enumerate(features)}
    assert {
        label: int(c.counts[row["MAL63"]].sum()) for label, c in release.items()
    } == {
        "glucose-6h": 12,
        "glucose-12h": 1,
        "lag-1h": 367,
        "lag-3h": 357,
        "mix-glucose-maltose": 16,
    }
    assert int(release["mix-glucose-maltose"].counts[row["MAL12"]].sum()) == 1535
    sample = j.SAMPLE_BY_LABEL["glucose-6h"]
    first = j.cell_phenotype(sample, release["glucose-6h"], 0)
    assert first.cell_barcodes == ["AAACCTGTCGGAAACG-2"]
    assert (first.total_umis, len(first.umi_count)) == (2708, 977)
    assert {g: first.umi_count[g] for g in ("TDH3", "ADH1", "FBA1", "AAT2")} == {
        "TDH3": 80,
        "ADH1": 64,
        "FBA1": 36,
        "AAT2": 2,
    }
    assert first.umi_count["21S_rRNA"] == 1
    assert "COS7" not in first.umi_count
    mix = j.SAMPLE_BY_LABEL["mix-glucose-maltose"]
    last = j.cell_phenotype(mix, release["mix-glucose-maltose"], 685)
    assert last.cell_barcodes == ["TTTGTCATCAACGAAA-5"]
    assert (last.total_umis, len(last.umi_count)) == (1215, 628)
    assert (last.umi_count["TDH3"], last.umi_count["PDC1"]) == (30, 20)
    reference = j.sample_reference_phenotype(sample, release["glucose-6h"])
    assert (reference.n_cells, reference.total_umis) == (1695, 9030146)
    assert reference.umi_count["TDH3"] == 281307
    assert len(reference.umi_count) == 5940


@pytest.mark.data
@pytest.mark.skipif(not osp.isfile(_PAPER), reason="Jariani 2020 paper OCR not on disk")
def test_every_quote_is_verbatim_in_the_pinned_paper() -> None:
    import hashlib

    data = Path(_PAPER).read_bytes()
    assert hashlib.sha256(data).hexdigest() == j.PAPER_MD_SHA256
    text = data.decode("utf-8")
    assert [q[:40] for q in j.PAPER_QUOTES if q not in text] == []


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_STORE, "preprocess", "release_ledger.json")),
    reason="Jariani 2020 dev store not built",
)
def test_the_built_store_accounts_for_every_released_cell() -> None:
    ledger = json.loads(Path(_STORE, "preprocess", "release_ledger.json").read_text())
    assert ledger["n_records"] == ledger["n_cells_released"] == 6118
    assert ledger["n_references"] == 5
    assert ledger["refused"] == {}
    assert ledger["cells_stored"] == ledger["paper_cells"]
    assert sum(ledger["umis_stored"].values()) == 19651004
    assert ledger["cells_on_unnamed_medium"] == 686
