# tests/torchcell/datasets/ecoli/test_silvis2021.py
# [[tests.torchcell.datasets.ecoli.test_silvis2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/ecoli/test_silvis2021.py
"""Silvis 2021 morphology loader: the assay, the readers, the hermetic build.

The hermetic tests run everywhere: a synthetic Table S3 (si7.xlsx) and Table S1
(si1.xlsx) are written to a tmp ``DATA_ROOT`` and the dataset is built with no genome
(the loader reads none); the verifier runs against the synthetic BW25113 assembly of
``tests/torchcell/sequence/genome/_bacterial_fixtures.py`` with the network refused. The
``--data`` tests read the real raw mirror: they assert the two pinned sha256 against the
deposited bytes and build the full 585-record store, checking exact values for named
strains.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import openpyxl
import pytest

import torchcell.datasets.ecoli.silvis2021 as s
from tests.torchcell.datasets._genome_injection_fakes import install_bacterial_fakes
from tests.torchcell.sequence.genome._bacterial_fixtures import (
    BW25113_LOCI,
    forbid_network,
    serve_tier,
    write_assembly,
)
from torchcell.datamodels.media import LB
from torchcell.datamodels.morphology_features import (
    MORPHOLOGY_ASSAYS,
    MorphologyStatistic,
    morphology_assay,
)
from torchcell.datamodels.schema import (
    ASSEMBLY_SET_ACCESSIONS,
    BACTERIAL_ASSEMBLY_SETS,
    ConcentrationUnit,
    MorphologyExperiment,
    MorphologyExperimentReference,
    MorphologyPhenotype,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
)
from torchcell.datasets.bacteria_common import BacterialGenomeInjector
from torchcell.datasets.dataset_registry import dataset_registry
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.sequence.genome.ecoli.k12 import (
    BW25113_ASSEMBLY,
    EcoliK12BW25113Genome,
    EcoliK12StrainName,
)
from torchcell.verification.report import FindingClass

# --------------------------------------------------------------------------- #
# The silvis2021 morphology assay
# --------------------------------------------------------------------------- #


def test_the_assay_is_registered_with_four_shape_symbols() -> None:
    assay = morphology_assay("silvis2021")
    assert assay is MORPHOLOGY_ASSAYS["silvis2021"]
    assert sorted(f.symbol for f in assay.features) == [
        "length",
        "length.CV",
        "width",
        "width.CV",
    ]


def test_length_and_width_are_medians_and_the_cvs_are_cvs() -> None:
    assay = morphology_assay("silvis2021")
    by_symbol = assay.by_symbol
    assert by_symbol["length"].statistic is MorphologyStatistic.median
    assert by_symbol["width"].statistic is MorphologyStatistic.median
    assert by_symbol["length"].unit == "µm"
    assert by_symbol["width"].unit == "µm"
    assert (
        by_symbol["length.CV"].statistic is MorphologyStatistic.coefficient_of_variation
    )
    assert (
        by_symbol["width.CV"].statistic is MorphologyStatistic.coefficient_of_variation
    )
    assert assay.value_symbols == frozenset({"length", "width"})
    assert assay.coefficient_of_variation_symbols == frozenset(
        {"length.CV", "width.CV"}
    )


def test_adding_median_did_not_disturb_the_campos_assay() -> None:
    campos = morphology_assay("campos2018")
    assert MorphologyStatistic.median not in {f.statistic for f in campos.features}


def test_a_median_filed_as_a_cv_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not belong in"):
        MorphologyPhenotype(
            assay="silvis2021",
            morphology={"length": 3.0},
            morphology_coefficient_of_variation={"width": 1.0},
        )


# --------------------------------------------------------------------------- #
# Environment and the inducer
# --------------------------------------------------------------------------- #


def test_the_induced_environment_carries_one_millimolar_iptg() -> None:
    env = s.environment(s.INDUCED)
    assert env.media is LB
    assert env.temperature is not None and env.temperature.value == 37.0
    assert env.duration_hours == 5.5
    (perturbation,) = env.perturbations
    assert perturbation.perturbation_type == "small_molecule"
    assert perturbation.concentration.value == 1.0
    assert perturbation.concentration.unit == ConcentrationUnit.millimolar


def test_the_uninduced_environment_adds_no_inducer() -> None:
    env = s.environment(s.UNINDUCED)
    assert env.perturbations == []
    assert env.duration_hours == 3.5


def test_iptg_resolves_to_a_compound() -> None:
    perturbation = s.iptg_perturbation()
    assert perturbation.compound is not None


# --------------------------------------------------------------------------- #
# Sourced values
# --------------------------------------------------------------------------- #


def test_every_non_column_value_is_sourced_to_the_paper() -> None:
    assert set(s.SOURCED_VALUES) == {
        "medium",
        "temperature_celsius",
        "uninduced_duration_hours",
        "induced_duration_hours",
        "inducer_iptg_mM",
        "median_and_robust_cv",
        "crispri_effector",
    }
    for sourced in s.SOURCED_VALUES.values():
        assert sourced.provenance.sha256 == s.PAPER_MD_SHA256
        assert sourced.provenance.citation_key == s.CITATION_KEY
        assert str(sourced.quote).strip() != ""
    assert s.SOURCED_VALUES["induced_duration_hours"].value == 5.5
    assert s.SOURCED_VALUES["inducer_iptg_mM"].value == 1.0


# --------------------------------------------------------------------------- #
# The median helper
# --------------------------------------------------------------------------- #


def test_the_median_of_an_odd_list_is_the_middle() -> None:
    assert s.median([3.0, 1.0, 2.0]) == 2.0


def test_the_median_of_an_even_list_is_the_midpoint() -> None:
    assert s.median([1.0, 2.0, 3.0, 4.0]) == 2.5


def test_the_median_of_nothing_is_refused() -> None:
    with pytest.raises(ValueError, match="no values"):
        s.median([])


# --------------------------------------------------------------------------- #
# Synthetic release
# --------------------------------------------------------------------------- #
_UNINDUCED_ROWS = (
    ("thrA", "ECK0002_thrA_1as", 3.5, 1.1, 0.30, 0.12, 2000, 1950),
    ("hokC", "ECK0003_hokC_2as", 4.0, 1.2, 0.33, 0.13, 1500, 1400),
    ("proB", "ECK0005_proB_3as", 2.8, 1.0, 0.25, 0.11, 1800, 1700),
    ("yaaX", "ECK0008_yaaX_4as", 3.1, 0.9, 0.28, 0.10, 1200, 1100),
    ("nosuchgene", "G0-9999_nosuchgene_5as", 9.9, 1.9, 0.40, 0.20, 500, 480),
)
_INDUCED_ROWS = (
    ("thrA", "ECK0002_thrA_1as", 2.2, 0.7, 0.25, 0.14, 4000, 3200),
    ("thrA", "ECK0002_thrA_9as", 5.0, 1.5, 0.35, 0.18, 900, 850),
    ("hokC", "ECK0003_hokC_2as", 2.6, 0.8, 0.26, 0.17, 3700, 3300),
)
#: Spacer.ID -> (well, gene, 20 nt spacer). Every synthetic shape row joins to one.
_LIBRARY = {
    "ECK0002_thrA_1as": ("1-A01", "thrA", "AAAACCCCGGGGTTTTAAAA"),
    "ECK0003_hokC_2as": ("1-A02", "hokC", "CCCCGGGGTTTTAAAACCCC"),
    "ECK0005_proB_3as": ("1-A03", "proB", "GGGGTTTTAAAACCCCGGGG"),
    "ECK0008_yaaX_4as": ("1-A04", "yaaX", "TTTTAAAACCCCGGGGTTTT"),
    "G0-9999_nosuchgene_5as": ("1-A05", "nosuchgene", "ACGTACGTACGTACGTACGT"),
    "ECK0002_thrA_9as": ("2-B01", "thrA", "TGCATGCATGCATGCATGCA"),
}


def _write_shape(path: Path) -> Path:
    """A synthetic Table S3: two sheets with the loader's exact header."""
    book = openpyxl.Workbook()
    book.remove(book.active)
    for sheet_name, rows in (
        (s.UNINDUCED_SHEET, _UNINDUCED_ROWS),
        (s.INDUCED_SHEET, _INDUCED_ROWS),
    ):
        sheet = book.create_sheet(sheet_name)
        sheet.append(list(s.SHAPE_COLUMNS))
        for row in rows:
            sheet.append(list(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path


def _write_library(path: Path) -> Path:
    """A synthetic Table S1 library sheet: four preamble rows, then the header."""
    book = openpyxl.Workbook()
    book.remove(book.active)
    sheet = book.create_sheet(s.LIBRARY_SHEET)
    for _ in range(s.LIBRARY_HEADER_ROW):
        sheet.append(["essentiality key"])
    sheet.append(
        [
            "Library.StrainLocation",
            "Gene.Name",
            "Gene.ID",
            "Spacer.ID",
            "Spacer.Sequence",
            "Strain OK?",
            "Essentiality.Category",
        ]
    )
    for spacer_id, (well, gene, sequence) in _LIBRARY.items():
        sheet.append(
            [
                well,
                gene,
                spacer_id.split("_")[0],
                spacer_id,
                sequence,
                True,
                "essential",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path


# --------------------------------------------------------------------------- #
# The readers
# --------------------------------------------------------------------------- #


def test_the_library_reader_maps_each_spacer_to_its_guide(tmp_path: Path) -> None:
    guides = s.read_library(_write_library(tmp_path / "si1.xlsx"))
    assert set(guides) == set(_LIBRARY)
    thra = guides["ECK0002_thrA_1as"]
    assert thra.well == "1-A01"
    assert thra.gene == "thrA"
    assert thra.spacer_sequence == "AAAACCCCGGGGTTTTAAAA"
    assert thra.strain_ok is True


def test_the_library_reader_refuses_a_repeated_spacer(tmp_path: Path) -> None:
    path = tmp_path / "si1.xlsx"
    book = openpyxl.Workbook()
    book.remove(book.active)
    sheet = book.create_sheet(s.LIBRARY_SHEET)
    for _ in range(s.LIBRARY_HEADER_ROW):
        sheet.append(["key"])
    sheet.append(
        [
            "Library.StrainLocation",
            "Gene.Name",
            "Gene.ID",
            "Spacer.ID",
            "Spacer.Sequence",
            "Strain OK?",
        ]
    )
    sheet.append(["1-A01", "thrA", "ECK0002", "dup", "AAAA", True])
    sheet.append(["1-A02", "hokC", "ECK0003", "dup", "CCCC", True])
    book.save(path)
    with pytest.raises(ValueError, match="repeats Spacer.ID"):
        s.read_library(path)


def test_the_shape_reader_reads_every_row_in_order(tmp_path: Path) -> None:
    rows = s.read_shape_rows(_write_shape(tmp_path / "si7.xlsx"), s.UNINDUCED_SHEET)
    assert [r.gene for r in rows] == ["thrA", "hokC", "proB", "yaaX", "nosuchgene"]
    assert rows[0].length == 3.5
    assert rows[0].width == 1.1
    assert rows[0].length_cv == 0.30
    assert rows[0].width_cv == 0.12
    assert rows[0].total_cells == 2000
    assert rows[0].cells_passing_threshold == 1950
    assert rows[0].values == {"length": 3.5, "width": 1.1}
    assert rows[0].coefficients_of_variation == {"length.CV": 0.30, "width.CV": 0.12}


def test_the_shape_reader_refuses_a_header_that_moved(tmp_path: Path) -> None:
    path = tmp_path / "si7.xlsx"
    book = openpyxl.Workbook()
    book.remove(book.active)
    sheet = book.create_sheet(s.UNINDUCED_SHEET)
    sheet.append(["Gene", "Spacer.ID", "length"])  # truncated header
    sheet.append(["thrA", "x", 1.0])
    book.save(path)
    with pytest.raises(ValueError, match="is not"):
        s.read_shape_rows(path, s.UNINDUCED_SHEET)


def test_the_shape_reader_refuses_a_partial_row(tmp_path: Path) -> None:
    path = tmp_path / "si7.xlsx"
    book = openpyxl.Workbook()
    book.remove(book.active)
    sheet = book.create_sheet(s.UNINDUCED_SHEET)
    sheet.append(list(s.SHAPE_COLUMNS))
    sheet.append(["thrA", "ECK0002_thrA_1as", 3.5, None, 0.3, 0.12, 2000, 1950])
    book.save(path)
    with pytest.raises(ValueError, match="partial row"):
        s.read_shape_rows(path, s.UNINDUCED_SHEET)


# --------------------------------------------------------------------------- #
# Phenotype and reference builders
# --------------------------------------------------------------------------- #


def test_a_morphology_phenotype_carries_the_medians_and_counts_the_passing_cells(
    tmp_path: Path,
) -> None:
    row = s.read_shape_rows(_write_shape(tmp_path / "si7.xlsx"), s.UNINDUCED_SHEET)[0]
    phenotype = s.morphology_phenotype(row)
    assert phenotype.assay == "silvis2021"
    assert phenotype.morphology == {"length": 3.5, "width": 1.1}
    assert phenotype.morphology_coefficient_of_variation == {
        "length.CV": 0.30,
        "width.CV": 0.12,
    }
    assert phenotype.n_samples == 1950
    assert phenotype.sample_unit is SampleUnit.cell
    assert phenotype.replicate_id is None


def test_the_reference_is_the_population_median(tmp_path: Path) -> None:
    rows = s.read_shape_rows(_write_shape(tmp_path / "si7.xlsx"), s.UNINDUCED_SHEET)
    reference = s.reference_phenotype(rows)
    assert reference.n_samples == len(rows)
    assert reference.sample_unit is SampleUnit.biological_replicate
    assert reference.morphology["length"] == s.median([r.length for r in rows])
    assert reference.morphology["width"] == s.median([r.width for r in rows])


def test_a_reference_needs_at_least_one_strain() -> None:
    with pytest.raises(ValueError, match="no morphology reference"):
        s.reference_phenotype([])


# --------------------------------------------------------------------------- #
# Resolving target symbols against the synthetic assembly
# --------------------------------------------------------------------------- #
@pytest.fixture
def bw25113(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EcoliK12BW25113Genome:
    """The synthetic BW25113 genome; the network refuses."""
    files = write_assembly(tmp_path / "tier", BW25113_ASSEMBLY, BW25113_LOCI)
    forbid_network(monkeypatch)
    serve_tier(monkeypatch, files)
    return EcoliK12BW25113Genome(genome_root=str(tmp_path / "bw25113"), overwrite=True)


def test_a_knockdown_carries_the_released_symbol_and_spacer_verbatim() -> None:
    row = s.ShapeRow(
        gene="rfp",
        spacer_id="rfp_124as",
        length=3.0,
        width=1.0,
        length_cv=0.3,
        width_cv=0.1,
        total_cells=10,
        cells_passing_threshold=9,
    )
    guide = s.LibraryGuide(
        well="1-A01", gene="rfp", spacer_sequence="ACGTACGTACGTACGTACGT", strain_ok=True
    )
    perturbation = s.knockdown(row, guide)
    assert isinstance(perturbation, ReleasedIdentifierPerturbation)
    assert perturbation.systematic_gene_name == "rfp"
    assert perturbation.perturbed_gene_name == "rfp"
    assert perturbation.strain_label == "rfp_124as"
    assert perturbation.identifier_kind == s.IDENTIFIER_KIND
    assert perturbation.released_kind is ReleasedKind.crispr_interference
    assert perturbation.gene_namespace == s.BW25113_NAMESPACE
    assert perturbation.crispr is not None
    assert perturbation.crispr.effector == "dCas9"
    assert perturbation.crispr.guide_sequence == "ACGTACGTACGTACGTACGT"
    assert perturbation.crispr.n_guides == 1


# --------------------------------------------------------------------------- #
# Registry and genome injection
# --------------------------------------------------------------------------- #


def test_the_dataset_is_registered_and_is_injected_no_genome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        dataset_registry["MorphologySilvis2021Dataset"] is s.MorphologySilvis2021Dataset
    )
    assert s.MorphologySilvis2021Dataset.REFERENCE_STRAIN == "BW25113"
    install_bacterial_fakes(monkeypatch)
    injector = BacterialGenomeInjector(data_root="/nowhere")
    assert injector.genome_kwargs(s.MorphologySilvis2021Dataset) == {}


def test_the_loader_declares_the_morphology_classes() -> None:
    dataset = s.MorphologySilvis2021Dataset.__new__(s.MorphologySilvis2021Dataset)
    assert dataset.experiment_class is MorphologyExperiment
    assert dataset.reference_class is MorphologyExperimentReference
    assert dataset.raw_file_names == [s.SHAPE_FILENAME, s.LIBRARY_FILENAME]
    frame = object()
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError, match="builds records in process"):
        dataset.create_experiment()


# --------------------------------------------------------------------------- #
# The whole loader, hermetic
# --------------------------------------------------------------------------- #
def _pin(strain: EcoliK12StrainName) -> ReferenceGenome:
    assembly_set = BACTERIAL_ASSEMBLY_SETS[strain]
    return ReferenceGenome(
        species="Escherichia coli",
        strain=strain,
        assembly_set=cast(Any, assembly_set),
        assembly_accession=ASSEMBLY_SET_ACCESSIONS[assembly_set][0],
    )


@pytest.fixture
def mirrored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bw25113: EcoliK12BW25113Genome
) -> Path:
    """A tmp DATA_ROOT whose raw mirror holds the synthetic workbooks.

    The genome is stubbed for ``verify_build`` only; the build itself reads none.
    """
    data_root = tmp_path / "data_root"
    mirror = data_root / s.RAW_DIR_REL
    shape = _write_shape(mirror / s.SHAPE_REL)
    library = _write_library(mirror / s.LIBRARY_REL)
    shape_sha = hashlib.sha256(shape.read_bytes()).hexdigest()
    library_sha = hashlib.sha256(library.read_bytes()).hexdigest()
    manifest = Manifest(
        citation_key=s.CITATION_KEY,
        files=[
            ArtifactRecord(
                path=s.SHAPE_REL,
                role="raw_data",
                bytes=shape.stat().st_size,
                sha256=shape_sha,
            ),
            ArtifactRecord(
                path=s.LIBRARY_REL,
                role="raw_data",
                bytes=library.stat().st_size,
                sha256=library_sha,
            ),
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(s, "SHAPE_SHA256", shape_sha)
    monkeypatch.setattr(s, "LIBRARY_SHA256", library_sha)
    monkeypatch.setattr(s, "RELEASED_UNINDUCED", len(_UNINDUCED_ROWS))
    monkeypatch.setattr(s, "RELEASED_INDUCED", len(_INDUCED_ROWS))
    monkeypatch.setattr(s, "RELEASED_ROWS", len(_UNINDUCED_ROWS) + len(_INDUCED_ROWS))
    monkeypatch.setattr(
        s, "bacterial_genome", lambda host, strain, data_root=None: bw25113
    )
    monkeypatch.setattr(s, "assembly_reference", _pin)
    return data_root


def test_the_loader_builds_the_synthetic_release_end_to_end(
    tmp_path: Path, mirrored: Path
) -> None:
    root = tmp_path / "store"
    dataset = s.MorphologySilvis2021Dataset(root=str(root))
    # every released row is a record: 5 uninduced + 3 induced, nosuchgene included.
    assert len(dataset) == 8
    records = [dataset[i]["experiment"] for i in range(len(dataset))]
    genes = [r["genotype"]["perturbations"][0]["perturbed_gene_name"] for r in records]
    assert genes == [
        "thrA",
        "hokC",
        "proB",
        "yaaX",
        "nosuchgene",
        "thrA",
        "thrA",
        "hokC",
    ]
    first = records[0]
    assert first["experiment_type"] == "morphology"
    perturbation = first["genotype"]["perturbations"][0]
    assert perturbation["perturbation_type"] == "released_identifier"
    assert perturbation["released_kind"] == "crispr_interference"
    assert perturbation["systematic_gene_name"] == "thrA"
    assert perturbation["strain_label"] == "ECK0002_thrA_1as"
    assert perturbation["gene_namespace"] == s.BW25113_NAMESPACE
    assert perturbation["crispr"]["effector"] == "dCas9"
    assert perturbation["crispr"]["guide_sequence"] == "AAAACCCCGGGGTTTTAAAA"
    assert first["phenotype"]["morphology"] == {"length": 3.5, "width": 1.1}
    assert first["phenotype"]["morphology_coefficient_of_variation"] == {
        "length.CV": 0.30,
        "width.CV": 0.12,
    }
    assert first["phenotype"]["n_samples"] == 1950
    assert first["environment"]["perturbations"] == []
    # a label no assembly carries is stored under its released name and values
    unplaced = records[4]
    assert unplaced["genotype"]["perturbations"][0]["systematic_gene_name"] == (
        "nosuchgene"
    )
    assert unplaced["phenotype"]["morphology"] == {"length": 9.9, "width": 1.9}
    assert unplaced["phenotype"]["n_samples"] == 480
    # the two induced thrA rows are two strains told apart by their guide sequence
    induced_thra = [
        r
        for r in records
        if r["genotype"]["perturbations"][0]["perturbed_gene_name"] == "thrA"
        and r["environment"]["duration_hours"] == 5.5
    ]
    guides = {
        r["genotype"]["perturbations"][0]["crispr"]["guide_sequence"]
        for r in induced_thra
    }
    assert guides == {"AAAACCCCGGGGTTTTAAAA", "TGCATGCATGCATGCATGCA"}
    # two references, one per condition
    references = dataset.experiment_reference_index
    assert references is not None
    assert len(references) == 2


def test_the_build_writes_the_record_accounting_and_released_counts(
    tmp_path: Path, mirrored: Path
) -> None:
    root = tmp_path / "store"
    s.MorphologySilvis2021Dataset(root=str(root))
    ledger = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert ledger["released_rows"] == 8
    assert ledger["kept_records"] == 8
    assert ledger["kept_by_condition"] == {"uninduced": 5, "induced": 3}
    assert ledger["rules"] == []
    assert ledger["dropped_records"] == 0
    counts = json.loads((root / "preprocess" / "released_counts.json").read_text())
    assert len(counts["per_strain"]["uninduced"]) == len(_UNINDUCED_ROWS)
    assert counts["per_strain"]["uninduced"][0]["total_cells"] == 2000
    sourced = json.loads((root / "preprocess" / "sourced_values.json").read_text())
    assert sourced["medium"]["value"] == "LB"


def test_verify_build_runs_the_morphology_gate_and_writes_its_report(
    tmp_path: Path, mirrored: Path, bw25113: EcoliK12BW25113Genome
) -> None:
    root = tmp_path / "store"
    s.MorphologySilvis2021Dataset(root=str(root))
    report = s.verify_build(str(root), genome=bw25113, expected_count=8)
    assert report.dataset_name == "store"
    # the gates hold; the genome-reference rows are findings over the released
    # symbols (nosuchgene has no locus), listed and never failing the store
    failed = {r.name: r.finding_class for r in report.results if not r.passed}
    assert set(failed.values()) == {FindingClass.report}
    assert "canonical_gene_names" in failed
    assert report.passed
    by_name = {result.name: result for result in report.results}
    # the two induced thrA strains differ only by guide, told apart by replicate_id
    assert by_name["pair_uniqueness"].details["n_pairs"] == 8
    assert by_name["pair_uniqueness"].details["n_duplicated"] == 0
    assert report.provenance.sha256 == s.SHAPE_SHA256
    written = json.loads((root / "preprocess" / "verification_report.json").read_text())
    assert written["dataset_name"] == "store"
    # the count oracle is a gate: the real pin refuses the 8-record synthetic store
    assert s.EXPECTED_RECORDS == 585
    assert not s.verify_build(str(root), genome=bw25113).passed


def test_verify_build_opens_the_bw25113_genome_when_none_is_injected(
    tmp_path: Path, mirrored: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "store"
    s.MorphologySilvis2021Dataset(root=str(root))
    assert s.verify_build(str(root), expected_count=8).passed
    monkeypatch.setattr(
        s, "bacterial_genome", lambda host, strain, data_root=None: object()
    )
    with pytest.raises(TypeError, match="expected the BW25113 genome"):
        s.verify_build(str(root), expected_count=8)


def test_the_required_features_are_the_whole_assay_vocabulary() -> None:
    assert s.REQUIRED_FEATURES == frozenset(morphology_assay("silvis2021").by_symbol)


def test_the_build_refuses_a_sheet_whose_row_count_moved(
    tmp_path: Path, mirrored: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(s, "RELEASED_UNINDUCED", 999)
    with pytest.raises(RuntimeError, match="uninduced sheet has 5 rows, not 999"):
        s.MorphologySilvis2021Dataset(root=str(tmp_path / "store"))


# --------------------------------------------------------------------------- #
# The real raw mirror (--data)
# --------------------------------------------------------------------------- #


@pytest.mark.data
def test_the_pinned_sha256_match_the_deposited_bytes() -> None:
    mirror = s.raw_mirror_dir()
    for relpath, pin in (
        (s.SHAPE_REL, s.SHAPE_SHA256),
        (s.LIBRARY_REL, s.LIBRARY_SHA256),
    ):
        digest = hashlib.sha256((mirror / relpath).read_bytes()).hexdigest()
        assert digest == pin, relpath
    manifest = s.load_manifest()
    assert s.manifest_sha256(manifest, s.SHAPE_REL) == s.SHAPE_SHA256
    assert s.manifest_sha256(manifest, s.LIBRARY_REL) == s.LIBRARY_SHA256


def _knockdown_of(record: dict[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], record["experiment"]["genotype"]["perturbations"][0])


@pytest.mark.data
def test_the_real_build_stores_every_one_of_585_released_rows(tmp_path: Path) -> None:
    dataset = s.MorphologySilvis2021Dataset(root=str(tmp_path / "store"))
    assert len(dataset) == 585
    records = [dataset[i] for i in range(len(dataset))]
    by_key = {
        (
            _knockdown_of(r)["strain_label"],
            r["experiment"]["environment"]["duration_hours"],
        ): r
        for r in records
    }
    # one record per (Spacer.ID, condition): no row was merged into another
    assert len(by_key) == 585
    assert sum(1 for k in by_key if k[1] == 3.5) == 346
    assert sum(1 for k in by_key if k[1] == 5.5) == 239

    ribf = by_key[("ECK0026_ribF_36as", 3.5)]["experiment"]
    assert ribf["phenotype"]["morphology"] == {
        "length": 3.879935423381602,
        "width": 1.1278393902003834,
    }
    assert ribf["phenotype"]["morphology_coefficient_of_variation"] == {
        "length.CV": 0.319073749160878,
        "width.CV": 0.131528752470983,
    }
    assert ribf["phenotype"]["n_samples"] == 2135
    assert (
        _knockdown_of(by_key[("ECK0026_ribF_36as", 3.5)])["systematic_gene_name"]
        == "ribF"
    )

    # the four labels no BW25113 locus carries are records under their released names
    rfp = by_key[("rfp_124as", 3.5)]
    assert _knockdown_of(rfp)["systematic_gene_name"] == "rfp"
    assert rfp["experiment"]["phenotype"]["morphology"] == {
        "length": 2.814300225275605,
        "width": 1.0891718249313178,
    }
    assert rfp["experiment"]["phenotype"]["n_samples"] == 1936
    c0614 = by_key[("G0-8907_C0614_5as", 5.5)]["experiment"]
    assert c0614["phenotype"]["morphology"]["length"] == 2.51108988085224
    assert c0614["phenotype"]["n_samples"] == 21378
    assert ("G0-9385_sroE_14as", 3.5) in by_key
    assert ("G0-8893_tpke11_6as", 5.5) in by_key

    # the two induced degS guides are two records with their own values
    degs = [by_key[("ECK3224_degS_26as", 5.5)], by_key[("ECK3224_degS_-6as", 5.5)]]
    assert [d["experiment"]["phenotype"]["n_samples"] for d in degs] == [125, 2382]
    assert len({_knockdown_of(d)["crispr"]["guide_sequence"] for d in degs}) == 2

    # each condition's reference is the median over all of its released strains
    uninduced_ref = by_key[("ECK0026_ribF_36as", 3.5)]["reference"]
    assert uninduced_ref["phenotype_reference"]["morphology"] == {
        "length": 2.9343178396361385,
        "width": 1.0480465093197253,
    }
    assert uninduced_ref["phenotype_reference"]["n_samples"] == 346
    induced_ref = by_key[("ECK0026_ribF_36as", 5.5)]["reference"]
    assert induced_ref["phenotype_reference"]["morphology"] == {
        "length": 2.58161397932591,
        "width": 0.791095738221106,
    }
    assert induced_ref["phenotype_reference"]["n_samples"] == 239

    ledger = json.loads(
        (Path(tmp_path / "store") / "preprocess" / "dropped_records.json").read_text()
    )
    assert ledger["released_rows"] == 585
    assert ledger["kept_by_condition"] == {"uninduced": 346, "induced": 239}
    assert ledger["dropped_records"] == 0
