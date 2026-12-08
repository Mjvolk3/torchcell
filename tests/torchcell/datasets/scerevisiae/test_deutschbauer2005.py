# tests/torchcell/datasets/scerevisiae/test_deutschbauer2005.py
# [[tests.torchcell.datasets.scerevisiae.test_deutschbauer2005]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_deutschbauer2005.py
"""Deutschbauer 2005 loaders on synthetic tables shaped like the two released ones.

The synthetic ``OrfGeneData.txt`` has four ORF rows (cells padded as released):

    YAL001C    TFC3   essential: het values only, hom cells ND, hom calls Essential
    YOR202W    HIS3   a BY4743 marker locus, every cell a number
    YML009c    MRPL39 a released ORF name outside the SGD systematic form
    YKL134C    37165  het pool B and HET_AV ND, slow_ypd_het 'no' on an ND value

so the strain store holds 4 + 8 + 8 + 6 = 26 records. The synthetic ``TagData.txt``
has three tag rows (two of YAL001C, one of YOR202W) and holds 3 + 1 + 6 = 10 records.
The real-release counts and named values are asserted by the ``data`` tests at the end,
which read the raw mirror.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.media import SD, YPD_LIQUID
from torchcell.datamodels.schema import (
    AssayType,
    BarcodedKanMxDeletionPerturbation,
    Genotype,
    HeterozygousDeletionPerturbation,
    MeasurementType,
    PreCultureSource,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    StrainEnvironmentResponseExperiment,
    StrainEnvironmentResponseExperimentReference,
)
from torchcell.datamodels.strain_background import BRACHMANN_1998, GIAEVER_2002
from torchcell.datasets.scerevisiae import deutschbauer2005 as m
from torchcell.verification.sourced import ProvenanceGapReason

ORF_ROWS = [
    "YAL001C  \tTFC3      \ttranscription\tfactor\tcomplex\tYES\t1.006\t1.007\t1.006\tno"
    "\tND\tND\tND\tEssential\t1.007\tno\tND\tEssential",
    "YOR202W  \this3      \thistidine biosynthesis\t\t\tNO\t0.953\t0.928\t0.941\tyes"
    "\t0.976\t0.991\t0.983\tno\t1.013\tyes\t0.837\tYES",
    "YML009c  \tMRPL39    \tprotein biosynthesis\t\t\tNO\t1.016\t1.010\t1.013\tno"
    "\t1.007\t1.012\t1.010\tyes\t0.994\tno\t1.014\tNO",
    "YKL134C  \t37165\tiron ion homeostasis*\t\t\tYES23NOYES899\t1.014\tND\tND\tno"
    "\t0.802\t0.795\t0.799\tyes\t1.009\tno\t0.819\tYES",
]
TAG_ROWS = [
    "84_13\tYAL001C\tTFC3      \tuptag\tantisense\tyes\t0.999\t0.802\t0.999\t0.888"
    "\tND\tND\tND\tND\t1.002\t0.959\tND\tND",
    "84_15\tYAL001C\tTFC3      \tuptag\tsense\tyes\t1.013\t0.058\tND\tND"
    "\tND\tND\tND\tND\tND\tND\tND\tND",
    "77_157\tYOR202W\this3      \tdowntag\tantisense\tno\t0.942\t1.175E-08\t0.921"
    "\t3.916E-06\t0.971\t0.342\t0.739\t0\t1.016\t0.661\t0.842\t6.343E-06",
]


def _table(header: tuple[str, ...], rows: list[str]) -> str:
    return "\t".join(header) + "\n" + "\n".join(rows) + "\n"


def _write_raw(root: Path, name: str, text: str) -> None:
    raw = root / "raw"
    raw.mkdir(parents=True)
    (raw / name).write_text(text)


@pytest.fixture
def strain(tmp_path: Path) -> m.FitnessDeutschbauer2005Dataset:
    root = tmp_path / "strain"
    _write_raw(root, m.ORF_FILENAME, _table(m.ORF_HEADER, ORF_ROWS))
    return m.FitnessDeutschbauer2005Dataset(root=str(root))


@pytest.fixture
def tag(tmp_path: Path) -> m.TagFitnessDeutschbauer2005Dataset:
    root = tmp_path / "tag"
    _write_raw(root, m.TAG_FILENAME, _table(m.TAG_HEADER, TAG_ROWS))
    return m.TagFitnessDeutschbauer2005Dataset(root=str(root))


def _experiment(
    dataset: m._Deutschbauer2005Base, i: int
) -> StrainEnvironmentResponseExperiment:
    return StrainEnvironmentResponseExperiment.model_validate(dataset[i]["experiment"])


def _reference(
    dataset: m._Deutschbauer2005Base, i: int
) -> StrainEnvironmentResponseExperimentReference:
    return StrainEnvironmentResponseExperimentReference.model_validate(
        dataset[i]["reference"]
    )


def _perturbation(experiment: StrainEnvironmentResponseExperiment) -> object:
    genotype = experiment.genotype
    assert isinstance(genotype, Genotype)
    assert len(genotype.perturbations) == 1
    return genotype.perturbations[0]


def _summary(
    dataset: m._Deutschbauer2005Base,
) -> list[tuple[str, str, str, float | None, str | None, str | None]]:
    out = []
    for i in range(len(dataset)):
        experiment = _experiment(dataset, i)
        perturbation = _perturbation(experiment)
        phenotype = experiment.phenotype
        out.append(
            (
                getattr(perturbation, "systematic_gene_name"),
                type(perturbation).__name__,
                str(phenotype.screen_id),
                phenotype.environment_response,
                phenotype.category_label,
                phenotype.replicate_id,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# The screens and the sourced constants
# --------------------------------------------------------------------------- #
def test_screens_name_every_released_fitness_column_with_its_replicate_count() -> None:
    assert [
        (s.column, s.arm, s.medium, s.pools, s.n_samples, s.call_column)
        for s in m.STRAIN_SCREENS
    ] == [
        ("het_ypd_A", "het", "ypd", ("A",), 6, None),
        ("het_ypd_B", "het", "ypd", ("B",), 6, None),
        ("HET_AV", "het", "ypd", ("A", "B"), 12, "slow_ypd_het"),
        ("hom_ypd_C", "hom", "ypd", ("C",), 6, None),
        ("hom_ypd_D", "hom", "ypd", ("D",), 6, None),
        ("HOM_AV", "hom", "ypd", ("C", "D"), 12, "slow_ypd_hom"),
        ("het_mm_B", "het", "mm", ("B",), 2, "slow_mm_het"),
        ("hom_mm_D", "hom", "mm", ("D",), 2, "slow_mm_hom"),
    ]
    assert [
        (s.column, s.prob_column, s.arm, s.medium, s.n_samples) for s in m.TAG_SCREENS
    ] == [
        ("ypd_HET_poolA_fit", "ypd_HET_poolA_prob", "het", "ypd", 6),
        ("ypd_HET_poolB_fit", "ypd_HET_poolB_prob", "het", "ypd", 6),
        ("ypd_HOM_poolC_fit", "ypd_HOM_poolC_prob", "hom", "ypd", 6),
        ("ypd_HOM_poolD_fit", "ypd_HOM_poolD_prob", "hom", "ypd", 6),
        ("mm_HET_poolB_fit", "mm_HET_poolB_prob", "het", "mm", 2),
        ("mm_HOM_poolD_fit", "mm_HOM_poolD_prob", "hom", "mm", 2),
    ]
    for spec in (*m.STRAIN_SCREENS, *m.TAG_SCREENS):
        header = m.ORF_HEADER if spec.prob_column is None else m.TAG_HEADER
        assert spec.column in header
        assert spec.prob_column is None or spec.prob_column in header
        assert spec.call_column is None or spec.call_column in header


def test_every_sourced_value_is_pinned_to_the_article_or_a_readme() -> None:
    pins = {
        m.PAPER_MD: m.PAPER_MD_SHA256,
        m.ORF_README_REL: m.ORF_README_SHA256,
        m.TAG_README_REL: m.TAG_README_SHA256,
    }
    assert len(m.SOURCED_VALUES) == 23
    for sourced in m.SOURCED_VALUES.values():
        assert sourced.provenance.citation_key == m.CITATION_KEY
        assert sourced.provenance.sha256 == pins[sourced.provenance.source_uri]
    assert (m.YPD_REPLICATES, m.MM_REPLICATES) == (6, 2)
    assert m.DURATION_GENERATIONS == 20.0
    assert m.REFERENCE_FITNESS == 1.0
    assert m.SOURCED_VALUES["ypd_replicates"].quote == (
        "each experiment was replicated 6 times per pool across 5 time points"
    )


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
def test_read_table_strips_padding_and_keeps_every_cell(tmp_path: Path) -> None:
    path = tmp_path / m.ORF_FILENAME
    path.write_text(_table(m.ORF_HEADER, ORF_ROWS))
    rows = m.read_table(path, m.ORF_HEADER)
    assert len(rows) == 4
    assert rows[0]["orf"] == "YAL001C"
    assert rows[0]["gene"] == "TFC3"
    assert rows[2]["orf"] == "YML009c"
    assert rows[3]["gene"] == "37165"
    assert rows[3]["essential"] == "YES23NOYES899"
    assert rows[1]["go_function"] == ""
    assert rows[1]["hom_mm_D"] == "0.837"


def test_read_table_refuses_another_header_and_a_short_row(tmp_path: Path) -> None:
    path = tmp_path / "t.txt"
    path.write_text(_table(m.TAG_HEADER, TAG_ROWS))
    with pytest.raises(ValueError, match="is not the released"):
        m.read_table(path, m.ORF_HEADER)
    path.write_text(_table(m.ORF_HEADER, [*ORF_ROWS, "YAL002W\tVPS8\t1.0"]))
    with pytest.raises(ValueError, match="line 6: 3 cells, expected 18"):
        m.read_table(path, m.ORF_HEADER)


def test_released_number_reads_nd_as_no_measurement() -> None:
    assert m.released_number("ND", "HET_AV") is None
    assert m.released_number("0.941", "HET_AV") == 0.941
    assert m.released_number("1.175E-08", "p") == 1.175e-08
    assert m.released_number("0", "p") == 0.0
    with pytest.raises(ValueError, match="non-finite released value 'nan'"):
        m.released_number("nan", "HET_AV")
    with pytest.raises(ValueError):
        m.released_number("", "HET_AV")


def test_cell_accounting_splits_values_from_nd_and_calls_by_value(
    tmp_path: Path,
) -> None:
    path = tmp_path / m.ORF_FILENAME
    path.write_text(_table(m.ORF_HEADER, ORF_ROWS))
    ledger = m.cell_accounting(m.read_table(path, m.ORF_HEADER), m.STRAIN_SCREENS)
    assert [(c.column, c.n_values, c.n_not_determined) for c in ledger] == [
        ("het_ypd_A", 4, 0),
        ("het_ypd_B", 3, 1),
        ("HET_AV", 3, 1),
        ("hom_ypd_C", 3, 1),
        ("hom_ypd_D", 3, 1),
        ("HOM_AV", 3, 1),
        ("het_mm_B", 4, 0),
        ("hom_mm_D", 3, 1),
    ]
    by_column = {c.column: c for c in ledger}
    assert by_column["HET_AV"].calls_with_value == {"no": 2, "yes": 1}
    assert by_column["HET_AV"].calls_without_value == {"no": 1}
    assert by_column["HOM_AV"].calls_with_value == {"no": 1, "yes": 2}
    assert by_column["HOM_AV"].calls_without_value == {"Essential": 1}
    assert by_column["hom_mm_D"].calls_with_value == {"NO": 1, "YES": 2}
    assert by_column["het_ypd_A"].calls_with_value == {}


# --------------------------------------------------------------------------- #
# Background, genotype, environment, phenotype
# --------------------------------------------------------------------------- #
def test_background_is_a_diploid_with_every_allele_pending_brachmann() -> None:
    background = m.deutschbauer_background()
    assert background.name == "BY4743"
    assert background.ploidy == "diploid"
    assert background.reference_strain == "S288C"
    assert background.mating_type is None
    assert background.parents is None
    assert sorted(g.field for g in background.provenance_gaps) == [
        "construction",
        "mating_type",
        "parents",
    ]
    assert background.provenance is not None
    assert [s.quote for s in background.provenance] == [
        m.QUOTE_BACKGROUND,
        m.QUOTE_DIPLOID,
        m.QUOTE_POOL_DEFERRAL,
    ]
    assert m.marker_loci(background) == frozenset(
        {"YOR202W", "YCL018W", "YBR115C", "YLR303W", "YEL021W"}
    )
    for allele in background.alleles:
        assert [g.resolve_with for g in allele.provenance_gaps] == [BRACHMANN_1998]


def test_a_systematic_orf_is_a_placed_deletion_of_its_arm() -> None:
    markers = m.marker_loci(m.deutschbauer_background())
    het = m.strain_perturbation("het", "YAL001C", "TFC3", markers)
    assert isinstance(het, HeterozygousDeletionPerturbation)
    assert (het.systematic_gene_name, het.perturbed_gene_name) == ("YAL001C", "TFC3")
    assert het.cassette == "kanMX4"
    assert het.collection == "heterozygous deletion collection"
    assert [g.field for g in het.provenance_gaps] == ["barcode", "downtag_barcode"]
    assert [g.resolve_with for g in het.provenance_gaps] == [GIAEVER_2002] * 2
    hom = m.strain_perturbation("hom", "YAL001C", "TFC3", markers)
    assert isinstance(hom, BarcodedKanMxDeletionPerturbation)
    assert hom.collection == "homozygous deletion collection"
    assert [g.field for g in hom.provenance_gaps] == ["barcode", "downtag_barcode"]


def test_a_marker_locus_gaps_what_the_cassette_replaced() -> None:
    markers = m.marker_loci(m.deutschbauer_background())
    het = m.strain_perturbation("het", "YOR202W", "his3", markers)
    assert isinstance(het, HeterozygousDeletionPerturbation)
    assert [g.field for g in het.provenance_gaps] == [
        "barcode",
        "downtag_barcode",
        "replaced_allele",
    ]
    hom = m.strain_perturbation("hom", "YOR202W", "his3", markers)
    assert isinstance(hom, BarcodedKanMxDeletionPerturbation)
    assert [g.field for g in hom.provenance_gaps] == [
        "barcode",
        "downtag_barcode",
        "constructed_orf",
    ]


@pytest.mark.parametrize(
    ("arm", "kind"),
    [("het", ReleasedKind.heterozygous_deletion), ("hom", ReleasedKind.deletion)],
)
def test_an_orf_outside_the_systematic_form_is_stored_as_released(
    arm: m.Arm, kind: ReleasedKind
) -> None:
    perturbation = m.strain_perturbation(arm, "YML009c", "MRPL39", frozenset())
    assert isinstance(perturbation, ReleasedIdentifierPerturbation)
    assert perturbation.systematic_gene_name == "YML009c"
    assert perturbation.perturbed_gene_name == "MRPL39"
    assert perturbation.released_kind is kind
    assert perturbation.identifier_kind == (
        "systematic S. cerevisiae open reading frame designation"
    )
    assert perturbation.gene_namespace == "scerevisiae_s288c_sgd_systematic"
    assert perturbation.cassette is None


def test_environment_states_the_culture_and_gaps_what_the_paper_omits() -> None:
    ypd = m.build_environment("ypd")
    assert ypd.media.base_medium == YPD_LIQUID.base_medium
    assert ypd.media.components == YPD_LIQUID.components
    assert ypd.media.provenance[-1].quote == m.QUOTE_MEDIA
    assert ypd.temperature is None
    assert ypd.aerobicity is None
    assert sorted(g.field for g in ypd.provenance_gaps) == ["aerobicity", "temperature"]
    assert {g.reason for g in ypd.provenance_gaps} == {
        ProvenanceGapReason.deferred_pending_source_review
    }
    assert ypd.duration_generations == 20.0
    assert ypd.auxotroph_supplements == []
    assert ypd.culture_format is not None
    assert (
        ypd.culture_format.vessel,
        ypd.culture_format.working_volume_ul,
        ypd.culture_format.inoculum_od600,
    ) == ("48-well microplate", 700.0, 0.0625)
    assert ypd.pre_culture is not None
    assert ypd.pre_culture.source is PreCultureSource.frozen_stock
    mm = m.build_environment("mm")
    assert mm.media.components == SD.components
    assert mm.auxotroph_supplements is not None
    assert [c.compound.name for c in mm.auxotroph_supplements] == [
        "L-histidine",
        "L-leucine",
        "uracil",
    ]
    assert [c.concentration for c in mm.auxotroph_supplements] == [None, None, None]
    assert mm != ypd


def test_phenotype_carries_the_value_its_test_and_the_released_call() -> None:
    spec = m.STRAIN_SCREENS[2]
    phenotype = m.build_phenotype(spec, 0.941, m.STRAIN_UNITS, call="yes")
    assert phenotype.measurement_type is MeasurementType.relative_growth_rate
    assert phenotype.assay_type is AssayType.pooled_competitive_growth_barcode
    assert phenotype.environment_response == 0.941
    assert (phenotype.category, phenotype.category_label) == (
        ResponseCategory.sensitive,
        "yes",
    )
    assert (phenotype.n_samples, phenotype.sample_unit) == (
        12,
        SampleUnit.biological_replicate,
    )
    assert phenotype.screen_id == "HET_AV"
    assert phenotype.replicate_id is None
    assert phenotype.environment_response_p_value is None
    assert phenotype.environment_response_se is None
    assert sorted(g.field for g in phenotype.provenance_gaps) == [
        "environment_response_uncertainty",
        "environment_response_uncertainty_type",
    ]
    assert m.build_phenotype(spec, 1.0, "u", call="NO").category is (
        ResponseCategory.no_change
    )
    plain = m.build_phenotype(m.STRAIN_SCREENS[0], 1.0, "u")
    assert (plain.category, plain.category_label) == (None, None)
    tag = m.build_phenotype(
        m.TAG_SCREENS[0], 0.942, m.TAG_UNITS, p_value=0.0, replicate_id="84_13:u:s"
    )
    assert tag.environment_response_p_value == 0.0
    assert tag.replicate_id == "84_13:u:s"
    assert tag.n_samples == 6
    with pytest.raises(KeyError, match="Essential"):
        m.build_phenotype(spec, 1.0, "u", call=m.ESSENTIAL_TOKEN)


def test_a_fitness_value_with_no_probability_beside_it_is_refused() -> None:
    row = dict(zip(m.TAG_HEADER, TAG_ROWS[0].split("\t"), strict=True))
    row["ypd_HET_poolA_prob"] = "ND"
    records = m.iter_records(
        "x", [row], m.TAG_SCREENS, m.TAG_UNITS, m.deutschbauer_background()
    )
    with pytest.raises(ValueError, match="a fitness value with no probability"):
        list(records)


# --------------------------------------------------------------------------- #
# The strain-level store
# --------------------------------------------------------------------------- #
def test_strain_store_holds_one_record_per_numeric_cell(
    strain: m.FitnessDeutschbauer2005Dataset,
) -> None:
    het, hom, released = (
        "HeterozygousDeletionPerturbation",
        "BarcodedKanMxDeletionPerturbation",
        "ReleasedIdentifierPerturbation",
    )
    assert len(strain) == 26
    assert _summary(strain) == [
        ("YAL001C", het, "het_ypd_A", 1.006, None, None),
        ("YAL001C", het, "het_ypd_B", 1.007, None, None),
        ("YAL001C", het, "HET_AV", 1.006, "no", None),
        ("YAL001C", het, "het_mm_B", 1.007, "no", None),
        ("YOR202W", het, "het_ypd_A", 0.953, None, None),
        ("YOR202W", het, "het_ypd_B", 0.928, None, None),
        ("YOR202W", het, "HET_AV", 0.941, "yes", None),
        ("YOR202W", hom, "hom_ypd_C", 0.976, None, None),
        ("YOR202W", hom, "hom_ypd_D", 0.991, None, None),
        ("YOR202W", hom, "HOM_AV", 0.983, "no", None),
        ("YOR202W", het, "het_mm_B", 1.013, "yes", None),
        ("YOR202W", hom, "hom_mm_D", 0.837, "YES", None),
        ("YML009c", released, "het_ypd_A", 1.016, None, None),
        ("YML009c", released, "het_ypd_B", 1.010, None, None),
        ("YML009c", released, "HET_AV", 1.013, "no", None),
        ("YML009c", released, "hom_ypd_C", 1.007, None, None),
        ("YML009c", released, "hom_ypd_D", 1.012, None, None),
        ("YML009c", released, "HOM_AV", 1.010, "yes", None),
        ("YML009c", released, "het_mm_B", 0.994, "no", None),
        ("YML009c", released, "hom_mm_D", 1.014, "NO", None),
        ("YKL134C", het, "het_ypd_A", 1.014, None, None),
        ("YKL134C", hom, "hom_ypd_C", 0.802, None, None),
        ("YKL134C", hom, "hom_ypd_D", 0.795, None, None),
        ("YKL134C", hom, "HOM_AV", 0.799, "yes", None),
        ("YKL134C", het, "het_mm_B", 1.009, "no", None),
        ("YKL134C", hom, "hom_mm_D", 0.819, "YES", None),
    ]


def test_strain_record_fields_and_reference(
    strain: m.FitnessDeutschbauer2005Dataset,
) -> None:
    experiment = _experiment(strain, 6)
    perturbation = _perturbation(experiment)
    assert isinstance(perturbation, HeterozygousDeletionPerturbation)
    assert perturbation.perturbed_gene_name == "his3"
    assert experiment.dataset_name == "FitnessDeutschbauer2005Dataset"
    assert experiment.phenotype.category is ResponseCategory.sensitive
    assert experiment.phenotype.n_samples == 12
    assert experiment.phenotype.units == m.STRAIN_UNITS
    assert experiment.environment == m.build_environment("ypd")
    reference = _reference(strain, 6)
    assert reference.genome_reference.strain == "BY4743"
    assert reference.genome_reference.ploidy == "diploid"
    assert reference.environment_reference == experiment.environment
    assert reference.phenotype_reference.environment_response == 1.0
    assert reference.phenotype_reference.screen_id == "HET_AV"
    assert reference.phenotype_reference.n_samples == 12
    assert reference.phenotype_reference.category is None
    minimal = _experiment(strain, 11)
    assert minimal.phenotype.screen_id == "hom_mm_D"
    assert minimal.phenotype.n_samples == 2
    assert minimal.environment == m.build_environment("mm")
    assert _reference(strain, 11).environment_reference == minimal.environment
    essential_hom_call = [row for row in _summary(strain) if row[0] == "YAL001C"]
    assert [row[2] for row in essential_hom_call] == [
        "het_ypd_A",
        "het_ypd_B",
        "HET_AV",
        "het_mm_B",
    ]


def test_strain_cell_accounting_ledger(
    strain: m.FitnessDeutschbauer2005Dataset,
) -> None:
    report = json.loads(
        (Path(strain.root) / "preprocess" / "cell_accounting.json").read_text()
    )
    assert report["file"] == "OrfGeneData.txt"
    assert report["sha256"] == m.ORF_SHA256
    assert report["released_rows"] == 4
    assert report["numeric_fitness_cells"] == 26
    assert report["not_determined_cells"] == 6
    assert report["records_stored"] == 26
    assert report["columns"][2] == {
        "column": "HET_AV",
        "n_values": 3,
        "n_not_determined": 1,
        "calls_with_value": {"no": 2, "yes": 1},
        "calls_without_value": {"no": 1},
    }


# --------------------------------------------------------------------------- #
# The tag-level store
# --------------------------------------------------------------------------- #
def test_tag_store_holds_one_record_per_numeric_tag_cell(
    tag: m.TagFitnessDeutschbauer2005Dataset,
) -> None:
    het, hom = ("HeterozygousDeletionPerturbation", "BarcodedKanMxDeletionPerturbation")
    assert len(tag) == 10
    assert _summary(tag) == [
        ("YAL001C", het, "ypd_HET_poolA_fit", 0.999, None, "84_13:uptag:antisense"),
        ("YAL001C", het, "ypd_HET_poolB_fit", 0.999, None, "84_13:uptag:antisense"),
        ("YAL001C", het, "mm_HET_poolB_fit", 1.002, None, "84_13:uptag:antisense"),
        ("YAL001C", het, "ypd_HET_poolA_fit", 1.013, None, "84_15:uptag:sense"),
        ("YOR202W", het, "ypd_HET_poolA_fit", 0.942, None, "77_157:downtag:antisense"),
        ("YOR202W", het, "ypd_HET_poolB_fit", 0.921, None, "77_157:downtag:antisense"),
        ("YOR202W", hom, "ypd_HOM_poolC_fit", 0.971, None, "77_157:downtag:antisense"),
        ("YOR202W", hom, "ypd_HOM_poolD_fit", 0.739, None, "77_157:downtag:antisense"),
        ("YOR202W", het, "mm_HET_poolB_fit", 1.016, None, "77_157:downtag:antisense"),
        ("YOR202W", hom, "mm_HOM_poolD_fit", 0.842, None, "77_157:downtag:antisense"),
    ]
    assert [
        _experiment(tag, i).phenotype.environment_response_p_value
        for i in range(len(tag))
    ] == [
        0.802,
        0.888,
        0.959,
        0.058,
        1.175e-08,
        3.916e-06,
        0.342,
        0.0,
        0.661,
        6.343e-06,
    ]
    experiment = _experiment(tag, 7)
    assert experiment.phenotype.units == m.TAG_UNITS
    assert experiment.phenotype.n_samples == 6
    assert experiment.phenotype.category is None
    reference = _reference(tag, 7)
    assert reference.phenotype_reference.screen_id == "ypd_HOM_poolD_fit"
    assert reference.phenotype_reference.environment_response == 1.0
    assert reference.phenotype_reference.replicate_id is None
    report = json.loads(
        (Path(tag.root) / "preprocess" / "cell_accounting.json").read_text()
    )
    assert (report["released_rows"], report["records_stored"]) == (3, 10)
    assert report["not_determined_cells"] == 8


def test_create_experiment_is_not_the_build_path(
    tag: m.TagFitnessDeutschbauer2005Dataset,
) -> None:
    assert tag.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError, match="see iter_records"):
        tag.create_experiment()
    assert tag.experiment_class is StrainEnvironmentResponseExperiment
    assert tag.reference_class is StrainEnvironmentResponseExperimentReference
    assert m.TagFitnessDeutschbauer2005Dataset.organism == "scerevisiae"
    assert m.FitnessDeutschbauer2005Dataset.organism == "scerevisiae"


# --------------------------------------------------------------------------- #
# download(): the mirror, the manifest and the pin
# --------------------------------------------------------------------------- #
def _mirror(data_root: Path, text: str, recorded: str) -> None:
    mirror = m.raw_mirror_dir(str(data_root))
    (mirror / "data").mkdir(parents=True)
    (mirror / m.ORF_REL).write_text(text)
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": m.CITATION_KEY,
                "files": [
                    {
                        "path": m.ORF_REL,
                        "role": "raw_data",
                        "bytes": len(text),
                        "sha256": recorded,
                    }
                ],
            }
        )
    )


def test_download_links_the_mirror_table_and_the_build_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    text = _table(m.ORF_HEADER, ORF_ROWS)
    digest = hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setattr(m.FitnessDeutschbauer2005Dataset, "_sha256", digest)
    _mirror(data_root, text, digest)
    dataset = m.FitnessDeutschbauer2005Dataset(root=str(tmp_path / "built"))
    linked = Path(dataset.raw_dir) / m.ORF_FILENAME
    assert os.path.realpath(linked) == str(m.raw_mirror_dir(str(data_root)) / m.ORF_REL)
    assert len(dataset) == 26
    manifest = m.load_manifest(str(data_root))
    assert m.manifest_sha256(manifest, m.ORF_REL) == digest
    with pytest.raises(KeyError, match="data/TagData.txt is not in"):
        m.manifest_sha256(manifest, m.TAG_REL)


def test_download_refuses_a_manifest_off_the_pin_and_a_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    text = _table(m.ORF_HEADER, ORF_ROWS)
    _mirror(data_root, text, "0" * 64)
    dataset = m.FitnessDeutschbauer2005Dataset.__new__(m.FitnessDeutschbauer2005Dataset)
    dataset.root = str(tmp_path / "built")
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()
    digest = hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setattr(m.FitnessDeutschbauer2005Dataset, "_sha256", digest)
    _mirror_dir = m.raw_mirror_dir(str(data_root))
    (_mirror_dir / "manifest.json").write_text(
        (_mirror_dir / "manifest.json").read_text().replace("0" * 64, digest)
    )
    (_mirror_dir / m.ORF_REL).rename(_mirror_dir / "data" / "moved.txt")
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        dataset.download()


# --------------------------------------------------------------------------- #
# The real release (raw mirror): exact counts and named values
# --------------------------------------------------------------------------- #
def _real(name: str) -> Path:
    return m.raw_mirror_dir() / "data" / name


@pytest.mark.data
def test_real_release_counts_every_cell() -> None:
    orf = m.read_table(_real(m.ORF_FILENAME), m.ORF_HEADER)
    tags = m.read_table(_real(m.TAG_FILENAME), m.TAG_HEADER)
    assert (len(orf), len(tags)) == (5922, 23578)
    strain = m.cell_accounting(orf, m.STRAIN_SCREENS)
    assert {c.column: c.n_values for c in strain} == {
        "het_ypd_A": 5755,
        "het_ypd_B": 5691,
        "HET_AV": 5777,
        "hom_ypd_C": 4682,
        "hom_ypd_D": 4679,
        "HOM_AV": 4735,
        "het_mm_B": 5672,
        "hom_mm_D": 4674,
    }
    assert sum(c.n_values for c in strain) == 41665
    assert sum(c.n_not_determined for c in strain) == 5711
    by_column = {c.column: c for c in strain}
    assert by_column["HET_AV"].calls_with_value == {"no": 5593, "yes": 184}
    assert by_column["HET_AV"].calls_without_value == {"no": 145}
    assert by_column["HOM_AV"].calls_with_value == {"no": 3847, "yes": 888}
    assert by_column["HOM_AV"].calls_without_value == {"Essential": 1102, "no": 85}
    assert by_column["het_mm_B"].calls_with_value == {"no": 5601, "yes": 71}
    assert by_column["hom_mm_D"].calls_with_value == {"NO": 3718, "YES": 956}
    tag = m.cell_accounting(tags, m.TAG_SCREENS)
    assert {c.column: c.n_values for c in tag} == {
        "ypd_HET_poolA_fit": 19051,
        "ypd_HET_poolB_fit": 18193,
        "ypd_HOM_poolC_fit": 17339,
        "ypd_HOM_poolD_fit": 16528,
        "mm_HET_poolB_fit": 18193,
        "mm_HOM_poolD_fit": 16528,
    }
    assert sum(c.n_values for c in tag) == 105832


@pytest.mark.data
def test_real_release_named_records_and_quotes() -> None:
    background = m.deutschbauer_background()
    orf = m.read_table(_real(m.ORF_FILENAME), m.ORF_HEADER)
    vps8 = [row for row in orf if row["orf"] == "YAL002W"]
    records = list(
        m.iter_records("x", vps8, m.STRAIN_SCREENS, m.STRAIN_UNITS, background)
    )
    assert [
        (column, e.phenotype.environment_response, e.phenotype.category_label)
        for e, column in records
    ] == [
        ("het_ypd_A", 0.953, None),
        ("het_ypd_B", 0.928, None),
        ("HET_AV", 0.941, "no"),
        ("hom_ypd_C", 0.976, None),
        ("hom_ypd_D", 0.991, None),
        ("HOM_AV", 0.983, "no"),
        ("het_mm_B", 1.013, "no"),
        ("hom_mm_D", 0.837, "YES"),
    ]
    odd = sorted(
        row["orf"]
        for row in orf
        if isinstance(
            m.strain_perturbation("het", row["orf"], row["gene"], frozenset()),
            ReleasedIdentifierPerturbation,
        )
    )
    assert odd == ["YAL034W-a", "YML009c", "YMR169c", "YMR174c", "YMR175w"]
    tags = m.read_table(_real(m.TAG_FILENAME), m.TAG_HEADER)
    assert len({m.tag_replicate_id(row) for row in tags}) == 23578
    first = next(
        m.iter_records("x", tags[2:3], m.TAG_SCREENS, m.TAG_UNITS, background)
    )[0]
    assert first.phenotype.replicate_id == "83_13:uptag:antisense"
    assert first.phenotype.environment_response == 0.942
    assert first.phenotype.environment_response_p_value == 1.175e-08
    library = Path(os.environ["DATA_ROOT"]) / "torchcell-library" / m.CITATION_KEY
    for sourced in m.SOURCED_VALUES.values():
        uri = sourced.provenance.source_uri
        path = (library if uri == m.PAPER_MD else m.raw_mirror_dir()) / uri
        payload = path.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == sourced.provenance.sha256
        assert sourced.quote in payload.decode()
