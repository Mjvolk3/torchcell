# tests/torchcell/datasets/scerevisiae/test_gasch2001
# [[tests.torchcell.datasets.scerevisiae.test_gasch2001]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_gasch2001
"""Gasch 2001 loader, built end to end on a synthetic Cluster table.

The synthetic table has the release's own layout: ``YORF, NAME, GWEIGHT``, the 52
array labels verbatim with the 12 unnamed spacer columns in the release's positions,
an ``EWEIGHT`` row, and three ORF rows. Array ``j`` (0-based, release order) of ORF
row ``i`` holds ``(i + 1) / 10 + j / 100``, except that the first array leaves
``Q0010`` blank and the second prints ``0`` for ``YAL001C``: 155 values, 146 on the 49
mRNA arrays and 9 on the 3 genomic DNA arrays.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from torchcell.data import ManifestPinMismatchError, Organism, RawSha256MismatchError
from torchcell.datamodels import schema as s
from torchcell.datasets.scerevisiae import gasch2001 as m
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.report import Level, Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

ORFS = ("YAL001C", "YBR136W", "Q0010")
#: Arrays per group of the release, each followed by one spacer (two after the crt1
#: pair), which is where the 12 unnamed columns sit.
GROUPS = (7, 7, 3, 8, 4, 8, 3, 3, 3, 3, 2, 1)
SYNTHETIC_COUNTS: dict[str, Any] = {
    "N_RELEASED_ORFS": 3,
    "N_RELEASED_VALUES": 155,
    "STORES": {
        m.EXPRESSION_STORE: ("mrna", "expression_log2_ratio", 49, 146),
        m.GENOMIC_DNA_STORE: ("genomic_dna", "dna_log2_ratio", 3, 9),
    },
}


def _cell(i: int, j: int) -> str:
    if (i, j) == (2, 0):
        return ""
    if (i, j) == (0, 1):
        return "0"
    return f"{(i + 1) / 10 + j / 100:.2f}"


def _value(i: int, j: int) -> float:
    return float(_cell(i, j))


def _table_rows() -> list[list[str]]:
    header = list(m.LEADING_COLUMNS)
    eweight = [m.EWEIGHT_LABEL, "", ""]
    body = [[orf, f"{orf}   NAME{i}", "1"] for i, orf in enumerate(ORFS)]
    j = 0
    for position, size in enumerate(GROUPS):
        for _ in range(size):
            header.append(m.ARRAY_COLUMNS[j])
            eweight.append("1")
            for i, row in enumerate(body):
                row.append(_cell(i, j))
            j += 1
        n_spacers = {len(GROUPS) - 1: 0, len(GROUPS) - 2: 2}.get(position, 1)
        for _ in range(n_spacers):
            header.append("")
            eweight.append("")
            for row in body:
                row.append("0")
    return [header, eweight, *body]


def _cdt(rows: list[list[str]] | None = None) -> bytes:
    lines = ["\t".join(row) for row in (rows or _table_rows())]
    return ("\n".join(lines) + "\n").encode(m.RAW_ENCODING)


_PAGE = b"<html>The data represent normalized log2 values</html>"


def _write_raw(raw: Path, cdt: bytes | None = None) -> None:
    raw.mkdir(parents=True)
    (raw / m.CDT_NAME).write_bytes(cdt or _cdt())
    (raw / m.DATA_PAGE_NAME).write_bytes(_PAGE)


def _table(tmp_path: Path, rows: list[list[str]] | None = None) -> m.ReleasedTable:
    path = tmp_path / "table.cdt"
    path.write_bytes(_cdt(rows))
    return m.parse_release(path)


@pytest.fixture
def shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic release's counts in place of the real release's."""
    for name, value in SYNTHETIC_COUNTS.items():
        monkeypatch.setattr(m, name, value)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data_root"
    root.mkdir()
    monkeypatch.setenv("DATA_ROOT", str(root))
    return root


@pytest.fixture
def expression(
    data_root: Path, tmp_path: Path, shape: None
) -> m.MicroarrayRatioGasch2001Dataset:
    root = tmp_path / m.EXPRESSION_STORE
    _write_raw(root / "raw")
    return m.MicroarrayRatioGasch2001Dataset(root=str(root))


@pytest.fixture
def genomic_dna(
    data_root: Path, tmp_path: Path, shape: None
) -> m.GenomicDnaRatioGasch2001Dataset:
    root = tmp_path / m.GENOMIC_DNA_STORE
    _write_raw(root / "raw")
    return m.GenomicDnaRatioGasch2001Dataset(root=str(root))


def _column(label: str) -> int:
    return m.ARRAY_COLUMNS.index(label)


def _array(label: str) -> m.ArraySpec:
    return m.ARRAYS[_column(label)]


# --------------------------------------------------------------------------- #
# the 52 released arrays
# --------------------------------------------------------------------------- #
def test_the_array_list_is_the_release_s_52_columns() -> None:
    assert len(m.ARRAYS) == m.N_RELEASED_ARRAYS == 52
    assert len(set(m.ARRAY_COLUMNS)) == 52
    assert sum(a.analyte == "mrna" for a in m.ARRAYS) == m.N_EXPRESSION_ARRAYS == 49
    assert (
        sum(a.analyte == "genomic_dna" for a in m.ARRAYS) == m.N_GENOMIC_DNA_ARRAYS == 3
    )
    assert m.N_EXPRESSION_VALUES + m.N_GENOMIC_DNA_VALUES == m.N_RELEASED_VALUES
    assert m.ARRAY_COLUMNS[0] == "DES460 + 0.02% MMS - 5 min"
    assert m.ARRAY_COLUMNS[3] == "DES460 + 0.2% MMS - 45 min"
    assert m.ARRAY_COLUMNS[14] == "dun1- + 0.02% MMs - 30 min"
    assert m.ARRAY_COLUMNS[-1] == "pRS-ROX1 GAL media"
    assert sum(GROUPS) == 52


def test_named_arrays_carry_the_strain_treatment_and_reference_of_the_methods() -> None:
    assert _array("DES460 + 0.2% MMS - 45 min") == m.ArraySpec(
        column="DES460 + 0.2% MMS - 45 min",
        analyte="mrna",
        strain="wt",
        treatment="mms",
        minutes=45,
        basis="untreated_same_strain",
    )
    assert _array("mec1_plus_gamma_120_min") == m.ArraySpec(
        column="mec1_plus_gamma_120_min",
        analyte="mrna",
        strain="mec1",
        treatment="gamma",
        minutes=120,
        basis="untreated_asynchronous",
    )
    heat = _array("MHY1 (dun1) + heat 20 min")
    assert (heat.strain, heat.treatment, heat.minutes) == ("dun1", "heat", 20)
    crt1 = _array("MHY1 (crt1) vs CRY1 (wild type)")
    assert (crt1.strain, crt1.basis) == ("crt1", "wt")
    dna = _array("DES460 genomic DNA vs. MHY26 (dun1) genomic DNA")
    assert (dna.analyte, dna.strain, dna.basis) == (
        "genomic_dna",
        "dun1",
        "wt_genomic_dna",
    )
    counts: dict[str, int] = {}
    for array in m.ARRAYS:
        counts[array.treatment] = counts.get(array.treatment, 0) + 1
    assert counts == {
        "mms": 17,
        "gamma": 16,
        "mock": 7,
        "heat": 3,
        "none": 8,
        "galactose": 1,
    }
    assert set(m.REFERENCE_BASIS) == {a.basis for a in m.ARRAYS}


# --------------------------------------------------------------------------- #
# genotype and reference genome
# --------------------------------------------------------------------------- #
def test_wild_type_asserts_no_edit() -> None:
    assert m.genotype_for("wt") == s.Genotype(perturbations=[])
    assert m.TABLE1_ROW["wt"] is None


def test_mec1_is_the_table_1_deletion_its_rnr1_integration_and_chromosome_iv() -> None:
    deletion, integration, gain = m.genotype_for("mec1").perturbations
    assert isinstance(deletion, s.ReleasedIdentifierPerturbation)
    assert deletion.systematic_gene_name == "MEC1"
    assert deletion.released_kind is s.ReleasedKind.deletion
    assert (deletion.cassette, deletion.strain_label) == ("HIS3", "Y581")
    assert isinstance(integration, s.GeneAdditionPerturbation)
    assert integration.systematic_gene_name == "RNR1"
    assert integration.localization is s.Localization.chromosomal_integration
    assert integration.construct_name == "trp1::GAP-RNR1-TRP1"
    assert integration.integration_locus == "trp1"
    assert integration.placement is None
    assert integration.gapped_fields() == {"placement"}
    assert isinstance(gain, s.ChromosomeCopyChangeCallPerturbation)
    assert gain.systematic_gene_name == "chromosome IV:gain_1"
    assert gain.copy_change == s.ChromosomeCopyChange(chromosome=4, change=1)
    assert gain.type_statement in m.SOURCED["chromosome_iv"].quote


@pytest.mark.parametrize(
    ("strain", "gene", "marker", "label"),
    [("dun1", "DUN1", "HIS3", "Y578"), ("crt1", "CRT1", "LEU2", "Y577")],
)
def test_dun1_and_crt1_are_one_released_deletion_each(
    strain: m.Strain, gene: str, marker: str, label: str
) -> None:
    (deletion,) = m.genotype_for(strain).perturbations
    assert isinstance(deletion, s.ReleasedIdentifierPerturbation)
    assert deletion.systematic_gene_name == deletion.perturbed_gene_name == gene
    assert (deletion.cassette, deletion.strain_label) == (marker, label)
    assert gene.lower() in m.SOURCED[str(m.TABLE1_ROW[strain])].quote


def test_rox1_is_an_episomal_addition_with_a_placement_gap() -> None:
    (plasmid,) = m.genotype_for("rox1").perturbations
    assert isinstance(plasmid, s.GeneAdditionPerturbation)
    assert plasmid.systematic_gene_name == "ROX1"
    assert plasmid.localization is s.Localization.episomal_replicon
    assert plasmid.construct_name == "pTS3"
    assert plasmid.is_heterologous is False
    assert plasmid.gapped_fields() == {"placement"}
    assert str(plasmid.replicon_statement) in m.SOURCED["rox1_strains"].quote


def test_an_unknown_strain_has_no_genotype() -> None:
    with pytest.raises(KeyError, match="no genotype mapping"):
        m.genotype_for("rad53")  # type: ignore[arg-type]


def test_both_hosts_pin_the_s288c_release_under_their_own_strain_name() -> None:
    w303 = m.genome_reference_for("mec1")
    assert (w303.strain, w303.ploidy) == ("W303", "haploid")
    assert w303.assembly_set == "sgd_S288C_R64-4-1_20230830"
    assert w303.assembly_accession == "GCA_000146045.2"
    assert m.genome_reference_for("wt") == w303
    assert m.genome_reference_for("rox1").strain == "S288C"
    assert "W303-derived Y300" in m.SOURCED["w303"].quote
    assert m.SOURCED["w303"].provenance.citation_key == m.HU2001


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
def test_mms_is_a_small_molecule_at_the_methods_dose_even_on_the_mislabeled_column() -> (
    None
):
    environment = m.environment_for(_array("DES460 + 0.2% MMS - 45 min"))
    (mms,) = environment.perturbations
    assert isinstance(mms, s.SmallMoleculePerturbation)
    assert mms.concentration == s.Concentration(
        value=0.02, unit=s.ConcentrationUnit.percent
    )
    assert environment.temperature == s.Temperature(value=30.0)
    assert environment.duration_hours == 0.75
    assert environment.media.base_medium == "YPD"
    assert environment.media.provenance[-1] == m.SOURCED["ypd_growth"]
    assert environment.aerobicity is None
    assert environment.gapped_fields() == {"aerobicity"}


def test_gamma_is_a_radiation_exposure_at_room_temperature() -> None:
    environment = m.environment_for(_array("wt_plus_gamma_10_min"))
    (gamma,) = environment.perturbations
    assert isinstance(gamma, s.PhysicalExposurePerturbation)
    assert gamma.factor is s.PhysicalFactor.radiation
    assert gamma.source_description == "ionizing (gamma) radiation, 170 Gray"
    assert gamma.exposure_duration_seconds is None
    assert gamma.gapped_fields() == {"exposure_duration_seconds"}
    assert environment.temperature is None
    assert environment.gapped_fields() == {"aerobicity", "temperature"}
    assert environment.duration_hours == pytest.approx(10 / 60)


def test_mock_irradiation_carries_no_agent_and_its_time() -> None:
    environment = m.environment_for(_array("DES459 (mec1) - mock irradiation - 30 min"))
    assert environment.perturbations == []
    assert environment.temperature is None
    assert environment.duration_hours == 0.5


def test_heat_is_twenty_minutes_at_37_against_the_30_degree_sample() -> None:
    array = _array("DES459 (mec1) + heat 20 min")
    environment = m.environment_for(array)
    assert environment.temperature == s.Temperature(value=37.0)
    assert environment.duration_hours == pytest.approx(1 / 3)
    assert environment.perturbations == []
    reference = m.reference_environment_for(array)
    assert reference.temperature == s.Temperature(value=30.0)
    assert reference.duration_hours is None


def test_a_time_course_reference_is_the_untreated_culture() -> None:
    reference = m.reference_environment_for(_array("DES460 + 0.02% MMS - 5 min"))
    assert reference.perturbations == []
    assert reference.duration_hours is None
    assert reference.temperature == s.Temperature(value=30.0)
    radiation = m.reference_environment_for(_array("mec1_plus_gamma_5_min"))
    assert radiation.temperature is None
    assert radiation.perturbations == []


def test_the_untreated_radiation_sample_comparison_is_at_room_temperature() -> None:
    ir = _array("DES459 (mec1) - log phase (IR time = 0 sample)")
    mms = _array("DES459 (mec1) - log phase (MMS time = 0 sample)")
    assert m.environment_for(ir).temperature is None
    assert m.environment_for(mms).temperature == s.Temperature(value=30.0)
    assert m.environment_for(mms) == m.reference_environment_for(mms)


def test_the_rox1_array_is_four_hours_in_galactose_for_both_channels() -> None:
    array = _array("pRS-ROX1 GAL media")
    environment = m.environment_for(array)
    assert environment == m.reference_environment_for(array)
    assert environment.duration_hours == 4.0
    assert environment.temperature == s.Temperature(value=30.0)
    (galactose,) = environment.media.components
    assert galactose.role is s.MediaComponentRole.carbon_source
    assert galactose.concentration == s.Concentration(
        value=2.0, unit=s.ConcentrationUnit.percent_w_v
    )
    assert environment.media.is_synthetic is True


# --------------------------------------------------------------------------- #
# the released table
# --------------------------------------------------------------------------- #
def test_parse_release_reads_arrays_and_skips_spacers(tmp_path: Path) -> None:
    table = _table(tmp_path)
    assert table.columns == m.ARRAY_COLUMNS
    assert table.orfs == list(ORFS)
    assert table.names == [f"{orf}   NAME{i}" for i, orf in enumerate(ORFS)]
    assert table.n_spacer_columns == m.N_SPACER_COLUMNS == 12
    assert table.n_values == 155
    assert table.values[m.ARRAY_COLUMNS[0]] == {"YAL001C": 0.1, "YBR136W": 0.2}
    assert table.values[m.ARRAY_COLUMNS[1]]["YAL001C"] == 0.0
    assert table.values["pRS-ROX1 GAL media"] == {
        "YAL001C": 0.61,
        "YBR136W": 0.71,
        "Q0010": 0.81,
    }


def _edited(r: int, c: int, value: str) -> list[list[str]]:
    rows = _table_rows()
    rows[r][c] = value
    return rows


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        (_edited(0, 0, "ORF"), "unexpected header"),
        (_edited(1, 0, "WEIGHT"), "unexpected header"),
        (_edited(1, 3, "2"), "EWEIGHT row does not match"),
        (_edited(1, 10, "1"), "EWEIGHT row does not match"),
        (_edited(2, 10, "0.5"), "has a value in a spacer column"),
        ([*_table_rows()[:4], _table_rows()[4][:-1]], "has 66 cells"),
    ],
)
def test_parse_release_refuses_another_layout(
    tmp_path: Path, rows: list[list[str]], match: str
) -> None:
    with pytest.raises(RuntimeError, match=match):
        _table(tmp_path, rows)


def test_check_released_shape_accepts_the_pinned_shape_and_refuses_others(
    tmp_path: Path, shape: None
) -> None:
    table = _table(tmp_path)
    m.check_released_shape(table)
    renamed = table.model_copy(update={"columns": ["other", *table.columns[1:]]})
    with pytest.raises(RuntimeError, match="not the 52 pinned labels"):
        m.check_released_shape(renamed)
    repeated = table.model_copy(update={"orfs": ["YAL001C", "YAL001C", "Q0010"]})
    with pytest.raises(RuntimeError, match=r"3 ORF rows \(2 distinct\), not 3"):
        m.check_released_shape(repeated)
    with pytest.raises(RuntimeError, match="11 spacer columns"):
        m.check_released_shape(table.model_copy(update={"n_spacer_columns": 11}))
    fewer = {**table.values, m.ARRAY_COLUMNS[0]: {"YAL001C": 0.1}}
    with pytest.raises(RuntimeError, match="holds 154 values, not 155"):
        m.check_released_shape(table.model_copy(update={"values": fewer}))


# --------------------------------------------------------------------------- #
# the build
# --------------------------------------------------------------------------- #
def test_the_expression_store_holds_one_record_per_mrna_array(
    expression: m.MicroarrayRatioGasch2001Dataset,
) -> None:
    assert m.MicroarrayRatioGasch2001Dataset.organism is Organism.scerevisiae
    assert expression.experiment_class is s.MicroarrayExpressionRatioExperiment
    assert expression.reference_class is s.MicroarrayExpressionRatioExperimentReference
    assert len(expression) == 49
    first = expression[0]["experiment"]
    assert first["experiment_type"] == "microarray_expression_ratio"
    assert first["dataset_name"] == "MicroarrayRatioGasch2001Dataset"
    assert first["phenotype"]["expression_log2_ratio"] == {
        "YAL001C": 0.1,
        "YBR136W": 0.2,
    }
    assert first["phenotype"]["measurement_type"] == m.MEASUREMENT_TYPE
    assert first["phenotype"]["array_platform"] == m.ARRAY_PLATFORM
    assert (
        first["phenotype"]["reference_basis"]
        == m.REFERENCE_BASIS["untreated_same_strain"]
    )
    assert first["phenotype"]["n_replicates"] is None
    assert first["genotype"]["perturbations"] == []
    last = expression[48]
    j = _column("pRS-ROX1 GAL media")
    assert last["experiment"]["phenotype"]["expression_log2_ratio"] == {
        orf: _value(i, j) for i, orf in enumerate(ORFS)
    }
    assert last["experiment"]["genotype"]["perturbations"][0][
        "systematic_gene_name"
    ] == ("ROX1")
    assert last["reference"]["genome_reference"]["strain"] == "S288C"
    assert last["reference"]["phenotype_reference"]["expression_log2_ratio"] == {
        orf: 0.0 for orf in ORFS
    }
    assert last["publication"]["doi"] == "10.1091/mbc.12.10.2987"
    # the mec1 arrays carry the three edits of the Table 1 strain
    mec1 = expression[7]["experiment"]
    assert [p["perturbation_type"] for p in mec1["genotype"]["perturbations"]] == [
        "released_identifier",
        "gene_addition",
        "chromosome_copy_change_call",
    ]
    assert expression[7]["reference"]["genome_reference"]["strain"] == "W303"


def test_the_genomic_dna_store_holds_the_three_dna_arrays(
    genomic_dna: m.GenomicDnaRatioGasch2001Dataset,
) -> None:
    assert m.GenomicDnaRatioGasch2001Dataset.organism is Organism.scerevisiae
    assert genomic_dna.experiment_class is s.MicroarrayGenomicDnaRatioExperiment
    assert genomic_dna.reference_class is s.MicroarrayGenomicDnaRatioExperimentReference
    assert len(genomic_dna) == 3
    j = _column("DES460 genomic DNA vs. MHY26 (dun1) genomic DNA")
    record = genomic_dna[2]
    experiment = record["experiment"]
    assert experiment["experiment_type"] == "microarray_genomic_dna_ratio"
    assert experiment["phenotype"]["dna_log2_ratio"] == {
        orf: _value(i, j) for i, orf in enumerate(ORFS)
    }
    assert (
        experiment["phenotype"]["reference_basis"]
        == m.REFERENCE_BASIS["wt_genomic_dna"]
    )
    assert experiment["genotype"]["perturbations"][0]["systematic_gene_name"] == "DUN1"
    assert experiment["environment"]["temperature"]["value"] == 30.0
    assert record["reference"]["phenotype_reference"]["dna_log2_ratio"] == {
        orf: 0.0 for orf in ORFS
    }
    assert (
        record["reference"]["experiment_reference_type"]
        == "microarray_genomic_dna_ratio"
    )


def test_the_ledgers_account_for_every_released_array_and_value(
    expression: m.MicroarrayRatioGasch2001Dataset,
    genomic_dna: m.GenomicDnaRatioGasch2001Dataset,
) -> None:
    ledgers = [
        m.ReleaseLedger.model_validate_json(
            (Path(d.preprocess_dir) / m.LEDGER_NAME).read_text()
        )
        for d in (expression, genomic_dna)
    ]
    rna, dna = ledgers
    assert (rna.n_released_arrays, rna.n_released_orfs, rna.n_released_values) == (
        52,
        3,
        155,
    )
    assert (rna.n_stored_records, rna.n_stored_values) == (49, 146)
    assert (dna.n_stored_records, dna.n_stored_values) == (3, 9)
    assert rna.n_arrays_in_other_store == dna.n_stored_records
    assert dna.n_arrays_in_other_store == rna.n_stored_records
    assert rna.n_stored_values + dna.n_stored_values == rna.n_released_values
    assert rna.other_store == m.GENOMIC_DNA_STORE
    assert rna.n_spacer_columns == 12
    assert sorted(a.column for a in rna.stored + dna.stored) == sorted(m.ARRAY_COLUMNS)
    assert rna.stored[3] == m.StoredArray(
        index=3,
        column="DES460 + 0.2% MMS - 45 min",
        analyte="mrna",
        strain="wt",
        table1_row=None,
        treatment="mms",
        minutes=45,
        reference_basis=m.REFERENCE_BASIS["untreated_same_strain"],
        n_values=3,
    )
    assert dna.stored[0].table1_row == "y581"
    assert rna.notes == m.LEDGER_NOTES
    names = (Path(expression.preprocess_dir) / m.RELEASED_NAMES_NAME).read_text()
    assert names.splitlines() == [
        "YORF\tNAME",
        "YAL001C\tYAL001C   NAME0",
        "YBR136W\tYBR136W   NAME1",
        "Q0010\tQ0010   NAME2",
    ]


def test_the_build_verifies_both_raw_files_before_reading(
    expression: m.MicroarrayRatioGasch2001Dataset, raw_pin_calls: list[Any]
) -> None:
    calls = [c for c in raw_pin_calls if c[1] == expression.raw_dir]
    assert len(calls) == 1
    assert calls[0][2] == {
        m.CDT_NAME: m.CDT_SHA256,
        m.DATA_PAGE_NAME: m.DATA_PAGE_SHA256,
    }
    assert expression.raw_file_names == [m.CDT_NAME, m.DATA_PAGE_NAME]


def test_an_off_pin_table_is_refused_before_any_record(
    data_root: Path, tmp_path: Path, shape: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.data.experiment_dataset import verify_raw_files

    monkeypatch.setattr(m, "verify_raw_files", verify_raw_files)
    root = tmp_path / "offpin"
    _write_raw(root / "raw")
    with pytest.raises(RawSha256MismatchError, match=m.CDT_NAME):
        m.MicroarrayRatioGasch2001Dataset(root=str(root))
    assert not (root / "processed" / "lmdb").exists()


def test_module_pins_are_sha256_digests_of_the_two_mirror_files() -> None:
    assert m.RAW_PINS == {
        "data/DNAcomplete_dataset.cdt": (
            "49678a53cfbfff5fdfd23fcba5d6bf159913c032db93ef7f4b0dae12de5d1315"
        ),
        "data/data.shtml": (
            "b40b6e3a588e24cb87a30cee9b0b223a5ee8a32c5ac63e0eba31ca47ffb507b2"
        ),
    }
    assert m.CITATION_KEY == "gaschGenomicExpressionResponses2001"


def test_the_unused_base_hooks_say_so(
    expression: m.MicroarrayRatioGasch2001Dataset,
) -> None:
    assert expression.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        expression.create_experiment()


# --------------------------------------------------------------------------- #
# the raw mirror
# --------------------------------------------------------------------------- #
def _mirror(data_root: Path, files: dict[str, bytes]) -> None:
    mirror = m.raw_mirror_dir(str(data_root))
    (mirror / "data").mkdir(parents=True)
    records = []
    for relpath, data in files.items():
        (mirror / relpath).write_bytes(data)
        records.append(
            ArtifactRecord(
                path=relpath,
                role="raw_data",
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    manifest = Manifest(citation_key=m.CITATION_KEY, files=records)
    (mirror / "manifest.json").write_text(manifest.model_dump_json())


def test_download_links_the_two_mirror_files(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {m.CDT_REL: _cdt(), m.DATA_PAGE_REL: _PAGE}
    _mirror(data_root, files)
    monkeypatch.setattr(
        m, "RAW_PINS", {r: hashlib.sha256(d).hexdigest() for r, d in files.items()}
    )
    dataset = m.MicroarrayRatioGasch2001Dataset.__new__(
        m.MicroarrayRatioGasch2001Dataset
    )
    dataset.root = str(tmp_path / "dl")
    dataset.download()
    raw = Path(dataset.raw_dir)
    assert sorted(p.name for p in raw.iterdir()) == [m.CDT_NAME, m.DATA_PAGE_NAME]
    assert (raw / m.CDT_NAME).read_bytes() == files[m.CDT_REL]
    assert m.raw_mirror_dir() == data_root / m.RAW_DIR_REL


def test_download_refuses_a_manifest_that_records_another_digest(
    data_root: Path, tmp_path: Path
) -> None:
    _mirror(data_root, {m.CDT_REL: _cdt(), m.DATA_PAGE_REL: _PAGE})
    dataset = m.GenomicDnaRatioGasch2001Dataset.__new__(
        m.GenomicDnaRatioGasch2001Dataset
    )
    dataset.root = str(tmp_path / "dl")
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        m.manifest_sha256(m.load_manifest(str(data_root)), "data/absent.cdt")


def test_main_builds_both_stores_under_the_data_root(
    data_root: Path, shape: None, capsys: pytest.CaptureFixture[str]
) -> None:
    for store in (m.EXPRESSION_STORE, m.GENOMIC_DNA_STORE):
        _write_raw(data_root / "data/torchcell" / store / "raw")
    m.main()
    out = capsys.readouterr().out
    assert f"{m.EXPRESSION_STORE}: len = 49" in out
    assert f"{m.GENOMIC_DNA_STORE}: len = 3" in out


# --------------------------------------------------------------------------- #
# verification of a built store
# --------------------------------------------------------------------------- #
def _by_name(report: Any) -> dict[str, Any]:
    return {r.name: r for r in report.results}


def _sgd(monkeypatch: pytest.MonkeyPatch) -> None:
    from torchcell.verification import runners

    monkeypatch.setattr(runners, "_sgd_gene_set", lambda root: {"YAL001C", "Q0010"})


def test_verify_build_passes_the_synthetic_stores_and_reports_the_genome_finding(
    expression: m.MicroarrayRatioGasch2001Dataset,
    genomic_dna: m.GenomicDnaRatioGasch2001Dataset,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _sgd(monkeypatch)
    expression.close_lmdb()
    genomic_dna.close_lmdb()
    report = m.verify_build(expression.root)
    results = _by_name(report)
    assert report.dataset_name == m.EXPRESSION_STORE
    assert report.provenance.sha256 == m.CDT_SHA256
    assert report.passed is True
    assert results["count"].details == {"observed": 49, "expected": 49}
    assert results["released_value_count"].details == {
        "n_stored_values": 146,
        "n_released_values": 146,
    }
    assert results["released_column_fidelity"].details == {
        "missing": [],
        "n_unmatched_records": 0,
    }
    assert "sourced_value_audit" not in results
    containment = results["released_name_containment_sgd"]
    assert containment.level is Level.L4
    assert containment.passed is True
    assert containment.details == {"n_names": 3, "n_absent": 1, "absent": ["YBR136W"]}
    dna = m.verify_build(genomic_dna.root, str(data_root))
    assert dna.dataset_name == m.GENOMIC_DNA_STORE
    assert dna.passed is True
    assert _by_name(dna)["released_value_count"].details["n_stored_values"] == 9


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    """Both stores share the entry point, so the root's name chooses the store."""
    with pytest.raises(ValueError, match="not_a_store is not a Gasch 2001 store"):
        m.verify_build(str(tmp_path / "not_a_store"), data_root=str(tmp_path))


def test_released_fidelity_names_a_column_the_store_does_not_hold(
    tmp_path: Path, shape: None
) -> None:
    table = _table(tmp_path)
    arrays = [a for a in m.ARRAYS if a.analyte == "genomic_dna"]
    records = [
        {"experiment": {"phenotype": {"dna_log2_ratio": table.values[a.column]}}}
        for a in arrays
    ]
    count, fidelity = m.released_fidelity(records, table, m.GENOMIC_DNA_STORE)
    assert (count.passed, fidelity.passed) == (True, True)
    records[1] = {"experiment": {"phenotype": {"dna_log2_ratio": {"YAL001C": 9.0}}}}
    count, fidelity = m.released_fidelity(records, table, m.GENOMIC_DNA_STORE)
    assert count.passed is False
    assert count.details == {"n_stored_values": 7, "n_released_values": 9}
    assert fidelity.passed is False
    assert fidelity.details == {"missing": [arrays[1].column], "n_unmatched_records": 1}


def test_audit_quotes_checks_the_digest_and_the_quote_in_either_mirror(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = data_root / m.LIBRARY_REL / m.CITATION_KEY / m.PAPER_MD
    page = data_root / m.RAW_DIR_REL / m.DATA_PAGE_REL
    for path, text in ((paper, "alpha beta gamma"), (page, "one two three")):
        path.parent.mkdir(parents=True)
        path.write_text(text)

    def sourced(quote: str, path: Path, uri: str, sha: str | None = None) -> Any:
        return SourcedValue(
            value=quote,
            quote=quote,
            provenance=Provenance(
                source_uri=uri,
                citation_key=m.CITATION_KEY,
                sha256=sha or hashlib.sha256(path.read_bytes()).hexdigest(),
            ),
        )

    raw_uri = f"{m.RAW_DIR_REL}/{m.DATA_PAGE_REL}"
    good = {
        "paper": sourced("beta", paper, m.PAPER_MD),
        "page": sourced("two", page, raw_uri),
    }
    monkeypatch.setattr(m, "SOURCED", good)
    assert m.sourced_path(good["page"], data_root) == page
    assert m.sourced_path(good["paper"], data_root) == paper
    result = m.audit_quotes(data_root)
    assert result.passed is True
    assert result.details == {"n_sourced": 2, "failed": []}
    bad = {
        "absent": sourced("delta", paper, m.PAPER_MD),
        "drift": sourced("two", page, raw_uri, "0" * 64),
    }
    monkeypatch.setattr(m, "SOURCED", bad)
    result = m.audit_quotes(data_root)
    assert result.passed is False
    assert result.details["failed"] == [
        "absent: quote not found in paper.md",
        "drift: sha256 drift in data.shtml",
    ]


def test_verify_build_audits_the_quotes_when_the_library_is_mounted(
    genomic_dna: m.GenomicDnaRatioGasch2001Dataset,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _sgd(monkeypatch)
    genomic_dna.close_lmdb()
    (data_root / m.LIBRARY_REL).mkdir()
    monkeypatch.setattr(m, "SOURCED", {})
    report = m.verify_build(genomic_dna.root)
    assert _by_name(report)["sourced_value_audit"].passed is True


# --------------------------------------------------------------------------- #
# the genomic-DNA ratio leaf
# --------------------------------------------------------------------------- #
def _gap() -> ProvenanceGap:
    return ProvenanceGap(
        field="n_replicates", reason=ProvenanceGapReason.not_reported_by_primary
    )


def _dna(**kw: Any) -> s.MicroarrayGenomicDnaRatioPhenotype:
    fields: dict[str, Any] = {
        "dna_log2_ratio": {"YBR136W": -0.47, "YAL001C": 1.0},
        "measurement_type": "log2 ratio",
        "reference_basis": "wild-type DNA",
        "array_platform": "ORF array",
        "provenance_gaps": [_gap()],
    }
    fields.update(kw)
    return s.MicroarrayGenomicDnaRatioPhenotype(**fields)


def test_the_dna_leaf_is_a_node_level_phenotype_outside_the_expression_family() -> None:
    phenotype = _dna()
    assert (phenotype.graph_level, phenotype.label_name) == ("node", "dna_log2_ratio")
    assert list(phenotype.dna_log2_ratio) == ["YAL001C", "YBR136W"]
    assert repr(phenotype) == "MicroarrayGenomicDnaRatioPhenotype(elements=2)"
    assert not issubclass(
        s.MicroarrayGenomicDnaRatioPhenotype, s.TwoChannelMicroarrayExpressionPhenotype
    )
    counted = _dna(n_replicates={"YBR136W": 2, "YAL001C": 1}, provenance_gaps=[])
    assert counted.n_replicates == {"YAL001C": 1, "YBR136W": 2}


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"dna_log2_ratio": {}}, "non-empty per-element dict"),
        ({"dna_log2_ratio": [1.0]}, "non-empty per-element dict"),
        ({"dna_log2_ratio": {"YAL001C": float("nan")}}, "not a finite number"),
        ({"dna_log2_ratio": {"YAL001C": True}}, "not a finite number"),
        ({"dna_log2_ratio": {"YAL001C": "x"}}, "not a finite number"),
        ({"measurement_type": " "}, "cannot be blank"),
        ({"provenance_gaps": []}, "n_replicates"),
        (
            {"n_replicates": {}, "provenance_gaps": []},
            "non-empty dict, or None with a gap",
        ),
        (
            {"n_replicates": {"YAL001C": 0, "YBR136W": 1}, "provenance_gaps": []},
            "must be a positive integer",
        ),
        (
            {"n_replicates": {"YAL001C": 1}, "provenance_gaps": []},
            "same keys as dna_log2_ratio",
        ),
    ],
)
def test_the_dna_leaf_refuses_what_it_cannot_state(
    kw: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _dna(**kw)


def test_the_dna_experiment_pair_is_in_the_unions_and_the_type_maps() -> None:
    import typing

    assert s.MicroarrayGenomicDnaRatioPhenotype in typing.get_args(s.PhenotypeType)
    assert s.MicroarrayGenomicDnaRatioExperiment in typing.get_args(s.ExperimentType)
    assert s.MicroarrayGenomicDnaRatioExperimentReference in typing.get_args(
        s.ExperimentReferenceType
    )
    key = "microarray_genomic_dna_ratio"
    assert s.EXPERIMENT_TYPE_MAP[key] is s.MicroarrayGenomicDnaRatioExperiment
    assert (
        s.EXPERIMENT_REFERENCE_TYPE_MAP[key]
        is s.MicroarrayGenomicDnaRatioExperimentReference
    )
    array = _array("DES460(wt) vs. DES459(mec1) genomic DNA comparison")
    experiment = m.experiment_for(array, {"YBR136W": -0.47}, "d")
    assert isinstance(experiment, s.MicroarrayGenomicDnaRatioExperiment)
    again = s.MicroarrayGenomicDnaRatioExperiment.model_validate(
        json.loads(experiment.model_dump_json())
    )
    assert again == experiment
    reference = m.reference_for(array, ["YBR136W"], "d")
    assert isinstance(reference, s.MicroarrayGenomicDnaRatioExperimentReference)
    assert reference.phenotype_reference.dna_log2_ratio == {"YBR136W": 0.0}


# --------------------------------------------------------------------------- #
# against the mirrors
# --------------------------------------------------------------------------- #
_DATA_ROOT = os.environ.get("DATA_ROOT", "")
_needs_mirrors = pytest.mark.skipif(
    not (
        _DATA_ROOT
        and (Path(_DATA_ROOT) / m.RAW_DIR_REL / m.CDT_REL).exists()
        and (Path(_DATA_ROOT) / m.LIBRARY_REL / m.CITATION_KEY / m.PAPER_MD).exists()
    ),
    reason="requires the Gasch 2001 raw and library mirrors at $DATA_ROOT",
)


@pytest.mark.data
@_needs_mirrors
def test_every_sourced_value_audits_against_the_mirrors() -> None:
    """Each quote is a verbatim substring of its mirrored file at the pinned sha256."""
    result = m.audit_quotes(_DATA_ROOT)
    assert result.details["failed"] == []
    assert result.details["n_sourced"] == 34


@pytest.mark.data
@_needs_mirrors
def test_the_released_table_parses_to_the_measured_counts() -> None:
    """6,167 ORFs by 52 arrays, 308,074 values: 289,972 mRNA and 18,102 genomic DNA."""
    path = m.raw_mirror_dir(_DATA_ROOT) / m.CDT_REL
    assert hashlib.sha256(path.read_bytes()).hexdigest() == m.CDT_SHA256
    table = m.parse_release(path)
    m.check_released_shape(table)
    per_analyte = {"mrna": 0, "genomic_dna": 0}
    for array in m.ARRAYS:
        per_analyte[array.analyte] += len(table.values[array.column])
    assert per_analyte == {"mrna": 289_972, "genomic_dna": 18_102}
    assert len(table.values["DES460 + 0.02% MMS - 5 min"]) == 5750
    assert table.values["DES460 + 0.02% MMS - 5 min"]["YNL027W"] == 0.394
    assert "YKL038W" not in table.values["DES460 + 0.02% MMS - 15 min"]
    assert table.values["pRS-ROX1 GAL media"]["YPR065W"] == 3.28
    dun1_dna = table.values["DES460 genomic DNA vs. MHY26 (dun1) genomic DNA"]
    assert dun1_dna["YDL101C"] == -3.585
    mec1_dna = table.values["DES460(wt) vs. DES459(mec1) genomic DNA comparison"]
    assert mec1_dna["YBR136W"] == -0.47
    assert table.values["MHY1 (crt1) vs. CRY1 (wild type) - log phase"]["YDL101C"] == 0
    assert table.names[0].startswith("YNL027W   CRZ1")
