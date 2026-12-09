# tests/torchcell/datasets/scerevisiae/test_causton2001
# [[tests.torchcell.datasets.scerevisiae.test_causton2001]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_causton2001
"""Causton 2001: 45 single-channel Affymetrix arrays over 6,191 released ORF rows.

The pure tests pin the sample table, the strains, the environments, the parser and its
refusals, and build the whole loader from a four-ORF synthetic copy of the release
(``conftest`` swaps the sha256 check for its recorder there). The ``data`` tests build
from the pinned mirror files and assert the released counts and named cells; two
mirror-backed audits (the verbatim quotes, the real table's shape) skip when the mirror
is not mounted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from torchcell.data import RawSha256MismatchError
from torchcell.data.experiment_dataset import verify_raw_files
from torchcell.datamodels.schema import (
    EnvironmentPhysicalPerturbation,
    GeneAdditionPerturbation,
    MicroarrayDetectionCall,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
)
from torchcell.datasets.scerevisiae import causton2001 as m
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification import runners
from torchcell.verification.report import FindingClass, Provenance, VerificationReport
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

DATA_ROOT = os.environ.get("DATA_ROOT")
_MIRROR = Path(DATA_ROOT, m.RAW_DIR_REL) if DATA_ROOT else None
_LIBRARY = Path(DATA_ROOT, "torchcell-library") if DATA_ROOT else None

PRESENT = MicroarrayDetectionCall.present
ABSENT = MicroarrayDetectionCall.absent


def _mirror_file(relpath: str) -> Path | None:
    """The mirror copy of one pinned raw file, or None when the mirror is absent."""
    if _MIRROR is None:
        return None
    path = _MIRROR / relpath
    return path if path.exists() else None


# --------------------------------------------------------------------------- #
# A synthetic copy of the release: the real header, four ORF rows
# --------------------------------------------------------------------------- #
#: ORFs of the synthetic table; the last has no cell in the 12 S98 columns.
SYNTHETIC_ORFS = ["YAL001C", "YAL002W", "YAL003W", "YBR999W"]
S98_COLUMNS = [c for c in m.SAMPLE_COLUMNS if c.startswith(("NaCl", "Sorbitol"))]
SYNTHETIC_VALUES = 4 * 45 - len(S98_COLUMNS)


def _cell(orf_index: int, column_index: int) -> tuple[str, str]:
    """The (value, call code) of one synthetic cell; the floor carries an absent call."""
    if orf_index == 3 and m.SAMPLE_COLUMNS[column_index] in S98_COLUMNS:
        return "", ""
    if orf_index == 1 and column_index % 2 == 1:
        return "20", "0"
    return f"{100 * (orf_index + 1) + column_index}.5", "1"


def _synthetic_rows() -> list[list[tuple[str, str]]]:
    return [[_cell(i, j) for j in range(45)] for i in range(len(SYNTHETIC_ORFS))]


def write_si1(path: Path, rows: list[list[tuple[str, str]]] | None = None) -> Path:
    """Write a synthetic ``si1.txt``: 1/0 calls, the trailing control byte kept."""
    header = [m.ORF_COLUMN, m.GENE_COLUMN]
    for column in m.SAMPLE_COLUMNS:
        header += [column, m.CALL_HEADER]
    header[-1] += "\x03"
    lines = ["\t".join(header)]
    for orf, cells in zip(SYNTHETIC_ORFS, rows or _synthetic_rows(), strict=True):
        flat = [text for cell in cells for text in cell]
        lines.append("\t".join([orf, orf.lower(), *flat]))
    path.write_text("\n".join(lines), encoding=m.RAW_ENCODING)
    return path


def write_si2(path: Path, rows: list[list[tuple[str, str]]] | None = None) -> Path:
    """Write a synthetic ``si2.txt``: ``<sample> Call`` headers and P/A letters."""
    letter = {"1": "P", "0": "A", "": ""}
    header = [m.ORF_COLUMN, m.GENE_COLUMN]
    for column in m.SAMPLE_COLUMNS:
        header += [column, column + m.SI2_CALL_SUFFIX]
    lines = ["\t".join(header)]
    for orf, cells in zip(SYNTHETIC_ORFS, rows or _synthetic_rows(), strict=True):
        flat = [text for value, call in cells for text in (value, letter[call])]
        lines.append("\t".join([orf, orf.upper(), *flat]))
    path.write_text("\n".join(lines) + "\n", encoding=m.RAW_ENCODING)
    return path


@pytest.fixture
def table(tmp_path: Path) -> m.ReleasedTable:
    """The synthetic release, parsed."""
    return m.parse_release(write_si1(tmp_path / "si1.txt"))


# --------------------------------------------------------------------------- #
# The sample table
# --------------------------------------------------------------------------- #
def test_the_release_is_45_sample_columns_in_seven_series() -> None:
    assert len(m.SAMPLES) == m.N_RELEASED_SAMPLES == 45
    assert len(set(m.SAMPLE_COLUMNS)) == 45
    assert m.N_RELEASED_ORFS * 45 == m.N_RELEASED_VALUES + m.N_EMPTY_CELLS == 278_595
    per_series = {
        name: [s.column for s in m.SAMPLES if s.series == name] for name in m.SERIES
    }
    assert {name: len(columns) for name, columns in per_series.items()} == {
        "Heat": 7,
        "Acid": 8,
        "Alkali": 8,
        "msn2/4 acid": 3,
        "Peroxide": 7,
        "NaCl": 6,
        "Sorbitol": 6,
    }
    assert per_series["Heat"][:3] == ["Heat 0' (A)", "Heat 0' (B)", "Heat 15'"]
    assert per_series["msn2/4 acid"] == [
        "msn2/4 acid 0'",
        "msn2/4 acid 10'",
        "msn2/4 acid 20'",
    ]
    # the released labels, not the Methods' prose: 120 for peroxide, no NaCl 90
    assert per_series["Peroxide"][-1] == "Peroxide 120'"
    assert "NaCl 90'" not in m.SAMPLE_COLUMNS
    assert "Sorbitol 90'" in m.SAMPLE_COLUMNS and "Sorbitol 60'" not in m.SAMPLE_COLUMNS


def test_every_time_zero_column_of_a_series_is_a_released_column() -> None:
    for series in m.SERIES.values():
        zeros = [
            s.column for s in m.SAMPLES if s.series == series.name and not s.minutes
        ]
        assert list(series.time_zero_columns) == zeros
    assert sum(len(s.time_zero_columns) for s in m.SERIES.values()) == 11


def test_the_array_is_s98_for_salt_and_sorbitol_and_ye6100_otherwise() -> None:
    platforms = {name: series.array_platform for name, series in m.SERIES.items()}
    assert platforms == {
        "Heat": "Affymetrix YE6100",
        "Acid": "Affymetrix YE6100",
        "Alkali": "Affymetrix YE6100",
        "msn2/4 acid": "Affymetrix YE6100",
        "Peroxide": "Affymetrix YE6100",
        "NaCl": "Affymetrix S98",
        "Sorbitol": "Affymetrix S98",
    }


# --------------------------------------------------------------------------- #
# Strains
# --------------------------------------------------------------------------- #
def test_the_s288c_strain_carries_no_perturbation_and_a_typed_background() -> None:
    assert m.genotype_for("ATCC-201388").perturbations == []
    reference = m.genome_reference_for("ATCC-201388")
    assert isinstance(reference, StrainReferenceGenome)
    assert reference.strain == "ATCC-201388"
    assert reference.assembly_set == "sgd_S288C_R64-4-1_20230830"
    background = reference.background
    assert [a.allele_name for a in background.alleles] == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]
    assert all(a.is_sourced for a in background.alleles)
    assert background.genotype_statement == "Mata his3D1 leu2D0 met15D0 ura3D0 (S288c)"


def test_the_msn_mutant_is_two_released_deletions_in_w303() -> None:
    perturbations = m.genotype_for("Z985 (1097)").perturbations
    assert all(isinstance(p, ReleasedIdentifierPerturbation) for p in perturbations)
    assert [
        (
            p.systematic_gene_name,
            p.cassette,
            p.strain_id,
            p.strain_label,
            p.released_kind,
        )
        for p in perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    ] == [
        ("MSN2", "HIS3", "W303", "Z985 (1097)", ReleasedKind.deletion),
        ("MSN4", "TRP1", "W303", "Z985 (1097)", ReleasedKind.deletion),
    ]
    reference = m.genome_reference_for("Z985 (1097)")
    assert type(reference) is ReferenceGenome
    assert reference.strain == "W303"
    assert reference.assembly_accession == "GCA_000146045.2"


def test_the_heat_strain_states_its_two_deletions_and_the_hsp82_integration() -> None:
    perturbations = m.genotype_for("wt-P82a").perturbations
    assert len(perturbations) == 3
    deletions = {
        p.systematic_gene_name: p
        for p in perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    }
    (addition,) = [p for p in perturbations if isinstance(p, GeneAdditionPerturbation)]
    assert {name: p.cassette for name, p in deletions.items()} == {
        "HSC82": "LEU2",
        "HSP82": "LEU2",
    }
    deletion_a = deletions["HSC82"]
    assert "hsc82D::LEU2" in deletion_a.identifier_kind
    assert addition.systematic_gene_name == "HSP82"
    assert addition.integration_locus == "his3"
    assert addition.is_heterologous is False
    assert addition.placement is None
    assert [g.field for g in addition.provenance_gaps] == ["placement"]
    assert m.genome_reference_for("wt-P82a").strain == "W303"


def test_an_unknown_strain_is_refused() -> None:
    with pytest.raises(KeyError, match="no genotype mapping for strain 'BY4741'"):
        m.genotype_for("BY4741")
    with pytest.raises(KeyError, match="no reference genome for strain 'BY4741'"):
        m.genome_reference_for("BY4741")


# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #
def test_time_zero_is_the_base_culture_with_no_agent_and_no_duration() -> None:
    for series in m.SERIES.values():
        environment = m.environment_for(series, 0)
        assert environment.perturbations == []
        assert environment.duration_hours is None
        assert environment.media.base_medium == "YPD"
        assert environment.media.state == "liquid"
        assert environment.aerobicity is None
        assert [g.field for g in environment.provenance_gaps] == ["aerobicity"]
    heat = m.environment_for(m.SERIES["Heat"], 0)
    assert heat.temperature is not None and heat.temperature.value == 25.0
    acid = m.environment_for(m.SERIES["Acid"], 0)
    assert acid.temperature is not None and acid.temperature.value == 30.0


def test_the_heat_shift_is_37c_with_the_minutes_as_duration() -> None:
    environment = m.environment_for(m.SERIES["Heat"], 15)
    assert environment.temperature is not None
    assert environment.temperature.value == 37.0
    assert environment.perturbations == []
    assert environment.duration_hours == 0.25
    assert m.environment_for(m.SERIES["Heat"], 120).duration_hours == 2.0


def test_each_change_states_its_agent_dose_and_ph() -> None:
    expected: dict[str, tuple[str, str, float, str, float | None]] = {
        "Acid": ("succinic acid", "KDYFGRWQOYBRFD-UHFFFAOYSA-N", 0.05, "M", 4.0),
        "msn2/4 acid": ("succinic acid", "KDYFGRWQOYBRFD-UHFFFAOYSA-N", 0.05, "M", 4.0),
        "Alkali": ("Tris", "LENZDBCJOHFCAS-UHFFFAOYSA-N", 0.1, "M", 7.9),
        "Peroxide": (
            "hydrogen peroxide",
            "MHAJPDPJQMAIIY-UHFFFAOYSA-N",
            0.4,
            "mM",
            None,
        ),
        "NaCl": ("sodium chloride", "FAPWRFPIFSIZLT-UHFFFAOYSA-M", 1.0, "M", None),
        "Sorbitol": ("sorbitol", "FBPFZTCFMRRESA-JGWLITMVSA-N", 1.5, "M", None),
    }
    for name, (compound, inchikey, dose, unit, ph) in expected.items():
        environment = m.environment_for(m.SERIES[name], 10)
        assert environment.temperature is not None
        assert environment.temperature.value == 30.0
        agent = environment.perturbations[0]
        assert isinstance(agent, SmallMoleculePerturbation)
        assert agent.compound.name == compound
        assert agent.compound.inchikey == inchikey
        assert agent.concentration.value == dose
        assert agent.concentration.unit is not None
        assert agent.concentration.unit.value == unit
        if ph is None:
            assert len(environment.perturbations) == 1
        else:
            physical = environment.perturbations[1]
            assert isinstance(physical, EnvironmentPhysicalPerturbation)
            assert physical.factor.value == "pH"
            assert physical.magnitude is not None and physical.magnitude.value == ph


def test_an_unknown_agent_or_a_negative_time_is_refused() -> None:
    with pytest.raises(KeyError, match="no environmental change named 'ethanol'"):
        m.agent_perturbations("ethanol")
    with pytest.raises(ValueError, match="a sample time cannot be negative: -5"):
        m.environment_for(m.SERIES["Acid"], -5)


def test_the_gaps_name_their_field_and_where_they_looked() -> None:
    gaps = {g.field: g for g in (m.aerobicity_gap(), m.placement_gap())}
    assert set(gaps) == {"aerobicity", "placement"}
    for gap in gaps.values():
        assert gap.looked_in is not None
        assert gap.looked_in.sha256 == m.PAPER_MD_SHA256
    call_gap = m.reference_call_gap()
    assert call_gap.field == "detection_call"
    assert call_gap.looked_in is not None and call_gap.looked_in.sha256 == m.SI1_SHA256


# --------------------------------------------------------------------------- #
# The parser
# --------------------------------------------------------------------------- #
def test_parse_release_reads_values_and_calls_and_skips_empty_cells(
    table: m.ReleasedTable,
) -> None:
    assert table.columns == m.SAMPLE_COLUMNS
    assert table.orfs == SYNTHETIC_ORFS
    assert table.genes == [orf.lower() for orf in SYNTHETIC_ORFS]
    assert table.n_values == SYNTHETIC_VALUES == 168
    assert table.values["Heat 0' (A)"]["YAL001C"] == 100.5
    assert table.calls["Heat 0' (A)"]["YAL001C"] is PRESENT
    assert table.values["Heat 0' (B)"]["YAL002W"] == 20.0
    assert table.calls["Heat 0' (B)"]["YAL002W"] is ABSENT
    assert "YBR999W" in table.values["Peroxide 120'"]
    assert "YBR999W" not in table.values["NaCl 0'"]
    assert "YBR999W" not in table.calls["Sorbitol 120'"]


def test_the_second_copy_parses_to_the_same_table(
    tmp_path: Path, table: m.ReleasedTable
) -> None:
    second = m.parse_second_copy(write_si2(tmp_path / "si2.txt"))
    assert second.values == table.values
    assert second.calls == table.calls
    assert second.genes != table.genes  # the alias column differs; nothing keys on it
    m.audit_second_copy(table, second)


def test_audit_second_copy_refuses_a_changed_value_call_or_orf(
    tmp_path: Path, table: m.ReleasedTable
) -> None:
    rows = _synthetic_rows()
    rows[0][0] = ("999", "1")
    changed_value = m.parse_second_copy(write_si2(tmp_path / "value.txt", rows))
    with pytest.raises(RuntimeError, match=r"differs in values: Heat 0' \(A\)"):
        m.audit_second_copy(table, changed_value)
    rows = _synthetic_rows()
    rows[0][2] = (rows[0][2][0], "0")
    changed_call = m.parse_second_copy(write_si2(tmp_path / "call.txt", rows))
    with pytest.raises(RuntimeError, match="differs in calls: Heat 15'"):
        m.audit_second_copy(table, changed_call)
    reordered = table.model_copy(update={"orfs": list(reversed(table.orfs))})
    with pytest.raises(RuntimeError, match="lists other ORFs or samples"):
        m.audit_second_copy(table, reordered)


def test_parse_refuses_a_malformed_table(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("")
    with pytest.raises(RuntimeError, match="is empty"):
        m.parse_release(empty)
    good = write_si1(tmp_path / "good.txt").read_text(encoding=m.RAW_ENCODING)
    header, first, *rest = good.split("\n")

    def variant(name: str, new_header: str, new_first: str) -> Path:
        path = tmp_path / name
        path.write_text("\n".join([new_header, new_first, *rest]), encoding="latin-1")
        return path

    with pytest.raises(RuntimeError, match="unexpected header"):
        m.parse_release(variant("h.txt", header.replace("ORF\t", "Probe\t", 1), first))
    with pytest.raises(RuntimeError, match="is 'Flag', not its call"):
        m.parse_release(
            variant("c.txt", header.replace(m.CALL_HEADER, "Flag", 1), first)
        )
    with pytest.raises(RuntimeError, match="has 91 cells, not 92"):
        m.parse_release(variant("s.txt", header, first.rsplit("\t", 1)[0]))
    cells = first.split("\t")
    cells[3] = "2"
    with pytest.raises(RuntimeError, match="pairs value '100.5' with call '2'"):
        m.parse_release(variant("v.txt", header, "\t".join(cells)))
    cells[2], cells[3] = "", "1"
    with pytest.raises(RuntimeError, match="pairs value '' with call '1'"):
        m.parse_release(variant("e.txt", header, "\t".join(cells)))


def test_check_released_shape_pins_columns_rows_and_value_count(
    table: m.ReleasedTable, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="holds 4 ORF rows, not 6191"):
        m.check_released_shape(table)
    monkeypatch.setattr(m, "N_RELEASED_ORFS", 4)
    with pytest.raises(RuntimeError, match="holds 168 values, not 275419"):
        m.check_released_shape(table)
    monkeypatch.setattr(m, "N_RELEASED_VALUES", SYNTHETIC_VALUES)
    m.check_released_shape(table)
    repeated = table.model_copy(update={"orfs": ["YAL001C"] * 4})
    with pytest.raises(RuntimeError, match="repeats an ORF"):
        m.check_released_shape(repeated)
    renamed = table.model_copy(update={"columns": ["Cold 0'", *table.columns[1:]]})
    with pytest.raises(
        RuntimeError, match=r"not the 45 pinned labels: \[\"Cold 0'\"\]"
    ):
        m.check_released_shape(renamed)


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def test_a_sample_phenotype_is_its_column_verbatim(table: m.ReleasedTable) -> None:
    phenotype = m.sample_phenotype(table, "NaCl 15'", "Affymetrix S98")
    assert dict(phenotype.expression_intensity) == table.values["NaCl 15'"]
    assert phenotype.detection_call is not None
    assert dict(phenotype.detection_call) == table.calls["NaCl 15'"]
    assert set(phenotype.expression_intensity) == {"YAL001C", "YAL002W", "YAL003W"}
    assert phenotype.replicate_id == "NaCl 15'"
    assert phenotype.array_platform == "Affymetrix S98"
    assert phenotype.intensity_floor == 20.0
    assert phenotype.measurement_type == m.MEASUREMENT_TYPE
    assert phenotype.provenance_gaps == []


def test_a_two_array_reference_is_the_mean_with_a_typed_call_gap(
    table: m.ReleasedTable,
) -> None:
    reference = m.reference_phenotype(table, m.SERIES["Heat"])
    # YAL001C: 100.5 (A) and 101.5 (B); YAL002W: 200.5 (A) and the floor 20 (B)
    assert reference.expression_intensity["YAL001C"] == 101.0
    assert reference.expression_intensity["YAL002W"] == 110.25
    assert len(reference.expression_intensity) == 4
    assert reference.detection_call is None
    assert [g.field for g in reference.provenance_gaps] == ["detection_call"]
    assert reference.replicate_id is None


def test_a_one_array_reference_is_that_array_with_its_calls(
    table: m.ReleasedTable,
) -> None:
    reference = m.reference_phenotype(table, m.SERIES["Sorbitol"])
    assert dict(reference.expression_intensity) == table.values["Sorbitol 0'"]
    assert reference.detection_call is not None
    assert dict(reference.detection_call) == table.calls["Sorbitol 0'"]
    assert reference.replicate_id is None
    assert reference.provenance_gaps == []
    assert reference.array_platform == "Affymetrix S98"


def test_a_two_array_reference_refuses_arrays_over_different_orfs(
    table: m.ReleasedTable,
) -> None:
    values = {column: dict(cells) for column, cells in table.values.items()}
    del values["Acid 0' (B)"]["YAL003W"]
    broken = table.model_copy(update={"values": values})
    with pytest.raises(RuntimeError, match="time-0 arrays of Acid carry values for"):
        m.reference_phenotype(broken, m.SERIES["Acid"])


# --------------------------------------------------------------------------- #
# The mirror manifest and download
# --------------------------------------------------------------------------- #
def test_manifest_sha256_returns_the_recorded_pin_and_refuses_an_absent_path() -> None:
    manifest = Manifest(
        citation_key="causton2001",
        files=[
            ArtifactRecord(path=m.SI1_REL, role="raw_data", bytes=3, sha256="a" * 64),
            ArtifactRecord(path=m.SI2_REL, role="raw_data", bytes=5, sha256="b" * 64),
        ],
    )
    assert m.manifest_sha256(manifest, m.SI1_REL) == "a" * 64
    assert m.manifest_sha256(manifest, m.SI2_REL) == "b" * 64
    with pytest.raises(KeyError, match="si/absent.txt is not in the raw-mirror"):
        m.manifest_sha256(manifest, "si/absent.txt")


def _stage_mirror(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic raw mirror under ``data_root`` whose bytes the module pins."""
    mirror = m.raw_mirror_dir(str(data_root))
    (mirror / "si").mkdir(parents=True)
    records = []
    for rel, pin_name, write in (
        (m.SI1_REL, "SI1_SHA256", write_si1),
        (m.SI2_REL, "SI2_SHA256", write_si2),
    ):
        path = write(mirror / rel)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        monkeypatch.setattr(m, pin_name, digest)
        records.append(
            {
                "path": rel,
                "role": "raw_data",
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    (mirror / "manifest.json").write_text(
        json.dumps({"citation_key": m.CITATION_KEY, "files": records})
    )
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(m, "N_RELEASED_ORFS", len(SYNTHETIC_ORFS))
    monkeypatch.setattr(m, "N_RELEASED_VALUES", SYNTHETIC_VALUES)


@pytest.fixture
def synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> m.SingleChannelMicroarrayCauston2001Dataset:
    """The loader run end to end (download, then process) on the synthetic mirror."""
    _stage_mirror(tmp_path / "dr", monkeypatch)
    root = tmp_path / "store"
    return m.SingleChannelMicroarrayCauston2001Dataset(root=str(root))


def test_download_links_both_pinned_copies_from_the_mirror(
    synthetic: m.SingleChannelMicroarrayCauston2001Dataset,
) -> None:
    assert synthetic.raw_file_names == ["si1.txt", "si2.txt"]
    for name in synthetic.raw_file_names:
        linked = Path(synthetic.raw_dir, name)
        assert linked.is_symlink()
        assert linked.resolve().parent.name == "si"


def test_download_refuses_a_mirror_missing_a_pinned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage_mirror(tmp_path / "dr", monkeypatch)
    shutil.move(
        str(m.raw_mirror_dir(str(tmp_path / "dr")) / m.SI2_REL),
        str(tmp_path / "moved.txt"),
    )
    with pytest.raises(RuntimeError, match="required raw artifact missing from mirror"):
        m.SingleChannelMicroarrayCauston2001Dataset(root=str(tmp_path / "store"))


def test_the_synthetic_release_builds_one_record_per_sample_column(
    synthetic: m.SingleChannelMicroarrayCauston2001Dataset,
) -> None:
    assert synthetic.organism.value == "scerevisiae"
    assert synthetic.experiment_class.__name__ == (
        "SingleChannelMicroarrayExpressionExperiment"
    )
    assert synthetic.reference_class.__name__ == (
        "SingleChannelMicroarrayExpressionExperimentReference"
    )
    assert len(synthetic) == 45
    labels = [
        synthetic[i]["experiment"]["phenotype"]["replicate_id"] for i in range(45)
    ]
    assert labels == m.SAMPLE_COLUMNS
    sizes = [
        len(synthetic[i]["experiment"]["phenotype"]["expression_intensity"])
        for i in range(45)
    ]
    assert sum(sizes) == SYNTHETIC_VALUES
    assert sizes[:33] == [4] * 33 and sizes[33:] == [3] * 12

    heat = synthetic[2]
    assert (
        heat["experiment"]["experiment_type"] == "single_channel_microarray_expression"
    )
    assert heat["experiment"]["phenotype"]["expression_intensity"]["YAL001C"] == 102.5
    assert heat["experiment"]["phenotype"]["detection_call"]["YAL001C"] == "present"
    assert heat["experiment"]["environment"]["temperature"]["value"] == 37.0
    assert heat["experiment"]["environment"]["duration_hours"] == 0.25
    assert len(heat["experiment"]["genotype"]["perturbations"]) == 3
    assert heat["reference"]["genome_reference"]["strain"] == "W303"
    assert heat["reference"]["environment_reference"]["temperature"]["value"] == 25.0
    assert heat["reference"]["phenotype_reference"]["detection_call"] is None
    assert heat["publication"]["doi"] == "10.1091/mbc.12.2.323"

    msn = synthetic[m.SAMPLE_COLUMNS.index("msn2/4 acid 20'")]
    names = [
        p["systematic_gene_name"]
        for p in msn["experiment"]["genotype"]["perturbations"]
    ]
    assert names == ["MSN2", "MSN4"]
    assert msn["reference"]["phenotype_reference"]["detection_call"]["YAL002W"] in (
        "present",
        "absent",
    )
    nacl = synthetic[m.SAMPLE_COLUMNS.index("NaCl 120'")]
    assert nacl["experiment"]["phenotype"]["array_platform"] == "Affymetrix S98"
    assert nacl["reference"]["genome_reference"]["background"]["name"] == "ATCC-201388"

    log = json.loads(Path(synthetic.preprocess_dir, "dropped_records.json").read_text())
    assert (log["source_records"], log["kept_records"]) == (45, 45)
    assert log["dropped_records"] == 0
    assert (log["source_values"], log["kept_values"]) == (168, 168)


def test_the_loader_has_no_separate_preprocess_or_create_step(
    synthetic: m.SingleChannelMicroarrayCauston2001Dataset,
) -> None:
    marker = object()
    assert synthetic.preprocess_raw(marker) is marker
    with pytest.raises(NotImplementedError):
        synthetic.create_experiment()


# --------------------------------------------------------------------------- #
# verify_build (L0-L4) on the synthetic store
# --------------------------------------------------------------------------- #
SYNTHETIC_SGD = {"YAL001C", "YAL002W", "YAL003W"}


@pytest.fixture
def store(
    synthetic: m.SingleChannelMicroarrayCauston2001Dataset,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """The synthetic store's root, with a three-ORF stand-in for the SGD gene set."""
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: SYNTHETIC_SGD)
    return Path(synthetic.root)


def _stored(store: Path) -> tuple[list[dict[str, Any]], m.ReleasedTable]:
    """The store's records in released column order, and the table its ``raw/`` holds.

    LMDB returns keys in byte order, and the records of one series share one interned
    reference object, so each record is copied to stand alone before a test edits it.
    """
    records = sorted(
        (copy.deepcopy(record) for record in runners.load_records(str(store))),
        key=lambda r: m.SAMPLE_COLUMNS.index(
            r["experiment"]["phenotype"]["replicate_id"]
        ),
    )
    return records, m.parse_release(store / "raw" / m.SI1_FILENAME)


def test_verify_build_passes_a_store_that_is_the_release(store: Path) -> None:
    """Every rule holds; the quote audit is skipped where no library is mounted."""
    report = m.verify_build(str(store), str(store.parent / "dr"))
    assert report.dataset_name == "single_channel_microarray_causton2001"
    assert report.provenance.sha256 == m.VERIFICATION_PROVENANCE.sha256
    assert [(r.name, r.passed) for r in report.results] == [
        ("structural", True),
        ("count", True),
        ("released_value_count", True),
        ("released_value_fidelity", True),
        ("reference_is_series_time_zero", True),
        ("released_name_containment_sgd", True),
    ]
    assert report.passed is True
    by_name = {r.name: r for r in report.results}
    assert by_name["count"].details == {"observed": 45, "expected": 45}
    assert by_name["released_value_count"].details == {
        "n_stored_values": SYNTHETIC_VALUES,
        "n_stored_calls": SYNTHETIC_VALUES,
        "n_released_values": SYNTHETIC_VALUES,
    }
    assert by_name["released_value_fidelity"].details["n_released"] == 45
    finding = by_name["released_name_containment_sgd"]
    assert finding.finding_class is FindingClass.report
    assert finding.details["absent_head"] == ["YBR999W"]
    assert finding.message.startswith("finding: 3 of 4 released ORF names")


def test_verify_build_reads_data_root_from_the_environment(store: Path) -> None:
    assert m.verify_build(str(store)).passed is True


def test_verify_build_refuses_a_raw_table_off_its_pin(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conftest recorder stands in for the pin check, so the real one is restored."""
    monkeypatch.setattr(m, "verify_raw_files", verify_raw_files)
    monkeypatch.setattr(m, "SI1_SHA256", "0" * 64)
    with pytest.raises(RawSha256MismatchError):
        m.verify_build(str(store))


def test_verify_build_audits_the_sourced_quotes_when_the_library_is_mounted(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One audit row for all quotes; a quote the pinned text lacks fails the store."""
    data_root = store.parent / "dr"
    paper = data_root / "torchcell-library" / m.CITATION_KEY / m.PAPER_MD
    paper.parent.mkdir(parents=True)
    paper.write_text("The normalized data were floored at 20.\n", encoding="utf-8")
    monkeypatch.setattr(
        m, "PAPER_MD_SHA256", hashlib.sha256(paper.read_bytes()).hexdigest()
    )
    backed = m._paper(20.0, "floored at 20", page="Methods")
    monkeypatch.setattr(m, "sourced_values", lambda: [backed])
    report = m.verify_build(str(store), str(data_root))
    audit = {r.name: r for r in report.results}["sourced_value_audit"]
    assert (audit.passed, audit.details) == (True, {"n_sourced": 1, "failed": []})
    assert audit.message == "1 sourced values backed by verbatim quotes"
    assert report.passed is True

    unbacked = m._paper(30.0, "floored at 30", page="Methods")
    monkeypatch.setattr(m, "sourced_values", lambda: [backed, unbacked])
    report = m.verify_build(str(store), str(data_root))
    audit = {r.name: r for r in report.results}["sourced_value_audit"]
    assert audit.passed is False
    assert audit.message == "1/2 sourced values failed the audit"
    assert [d["value"] for d in audit.details["failed"]] == ["30.0"]
    assert report.passed is False


def test_sourced_values_are_the_module_constants() -> None:
    values = m.sourced_values()
    assert len(values) == 32
    assert m.INTENSITY_FLOOR in values and m.CALL_CODES in values


def test_the_fidelity_rule_names_a_dropped_a_repeated_and_a_changed_column(
    store: Path,
) -> None:
    records, table = _stored(store)
    assert m._l2_released_fidelity(records, table).passed is True

    dropped = m._l2_released_fidelity(records[1:], table)
    assert dropped.passed is False
    assert dropped.details["not_stored"] == [m.SAMPLE_COLUMNS[0]]

    repeated = m._l2_released_fidelity([*records, records[3]], table)
    assert repeated.details["repeated"] == [m.SAMPLE_COLUMNS[3]]
    assert repeated.passed is False

    changed = copy.deepcopy(records)
    changed[5]["experiment"]["phenotype"]["expression_intensity"]["YAL001C"] += 1.0
    changed[6]["experiment"]["phenotype"]["detection_call"]["YAL001C"] = "absent"
    changed[7]["experiment"]["phenotype"]["replicate_id"] = "Heat 999'"
    result = m._l2_released_fidelity(changed, table)
    assert result.details["drifted"] == m.SAMPLE_COLUMNS[5:7]
    assert result.details["not_released"] == ["Heat 999'"]
    assert result.details["not_stored"] == [m.SAMPLE_COLUMNS[7]]
    assert result.message == (
        "1 records are not released columns, 2 differ from their column, 0 columns "
        "are stored more than once and 1 are not stored"
    )


def test_the_value_count_rule_counts_signals_and_calls(store: Path) -> None:
    records, table = _stored(store)
    assert m._l1_released_value_count(records, table).passed is True
    short = m._l1_released_value_count(records[:-1], table)
    assert short.passed is False
    assert short.details["n_stored_values"] == SYNTHETIC_VALUES - 3
    uncalled = copy.deepcopy(records)
    uncalled[0]["experiment"]["phenotype"]["detection_call"] = None
    result = m._l1_released_value_count(uncalled, table)
    assert result.passed is False
    assert result.details["n_stored_calls"] == SYNTHETIC_VALUES - 4


def test_the_reference_rule_refuses_another_profile_platform_or_series(
    store: Path,
) -> None:
    records, table = _stored(store)
    assert m._l3_reference_is_series_time_zero(records, table).passed is True
    changed = copy.deepcopy(records)
    changed[2]["reference"]["phenotype_reference"]["expression_intensity"][
        "YAL001C"
    ] += 1.0
    changed[4]["reference"]["phenotype_reference"]["array_platform"] = "another array"
    changed[8]["experiment"]["phenotype"]["replicate_id"] = "Heat 999'"
    result = m._l3_reference_is_series_time_zero(changed, table)
    assert result.passed is False
    assert result.message.startswith("3 of 45 records carry a reference")
    assert result.message.endswith(
        str([m.SAMPLE_COLUMNS[2], m.SAMPLE_COLUMNS[4], "Heat 999'"])
    )


def test_the_environment_expression_family_dispatches_to_verify_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The registry entry is this store's dev-tree root, its count and its verifier."""
    spec = runners.ENVIRONMENT_EXPRESSION_DATASETS[m.DATASET_NAME]
    assert spec["root"] == m.DATASET_ROOT
    assert spec["root"] == "data/torchcell/single_channel_microarray_causton2001"
    assert spec["expected_count"] == m.N_RELEASED_SAMPLES == 45
    assert spec["provenance"].citation_key == m.CITATION_KEY
    sentinel = VerificationReport(
        dataset_name=m.DATASET_NAME, provenance=Provenance(source_uri="synthetic")
    )
    seen: list[tuple[str, str]] = []

    def fake(dataset_root: str, data_root: str) -> VerificationReport:
        seen.append((dataset_root, data_root))
        return sentinel

    monkeypatch.setattr(m, "verify_build", fake)
    assert spec["verify"]("/store", "/root") is sentinel
    assert seen == [("/store", "/root")]


# --------------------------------------------------------------------------- #
# Mirror-backed audits
# --------------------------------------------------------------------------- #
def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    if _LIBRARY is None or not (_LIBRARY / m.CITATION_KEY).is_dir():
        pytest.skip("torchcell-library mirror not mounted")
    values = [value for value in vars(m).values() if isinstance(value, SourcedValue)]
    assert len(values) == 32
    for value in values:
        result = audit_sourced_value(value, _LIBRARY)
        assert result.passed, f"{value.value!r}: {result.message}"


@pytest.fixture
def built(tmp_path: Path) -> m.SingleChannelMicroarrayCauston2001Dataset:
    """The dataset built from the pinned mirror files copied into a fresh root."""
    si1 = _mirror_file(m.SI1_REL)
    si2 = _mirror_file(m.SI2_REL)
    if si1 is None or si2 is None:
        pytest.skip("Causton 2001 raw mirror not mounted")
    root = tmp_path / "single_channel_microarray_causton2001"
    (root / "raw").mkdir(parents=True)
    shutil.copyfile(si1, root / "raw" / m.SI1_FILENAME)
    shutil.copyfile(si2, root / "raw" / m.SI2_FILENAME)
    return m.SingleChannelMicroarrayCauston2001Dataset(root=str(root))


@pytest.mark.data
def test_the_release_builds_45_records_holding_all_275419_released_values(
    built: m.SingleChannelMicroarrayCauston2001Dataset,
) -> None:
    """6,191 ORF rows x 45 columns, less the 3,176 empty cells, value and call alike."""
    assert len(built) == 45
    labels = [built[i]["experiment"]["phenotype"]["replicate_id"] for i in range(45)]
    assert labels == m.SAMPLE_COLUMNS
    sizes: dict[str, int] = {}
    n_present = 0
    n_floor = 0
    for i in range(45):
        phenotype = built[i]["experiment"]["phenotype"]
        assert set(phenotype["detection_call"]) == set(
            phenotype["expression_intensity"]
        )
        sizes[labels[i]] = len(phenotype["expression_intensity"])
        n_present += sum(c == "present" for c in phenotype["detection_call"].values())
        n_floor += sum(v == 20.0 for v in phenotype["expression_intensity"].values())
        assert min(phenotype["expression_intensity"].values()) >= 20.0
    assert sum(sizes.values()) == 275_419
    assert n_present == 207_452
    assert n_floor == 32_099
    assert sizes["Heat 0' (A)"] == sizes["Acid 40'"] == 6191
    assert (
        sizes["Acid 60'"] == sizes["Peroxide 120'"] == sizes["msn2/4 acid 0'"] == 6135
    )
    assert sizes["NaCl 0'"] == sizes["Sorbitol 120'"] == 6015
    assert sorted(set(sizes.values())) == [6015, 6135, 6191]
    log = json.loads(Path(built.preprocess_dir, "dropped_records.json").read_text())
    assert (log["source_records"], log["kept_records"]) == (45, 45)
    assert (log["source_values"], log["kept_values"]) == (275_419, 275_419)


@pytest.mark.data
def test_named_records_carry_the_released_cells(
    built: m.SingleChannelMicroarrayCauston2001Dataset,
) -> None:
    """Cells of YAL001C (TFC3), YAL002W (VPS8) and YAL003W (EFB1) read off si1.txt."""
    heat_a = built[0]["experiment"]["phenotype"]
    assert heat_a["replicate_id"] == "Heat 0' (A)"
    assert heat_a["expression_intensity"]["YAL001C"] == 126.0
    assert heat_a["detection_call"]["YAL001C"] == "present"
    assert heat_a["expression_intensity"]["YAL003W"] == 9651.0
    heat_b = built[1]["experiment"]["phenotype"]
    assert heat_b["expression_intensity"]["YAL001C"] == 114.6
    heat_120 = built[6]["experiment"]
    assert heat_120["phenotype"]["replicate_id"] == "Heat 120'"
    assert heat_120["phenotype"]["expression_intensity"]["YAL001C"] == 59.3
    assert heat_120["phenotype"]["detection_call"]["YAL001C"] == "absent"
    assert heat_120["environment"]["duration_hours"] == 2.0
    acid_10 = built[m.SAMPLE_COLUMNS.index("Acid 10'")]["experiment"]["phenotype"]
    assert acid_10["expression_intensity"]["YAL001C"] == 437.4
    assert acid_10["expression_intensity"]["YAL002W"] == 141.1
    reference = built[0]["reference"]["phenotype_reference"]
    assert reference["expression_intensity"]["YAL001C"] == pytest.approx(120.3)
    assert reference["detection_call"] is None


@pytest.mark.data
def test_the_twice_released_time_zero_columns_stay_separate_records(
    built: m.SingleChannelMicroarrayCauston2001Dataset,
) -> None:
    """Acid/Alkali 0' (A), (B) and NaCl/Sorbitol 0' are released twice; both are kept."""
    for first, second in (
        ("Acid 0' (A)", "Alkali 0' (A)"),
        ("Acid 0' (B)", "Alkali 0' (B)"),
        ("NaCl 0'", "Sorbitol 0'"),
    ):
        a = built[m.SAMPLE_COLUMNS.index(first)]["experiment"]["phenotype"]
        b = built[m.SAMPLE_COLUMNS.index(second)]["experiment"]["phenotype"]
        assert a["expression_intensity"] == b["expression_intensity"]
        assert a["detection_call"] == b["detection_call"]
        assert (a["replicate_id"], b["replicate_id"]) == (first, second)
