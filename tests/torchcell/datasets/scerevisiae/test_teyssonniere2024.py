# tests/torchcell/datasets/scerevisiae/test_teyssonniere2024.py
# [[tests.torchcell.datasets.scerevisiae.test_teyssonniere2024]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_teyssonniere2024.py
"""Teyssonniere 2024 proteome loaders, built end to end on a synthetic deposit.

The genotype half reuses the Caudal 2024 synthetic Peter tier
(``test_caudal2024_synthetic``): Peter isolates AAA, SACE_YAU and ZZZ among them. The
deposit is written here as a zip with the release's member paths. Release strain
columns: AAA, SACE.YAU (the release's dotted spelling of SACE_YAU), ZZZ, XTRA.QQQ (no
Peter genome) and Reference (FY4), so four build (FY4 last, on its own reference genome
with no perturbation) and XTRA.QQQ is held out.

The 80% matrix (linear MaxLFQ, ``NA`` = missing)::

    Protein.Group  AAA   SACE.YAU  ZZZ   XTRA.QQQ  Reference
    YAL001C        10.0  30.0      20.0  5.0       7.0
    YBR001W        NA    4.0       6.0   6.0       8.0
    Q0010          2.0   NA        NA    NA        NA

The reference is the Reference column: YAL001C 7.0 and YBR001W 8.0. Q0010 has no
reference key, so AAA's Q0010 is the one stored value without a reference. The 30%
matrix adds YCR001W and re-quantifies YAL001C::

    Protein.Group  AAA   SACE.YAU  ZZZ   XTRA.QQQ  Reference
    YAL001C        11.0  31.0      21.0  5.5       7.5
    YBR001W        NA    4.0       6.0   6.0       8.0
    Q0010          2.0   NA        NA    NA        NA
    YCR001W        NA    9.0       NA    1.0       3.0
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import os.path as osp
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.torchcell.datasets.scerevisiae.test_caudal2024_synthetic import (
    _absent,
    _descriptor,
    _present,
    _raw_bytes,
    _variant,
    _write_peter_tier,
    _write_sgd_tier,
)
from torchcell.data import ManifestPinMismatchError, RawSha256MismatchError
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    Environment,
    GenePerturbationType,
    Genotype,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    ReferenceGenome,
    Temperature,
)
from torchcell.datasets.scerevisiae import teyssonniere2024 as m
from torchcell.sequence import natural_isolate as ni
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    audit_sourced_value,
)

_HEADER = ["Protein.Group", "AAA", "SACE.YAU", "ZZZ", "XTRA.QQQ", "Reference"]
_MATRIX_ROWS = [
    ["YAL001C", "10.0", "30.0", "20.0", "5.0", "7.0"],
    ["YBR001W", "NA", "4.0", "6.0", "6.0", "8.0"],
    ["Q0010", "2.0", "NA", "NA", "NA", "NA"],
]
_DETECTION30_ROWS = [
    ["YAL001C", "11.0", "31.0", "21.0", "5.5", "7.5"],
    ["YBR001W", "NA", "4.0", "6.0", "6.0", "8.0"],
    ["Q0010", "2.0", "NA", "NA", "NA", "NA"],
    ["YCR001W", "NA", "9.0", "NA", "1.0", "3.0"],
]
_INFO_HEADER = "Strain_name;Standardized_name;Isolation;Ploidy;Aneuploidies"
_INFO_ROWS = [
    "CBS1;AAA;Wine;2;euploid",
    "YJM1;SACE_YAU;Clinical;2;euploid",
    "F25;XTRA_QQQ;Flor;3;",
    "FY4;Reference;Lab strain;1;",
]


def _tsv(rows: list[list[str]], header: list[str] | None = None) -> bytes:
    lines = ["\t".join(header or _HEADER), *("\t".join(row) for row in rows)]
    return ("\n".join(lines) + "\n").encode()


def _info(rows: list[str] | None = None) -> bytes:
    return ("\r\n".join([_INFO_HEADER, *(rows or _INFO_ROWS)]) + "\r\n").encode(
        "latin1"
    )


def _members() -> dict[str, bytes]:
    return {
        m.MATRIX_MEMBER: _tsv(_MATRIX_ROWS),
        m.DETECTION30_MEMBER: _tsv(_DETECTION30_ROWS),
        m.STRAIN_INFO_MEMBER: _info(),
    }


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pin_members(monkeypatch: pytest.MonkeyPatch, members: dict[str, bytes]) -> None:
    """Point the member pins at the synthetic members (the real pins are the release's)."""
    monkeypatch.setattr(
        m.ProteomeTeyssonniere2024Dataset,
        "member_sha256",
        _sha(members[m.MATRIX_MEMBER]),
    )
    monkeypatch.setattr(
        m.ProteomeDetection30Teyssonniere2024Dataset,
        "member_sha256",
        _sha(members[m.DETECTION30_MEMBER]),
    )
    monkeypatch.setattr(
        m, "STRAIN_INFO_MEMBER_SHA256", _sha(members[m.STRAIN_INFO_MEMBER])
    )


def _write_raw(raw: Path, members: dict[str, bytes] | None = None) -> None:
    raw.mkdir(parents=True)
    (raw / m.ZIP_NAME).write_bytes(_zip(members or _members()))
    peter = _raw_bytes()
    for name in ni.GENOTYPE_FILES:
        (raw / name).write_bytes(peter[name])


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    _write_sgd_tier(root)
    _write_peter_tier(root)
    _pin_members(monkeypatch, _members())
    return root


@pytest.fixture
def proteome(data_root: Path, tmp_path: Path) -> m.ProteomeTeyssonniere2024Dataset:
    root = tmp_path / "proteome"
    _write_raw(root / "raw")
    return m.ProteomeTeyssonniere2024Dataset(root=str(root))


@pytest.fixture
def detection30(
    data_root: Path, tmp_path: Path
) -> m.ProteomeDetection30Teyssonniere2024Dataset:
    root = tmp_path / "detection30"
    _write_raw(root / "raw")
    return m.ProteomeDetection30Teyssonniere2024Dataset(root=str(root))


# Genotypes: the Caudal construction on the shared synthetic Peter tier.
_GENOTYPES: dict[str, list[GenePerturbationType]] = {
    "AAA": [
        _variant("AAA", "Q0010", "COX1", "AAA_Q0010_COX1"),
        _present("AAA", "2-EC1118_1F14_0012g", 2.5),
        _absent("AAA", "YAL005C", "3-YAL005C_NumOfGenes_3"),
    ],
    "SACE_YAU": [
        _variant("SACE_YAU", "YAL001C", "TFC3", "SACE_YAU_YAL001C_TFC3"),
        _variant("SACE_YAU", "YBR001W", "YBR001W", "SACE_YAU_YBR001W_"),
        _present("SACE_YAU", "5-contig_7", 1.0),
        _absent("SACE_YAU", "YCR001W", "6-YCR001W"),
    ],
    "ZZZ": [
        _variant("ZZZ", "YAL001C", "TFC3", "ZZZ_YAL001C_TFC3"),
        _absent("ZZZ", "YBR001W", "4-YBR001W"),
    ],
}
_ENV = Environment(
    media=m.TEYSSONNIERE_SC, temperature=Temperature(value=30), duration_hours=8.0
)
_S288C = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain="S288C",
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)
_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_applicable_single_measurement,
    note=m.SINGLE_SAMPLE_SE_NOTE,
)


def _phenotype(values: dict[str, float], kind: str) -> ProteinAbundancePhenotype:
    return ProteinAbundancePhenotype(
        protein_abundance=values,
        protein_abundance_se=None,
        n_replicates={k: 1 for k in values},
        measurement_type=kind,
        provenance_gaps=[_SE_GAP],
    )


def _experiment(
    name: str, genotype: Genotype, values: dict[str, float], kind: str
) -> ProteinAbundanceExperiment:
    return ProteinAbundanceExperiment(
        dataset_name=name,
        genotype=genotype,
        environment=_ENV,
        phenotype=_phenotype(values, kind),
    )


def _isolate(strain: str) -> Genotype:
    return Genotype(
        perturbations=_GENOTYPES[strain], natural_isolate=_descriptor(strain)
    )


def _reference(
    name: str, values: dict[str, float], kind: str, genome: ReferenceGenome = _S288C
) -> ProteinAbundanceExperimentReference:
    return ProteinAbundanceExperimentReference(
        dataset_name=name,
        genome_reference=genome,
        environment_reference=_ENV,
        phenotype_reference=_phenotype(values, kind),
    )


_FY4 = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain="FY4",
    ploidy="haploid",
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)


# --------------------------------------------------------------------------- #
# end-to-end builds
# --------------------------------------------------------------------------- #
def test_proteome_builds_three_isolates_and_fy4_against_the_reference_column(
    proteome: m.ProteomeTeyssonniere2024Dataset,
) -> None:
    """AAA, SACE_YAU and ZZZ build in Peter-code order, FY4 last; 'NA' is key-absent;
    XTRA.QQQ builds nothing; the reference is the Reference column's measured cells.
    """
    name, kind = "ProteomeTeyssonniere2024Dataset", m.MEASUREMENT_TYPE
    assert len(proteome) == 4
    expected = [
        _experiment(name, _isolate("AAA"), {"YAL001C": 10.0, "Q0010": 2.0}, kind),
        _experiment(
            name, _isolate("SACE_YAU"), {"YAL001C": 30.0, "YBR001W": 4.0}, kind
        ),
        _experiment(name, _isolate("ZZZ"), {"YAL001C": 20.0, "YBR001W": 6.0}, kind),
    ]
    reference = _reference(name, {"YAL001C": 7.0, "YBR001W": 8.0}, kind)
    for i, experiment in enumerate(expected):
        assert proteome[i]["experiment"] == experiment.model_dump()
        assert proteome[i]["reference"] == reference.model_dump()
    fy4 = _experiment(
        name, Genotype(perturbations=[]), {"YAL001C": 7.0, "YBR001W": 8.0}, kind
    )
    assert proteome[3]["experiment"] == fy4.model_dump()
    assert (
        proteome[3]["reference"]
        == _reference(name, {"YAL001C": 7.0, "YBR001W": 8.0}, kind, _FY4).model_dump()
    )
    assert "natural_isolate" not in proteome[3]["experiment"]["genotype"]
    assert proteome[0]["publication"] == m.PUBLICATION.model_dump()
    assert m.PUBLICATION.doi_url == "https://doi.org/10.1073/pnas.2319211121"
    assert m.PUBLICATION.pubmed_id is None
    data = pd.read_csv(osp.join(proteome.preprocess_dir, "data.csv"))
    assert data["strain_id"].tolist() == ["AAA", "SACE_YAU", "ZZZ", "FY4"]


def test_detection30_builds_its_own_values_and_measurement_type(
    detection30: m.ProteomeDetection30Teyssonniere2024Dataset,
) -> None:
    """The 30% member is its own store: four proteins, its own quantities and type."""
    name = "ProteomeDetection30Teyssonniere2024Dataset"
    kind = m.DETECTION30_MEASUREMENT_TYPE
    assert kind != m.MEASUREMENT_TYPE
    assert len(detection30) == 4
    expected = [
        _experiment(name, _isolate("AAA"), {"YAL001C": 11.0, "Q0010": 2.0}, kind),
        _experiment(
            name,
            _isolate("SACE_YAU"),
            {"YAL001C": 31.0, "YBR001W": 4.0, "YCR001W": 9.0},
            kind,
        ),
        _experiment(name, _isolate("ZZZ"), {"YAL001C": 21.0, "YBR001W": 6.0}, kind),
    ]
    reference = _reference(name, {"YAL001C": 7.5, "YBR001W": 8.0, "YCR001W": 3.0}, kind)
    for i, experiment in enumerate(expected):
        assert detection30[i]["experiment"] == experiment.model_dump()
        assert detection30[i]["reference"] == reference.model_dump()


def test_ledger_accounts_for_every_column_and_cell(
    proteome: m.ProteomeTeyssonniere2024Dataset,
) -> None:
    """5 strain columns = 4 built + 1 refused; 15 cells = 10 measured + 5 'NA'; the
    refused column holds 2 measured cells, so 8 measured values are stored; AAA's Q0010
    is the one stored value on a protein the Reference column left 'NA'.
    """
    ledger = m.ProteomeLedger.model_validate_json(
        Path(proteome.preprocess_dir, m.LEDGER_NAME).read_text()
    )
    assert ledger.member == m.MATRIX_MEMBER
    assert ledger.measurement_type == m.MEASUREMENT_TYPE
    assert (ledger.n_release_strain_columns, ledger.n_release_proteins) == (5, 3)
    assert (
        ledger.n_release_cells,
        ledger.n_release_measured,
        ledger.n_release_missing,
    ) == (15, 10, 5)
    assert [r.model_dump() for r in ledger.refused] == [
        {
            "release_code": "XTRA.QQQ",
            "strain_name": "F25",
            "ploidy": "3",
            "n_measured": 2,
            "n_missing": 1,
            "reason": "no Peter 2018 genome: 'XTRA_QQQ' is not an isolate of "
            "genesMatrix_PresenceAbsence.tab.gz, so no genotype can be written",
        }
    ]
    assert [(s.release_code, s.strain, s.ploidy) for s in ledger.s288c_derived] == [
        ("Reference", "FY4", "1")
    ]
    assert "Winston 1995" in ledger.s288c_derived[0].basis
    assert (ledger.n_built, ledger.n_measured_built, ledger.n_missing_built) == (
        4,
        8,
        4,
    )
    assert ledger.n_measured_built + ledger.refused[0].n_measured == 10
    assert ledger.missing_by_strain == {"AAA": 1, "SACE_YAU": 1, "ZZZ": 1, "FY4": 1}
    assert ledger.reference_release_code == "Reference"
    assert (ledger.n_reference_keys, ledger.n_measured_without_reference) == (2, 1)
    assert ledger.not_stored_members == m.NOT_STORED_MEMBERS
    genotype_ledger = json.loads(
        Path(proteome.preprocess_dir, m.GENOTYPE_LEDGER).read_text()
    )
    assert genotype_ledger


def test_build_verifies_the_archive_and_the_peter_files_before_reading(
    proteome: m.ProteomeTeyssonniere2024Dataset,
    data_root: Path,
    raw_pin_calls: list[Any],
) -> None:
    """The recorder saw the archive pin and the Peter-tier manifest pins."""
    from torchcell.sequence.genome.registry import PETER2018_1011, load_genome_manifest

    calls = [c for c in raw_pin_calls if c[1] == proteome.raw_dir]
    assert len(calls) == 1
    pins = calls[0][2]
    assert sorted(pins) == sorted(m.RAW_FILES)
    assert pins[m.ZIP_NAME] == m.ZIP_SHA256
    tier = load_genome_manifest(PETER2018_1011, str(data_root))
    for name in ni.GENOTYPE_FILES:
        assert pins[name] == tier.record(name).sha256


def test_an_off_pin_archive_is_refused_before_any_record(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.data.experiment_dataset import verify_raw_files

    monkeypatch.setattr(m, "verify_raw_files", verify_raw_files)
    root = tmp_path / "offpin"
    _write_raw(root / "raw")
    with pytest.raises(RawSha256MismatchError, match=m.ZIP_NAME):
        m.ProteomeTeyssonniere2024Dataset(root=str(root))
    assert not (root / "processed" / "lmdb").exists()


def test_an_off_pin_member_is_refused_before_any_record(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each member read is pinned again by its own digest, inside the pinned archive."""
    monkeypatch.setattr(
        m.ProteomeTeyssonniere2024Dataset, "member_sha256", m.MATRIX_MEMBER_SHA256
    )
    root = tmp_path / "offmember"
    _write_raw(root / "raw")
    with pytest.raises(m.ZipMemberSha256MismatchError) as err:
        m.ProteomeTeyssonniere2024Dataset(root=str(root))
    assert err.value.member == m.MATRIX_MEMBER
    assert err.value.expected == m.MATRIX_MEMBER_SHA256
    assert err.value.observed == _sha(_tsv(_MATRIX_ROWS))
    assert not (root / "processed" / "lmdb").exists()


def test_a_matrix_without_exactly_one_reference_column_stops_the_build(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = _members()
    members[m.MATRIX_MEMBER] = _tsv(
        [row[:-1] for row in _MATRIX_ROWS], header=_HEADER[:-1]
    )
    _pin_members(monkeypatch, members)
    root = tmp_path / "noreference"
    _write_raw(root / "raw", members)
    with pytest.raises(ValueError, match="exactly one 'Reference' column"):
        m.ProteomeTeyssonniere2024Dataset(root=str(root))


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def test_abundance_matrix_reads_na_as_missing_and_keeps_the_decimal_text() -> None:
    values = m.abundance_matrix(
        _tsv([["YAL003W", "21378.5800918046", "NA", "6.33420755800296", "1", "2"]])
    )
    assert list(values.columns) == _HEADER[1:]
    assert list(values.index) == ["YAL003W"]
    assert values.loc["YAL003W", "AAA"] == 21378.5800918046
    assert values.loc["YAL003W", "ZZZ"] == 6.33420755800296
    assert bool(pd.isna(values.loc["YAL003W", "SACE.YAU"]))
    assert int(values.isna().to_numpy().sum()) == 1


@pytest.mark.parametrize(
    ("rows", "header", "message"),
    [
        ([["YAL001C", "1", "2", "3", "4", ""]], None, "empty cell"),
        ([["YAL001C", "1", "2", "3", "4", "0"]], None, "non-finite or non-positive"),
        ([["YAL001C", "1", "2", "3", "4", "-1"]], None, "non-finite or non-positive"),
        ([["YAL001C", "1", "2", "3", "4", "inf"]], None, "non-finite or non-positive"),
        ([["YAL001C", "1", "2", "3", "4", "n/a"]], None, "could not convert"),
        (
            [
                ["YAL001C", "1", "2", "3", "4", "5"],
                ["YAL001C", "1", "2", "3", "4", "5"],
            ],
            None,
            "repeats a protein",
        ),
        (
            [["YAL001C", "1", "2", "3", "4", "5"]],
            ["Protein.Group", "AAA", "AAA", "ZZZ", "XTRA.QQQ", "Reference"],
            "repeats a strain column",
        ),
        (
            [["YAL001C", "1", "2", "3", "4", "5"]],
            ["Protein", "AAA", "SACE.YAU", "ZZZ", "XTRA.QQQ", "Reference"],
            "first column is 'Protein'",
        ),
    ],
)
def test_abundance_matrix_refuses_what_the_release_does_not_hold(
    rows: list[list[str]], header: list[str] | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        m.abundance_matrix(_tsv(rows, header))


def test_peter_code_restores_the_underscore_prefixes() -> None:
    assert m.peter_code("SACE.YAB") == "SACE_YAB"
    assert m.peter_code("XTRA.DCZ") == "XTRA_DCZ"
    assert m.peter_code("AAA") == "AAA"


def test_the_reference_column_must_be_named_fy4_and_haploid() -> None:
    info = m.strain_info(_info())
    assert m.s288c_derived_isolate("Reference", info).strain == "FY4"
    renamed = m.strain_info(_info([*_INFO_ROWS[:3], "BY4741;Reference;Lab strain;1;"]))
    with pytest.raises(ValueError, match="names 'Reference' 'BY4741', not 'FY4'"):
        m.s288c_derived_isolate("Reference", renamed)
    diploid = m.strain_info(_info([*_INFO_ROWS[:3], "FY4;Reference;Lab strain;2;"]))
    with pytest.raises(ValueError, match="gives FY4 ploidy 2"):
        m.s288c_derived_isolate("Reference", diploid)
    with pytest.raises(ValueError, match="no row for 'Reference'"):
        m.s288c_derived_isolate("Reference", m.strain_info(_info(_INFO_ROWS[:3])))


def test_strain_info_refuses_a_repeated_name_and_a_missing_column() -> None:
    with pytest.raises(ValueError, match="repeats a standardized name"):
        m.strain_info(_info([_INFO_ROWS[0], _INFO_ROWS[0]]))
    with pytest.raises(ValueError, match="lacks columns"):
        m.strain_info(b"Strain_name;Standardized_name\r\nFY4;Reference\r\n")


def test_match_isolates_refuses_a_column_the_strain_table_does_not_know() -> None:
    """A column with no Peter genome is refused with or without a strain-table row."""
    values = m.abundance_matrix(
        _tsv(
            [["YAL001C", "1", "NA", "3"]],
            header=["Protein.Group", "AAA", "XTRA.NEW", "Reference"],
        )
    )
    matched, s288c, refused = m.match_isolates(values, {"AAA"}, m.strain_info(_info()))
    assert matched == {"AAA": "AAA"}
    assert [s.strain for s in s288c] == ["FY4"]
    assert [(r.release_code, r.strain_name, r.ploidy) for r in refused] == [
        ("XTRA.NEW", None, None)
    ]
    assert (refused[0].n_measured, refused[0].n_missing) == (0, 1)


def test_two_release_codes_on_one_peter_isolate_stop_the_build() -> None:
    values = m.abundance_matrix(
        _tsv(
            [["YAL001C", "1", "2", "3"]],
            header=["Protein.Group", "SACE.YAU", "SACE_YAU", "Reference"],
        )
    )
    with pytest.raises(ValueError, match="two release codes map to one Peter"):
        m.match_isolates(values, {"SACE_YAU"}, m.strain_info(_info()))


# --------------------------------------------------------------------------- #
# medium, environment, constants
# --------------------------------------------------------------------------- #
def test_medium_is_library_sc_with_the_papers_statements() -> None:
    """Same composition as the library SC; the paper's four statements are appended."""
    assert m.TEYSSONNIERE_SC.components == SC.components
    assert m.TEYSSONNIERE_SC.base_medium == "SC"
    added = m.TEYSSONNIERE_SC.provenance[len(SC.provenance) :]
    assert added == [
        m.SOURCED_VALUES[k] for k in ("medium", "ynb", "recipe", "liquid_culture")
    ]
    environment = m.culture_environment()
    assert environment.temperature == Temperature(value=30)
    assert environment.duration_hours == 8.0
    assert environment.aerobicity == "aerobic"


def test_the_loader_names_the_shared_genotype_files_and_classes() -> None:
    assert m.RAW_FILES == [m.ZIP_NAME, *ni.GENOTYPE_FILES]
    assert m.GENOTYPE_CLASSES == ni.ISOLATE_GENOTYPE_CLASSES
    assert m.CITATION_KEY == "teyssonniereSpecieswideQuantitativeTranscriptomes2024"
    assert m.S288C_DERIVED == {"Reference": "FY4"}
    assert sorted(m.NOT_STORED_MEMBERS) == sorted([m.KNN_MEMBER, m.MINVAL_MEMBER])
    for sv in [*m.SOURCED_VALUES.values(), *m.DEPOSIT_SOURCED_VALUES.values()]:
        assert sv.provenance.citation_key == m.CITATION_KEY
    for sv in m.SOURCED_VALUES.values():
        assert (sv.provenance.source_uri, sv.provenance.sha256) == (
            "paper.md",
            m.PAPER_MD_SHA256,
        )
    for sv in m.DEPOSIT_SOURCED_VALUES.values():
        assert sv.provenance.source_uri == f"{m.ZIP_REL}!{m.README_MEMBER}"
        assert sv.provenance.sha256 == m.README_MEMBER_SHA256


# --------------------------------------------------------------------------- #
# download
# --------------------------------------------------------------------------- #
def _write_mirror(data_root: Path, archive: bytes, recorded: str) -> None:
    mirror = m.raw_mirror_dir(str(data_root))
    (mirror / "data").mkdir(parents=True)
    (mirror / m.ZIP_REL).write_bytes(archive)
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": m.CITATION_KEY,
                "files": [
                    {
                        "path": m.ZIP_REL,
                        "role": "raw_data",
                        "bytes": len(archive),
                        "sha256": recorded,
                    }
                ],
            }
        )
    )


def test_download_links_the_mirror_archive_and_the_peter_files(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _zip(_members())
    monkeypatch.setattr(m, "ZIP_SHA256", _sha(archive))
    _write_mirror(data_root, archive, _sha(archive))
    cls = m.ProteomeTeyssonniere2024Dataset
    dataset = cls.__new__(cls)
    dataset.root = str(tmp_path / "dl")
    dataset.download()
    raw = Path(dataset.raw_dir)
    assert sorted(p.name for p in raw.iterdir()) == sorted(m.RAW_FILES)
    assert (raw / m.ZIP_NAME).read_bytes() == archive
    assert os.readlink(raw / m.ZIP_NAME) == str(
        data_root / "torchcell-raw" / m.CITATION_KEY / "data" / m.ZIP_NAME
    )
    tier = data_root / "torchcell-genomes" / "peter2018_1011_assemblies"
    assert os.readlink(raw / ni.PRESENCE_NAME) == str(tier / ni.PRESENCE_NAME)


def test_download_refuses_a_manifest_that_records_another_digest(
    data_root: Path, tmp_path: Path
) -> None:
    _write_mirror(data_root, _zip(_members()), "0" * 64)
    cls = m.ProteomeDetection30Teyssonniere2024Dataset
    dataset = cls.__new__(cls)
    dataset.root = str(tmp_path / "dl")
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()
    assert list(Path(dataset.raw_dir).iterdir()) == []


# --------------------------------------------------------------------------- #
# the real release (mirror-backed; run with --data)
# --------------------------------------------------------------------------- #
_DATA_ROOT = os.environ.get("DATA_ROOT", "")
_LIBRARY = osp.join(_DATA_ROOT, "torchcell-library")
_ZIP = osp.join(_DATA_ROOT, m.RAW_DIR_REL, m.ZIP_REL)
_needs_library = pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, m.CITATION_KEY)),
    reason="requires the Teyssonniere 2024 library mirror at $DATA_ROOT",
)
_needs_mirror = pytest.mark.skipif(
    not osp.isfile(_ZIP), reason="requires the Teyssonniere 2024 raw mirror"
)


@pytest.mark.data
@_needs_library
@pytest.mark.parametrize("key", sorted(m.SOURCED_VALUES))
def test_every_sourced_value_audits_against_the_mirror(key: str) -> None:
    """Each quote is a verbatim substring of ``paper.md`` at the pinned sha256."""
    result = audit_sourced_value(m.SOURCED_VALUES[key], _LIBRARY)
    assert result.passed, result.message


@pytest.mark.data
@_needs_mirror
def test_the_deposited_archive_and_its_readme_carry_the_quoted_statements() -> None:
    """The archive is the pinned one and every README quote is in the pinned member."""
    digest = hashlib.sha256()
    with open(_ZIP, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == m.ZIP_SHA256
    readme = m.read_member(_ZIP, m.README_MEMBER, m.README_MEMBER_SHA256).decode()
    for sv in m.DEPOSIT_SOURCED_VALUES.values():
        assert sv.quote in readme


@pytest.mark.data
@_needs_mirror
def test_the_deposited_matrices_parse_to_the_measured_counts() -> None:
    """80% member: 630 proteins x 942 strain columns, 574,019 measured and 19,441 'NA'.
    30% member: 887 x 942, 729,078 measured and 106,476 'NA'; it holds all 630 proteins
    of the first on the same columns. Named cells are the released decimals.
    """
    values = m.abundance_matrix(
        m.read_member(_ZIP, m.MATRIX_MEMBER, m.MATRIX_MEMBER_SHA256)
    )
    assert values.shape == (630, m.RELEASED_STRAIN_COLUMNS) == (630, 942)
    assert int(values.notna().to_numpy().sum()) == 574019
    assert int(values.isna().to_numpy().sum()) == 19441
    assert values.loc["YAL003W", "AAA"] == 21378.5800918046
    assert values.loc["YAL003W", "AAD"] == 28198.6040292803
    assert values.loc["YAL005C", "AAA"] == 11890.8702684655
    assert values.loc["YAL003W", "Reference"] == 28792.9597116284
    assert values.loc["YAL005C", "SACE.YAB"] == 4115.07346111662
    assert float(values.min().min()) == 6.33420755800296
    assert int(values["Reference"].isna().sum()) == 52
    wide = m.abundance_matrix(
        m.read_member(_ZIP, m.DETECTION30_MEMBER, m.DETECTION30_MEMBER_SHA256)
    )
    assert wide.shape == (887, 942)
    assert int(wide.notna().to_numpy().sum()) == 729078
    assert int(wide.isna().to_numpy().sum()) == 106476
    assert list(wide.columns) == list(values.columns)
    assert set(values.index) <= set(wide.index)
    assert wide.loc["YAL003W", "AAA"] == 21283.4616808141
    assert wide.loc["YAL003W", "Reference"] == 28792.9597115508
    assert int(wide["Reference"].isna().sum()) == 208


@pytest.mark.data
@_needs_mirror
def test_the_deposited_columns_are_940_peter_isolates_fy4_and_one_held_out() -> None:
    """942 strain columns = 940 Peter isolates + Reference (FY4) + XTRA.DCZ (F25,
    ploidy 3, no Peter genome), so 941 records are built per matrix and one column is
    held out with its measured cells counted.
    """
    from torchcell.sequence.genome.registry import PETER2018_1011, resolve

    presence = resolve(PETER2018_1011, ni.PRESENCE_NAME, data_root=_DATA_ROOT)
    panel = ni.panel_isolates(Path(presence).parent)
    info = m.strain_info(
        m.read_member(_ZIP, m.STRAIN_INFO_MEMBER, m.STRAIN_INFO_MEMBER_SHA256)
    )
    assert len(info) == 1040
    for member, sha, measured in [
        (m.MATRIX_MEMBER, m.MATRIX_MEMBER_SHA256, 574019),
        (m.DETECTION30_MEMBER, m.DETECTION30_MEMBER_SHA256, 729078),
    ]:
        values = m.abundance_matrix(m.read_member(_ZIP, member, sha))
        matched, s288c, refused = m.match_isolates(values, panel, info)
        assert len(matched) == 940
        assert [(s.release_code, s.strain) for s in s288c] == [("Reference", "FY4")]
        assert tuple(r.release_code for r in refused) == m.EXPECTED_REFUSED
        assert (refused[0].strain_name, refused[0].ploidy) == ("F25", "3")
        assert len(matched) + len(s288c) == m.EXPECTED_RECORDS == 941
        built = values[[*matched, "Reference"]]
        assert int(built.notna().to_numpy().sum()) + refused[0].n_measured == measured
    assert matched["SACE.YAB"] == "SACE_YAB"


@pytest.mark.data
@_needs_mirror
def test_the_imputed_members_repeat_every_measured_cell_of_the_stored_matrix() -> None:
    """The KNN and minVal members hold no 'NA' and equal the non-imputed member on its
    574,019 measured cells, so leaving them out drops no measurement.
    """
    values = m.abundance_matrix(
        m.read_member(_ZIP, m.MATRIX_MEMBER, m.MATRIX_MEMBER_SHA256)
    )
    measured = values.notna().to_numpy()
    for member, sha in [
        (m.KNN_MEMBER, m.KNN_MEMBER_SHA256),
        (m.MINVAL_MEMBER, m.MINVAL_MEMBER_SHA256),
    ]:
        imputed = m.abundance_matrix(m.read_member(_ZIP, member, sha))
        assert imputed.shape == values.shape
        assert list(imputed.index) == list(values.index)
        assert list(imputed.columns) == list(values.columns)
        assert int(imputed.isna().to_numpy().sum()) == 0
        assert bool((imputed.to_numpy()[measured] == values.to_numpy()[measured]).all())


@pytest.mark.data
@pytest.mark.parametrize(
    ("cls", "store", "proteins", "stored", "held_out", "reference_keys", "aaa"),
    [
        (
            m.ProteomeTeyssonniere2024Dataset,
            m.STORE,
            630,
            573570,
            449,
            578,
            (21378.5800918046, 28792.9597116284),
        ),
        (
            m.ProteomeDetection30Teyssonniere2024Dataset,
            m.DETECTION30_STORE,
            887,
            728503,
            575,
            679,
            (21283.4616808141, 28792.9597115508),
        ),
    ],
    ids=["detection80", "detection30"],
)
def test_the_built_store_holds_941_records_and_every_built_measurement(
    cls: type[m._TeyssonniereProteomeDataset],
    store: str,
    proteins: int,
    stored: int,
    held_out: int,
    reference_keys: int,
    aaa: tuple[float, float],
) -> None:
    """942 released strain columns, 941 records, 1 column held out (XTRA.DCZ); stored
    values plus the held-out column's measured cells equal the released measured cells.
    Record 0 is AAA, record 868 SACE_YAB, record 940 FY4 on its own reference genome.
    """
    root = osp.join(_DATA_ROOT, "data/torchcell", store)
    if not osp.isdir(osp.join(root, "processed", "lmdb")):
        pytest.skip(f"dev store {store} is not built on this machine")
    dataset = cls(root=root)
    assert len(dataset) == m.EXPECTED_RECORDS == 941
    ledger = m.ProteomeLedger.model_validate_json(
        Path(dataset.preprocess_dir, m.LEDGER_NAME).read_text()
    )
    assert ledger.n_release_strain_columns == m.RELEASED_STRAIN_COLUMNS == 942
    assert ledger.n_release_proteins == proteins
    assert tuple(r.release_code for r in ledger.refused) == m.EXPECTED_REFUSED
    assert ledger.refused[0].n_measured == held_out
    assert ledger.n_measured_built == stored
    assert ledger.n_release_measured == stored + held_out
    assert ledger.n_reference_keys == reference_keys
    n_values = sum(
        len(dataset[i]["experiment"]["phenotype"]["protein_abundance"])
        for i in range(len(dataset))
    )
    assert n_values == stored
    first = dataset[0]
    genotype = first["experiment"]["genotype"]
    assert genotype["natural_isolate"]["isolate"] == "AAA"
    phenotype = first["experiment"]["phenotype"]
    assert phenotype["protein_abundance"]["YAL003W"] == aaa[0]
    assert phenotype["protein_abundance"]["YAL005C"] == 11890.8702684655
    assert set(phenotype["n_replicates"].values()) == {1}
    assert phenotype["measurement_type"] == cls.measurement_type
    reference = first["reference"]
    assert reference["genome_reference"]["strain"] == "S288C"
    assert reference["phenotype_reference"]["protein_abundance"]["YAL003W"] == aaa[1]
    assert len(reference["phenotype_reference"]["protein_abundance"]) == reference_keys
    environment = first["experiment"]["environment"]
    assert environment["temperature"]["value"] == 30
    assert environment["duration_hours"] == 8.0
    assert environment["media"]["base_medium"] == "SC"
    yab = dataset[868]["experiment"]
    assert yab["genotype"]["natural_isolate"]["isolate"] == "SACE_YAB"
    assert yab["phenotype"]["protein_abundance"]["YAL005C"] == 4115.07346111662
    fy4 = dataset[940]
    assert fy4["experiment"]["genotype"]["perturbations"] == []
    assert fy4["reference"]["genome_reference"]["strain"] == "FY4"
    assert fy4["experiment"]["phenotype"]["protein_abundance"]["YAL005C"] == (
        33273.200505618
    )
    assert (
        fy4["experiment"]["phenotype"]["protein_abundance"]
        == reference["phenotype_reference"]["protein_abundance"]
    )
