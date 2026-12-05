# tests/torchcell/datasets/scerevisiae/test_tengolics2024.py
# [[tests.torchcell.datasets.scerevisiae.test_tengolics2024]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_tengolics2024.py
"""Tengolics 2024 loaders built end to end on synthetic workbooks and genome tier.

The Peter 2018 genome tier, the SGD FASTA and the reference-gene tarball are the Caudal
2024 synthetic fixtures (``test_caudal2024_synthetic``): isolates AAA, SACE_YAU and ZZZ.

Synthetic Dataset S6 (strain -> Peter 2018 id): ``Scer_A`` -> AAA, ``Scer_B`` ->
SACE_YAU, ``Scer_Q`` -> QQQ (not in the panel), ``Spar_X`` -> blank. ``Scer_C`` is not
listed. So ``Scer_A`` and ``Scer_B`` are stored and the other three are held out, one
per reason.

Synthetic Dataset S1 (Alanine, Glycine): strain-level rows for ``Scer_A``, ``Scer_B``,
``Spar_X`` and ``Scer_Q``; replicate rows for ``Scer_A`` (3 cultures, the first two
Alanine rows byte-identical) and ``Spar_X`` (2 cultures), so ``Scer_B`` has no
replicate rows and its strain-level ``n_replicates`` is the sheet's lowest count, 2.

Synthetic Dataset S2 (``pyruvate|3-oxopropanoate``, ``diacetyl``): ``Scer_A`` with 2
cultures (batches 1 and 2) and ``Scer_C`` with 1.

Synthetic Dataset S3 (succinate, Pyruvate): ``Scer_A`` with 3 cultures at OD 0.5, 0.3
and 0.5 (a tie), released in a different order per metabolite, ``Scer_B`` and
``Scer_Q`` with 1 culture each.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
import openpyxl
import pandas as pd
import pytest

from tests.torchcell.conftest import REAL_VERIFY_RAW_FILES
from tests.torchcell.datasets.scerevisiae import test_caudal2024_synthetic as caudal
from torchcell.data import Organism, RawSha256MismatchError
from torchcell.datasets.scerevisiae import tengolics2024 as m
from torchcell.sequence import natural_isolate as ni
from torchcell.sequence.genome.registry import PETER2018_1011, SGD_S288C_R64
from torchcell.sequence.natural_isolate import SGD_FSA_NAME
from torchcell.verification.report import FindingClass, Provenance
from torchcell.verification.sourced import ProvenanceGapReason, SourcedValue

Row = list[Any]
ID = m.STRAIN_ID

S6_ROWS: list[Row] = [
    [ID, "Species name", "Strain name", m.PETER_ID],
    ["Scer_A", "Saccharomyces cerevisiae", "A", "AAA"],
    ["Scer_B", "Saccharomyces cerevisiae", "B", "SACE_YAU"],
    ["Scer_Q", "Saccharomyces cerevisiae", "Q", "QQQ"],
    ["Spar_X", "Saccharomyces paradoxus", "X", None],
]

S1_STRAIN: list[Row] = [
    [ID, "Metabolite", "OD", "Measured intensity", "Normalized intensity"],
    ["Scer_A", "Alanine", 0.4, 100.5, 0.25],
    ["Scer_A", "Glycine", 0.4, 10.0, -0.5],
    ["Scer_B", "Alanine", 0.5, 80.0, -0.1],
    ["Scer_B", "Glycine", 0.5, 12.0, 0.3],
    ["Spar_X", "Alanine", 0.3, 50.0, 0.0],
    ["Spar_X", "Glycine", 0.3, 5.0, 0.0],
    ["Scer_Q", "Alanine", 0.6, 60.0, 0.1],
    ["Scer_Q", "Glycine", 0.6, 6.0, 0.2],
]
S1_REPLICATE: list[Row] = [
    [ID, "Metabolite", "PQN normalized concentration", "OD normalized concentration"],
    ["Scer_A", "Alanine", 2.0, 0.1],
    ["Scer_A", "Alanine", 2.0, 0.1],
    ["Scer_A", "Glycine", 1.0, -0.2],
    ["Spar_X", "Alanine", 3.0, 0.0],
    ["Scer_A", "Glycine", 4.0, 0.4],
    ["Spar_X", "Glycine", 1.5, 0.2],
    ["Scer_A", "Alanine", 8.0, 0.9],
    ["Scer_A", "Glycine", 0.5, -0.7],
    ["Spar_X", "Alanine", 3.5, 0.1],
    ["Spar_X", "Glycine", 2.5, 0.3],
]

PYR = "pyruvate|3-oxopropanoate"
S2_STRAIN: list[Row] = [
    [
        ID,
        "Putative metabolites",
        "KEGG ids of putative metabolites",
        "OD normalized intensity",
    ],
    ["Scer_A", PYR, "C00022|C00222", 0.05],
    ["Scer_A", "diacetyl", "C00741", -0.15],
    ["Scer_C", PYR, "C00022|C00222", 0.5],
    ["Scer_C", "diacetyl", "C00741", 0.6],
]
S2_REPLICATE: list[Row] = [
    [
        "Batch",
        ID,
        "Putative metabolites",
        "OD",
        "PQN normalized intensity",
        "OD normalized intensity",
    ],
    [1, "Scer_A", PYR, 0.2, 1000.0, 0.1],
    [2, "Scer_A", PYR, 0.3, 2000.0, 0.0],
    [1, "Scer_A", "diacetyl", 0.2, 30.0, -0.1],
    [2, "Scer_A", "diacetyl", 0.3, 40.0, -0.2],
    [1, "Scer_C", PYR, 0.25, 1500.0, 0.5],
    [1, "Scer_C", "diacetyl", 0.25, 35.0, 0.6],
]

PQN_LN = "PQN normalized concentration (ln)"
OD_NORM = "OD normalized concentration"
S3_STRAIN: list[Row] = [
    [ID, "Metabolite", "OD", PQN_LN, OD_NORM],
    ["Scer_A", "succinate", 0.43, 3.0, 0.3],
    ["Scer_A", "Pyruvate", 0.43, 6.0, 0.6],
    ["Scer_B", "succinate", 0.4, 2.0, 0.2],
    ["Scer_B", "Pyruvate", 0.4, 8.0, 0.8],
    ["Scer_Q", "succinate", 0.6, 9.0, 0.9],
    ["Scer_Q", "Pyruvate", 0.6, 9.5, 0.95],
]
S3_REPLICATE: list[Row] = [
    [ID, "Metabolite", "OD", PQN_LN, OD_NORM],
    ["Scer_A", "succinate", 0.5, 1.0, 0.1],
    ["Scer_B", "succinate", 0.4, 2.0, 0.2],
    ["Scer_A", "succinate", 0.3, 3.0, 0.3],
    ["Scer_A", "succinate", 0.5, 4.0, 0.4],
    ["Scer_Q", "succinate", 0.6, 9.0, 0.9],
    ["Scer_A", "Pyruvate", 0.3, 5.0, 0.5],
    ["Scer_A", "Pyruvate", 0.5, 6.0, 0.6],
    ["Scer_Q", "Pyruvate", 0.6, 9.5, 0.95],
    ["Scer_A", "Pyruvate", 0.5, 7.0, 0.7],
    ["Scer_B", "Pyruvate", 0.4, 8.0, 0.8],
]


def _xlsx(sheets: dict[str, list[Row]]) -> bytes:
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for title, rows in sheets.items():
        sheet = workbook.create_sheet(title)
        for row in rows:
            sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _workbook(spec: m.WorkbookSpec, strain: list[Row], replicate: list[Row]) -> bytes:
    return _xlsx({spec.strain_sheet: strain, spec.replicate_sheet: replicate})


S6_BYTES = _xlsx({"Sheet1": S6_ROWS})
WORKBOOK_BYTES: dict[str, bytes] = {
    m.AMINO_ACID.filename: _workbook(m.AMINO_ACID, S1_STRAIN, S1_REPLICATE),
    m.UNTARGETED.filename: _workbook(m.UNTARGETED, S2_STRAIN, S2_REPLICATE),
    m.TCA.filename: _workbook(m.TCA, S3_STRAIN, S3_REPLICATE),
}
CLASSES: tuple[type[m._Tengolics2024Dataset], ...] = (
    m.AminoAcidTengolics2024Dataset,
    m.UntargetedMetabolomeTengolics2024Dataset,
    m.TcaMetaboliteTengolics2024Dataset,
)
ORF_FASTA = ">YAL001C TFC3\nA\n>YBR001W NTH2\nA\n>Q0010 COX1\nA\n"
AAA_GENOTYPE = [
    ("natural_gene_absence", "YAL005C"),
    ("natural_gene_presence", "2-EC1118_1F14_0012g"),
    ("sequence_variant", "Q0010"),
]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A ``DATA_ROOT`` with the synthetic genome tiers and the fixture pins."""
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    monkeypatch.setattr(m, "STRAINS_SHA256", _sha(S6_BYTES))
    for cls in CLASSES:
        pinned = cls.spec.model_copy(
            update={"sha256": _sha(WORKBOOK_BYTES[cls.spec.filename])}
        )
        monkeypatch.setattr(cls, "spec", pinned)
    raw = caudal._raw_bytes()
    caudal._write_tier(
        root,
        SGD_S288C_R64,
        {
            SGD_FSA_NAME: caudal._SGD_FSA.encode(),
            "orf_coding_all_R64-4-1_20230830.fasta": ORF_FASTA.encode(),
            "rna_coding_R64-4-1_20230830.fasta": b">YNCA0001W tA\nA\n",
        },
    )
    caudal._write_tier(
        root, PETER2018_1011, {name: raw[name] for name in ni.GENOTYPE_FILES}
    )
    return root


def _store(data_root: Path, cls: type[m._Tengolics2024Dataset]) -> Path:
    """A store root holding the synthetic raw files, so ``download`` never runs."""
    root = data_root / "data" / "torchcell" / cls.__name__
    raw = root / "raw"
    raw.mkdir(parents=True)
    (raw / cls.spec.filename).write_bytes(WORKBOOK_BYTES[cls.spec.filename])
    (raw / m.STRAINS_FILENAME).write_bytes(S6_BYTES)
    for name, data in caudal._raw_bytes().items():
        if name in ni.GENOTYPE_FILES:
            (raw / name).write_bytes(data)
    return root


def _build(
    data_root: Path, cls: type[m._Tengolics2024Dataset]
) -> m._Tengolics2024Dataset:
    return cls(root=str(_store(data_root, cls)))


def _records(dataset: m._Tengolics2024Dataset) -> list[dict[str, Any]]:
    return [dataset[i] for i in range(len(dataset))]


def _raw_records(root: Path) -> list[dict[str, Any]]:
    env = lmdb.open(str(root / "processed" / "lmdb"), readonly=True, lock=False)
    with env.begin() as txn:
        out = [pickle.loads(v) for _, v in txn.cursor()]
    env.close()
    return out


def _ledger(dataset: m._Tengolics2024Dataset) -> dict[str, Any]:
    path = Path(dataset.preprocess_dir) / m.RELEASE_LEDGER
    loaded: dict[str, Any] = json.loads(path.read_text())
    return loaded


def _strain(record: dict[str, Any]) -> str:
    return str(record["experiment"]["genotype"]["perturbations"][0]["strain_id"])


def _read(tmp_path: Path, spec: m.WorkbookSpec, data: bytes) -> m.Release:
    path = tmp_path / spec.filename
    path.write_bytes(data)
    return m.read_release(str(path), spec)


# --------------------------------------------------------------------------- #
# Pure parts
# --------------------------------------------------------------------------- #
def test_every_class_declares_yeast_and_its_own_workbook() -> None:
    assert [cls.organism for cls in CLASSES] == [Organism.scerevisiae] * 3
    assert [cls.spec.filename for cls in CLASSES] == [
        "si2.xlsx",
        "si3.xlsx",
        "si4.xlsx",
    ]
    assert [spec.sha256 for spec in m.WORKBOOKS] == [
        "e7976ea81ed483e4afbc8655ebbe92f503cb9903f3021cea5b7ede7cfbe65ed0",
        "4e54000ff50000355e1c9907a84adef525c39165a1437e30f513f932dff939f3",
        "1673054553a4aea8f08af0d2b25e5d7042e3f79d08e2e9899fbac99fd0987f58",
    ]
    assert m.STRAINS_SHA256 == (
        "b1b5137941755891dfc86e0e6a74d25e0341f1723898a2099a2516592183d87f"
    )
    assert m.CITATION_KEY == "tengolicsMetabolicDomesticationSyndrome2024"


def test_sourced_values_are_pinned_to_the_mirror() -> None:
    for sourced in m.SOURCED_VALUES.values():
        assert sourced.provenance.citation_key == m.CITATION_KEY
        assert sourced.provenance.sha256 in {m.PAPER_MD_SHA256, m.SI_MD_SHA256}
        assert sourced.quote
    assert m.SOURCED_VALUES["untargeted_batch_replicates"].value == 4
    assert len(m.SHEET_SOURCED_VALUES) == 6
    sheet = m.SHEET_SOURCED_VALUES["Dataset S3 strain-level sheet"]
    assert sheet.quote == "Average of replicates"
    assert sheet.provenance.sha256 == m.TCA.sha256
    assert sheet.provenance.page == "sheet 'description sheet'"


def test_the_culture_environment_is_the_papers_sd_at_25_c() -> None:
    environment = m.culture_environment()
    assert environment.temperature is not None
    assert environment.temperature.value == 25.0
    assert environment.duration_hours == 10.0
    assert environment.aerobicity is None
    assert [g.field for g in environment.provenance_gaps] == ["aerobicity"]
    assert environment.media.state == "liquid"
    amounts: dict[str | None, float] = {}
    for component in environment.media.components:
        assert component.concentration is not None
        assert component.concentration.value is not None
        amounts[component.compound.name] = component.concentration.value
    assert sorted(amounts.values()) == [0.145, 0.5, 2.0]
    assert amounts["yeast nitrogen base (w/o amino acids)"] == 0.145


def test_read_peter_ids_keeps_the_released_id_and_blanks(tmp_path: Path) -> None:
    path = tmp_path / "si7.xlsx"
    path.write_bytes(S6_BYTES)
    ids = m.read_peter_ids(str(path))
    assert ids == {"Scer_A": "AAA", "Scer_B": "SACE_YAU", "Scer_Q": "QQQ", "Spar_X": ""}
    panel = {"AAA", "SACE_YAU"}
    assert m.host_fate("Scer_A", ids, panel) is m.HostFate.stored
    assert m.host_fate("Spar_X", ids, panel) is m.HostFate.no_peter_id
    assert m.host_fate("Scer_C", ids, panel) is m.HostFate.not_listed
    assert m.host_fate("Scer_Q", ids, panel) is m.HostFate.not_in_panel


def test_read_peter_ids_refuses_a_repeated_strain(tmp_path: Path) -> None:
    path = tmp_path / "si7.xlsx"
    path.write_bytes(_xlsx({"Sheet1": [*S6_ROWS, S6_ROWS[1]]}))
    with pytest.raises(m.ReleaseFormatError, match="more than once"):
        m.read_peter_ids(str(path))


def test_read_release_refuses_bad_sheets(tmp_path: Path) -> None:
    spec = m.AMINO_ACID
    no_column = [row[:3] for row in S1_REPLICATE]
    with pytest.raises(m.ReleaseFormatError, match="lacks columns"):
        _read(tmp_path, spec, _workbook(spec, S1_STRAIN, no_column))
    not_a_number = [*S1_REPLICATE[:-1], ["Spar_X", "Glycine", "NA", 0.3]]
    with pytest.raises(m.ReleaseFormatError, match="1 cells are not finite numbers"):
        _read(tmp_path, spec, _workbook(spec, S1_STRAIN, not_a_number))
    repeated = [*S1_STRAIN, S1_STRAIN[1]]
    with pytest.raises(m.ReleaseFormatError, match="1 .strain, metabolite. keys"):
        _read(tmp_path, spec, _workbook(spec, repeated, S1_REPLICATE))


def test_read_release_keeps_the_released_double_to_the_last_bit(tmp_path: Path) -> None:
    # Dataset S1's released Proline value of Scer_HN15; pd.to_numeric reads this text
    # as -0.003177197191384, a different double.
    released = -0.00317719719138408
    assert pd.to_numeric(pd.Series([repr(released)]))[0] != released
    replicate = [S1_REPLICATE[0], [*S1_REPLICATE[1][:2], released, released]]
    replicate += S1_REPLICATE[2:]
    release = _read(
        tmp_path, m.AMINO_ACID, _workbook(m.AMINO_ACID, S1_STRAIN, replicate)
    )
    pqn = release.replicate["PQN normalized concentration"]
    od = release.replicate["OD normalized concentration"]
    assert pqn.iloc[0] == released
    assert od.iloc[0] == released


def test_release_position_groups_non_contiguous_rows_into_cultures(
    tmp_path: Path,
) -> None:
    release = _read(tmp_path, m.AMINO_ACID, WORKBOOK_BYTES["si2.xlsx"])
    cultures = m.assign_cultures(release.replicate, m.AMINO_ACID)
    assert cultures["culture"].tolist() == [1, 2, 1, 1, 2, 1, 3, 3, 2, 2]
    assert list(cultures.columns[:2]) == [ID, "Metabolite"]
    assert m.od_offset_rank(cultures, m.AMINO_ACID) == 2


def test_od_rank_groups_shuffled_rows_and_counts_ties(tmp_path: Path) -> None:
    release = _read(tmp_path, m.TCA, WORKBOOK_BYTES["si4.xlsx"])
    cultures = m.assign_cultures(release.replicate, m.TCA)
    assert cultures["culture"].tolist() == [2, 1, 1, 3, 1, 1, 2, 1, 3, 1]
    assert m.tied_od_cultures(cultures) == 2
    assert "_od" not in cultures.columns


def test_uneven_replicate_rows_are_refused(tmp_path: Path) -> None:
    release = _read(tmp_path, m.AMINO_ACID, WORKBOOK_BYTES["si2.xlsx"])
    with pytest.raises(m.ReplicateAlignmentError, match=r"\['Spar_X'\]"):
        m.assign_cultures(release.replicate.iloc[:-1], m.AMINO_ACID)


def test_a_culture_with_two_released_ods_is_refused(tmp_path: Path) -> None:
    rows = [list(row) for row in S2_REPLICATE]
    rows[3][3] = 0.31
    release = _read(tmp_path, m.UNTARGETED, _workbook(m.UNTARGETED, S2_STRAIN, rows))
    with pytest.raises(m.ReplicateAlignmentError, match="1 cultures carry more than"):
        m.assign_cultures(release.replicate, m.UNTARGETED)


def test_offset_rank_tells_paired_rows_from_mispaired_rows() -> None:
    """Offsets a_m + b_m * OD_c have rank 1; mispairing the rows raises it."""
    rng = np.random.default_rng(0)
    metabolites = [f"m{i}" for i in range(5)]
    od = rng.uniform(0.2, 0.8, size=12)
    slope = rng.uniform(-1.0, 1.0, size=5)
    rows = [
        {
            ID: "Scer_A",
            "Metabolite": name,
            "culture": c + 1,
            PQN_LN: 1.0 + 0.1 * i + c + slope[i] * od[c],
            OD_NORM: float(c),
        }
        for i, name in enumerate(metabolites)
        for c in range(12)
    ]
    paired = pd.DataFrame(rows)
    assert m.od_offset_rank(paired, m.TCA) == 1
    mispaired = paired.copy()
    mispaired["culture"] = mispaired.groupby("Metabolite")["culture"].transform(
        lambda s: rng.permutation(s.to_numpy())
    )
    assert m.od_offset_rank(mispaired, m.TCA) == 5
    constant = paired.assign(**{PQN_LN: 1.0, OD_NORM: 0.0})
    assert m.od_offset_rank(constant, m.TCA) == 0


def test_a_strain_with_replicate_rows_missing_a_metabolite_is_refused(
    tmp_path: Path,
) -> None:
    strain = [*S1_STRAIN, ["Scer_A", "Serine", 0.4, 1.0, 0.0]]
    release = _read(
        tmp_path, m.AMINO_ACID, _workbook(m.AMINO_ACID, strain, S1_REPLICATE)
    )
    cultures = m.assign_cultures(release.replicate, m.AMINO_ACID)
    with pytest.raises(m.ReleaseFormatError, match=r"none for \['Serine'\]"):
        m.strain_profiles(release, cultures, m.AMINO_ACID)


def test_a_culture_that_repeats_a_metabolite_is_refused(tmp_path: Path) -> None:
    release = _read(tmp_path, m.AMINO_ACID, WORKBOOK_BYTES["si2.xlsx"])
    cultures = m.assign_cultures(release.replicate, m.AMINO_ACID)
    cultures["culture"] = 1
    with pytest.raises(m.ReplicateAlignmentError, match="repeats a metabolite"):
        m.replicate_profiles(cultures, m.AMINO_ACID)


def test_reference_phenotype_is_the_mean_with_its_standard_error() -> None:
    members = [
        m.Profile(
            strain_id=s,
            layer=m.Layer.strain,
            column="c",
            measurement_type="t",
            replicate_id=None,
            levels=levels,
            n_replicates=dict.fromkeys(levels, 1),
        )
        for s, levels in (("a", {"x": 1.0, "y": 5.0}), ("b", {"x": 3.0}))
    ]
    reference = m.reference_phenotype(members, "t")
    assert reference.metabolite_level == {"x": 2.0, "y": 5.0}
    assert reference.metabolite_level_se == {"x": 1.0}
    assert reference.n_replicates == {"x": 2, "y": 1}
    assert reference.replicate_id is None
    alone = m.reference_phenotype(members[1:], "t")
    assert alone.metabolite_level_se is None


# --------------------------------------------------------------------------- #
# Builds
# --------------------------------------------------------------------------- #
def test_amino_acid_build_stores_every_profile_of_the_two_isolates(
    data_root: Path,
) -> None:
    """10 records: Scer_A 2 strain-level + 3 cultures x 2 columns, Scer_B 2."""
    dataset = _build(data_root, m.AminoAcidTengolics2024Dataset)
    records = _records(dataset)
    assert len(records) == 10
    assert [_strain(r) for r in records] == ["AAA"] * 8 + ["SACE_YAU"] * 2
    phenotypes = [r["experiment"]["phenotype"] for r in records]
    assert [(p["measurement_type"], p["replicate_id"]) for p in phenotypes] == [
        ("lcms_strain_level_measured_intensity", None),
        ("lcms_strain_level_normalized_intensity", None),
        ("lcms_pqn_normalized_concentration", "1"),
        ("lcms_pqn_od_normalized_ln_concentration", "1"),
        ("lcms_pqn_normalized_concentration", "2"),
        ("lcms_pqn_od_normalized_ln_concentration", "2"),
        ("lcms_pqn_normalized_concentration", "3"),
        ("lcms_pqn_od_normalized_ln_concentration", "3"),
        ("lcms_strain_level_measured_intensity", None),
        ("lcms_strain_level_normalized_intensity", None),
    ]
    assert [p["metabolite_level"] for p in phenotypes] == [
        {"Alanine": 100.5, "Glycine": 10.0},
        {"Alanine": 0.25, "Glycine": -0.5},
        {"Alanine": 2.0, "Glycine": 1.0},
        {"Alanine": 0.1, "Glycine": -0.2},
        {"Alanine": 2.0, "Glycine": 4.0},
        {"Alanine": 0.1, "Glycine": 0.4},
        {"Alanine": 8.0, "Glycine": 0.5},
        {"Alanine": 0.9, "Glycine": -0.7},
        {"Alanine": 80.0, "Glycine": 12.0},
        {"Alanine": -0.1, "Glycine": 0.3},
    ]
    # Scer_A's strain-level n is its 3 replicate rows; Scer_B has none, so the floor (2).
    assert [p["n_replicates"]["Alanine"] for p in phenotypes] == [
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        1,
        2,
        2,
    ]
    assert all(p["metabolite_level_se"] is None for p in phenotypes)
    assert all(p["target_metabolite_ids"] is None for p in phenotypes)
    reasons = [p["provenance_gaps"][0]["reason"] for p in phenotypes]
    assert reasons[0] == ProvenanceGapReason.not_reported_by_primary
    assert reasons[2] == ProvenanceGapReason.not_applicable_single_measurement
    genotype = records[0]["experiment"]["genotype"]
    assert (
        sorted(
            (p["perturbation_type"], p["systematic_gene_name"])
            for p in genotype["perturbations"]
        )
        == AAA_GENOTYPE
    )
    environment = records[0]["experiment"]["environment"]
    assert environment["temperature"]["value"] == 25.0
    assert environment["media"]["name"] == m.SD_TENGOLICS.name
    assert records[0]["publication"]["doi"] == "10.1073/pnas.2313354121"
    assert records[0]["reference"]["genome_reference"]["strain"] == "S288C"


def test_amino_acid_reference_is_the_population_mean_of_its_layer_and_type(
    data_root: Path,
) -> None:
    records = _records(_build(data_root, m.AminoAcidTengolics2024Dataset))
    strain_level = records[0]["reference"]["phenotype_reference"]
    assert strain_level["measurement_type"] == "lcms_strain_level_measured_intensity"
    assert strain_level["metabolite_level"] == {"Alanine": 90.25, "Glycine": 11.0}
    assert strain_level["n_replicates"] == {"Alanine": 2, "Glycine": 2}
    assert strain_level["metabolite_level_se"] == pytest.approx(
        {"Alanine": 10.25, "Glycine": 1.0}
    )
    assert records[8]["reference"]["phenotype_reference"] == strain_level
    replicate = records[2]["reference"]["phenotype_reference"]
    assert replicate["metabolite_level"] == {"Alanine": 4.0, "Glycine": 5.5 / 3}
    assert replicate["n_replicates"] == {"Alanine": 3, "Glycine": 3}


def test_the_genotype_is_interned_once_per_isolate(data_root: Path) -> None:
    dataset = _build(data_root, m.AminoAcidTengolics2024Dataset)
    raw = _raw_records(Path(dataset.root))
    refs = [r["experiment"]["genotype"]["$ref"] for r in raw]
    assert len(set(refs)) == 2
    assert refs.count(refs[0]) == 8
    assert raw[0]["experiment"]["genotype"]["name"] == "genotype AAA"
    assert raw[9]["experiment"]["genotype"]["name"] == "genotype SACE_YAU"


def test_the_amino_acid_ledger_counts_every_released_value(data_root: Path) -> None:
    dataset = _build(data_root, m.AminoAcidTengolics2024Dataset)
    ledger = _ledger(dataset)
    assert ledger["n_strain_level_rows"] == 8
    assert ledger["n_replicate_level_rows"] == 10
    assert ledger["n_profiles_released"] == 18
    assert ledger["n_profiles_stored"] == 10
    assert ledger["n_values_released"] == 36
    assert ledger["n_values_stored"] == 20
    assert ledger["od_offset_rank"] == 2
    assert ledger["n_cultures_with_tied_od"] is None
    assert ledger["unreleased_replicate_count_floor"] == 2
    assert ledger["n_strain_level_profiles_with_unreleased_replicate_count"] == 2
    assert ledger["held_out_strains"] == {
        "held_out_dataset_s6_gives_no_peter_2018_id": ["Spar_X"],
        "held_out_peter_2018_id_not_in_genomes_tier": ["Scer_Q"],
    }
    by_fate: dict[str, int] = {}
    for row in ledger["rows"]:
        by_fate[row["fate"]] = by_fate.get(row["fate"], 0) + row["n_values"]
    assert by_fate == {
        "stored": 20,
        "held_out_dataset_s6_gives_no_peter_2018_id": 12,
        "held_out_peter_2018_id_not_in_genomes_tier": 4,
    }
    summary = pd.read_csv(Path(dataset.preprocess_dir) / "data.csv")
    assert len(summary) == 10
    assert summary["peter_2018_id"].tolist() == ["AAA"] * 8 + ["SACE_YAU"] * 2


def test_untargeted_build_keeps_the_released_od_and_batch_beside_the_store(
    data_root: Path,
) -> None:
    """5 records for Scer_A: 1 strain-level + 2 cultures x 2 columns; Scer_C held out."""
    dataset = _build(data_root, m.UntargetedMetabolomeTengolics2024Dataset)
    records = _records(dataset)
    assert len(records) == 5
    phenotypes = [r["experiment"]["phenotype"] for r in records]
    assert [(p["measurement_type"], p["replicate_id"]) for p in phenotypes] == [
        ("fia_ms_pqn_od_normalized_ln_intensity", None),
        ("fia_ms_pqn_normalized_intensity", "1"),
        ("fia_ms_pqn_od_normalized_ln_intensity", "1"),
        ("fia_ms_pqn_normalized_intensity", "2"),
        ("fia_ms_pqn_od_normalized_ln_intensity", "2"),
    ]
    assert phenotypes[0]["metabolite_level"] == {PYR: 0.05, "diacetyl": -0.15}
    assert phenotypes[0]["n_replicates"] == {PYR: 2, "diacetyl": 2}
    assert phenotypes[3]["metabolite_level"] == {PYR: 2000.0, "diacetyl": 40.0}
    assert phenotypes[4]["metabolite_level"] == {PYR: 0.0, "diacetyl": -0.2}
    summary = pd.read_csv(Path(dataset.preprocess_dir) / "data.csv")
    assert summary["OD"].tolist()[1:] == [0.2, 0.2, 0.3, 0.3]
    assert summary["Batch"].tolist()[1:] == [1.0, 1.0, 2.0, 2.0]
    ledger = _ledger(dataset)
    assert ledger["n_profiles_released"] == 8
    assert ledger["n_profiles_stored"] == 5
    assert ledger["held_out_strains"] == {
        "held_out_strain_not_listed_in_dataset_s6": ["Scer_C"]
    }
    assert ledger["n_strain_level_profiles_with_unreleased_replicate_count"] == 0


def test_tca_build_pairs_cultures_by_released_od(data_root: Path) -> None:
    """12 records: Scer_A 2 + 3 x 2, Scer_B 2 + 1 x 2; the OD 0.5 tie is counted."""
    dataset = _build(data_root, m.TcaMetaboliteTengolics2024Dataset)
    records = _records(dataset)
    assert len(records) == 12
    assert [_strain(r) for r in records] == ["AAA"] * 8 + ["SACE_YAU"] * 4
    levels = [r["experiment"]["phenotype"]["metabolite_level"] for r in records]
    assert levels[:8] == [
        {"succinate": 3.0, "Pyruvate": 6.0},
        {"succinate": 0.3, "Pyruvate": 0.6},
        {"succinate": 1.0, "Pyruvate": 6.0},
        {"succinate": 0.1, "Pyruvate": 0.6},
        {"succinate": 3.0, "Pyruvate": 5.0},
        {"succinate": 0.3, "Pyruvate": 0.5},
        {"succinate": 4.0, "Pyruvate": 7.0},
        {"succinate": 0.4, "Pyruvate": 0.7},
    ]
    replicate_ids = [r["experiment"]["phenotype"]["replicate_id"] for r in records]
    assert replicate_ids == [
        None,
        None,
        "2",
        "2",
        "1",
        "1",
        "3",
        "3",
        None,
        None,
        "1",
        "1",
    ]
    ledger = _ledger(dataset)
    assert ledger["culture_key"] == "rank_of_released_od"
    assert ledger["n_cultures_with_tied_od"] == 2
    assert ledger["n_stored_cultures_with_tied_od"] == 2
    assert ledger["n_profiles_released"] == 16
    assert ledger["n_values_stored"] == 24


def test_a_grouping_the_offsets_do_not_support_stops_the_build(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "MAX_OFFSET_RANK", 1)
    root = _store(data_root, m.AminoAcidTengolics2024Dataset)
    with pytest.raises(m.ReplicateAlignmentError, match=r"rank 2 \(> 1\)"):
        m.AminoAcidTengolics2024Dataset(root=str(root))
    assert not (root / "processed" / "lmdb").exists()


def test_download_copies_the_pinned_workbooks_from_the_raw_mirror(
    data_root: Path,
) -> None:
    mirror = data_root / m.RAW_MIRROR_REL / "si"
    mirror.mkdir(parents=True)
    (mirror / "si4.xlsx").write_bytes(WORKBOOK_BYTES["si4.xlsx"])
    (mirror / m.STRAINS_FILENAME).write_bytes(S6_BYTES)
    root = data_root / "data" / "torchcell" / "tca_download"
    dataset = m.TcaMetaboliteTengolics2024Dataset(root=str(root))
    assert len(dataset) == 12
    raw = Path(dataset.raw_dir)
    assert (raw / "si4.xlsx").read_bytes() == WORKBOOK_BYTES["si4.xlsx"]
    assert sorted(p.name for p in raw.iterdir()) == sorted(dataset.raw_file_names)
    assert dataset.experiment_class.__name__ == "MetaboliteExperiment"
    assert dataset.reference_class.__name__ == "MetaboliteExperimentReference"
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError, match="built in process"):
        dataset.create_experiment()


def test_a_workbook_off_its_pin_is_refused_before_any_record(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _store(data_root, m.TcaMetaboliteTengolics2024Dataset)
    monkeypatch.setattr(m, "STRAINS_SHA256", "f" * 64)
    # tests/torchcell/conftest.py swaps in a presence-only recorder; the refusal needs
    # the real byte check back.
    monkeypatch.setattr(m, "verify_raw_files", REAL_VERIFY_RAW_FILES)
    with pytest.raises(RawSha256MismatchError, match="expected f{64}"):
        m.TcaMetaboliteTengolics2024Dataset(root=str(root))
    assert not (root / "processed" / "lmdb").exists()


# --------------------------------------------------------------------------- #
# verify_build
# --------------------------------------------------------------------------- #
DESCRIPTION_ROWS: list[Row] = [
    ["Sheet", "Description"],
    ["Strain-level data", m.STRAIN_LEVEL_QUOTE],
    ["Replicate-level data", m.REPLICATE_LEVEL_QUOTE],
]


def _verifiable_store(
    data_root: Path, cls: type[m._Tengolics2024Dataset], monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A built store at its registry basename, with what ``verify_build`` re-reads.

    The workbook gains the description sheet the sheet quotes are pinned to, the
    literature mirror holds one synthetic sourced value, and Peter's Table S1 is the
    synthetic workbook the isolate-genotype audit re-reads.
    """
    (name,) = [k for k, v in m.STORE_CLASSES.items() if v is cls]
    workbook = openpyxl.load_workbook(io.BytesIO(WORKBOOK_BYTES[cls.spec.filename]))
    sheet = workbook.create_sheet(cls.spec.description_sheet)
    for row in DESCRIPTION_ROWS:
        sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    data = buffer.getvalue()
    monkeypatch.setattr(cls, "spec", cls.spec.model_copy(update={"sha256": _sha(data)}))
    root = data_root / "data" / "torchcell" / name
    raw = root / "raw"
    raw.mkdir(parents=True)
    (raw / cls.spec.filename).write_bytes(data)
    (raw / m.STRAINS_FILENAME).write_bytes(S6_BYTES)
    for filename, content in caudal._raw_bytes().items():
        if filename in ni.GENOTYPE_FILES:
            (raw / filename).write_bytes(content)
    text = b"The strains were grown in SD media.\n"
    folder = data_root / "torchcell-library" / m.CITATION_KEY
    folder.mkdir(parents=True)
    (folder / "paper.md").write_bytes(text)
    sourced = SourcedValue(
        value="SD",
        quote="grown in SD media",
        provenance=Provenance(
            source_uri="paper.md", citation_key=m.CITATION_KEY, sha256=_sha(text)
        ),
    )
    monkeypatch.setattr(m, "SOURCED_VALUES", {"medium": sourced})
    tables = data_root / "torchcell-library" / ni.CITATION_KEY / ni.LIBRARY_TABLES_REL
    tables.parent.mkdir(parents=True)
    tables.write_bytes(caudal._WORKBOOK)
    monkeypatch.setattr(ni, "TABLES_SHA256", _sha(caudal._WORKBOOK))
    # CI runs the whole suite in one process: release the build's LMDB handle before
    # verify_build opens the same store with its own reader.
    cls(root=str(root)).close_lmdb()
    return root


@pytest.mark.parametrize(
    ("cls", "n_stored", "n_released", "n_isolates", "types"),
    [
        (
            m.AminoAcidTengolics2024Dataset,
            10,
            18,
            2,
            [
                "lcms_pqn_normalized_concentration",
                "lcms_pqn_od_normalized_ln_concentration",
                "lcms_strain_level_measured_intensity",
                "lcms_strain_level_normalized_intensity",
            ],
        ),
        (
            m.UntargetedMetabolomeTengolics2024Dataset,
            5,
            8,
            1,
            [
                "fia_ms_pqn_normalized_intensity",
                "fia_ms_pqn_od_normalized_ln_intensity",
            ],
        ),
        (
            m.TcaMetaboliteTengolics2024Dataset,
            12,
            16,
            2,
            [
                "lcmsms_pqn_normalized_ln_concentration",
                "lcmsms_pqn_od_normalized_ln_concentration",
            ],
        ),
    ],
    ids=lambda v: v.__name__ if isinstance(v, type) else None,
)
def test_verify_build_passes_each_synthetic_store(
    cls: type[m._Tengolics2024Dataset],
    n_stored: int,
    n_released: int,
    n_isolates: int,
    types: list[str],
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rule holds, and the released profiles are stored plus held out."""
    root = _verifiable_store(data_root, cls, monkeypatch)
    report = m.verify_build(str(root), data_root=str(data_root))
    results = {r.name: r for r in report.results}
    assert report.passed, report.summary()
    assert [r.name for r in report.results if not r.passed] == []
    assert results["count"].details == {"observed": n_stored, "expected": n_stored}
    accounting = results["release_accounting"].details
    assert accounting["n_released_profiles"] == n_released
    assert accounting["n_stored_profiles"] == n_stored
    assert accounting["n_held_out_profiles"] == n_released - n_stored
    assert sum(accounting["held_out_profiles_by_reason"].values()) == (
        n_released - n_stored
    )
    assert results["measurement_type_consistent"].details["measurement_types"] == types
    assert results["sourced_quotes_are_verbatim"].message == (
        "1 quotes re-read against their sha256-pinned mirror files and 2 against the "
        "pinned workbook's description sheet; 0 failed"
    )
    assert results["isolate_genotype_round_trip"].message == (
        f"{n_isolates} stored genotypes equal their re-derivation from the pinned "
        "Peter 2018 releases"
    )
    containment = results["s288c_gene_containment"]
    assert containment.finding_class is FindingClass.report
    # AAA carries the fixture's one sequence variant gene; SACE_YAU adds two more.
    assert containment.details["n_genes"] == {1: 1, 2: 3}[n_isolates]


def test_verify_build_names_a_changed_value_a_lost_record_and_a_missing_quote(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stored level off its released cell, a deleted record and an absent sheet
    quote each fail their own rule; ``data_root`` defaults to ``$DATA_ROOT``.
    """
    cls = m.AminoAcidTengolics2024Dataset
    root = _verifiable_store(data_root, cls, monkeypatch)
    env = lmdb.open(str(root / "processed" / "lmdb"), map_size=1 << 28)
    with env.begin(write=True) as txn:
        raw = txn.get(b"0")
        assert raw is not None
        record = pickle.loads(raw)
        record["experiment"]["phenotype"]["metabolite_level"]["Alanine"] = 101.5
        txn.put(b"0", pickle.dumps(record))
        assert txn.delete(b"9")
    env.close()
    absent = m.SHEET_SOURCED_VALUES["Dataset S1 strain-level sheet"].model_copy(
        update={"quote": "Median of replicates"}
    )
    monkeypatch.setattr(m, "SHEET_SOURCED_VALUES", {"absent": absent})
    report = m.verify_build(str(root))
    results = {r.name: r for r in report.results}
    assert not report.passed
    assert [r.name for r in report.results if not r.passed] == [
        "count",
        "release_accounting",
        "released_value_fidelity",
        "sourced_quotes_are_verbatim",
    ]
    assert results["count"].details == {"observed": 9, "expected": 10}
    fidelity = results["released_value_fidelity"].details
    assert fidelity["mismatched"] == [
        "AAA|strain_level|lcms_strain_level_measured_intensity|None"
    ]
    assert fidelity["missing"] == [
        "SACE_YAU|strain_level|lcms_strain_level_normalized_intensity|None"
    ]
    assert results["sourced_quotes_are_verbatim"].details["failed"] == [
        "si2.xlsx: Median of replicates"
    ]


def test_verify_build_refuses_a_root_that_is_none_of_its_stores(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="basename 'proteome_muenzner2024'"):
        m.verify_build(str(tmp_path / "proteome_muenzner2024"))
