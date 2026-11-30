# tests/torchcell/datasets/scerevisiae/test_mukherjee2021.py
# [[tests.torchcell.datasets.scerevisiae.test_mukherjee2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_mukherjee2021.py
"""Mukherjee 2021 CRISPRi x acetic acid loader: one record per colony or culture.

Everything above the data-gated block is hermetic: a synthetic ``Data1.xlsx`` in the
released 22-column layout and a synthetic ``Data5.xlsx`` in the released 40-column
layout, written under ``tmp_path``. Nine Data1 rows, as (gRNA, GENE, Seq, round,
position), each carrying a basal (CTRL) and an acetic acid (AA) colony:

0. FBP26-TRg-1, FBP26, 20 nt, 1st_round, A1 -> 2 records, released-identifier leaf
1. YDR115W-NRg-1, YDR115W, 20 nt, A2, AA cells blank -> 1 record, placed leaf
2. YHR050W-A-TRg-15, YHR050W (the release drops ``-A``), A3 -> 2 records, released leaf
3. YJL175W-TRg-3, YJL175W, Seq ``T`` (one letter), A4 -> 2 records, released leaf
4. CC2, Ctrl_2, Control.gRNA 1, A5 -> 2 records, empty genotype
5. SP_Ctrl_CC23 (spatial control, NORM 0.0), A6 -> 2 records, empty genotype
6. blank gRNA, A7, a CTRL value and blank AA -> no strain named, no record
7. IMP2'-TRg-1, IMP2', A8 -> 2 records, released leaf, gene name ``IMP2_prime``
8. FBP26-TRg-1 again, 2nd_round, A1 -> 2 records under screen_id 2nd_round

So every Scan-o-matic store holds 15 records of 18 released cells (2 unnamed, 1 with a
value; 1 blank). Three Data5 wells: FBP26-TRg-1 (12 cultures), CC2 with a blank
AA150_GT_R1 (11), BLANK (no strain, all blank): 23 records of 36 cells.

The data-gated tests (``--data --slow``) build every store from the pinned raw mirror
and assert the exact counts and named records measured 2026.11.30.
"""

from __future__ import annotations

import json
import math
import os
import os.path as osp
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from torchcell.datamodels.schema import (
    AssayType,
    CrisprInterferencePerturbation,
    EnvironmentPhysicalPerturbation,
    MeasurementType,
    ReleasedIdentifierPerturbation,
    SampleUnit,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import mukherjee2021 as m

D1_COLUMNS = [
    "SL_No",
    "gRNA_name",
    "Seq",
    "SOURCEPLATEID",
    "SOURCEDENSITY",
    "SOURCECOLONYCOLUMN",
    "SOURCECOLONYROW",
    "border",
    "GENE",
    "Control.gRNA",
    "Location_1536",
    "Round_ID",
    "CTRL_Y_ABS",
    "CTRL_GT_ABS",
    "AA_Y_ABS",
    "AA_GT_ABS",
    "CTRL_Y_NORM",
    "CTRL_GT_NORM",
    "AA_Y_NORM",
    "AA_GT_NORM",
    "LPI_Y",
    "LPI_GT",
]
SPACER = "GCTTATCATACATTTACATC"
NAN = float("nan")

#: (gRNA, GENE, Seq, control flag, round, position, CTRL values, AA values); the values
#: are (Y_ABS, GT_ABS, Y_NORM, GT_NORM).
_ROWS: list[tuple[Any, ...]] = [
    (
        "FBP26-TRg-1",
        "FBP26",
        SPACER,
        0,
        "1st_round",
        "A1",
        (7e6, 3.15, 0.9, -0.1),
        (8e5, 13.1, -0.36, 0.27),
    ),
    (
        "YDR115W-NRg-1",
        "YDR115W",
        "GTTGTACCTCACAGCTTCTA",
        0,
        "1st_round",
        "A2",
        (4.8e6, 2.67, 0.56, 0.008),
        (NAN, NAN, NAN, NAN),
    ),
    (
        "YHR050W-A-TRg-15",
        "YHR050W",
        "ACTCTGTAGTACTCTTTCCA",
        0,
        "1st_round",
        "A3",
        (5.4e6, 2.29, 0.6, -0.13),
        (8.9e5, 11.9, -0.19, 0.23),
    ),
    (
        "YJL175W-TRg-3",
        "YJL175W",
        "T",
        0,
        "1st_round",
        "A4",
        (3e6, 2.65, -0.04, 0.025),
        (3.2e5, 12.5, -1.9, 0.18),
    ),
    (
        "CC2",
        "Ctrl_2",
        "GTATATTCTAGCGCTGTGGC",
        1,
        "1st_round",
        "A5",
        (4.6e6, 3.13, 0.26, -0.15),
        (1.2e6, 10.5, -0.19, 0.084),
    ),
    (
        "SP_Ctrl_CC23",
        None,
        None,
        0,
        "1st_round",
        "A6",
        (3.8e6, 3.38, 0.0, 0.0),
        (1.1e6, 10.8, 0.0, 0.0),
    ),
    (
        None,
        None,
        None,
        0,
        "1st_round",
        "A7",
        (2e6, 2.47, 0.1, 0.05),
        (NAN, NAN, NAN, NAN),
    ),
    (
        "IMP2'-TRg-1",
        "IMP2'",
        "AAAAATTCTGACACATCACA",
        0,
        "1st_round",
        "A8",
        (5e6, 3.0, 0.2, 0.01),
        (7e5, 12.0, -0.3, 0.2),
    ),
    (
        "FBP26-TRg-1",
        "FBP26",
        SPACER,
        0,
        "2nd_round",
        "A1",
        (6e6, 3.0, 0.8, 0.05),
        (7e5, 12.9, -0.3, 0.02),
    ),
]
SCANOMATIC_CLASSES = [
    m.GenerationTimeMukherjee2021Dataset,
    m.CellYieldMukherjee2021Dataset,
    m.LscGenerationTimeMukherjee2021Dataset,
    m.LscCellYieldMukherjee2021Dataset,
]
_VALUE_INDEX = {("Y", "ABS"): 0, ("GT", "ABS"): 1, ("Y", "NORM"): 2, ("GT", "NORM"): 3}


def _data1_frame(rows: list[tuple[Any, ...]] = _ROWS) -> pd.DataFrame:
    """The synthetic Data1 rows in the released column layout."""
    records = []
    for i, (grna, gene, seq, ctrl, rnd, loc, basal, acid) in enumerate(rows):
        spatial = grna == m.SPATIAL_CONTROL_LABEL
        cells: dict[str, Any] = {
            "SL_No": float(i + 1),
            "gRNA_name": grna,
            "Seq": seq,
            "SOURCEPLATEID": "R2877.H.001",
            "SOURCEDENSITY": None if spatial else "384A",
            "SOURCECOLONYCOLUMN": None if spatial else float(i + 1),
            "SOURCECOLONYROW": None if spatial else "A",
            "border": None if spatial else True,
            "GENE": gene,
            "Control.gRNA": ctrl,
            "Location_1536": loc,
            "Round_ID": rnd,
        }
        for prefix, values in (("CTRL", basal), ("AA", acid)):
            cells[f"{prefix}_Y_ABS"] = values[0]
            cells[f"{prefix}_GT_ABS"] = values[1]
            cells[f"{prefix}_Y_NORM"] = values[2]
            cells[f"{prefix}_GT_NORM"] = values[3]
        cells["LPI_Y"] = acid[2] - basal[2]
        cells["LPI_GT"] = acid[3] - basal[3]
        records.append(cells)
    return pd.DataFrame(records, columns=D1_COLUMNS)


_TRAIT_SHIFT = {"GT": 0.5, "Lag": 0.25, "Yield": 0.75}


def _data5_frame() -> pd.DataFrame:
    """Three Bioscreen wells in the released column layout.

    A well's Lag, GT and Yield cells differ (n + 0.25, n + 0.5, n + 0.75), so a store
    reading another quantity's column fails its value assertion.
    """
    columns = ["Container Name", "gRNA_name", "CTRL_GT_Mean_all", "LPI_GT_Mean_all"]
    for k in range(1, 7):
        acid = "AA150" if k <= 3 else "AA125"
        for prefix in ("Ctrl", acid):
            columns += [
                f"{prefix}_Lag_R{k}",
                f"{prefix}_GT_R{k}",
                f"{prefix}_Yield_R{k}",
            ]
    wells = []
    for n, grna in enumerate(("FBP26-TRg-1", "CC2", "BLANK"), start=1):
        cells: dict[str, Any] = {"Container Name": f"Well {n}", "gRNA_name": grna}
        for column in columns[2:]:
            trait = column.split("_")[1]
            # a culture that gave no curve is blank in all three of its quantities
            failed = grna == "CC2" and column == f"AA150_{trait}_R1"
            blank = grna == "BLANK" or failed
            cells[column] = NAN if blank else float(n) + _TRAIT_SHIFT[trait]
        wells.append(cells)
    return pd.DataFrame(wells, columns=columns)


def _write(frame: pd.DataFrame, path: Path, sheet: str) -> None:
    """Write ``frame`` to ``path`` beside a README sheet, as the release does."""
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"a": ["README"]}).to_excel(writer, sheet_name="README")
        frame.to_excel(writer, sheet_name=sheet, index=False)


def _stage(
    root: Path, rows: list[tuple[Any, ...]] = _ROWS, data5: bool = False
) -> None:
    raw = root / "raw"
    raw.mkdir(parents=True)
    _write(_data1_frame(rows), raw / m.DATA1_FILENAME, m.DATA1_SHEET)
    if data5:
        _write(_data5_frame(), raw / m.DATA5_FILENAME, m.DATA5_SHEET)


def _ledger(dataset: Any) -> dict[str, Any]:
    with open(osp.join(dataset.preprocess_dir, "dropped_records.json")) as fh:
        return dict(json.load(fh))


# --- pure helpers ---------------------------------------------------------------


def test_guide_target_reads_the_library_guide_name() -> None:
    assert m.guide_target("FBP26-TRg-1") == "FBP26"
    assert m.guide_target("YHR050W-A-TRg-15") == "YHR050W-A"
    assert m.guide_target("IMP2'-NRg-3") == "IMP2'"
    assert m.guide_target("CC2") is None


def test_the_placed_leaf_needs_all_three_released_identifiers_to_agree() -> None:
    assert m.placed_on_systematic_leaf("YDR115W", "YDR115W-NRg-1", SPACER)
    assert not m.placed_on_systematic_leaf("FBP26", "FBP26-TRg-1", SPACER)
    assert not m.placed_on_systematic_leaf("YHR050W", "YHR050W-A-TRg-15", SPACER)
    assert not m.placed_on_systematic_leaf("YJL175W", "YJL175W-TRg-3", "T")


def test_a_released_target_keeps_gene_cell_guide_name_and_spacer_verbatim() -> None:
    placed = m.released_target("YDR115W", "YDR115W-NRg-1", SPACER)
    assert isinstance(placed, CrisprInterferencePerturbation)
    assert placed.systematic_gene_name == "YDR115W"
    assert placed.crispr.effector == "dCas9-Mxi1"
    assert placed.crispr.guide_sequence == SPACER
    assert placed.crispr.n_guides == 1
    released = m.released_target("YJL175W", "YJL175W-TRg-3", "T")
    assert isinstance(released, ReleasedIdentifierPerturbation)
    assert released.systematic_gene_name == "YJL175W"
    assert released.strain_label == "YJL175W-TRg-3"
    assert released.crispr is not None and released.crispr.guide_sequence == "T"
    prime = m.released_target("IMP2'", "IMP2'-TRg-1", SPACER)
    assert prime.systematic_gene_name == "IMP2'"
    assert prime.perturbed_gene_name == "IMP2_prime"


def _small(perturbation: Any) -> SmallMoleculePerturbation:
    assert isinstance(perturbation, SmallMoleculePerturbation)
    return perturbation


def test_the_screen_environments_carry_the_papers_doses() -> None:
    basal = m.scanomatic_environment(None)
    acid = m.scanomatic_environment(150.0)
    assert basal.media.name == m.MUKHERJEE_YNB_AGAR.name
    assert basal.media.state == "solid"
    assert basal.temperature is not None and basal.temperature.value == 30.0
    assert basal.duration_hours == 96.0
    assert basal.aerobicity is None
    assert [g.field for g in basal.provenance_gaps] == ["aerobicity"]
    atc = _small(basal.perturbations[0])
    ph = basal.perturbations[1]
    assert atc.compound.name == "anhydrotetracycline"
    assert atc.concentration.value == 7.5
    assert atc.solvent is not None and atc.solvent.percent == 0.03
    assert isinstance(ph, EnvironmentPhysicalPerturbation)
    assert ph.magnitude is not None and ph.magnitude.value == 4.5
    assert len(acid.perturbations) == 3
    assert _small(acid.perturbations[2]).compound.name == "acetic acid"
    assert _small(acid.perturbations[2]).concentration.value == 150.0
    bio = m.bioscreen_environment(125.0)
    assert bio.media.state == "liquid"
    assert bio.aerobicity == "aerobic"
    bio_atc = _small(bio.perturbations[0])
    assert bio_atc.concentration.value == 2.0
    assert bio_atc.solvent is not None and bio_atc.solvent.percent == 0.008
    assert _small(bio.perturbations[2]).concentration.value == 125.0


def test_the_media_state_the_printed_recipe() -> None:
    amounts = {
        c.compound.name: c.concentration.value
        for c in m.MUKHERJEE_YNB_AGAR.components
        if c.concentration is not None
    }
    assert amounts == {
        "yeast nitrogen base (w/o amino acids and ammonium sulfate)": 1.7,
        "ammonium sulfate": 5.0,
        "complete supplement mixture (CSM, Formedium)": 0.79,
        "D-glucose": 20.0,
        "succinic acid": 10.0,
        "sodium hydroxide": 6.0,
        "agar": 20.0,
    }
    liquid = {c.compound.name for c in m.MUKHERJEE_YNB_LIQUID.components}
    assert liquid == set(amounts) - {"agar"}


# --- synthetic builds -------------------------------------------------------------


@pytest.mark.parametrize("cls", SCANOMATIC_CLASSES, ids=lambda c: c.__name__)
def test_scanomatic_build_stores_every_named_colony_as_released(
    cls: type[m._ScanomaticMukherjee2021Dataset], tmp_path: Path
) -> None:
    _stage(tmp_path)
    dataset = cls(root=str(tmp_path))
    assert len(dataset) == 15
    column = _VALUE_INDEX[(cls.trait, cls.block)]
    expected: list[tuple[str, str, float]] = []
    for grna, _gene, _seq, _c, rnd, loc, basal, acid in _ROWS:
        if grna is None:
            continue
        for prefix, values in (("CTRL", basal), ("AA", acid)):
            if not math.isnan(values[column]):
                rid = f"{grna}/{rnd}/R2877.H.001/{loc}"
                expected.append((rid, prefix, values[column]))
    got = []
    for i in range(len(dataset)):
        record = dataset[i]
        phenotype = record["experiment"]["phenotype"]
        perturbations = record["experiment"]["environment"]["perturbations"]
        prefix = "AA" if len(perturbations) == 3 else "CTRL"
        got.append(
            (phenotype["replicate_id"], prefix, phenotype["environment_response"])
        )
        assert phenotype["measurement_type"] == cls.measurement_type
        assert phenotype["assay_type"] == AssayType.colony_size_array
        assert phenotype["n_samples"] == 1
        assert phenotype["sample_unit"] == SampleUnit.colony
        assert phenotype["screen_id"] == phenotype["replicate_id"].split("/")[1]
        reference = record["reference"]["phenotype_reference"]
        assert reference["environment_response"] == cls.reference_value
        assert record["reference"]["genome_reference"]["strain"] == "BY4742"
    assert got == expected


def test_each_strain_lands_on_the_leaf_its_release_supports(tmp_path: Path) -> None:
    _stage(tmp_path)
    dataset = m.GenerationTimeMukherjee2021Dataset(root=str(tmp_path))
    by_rid: dict[str, list[dict[str, Any]]] = {}
    for i in range(len(dataset)):
        experiment = dataset[i]["experiment"]
        by_rid[experiment["phenotype"]["replicate_id"].split("/")[0]] = experiment[
            "genotype"
        ]["perturbations"]
    assert by_rid["YDR115W-NRg-1"][0]["perturbation_type"] == "crispr_interference"
    for grna in ("FBP26-TRg-1", "YHR050W-A-TRg-15", "YJL175W-TRg-3", "IMP2'-TRg-1"):
        (pert,) = by_rid[grna]
        assert pert["perturbation_type"] == "released_identifier"
        assert pert["strain_label"] == grna
        assert pert["released_kind"] == "crispr_interference"
    assert by_rid["YHR050W-A-TRg-15"][0]["systematic_gene_name"] == "YHR050W"
    assert by_rid["CC2"] == []
    assert by_rid["SP_Ctrl_CC23"] == []


def test_the_ledger_accounts_for_every_released_cell(tmp_path: Path) -> None:
    _stage(tmp_path)
    dataset = m.LscGenerationTimeMukherjee2021Dataset(root=str(tmp_path))
    ledger = _ledger(dataset)
    assert ledger["source_rows"] == 9
    assert ledger["released_cells"] == 18
    assert ledger["records"] == 15
    assert ledger["records_by_kind"] == {
        "control_guide": 2,
        "spatial_control": 2,
        "targeting": 11,
    }
    assert ledger["records_by_condition"] == {"AA": 7, "CTRL": 8}
    assert ledger["records_on_placed_leaf"] == 1
    assert ledger["records_on_released_leaf"] == 10
    no_strain, blank = ledger["held_out"]
    assert (no_strain["n_cells"], no_strain["n_cells_with_value"]) == (2, 1)
    assert no_strain["items"] == ["1st_round/R2877.H.001/A7/CTRL=0.05"]
    assert blank["items"] == ["YDR115W-NRg-1/1st_round/R2877.H.001/A2/AA"]
    notes = ledger["identity_notes"]
    assert notes["guides_whose_seq_cell_is_not_a_20nt_spacer"] == [
        "YJL175W-TRg-3: Seq 'T'"
    ]
    assert notes["guides_whose_gene_cell_differs_from_the_guide_name_target"] == [
        "YHR050W-A-TRg-15: GENE 'YHR050W'"
    ]
    blocks = [entry["block"] for entry in ledger["not_stored"]]
    assert blocks[:4] == [
        "Data1 LPI_GT",
        "Data1 *_GT_ABS",
        "Data1 *_Y_ABS",
        "Data1 *_Y_NORM",
    ]


def test_an_lpi_that_is_not_the_lsc_difference_refuses_the_build(
    tmp_path: Path,
) -> None:
    _stage(tmp_path)
    path = tmp_path / "raw" / m.DATA1_FILENAME
    frame = _data1_frame()
    frame.loc[0, "LPI_GT"] = 9.0
    _write(frame, path, m.DATA1_SHEET)
    with pytest.raises(m.LpiNotADifferenceError):
        m.GenerationTimeMukherjee2021Dataset(root=str(tmp_path))


def test_a_repeated_colony_position_refuses_the_build(tmp_path: Path) -> None:
    _stage(tmp_path, rows=[*_ROWS, _ROWS[0]])
    with pytest.raises(m.RepeatedPositionError):
        m.GenerationTimeMukherjee2021Dataset(root=str(tmp_path))


def test_a_guide_without_its_gene_cell_refuses_the_build(tmp_path: Path) -> None:
    row = (
        "ACT1-NRg-5",
        None,
        SPACER,
        0,
        "1st_round",
        "B1",
        (1.0, 1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0, 0.0),
    )
    _stage(tmp_path, rows=[*_ROWS, row])
    with pytest.raises(m.UnnamedTargetError):
        m.GenerationTimeMukherjee2021Dataset(root=str(tmp_path))


BIOSCREEN_CASES = [
    (
        m.BioscreenGenerationTimeMukherjee2021Dataset,
        "GT",
        MeasurementType.growth_rate,
        1.5,
    ),
    (m.BioscreenLagTimeMukherjee2021Dataset, "Lag", MeasurementType.lag_time, 1.25),
    (
        m.BioscreenYieldMukherjee2021Dataset,
        "Yield",
        MeasurementType.optical_density_yield,
        1.75,
    ),
]


@pytest.mark.parametrize(
    ("cls", "trait", "measurement_type", "first_value"),
    BIOSCREEN_CASES,
    ids=lambda v: getattr(v, "__name__", str(v)),
)
def test_bioscreen_build_stores_every_named_culture(
    cls: type[Any],
    trait: str,
    measurement_type: MeasurementType,
    first_value: float,
    tmp_path: Path,
) -> None:
    """Each of the three Data5 quantities is a store of its own released columns."""
    _stage(tmp_path, data5=True)
    dataset = cls(root=str(tmp_path))
    assert len(dataset) == 23
    first = dataset[0]["experiment"]
    assert first["phenotype"]["replicate_id"] == f"FBP26-TRg-1/Well 1/Ctrl_{trait}_R1"
    assert first["phenotype"]["environment_response"] == first_value
    assert first["phenotype"]["assay_type"] == AssayType.liquid_od_growth
    assert first["phenotype"]["sample_unit"] == SampleUnit.biological_replicate
    assert first["phenotype"]["measurement_type"] == measurement_type
    assert first["phenotype"]["screen_id"] is None
    gapped = [g["field"] for g in first["phenotype"]["provenance_gaps"]]
    if trait == "Lag":
        # the release prints no time unit for the lag: a typed gap, not a guess
        assert first["phenotype"]["units"] is None
        assert gapped[-1] == "units"
    else:
        assert first["phenotype"]["units"].startswith(
            "h;" if trait == "GT" else "calibrated OD600;"
        )
        assert "units" not in gapped
    ledger = _ledger(dataset)
    assert (ledger["released_cells"], ledger["records"]) == (36, 23)
    assert ledger["records_by_condition"] == {"AA125": 6, "AA150": 5, "Ctrl": 12}
    assert ledger["records_by_kind"] == {"control_guide": 11, "targeting": 12}
    no_strain, blank = ledger["held_out"]
    assert (no_strain["n_cells"], no_strain["n_cells_with_value"]) == (12, 0)
    assert blank["items"] == [f"CC2/Well 2/AA150_{trait}_R1"]
    first_sibling, second_sibling, means = ledger["not_stored"]
    assert (first_sibling["n_cells"], second_sibling["n_cells"]) == (23, 23)
    assert means["n_cells"] == 4
    # every Data5 quantity is a store: the two siblings are named, none is held out
    others = [t for t in ("GT", "Lag", "Yield") if t != trait]
    for sibling, other in zip((first_sibling, second_sibling), others, strict=True):
        assert sibling["reason"] == f"stored by {m.BIOSCREEN_STORES[other]}"
        assert f"Ctrl_{other}_R1" in sibling["block"]
    expected_reference_gaps = ["environment_response"] + (
        ["units"] if trait == "Lag" else []
    )
    for i in range(len(dataset)):
        reference = dataset[i]["reference"]["phenotype_reference"]
        assert reference["environment_response"] is None
        assert [
            g["field"] for g in reference["provenance_gaps"]
        ] == expected_reference_gaps


def test_the_three_bioscreen_stores_cover_every_data5_culture_column() -> None:
    """No released per-culture column of Data5 is left without a store."""
    columns = [c for c in _data5_frame().columns if "_R" in c]
    matched = [
        c
        for trait in m.BIOSCREEN_STORES
        for c in columns
        if m.bioscreen_column_re(trait).match(c)
    ]
    assert sorted(matched) == sorted(columns)
    assert len(matched) == 36


def test_two_guide_identities_under_one_name_refuse_the_bioscreen_build(
    tmp_path: Path,
) -> None:
    other = (
        "FBP26-TRg-1",
        "FBP26",
        "A" * 20,
        0,
        "2nd_round",
        "A9",
        (1.0, 1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0, 0.0),
    )
    _stage(tmp_path, rows=[*_ROWS, other], data5=True)
    with pytest.raises(m.InconsistentGuideError):
        m.BioscreenGenerationTimeMukherjee2021Dataset(root=str(tmp_path))


# --- data-gated: the real raw-mirror files -----------------------------------------

_DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = osp.join(_DATA_ROOT, m.RAW_DIR_REL)
_LIBRARY = osp.join(_DATA_ROOT, "torchcell-library")
_needs_mirror = pytest.mark.skipif(
    not osp.exists(osp.join(_MIRROR, m.DATA1_REL)),
    reason="requires the Mukherjee 2021 raw mirror at $DATA_ROOT (absent in CI)",
)

#: Named colonies measured on the pinned Data1 (2026.11.30): replicate id ->
#: (CTRL_Y_ABS, CTRL_GT_ABS, CTRL_Y_NORM, CTRL_GT_NORM, AA_Y_ABS, AA_GT_ABS, AA_Y_NORM,
#: AA_GT_NORM).
NAMED_COLONIES: dict[str, tuple[float, ...]] = {
    "FBP26-TRg-1/1st_round/R2877.H.001/A1": (
        7046464.838,
        3.1521377,
        0.899409853,
        -0.100764785,
        833656.9546,
        13.09468181,
        -0.362172851,
        0.273255105,
    ),
    "YHR050W-A-TRg-15/1st_round/R2877.H.008/A41": (
        5441478.503,
        2.29092418,
        0.598177211,
        -0.128250831,
        889595.0623,
        11.94538042,
        -0.189009267,
        0.22507817,
    ),
    "YJL175W-TRg-3/1st_round/R2877.H.015/C37": (
        3021328.143,
        2.646744162,
        -0.037295376,
        0.025478746,
        316268.3542,
        12.53273546,
        -1.896628055,
        0.183300246,
    ),
    "CC2/1st_round/R2877.H.008/AE1": (
        4641563.916,
        3.128473051,
        0.263673635,
        -0.153071453,
        1179122.589,
        10.45036747,
        -0.188234477,
        0.08399595,
    ),
    "SP_Ctrl_CC23/1st_round/R2877.H.001/B2": (
        3777651.975,
        3.380168918,
        0.0,
        0.0,
        1071549.577,
        10.83520086,
        0.0,
        0.0,
    ),
    "YDR115W-NRg-1/1st_round/R2877.H.003/A39": (
        4861566.177,
        2.666424709,
        0.557018749,
        0.007962584,
        762969.8074,
        11.67741322,
        -0.086178645,
        -0.069707351,
    ),
}
_NAMED_OFFSET = {("Y", "ABS"): 0, ("GT", "ABS"): 1, ("Y", "NORM"): 2, ("GT", "NORM"): 3}


def _real_build(cls: type[Any], tmp_path: Path, files: tuple[str, ...]) -> Any:
    root = tmp_path / cls.__name__
    (root / "raw").mkdir(parents=True)
    for rel in files:
        shutil.copy(osp.join(_MIRROR, rel), root / "raw" / osp.basename(rel))
    return cls(root=str(root))


@pytest.mark.data
@pytest.mark.slow
@_needs_mirror
@pytest.mark.parametrize("cls", SCANOMATIC_CLASSES, ids=lambda c: c.__name__)
def test_real_scanomatic_store_holds_every_named_colony(
    cls: type[m._ScanomaticMukherjee2021Dataset], tmp_path: Path
) -> None:
    """73,728 Data1 rows x 2 conditions = 147,456 released cells per store: 144,079
    records (106,997 targeting, 240 control-guide, 36,842 spatial-control; 72,302 basal,
    71,777 acetic acid; 7,804 on the placed CRISPRi leaf), 1,644 cells on the 822
    positions naming no strain (151 of them carrying a value) and 1,733 blank cells.
    The blank pattern is the same in all four blocks, so the counts are too.
    """
    dataset = _real_build(cls, tmp_path, (m.DATA1_REL,))
    assert len(dataset) == 144079
    ledger = _ledger(dataset)
    assert ledger["released_cells"] == 147456
    assert ledger["records_by_kind"] == {
        "control_guide": 240,
        "spatial_control": 36842,
        "targeting": 106997,
    }
    assert ledger["records_by_condition"] == {"AA": 71777, "CTRL": 72302}
    assert ledger["records_on_placed_leaf"] == 7804
    no_strain, blank = ledger["held_out"]
    assert (no_strain["n_cells"], no_strain["n_cells_with_value"]) == (1644, 151)
    assert blank["n_cells"] == 1733
    notes = ledger["identity_notes"]
    assert len(notes["guides_whose_seq_cell_is_not_a_20nt_spacer"]) == 28
    assert len(notes["guides_whose_gene_cell_differs_from_the_guide_name_target"]) == 55
    assert notes["guides_on_more_than_one_library_position"] == ["IMP2-TRg-6"]
    table = dataset.df
    offset = _NAMED_OFFSET[(cls.trait, cls.block)]
    for rid, values in NAMED_COLONIES.items():
        for prefix, shift in (("CTRL", 0), ("AA", 4)):
            (index,) = table.index[
                (table["replicate_id"] == rid) & (table["condition"] == prefix)
            ]
            phenotype = dataset[int(index)]["experiment"]["phenotype"]
            assert phenotype["replicate_id"] == rid
            assert phenotype["environment_response"] == pytest.approx(
                values[offset + shift], rel=1e-12, abs=1e-15
            )


REAL_WELL3 = {
    "GT": (2.606922563, 17.79187925, 7.39941284),
    "Lag": (2.197056056, 46.97923173, 21.60545238),
    "Yield": (1.966681808, 0.294017762, 0.729404822),
}


@pytest.mark.data
@pytest.mark.slow
@_needs_mirror
@pytest.mark.parametrize(
    ("cls", "trait", "measurement_type", "first_value"),
    BIOSCREEN_CASES,
    ids=lambda v: getattr(v, "__name__", str(v)),
)
def test_real_bioscreen_store_holds_every_named_culture(
    cls: type[Any],
    trait: str,
    measurement_type: MeasurementType,
    first_value: float,
    tmp_path: Path,
) -> None:
    """200 wells x 12 culture columns = 2,400 cells per quantity: 2,015 records (1,140
    basal, 357 at 150 mM, 518 at 125 mM; 1,853 targeting, 162 control-guide), the 10
    BLANK wells' 120 cells and 265 blank cells. The blank pattern is the same for the
    generation time, the lag and the yield. COG1-NRg-3 in Well 3 is named.
    """
    dataset = _real_build(cls, tmp_path, (m.DATA5_REL, m.DATA1_REL))
    assert len(dataset) == 2015
    ledger = _ledger(dataset)
    assert ledger["released_cells"] == 2400
    assert ledger["records_by_condition"] == {"AA125": 518, "AA150": 357, "Ctrl": 1140}
    assert ledger["records_by_kind"] == {"control_guide": 162, "targeting": 1853}
    no_strain, blank = ledger["held_out"]
    assert (no_strain["n_cells"], blank["n_cells"]) == (120, 265)
    assert no_strain["n_cells_with_value"] == 0
    assert [entry["n_cells"] for entry in ledger["not_stored"][:2]] == [2015, 2015]
    table = dataset.df
    columns = (f"Ctrl_{trait}_R1", f"AA150_{trait}_R1", f"AA125_{trait}_R4")
    for column, value in zip(columns, REAL_WELL3[trait], strict=True):
        (index,) = table.index[table["replicate_id"] == f"COG1-NRg-3/Well 3/{column}"]
        phenotype = dataset[int(index)]["experiment"]["phenotype"]
        assert phenotype["measurement_type"] == measurement_type
        assert phenotype["environment_response"] == pytest.approx(value, rel=1e-9)


@pytest.mark.data
@_needs_mirror
def test_the_raw_mirror_manifest_pins_the_files_the_loader_reads() -> None:
    manifest = m.load_manifest(_DATA_ROOT)
    assert m.manifest_sha256(manifest, m.DATA1_REL) == m.DATA1_SHA256
    assert m.manifest_sha256(manifest, m.DATA5_REL) == m.DATA5_SHA256


def _source_text(provenance: Any) -> str:
    key, uri = provenance.citation_key, provenance.source_uri
    if uri == m.PAPER_PDF:
        return subprocess.run(
            ["pdftotext", osp.join(_LIBRARY, key, uri), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    if uri in (m.DATA1_REL, m.DATA5_REL):
        import openpyxl

        book = openpyxl.load_workbook(osp.join(_MIRROR, uri), read_only=True)
        return "\n".join(
            str(c) for r in book["README"].iter_rows(values_only=True) for c in r if c
        )
    return Path(osp.join(_LIBRARY, key, uri)).read_text(encoding="utf-8")


@pytest.mark.data
@_needs_mirror
@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="needs poppler")
def test_every_sourced_quote_is_verbatim_in_its_pinned_source() -> None:
    import hashlib

    texts: dict[tuple[str, str], str] = {}
    for name, sourced in m.SOURCED_VALUES.items():
        provenance = sourced.provenance
        key = (str(provenance.citation_key), provenance.source_uri)
        if key not in texts:
            texts[key] = _source_text(provenance)
            root = (
                _MIRROR
                if provenance.source_uri.startswith("data/")
                else osp.join(_LIBRARY, key[0])
            )
            path = osp.join(root, provenance.source_uri)
            with open(path, "rb") as fh:
                assert hashlib.sha256(fh.read()).hexdigest() == provenance.sha256, name
        assert sourced.quote in texts[key], name


@pytest.mark.data
@_needs_mirror
def test_data2_replicates_are_data1_lsc_less_the_plate_median() -> None:
    """The ledger's claim on Data2: each CTRL/AA replicate column equals the Data1 LSC
    value of that colony less the median over all 1,536 positions of its plate, round
    and condition, for every library position but IMP2-TRg-6's merged pair.
    """
    d1 = pd.read_excel(osp.join(_MIRROR, m.DATA1_REL), sheet_name=m.DATA1_SHEET)
    d2 = pd.read_excel(
        osp.join(_MIRROR, "data/Data2.xlsx"), sheet_name="Analysis_scan_o_matic"
    )
    d1["rnd"] = d1["Round_ID"].map({"1st_round": 1, "2nd_round": 2})
    lib = d1[d1["SOURCEDENSITY"].notna() & d1["gRNA_name"].notna()].copy()
    keys = ["SOURCEPLATEID", "SOURCECOLONYCOLUMN", "SOURCECOLONYROW"]
    lib["rep"] = lib.groupby([*keys, "Round_ID"]).cumcount() + 1
    d2k = d2.set_index(keys)
    off: set[str] = set()
    for cond in ("CTRL", "AA"):
        for trait in ("GT", "Y"):
            norm = f"{cond}_{trait}_NORM"
            median = d1.groupby(["SOURCEPLATEID", "rnd"])[norm].median().rename("med")
            cols = [f"{cond}_{trait}_RND{r}_R{k}" for r in (1, 2) for k in (1, 2, 3)]
            joined = lib.join(median, on=["SOURCEPLATEID", "rnd"]).join(
                d2k[cols], on=keys
            )
            for row in joined.itertuples(index=False):
                released = getattr(row, f"{cond}_{trait}_RND{row.rnd}_R{row.rep}")
                corrected = getattr(row, norm) - row.med
                same = (math.isnan(released) and math.isnan(corrected)) or abs(
                    released - corrected
                ) < 1e-9
                if not same:
                    off.add(str(row.gRNA_name))
    assert off == {"IMP2-TRg-6"}
