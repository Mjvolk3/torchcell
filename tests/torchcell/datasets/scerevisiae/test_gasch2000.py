# tests/torchcell/datasets/scerevisiae/test_gasch2000.py
# [[tests.torchcell.datasets.scerevisiae.test_gasch2000]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_gasch2000.py
"""Gasch 2000 loader: reader, header parsing, schema objects, build and pins.

The build tests run on a synthetic release that carries the 173 released column
headers verbatim over three genes; the ``data`` tests read the real pinned mirror.
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import pytest

import torchcell.datasets.scerevisiae.gasch2000 as g
from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.media import SC_URA, YPD_LIQUID
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    EukaryoticStrainBackground,
    GeneAdditionPerturbation,
    KanMxDeletionPerturbation,
    Localization,
    MarkerDeletionPerturbation,
    MatingType,
)
from torchcell.literature.manifest import ArtifactRecord, Manifest

#: The 173 array-column headers of ``complete_dataset.txt``, verbatim and in order.
_HEADERS: tuple[str, ...] = (
    "Heat Shock 05 minutes hs-1",
    "Heat Shock 10 minutes hs-1",
    "Heat Shock 15 minutes hs-1",
    "Heat Shock 20 minutes hs-1",
    "Heat Shock 30 minutes hs-1",
    "Heat Shock 40 minutes hs-1",
    "Heat Shock 60 minutes hs-1",
    "Heat Shock 80 minutes hs-1",
    "Heat Shock 000 minutes hs-2",
    "Heat Shock 000 minutes  hs-2",
    "Heat Shock 000 minutes  hs-2",
    "Heat Shock 005 minutes  hs-2",
    "Heat Shock 015 minutes  hs-2",
    "Heat Shock 030inutes  hs-2",
    "Heat Shock 060 minutes  hs-2",
    "37C to 25C shock - 15 min",
    "37C to 25C shock - 30 min",
    "37C to 25C shock - 45 min",
    "37C to 25C shock - 60 min",
    "37C to 25C shock - 90 min",
    "heat shock 17 to 37, 20 minutes",
    "heat shock 21 to 37, 20 minutes",
    "heat shock 25 to 37, 20 minutes",
    "heat shock 29 to 37, 20 minutes",
    "heat shock 33 to 37, 20 minutes",
    "29C to 33C - 5 minutes",
    "29C to 33C - 15 minutes",
    "29C to 33C - 30 minutes",
    "33C vs. 30C - 90 minutes",
    "29C +1M sorbitol to 33C + 1M sorbitol - 5 minutes",
    "29C +1M sorbitol to 33C + 1M sorbitol - 15 minutes",
    "29C +1M sorbitol to 33C + 1M sorbitol - 30 minutes",
    "29C +1M sorbitol to 33C + *NO sorbitol - 5 minutes",
    "29C +1M sorbitol to 33C + *NO sorbitol - 15 minutes",
    "29C +1M sorbitol to 33C + *NO sorbitol - 30 minutes",
    "constant 0.32 mM H2O2 (10 min) redo",
    "constant 0.32 mM H2O2 (20 min) redo",
    "constant 0.32 mM H2O2 (30 min) redo",
    "constant 0.32 mM H2O2 (40 min) rescan",
    "constant 0.32 mM H2O2 (50 min) redo",
    "constant 0.32 mM H2O2 (60 min) redo",
    "constant 0.32 mM H2O2 (80 min) redo",
    "constant 0.32 mM H2O2 (100 min) redo",
    "constant 0.32 mM H2O2 (120 min) redo",
    "constant 0.32 mM H2O2 (160 min) redo",
    "1 mM Menadione (10 min)redo",
    "1 mM Menadione (20 min) redo",
    "1 mM Menadione (30 min) redo",
    "1mM Menadione (40 min) redo",
    "1 mM Menadione (50 min)redo",
    "1 mM Menadione (80 min) redo",
    "1 mM Menadione (105 min) redo",
    "1 mM Menadione (120 min)redo",
    "1 mM Menadione (160 min) redo",
    "2.5mM DTT 005 min dtt-1",
    "2.5mM DTT 015 min dtt-1",
    "2.5mM DTT 030 min dtt-1",
    "2.5mM DTT 045 min dtt-1",
    "2.5mM DTT 060 min dtt-1",
    "2.5mM DTT 090 min dtt-1",
    "2.5mM DTT 120 min dtt-1",
    "2.5mM DTT 180 min dtt-1",
    "dtt 000 min  dtt-2",
    "dtt 015 min dtt-2",
    "dtt 030 min  dtt-2",
    "dtt 060 min dtt-2",
    "dtt 120 min dtt-2",
    "dtt 240 min dtt-2",
    "dtt 480 min dtt-2",
    "1.5 mM diamide (5 min)",
    "1.5 mM diamide (10 min)",
    "1.5 mM diamide (20 min)",
    "1.5 mM diamide (30 min)",
    "1.5 mM diamide (40 min)",
    "1.5 mM diamide (50 min)",
    "1.5 mM diamide (60 min)",
    "1.5 mM diamide (90 min)",
    "1M sorbitol - 5 min",
    "1M sorbitol - 15 min",
    "1M sorbitol - 30 min",
    "1M sorbitol - 45 min ",
    "1M sorbitol - 60 min",
    "1M sorbitol - 90 min",
    "1M sorbitol - 120 min",
    "Hypo-osmotic shock - 5 min",
    "Hypo-osmotic shock - 15 min",
    "Hypo-osmotic shock - 30 min",
    "Hypo-osmotic shock - 45 min",
    "Hypo-osmotic shock - 60 min",
    "steady-state 1M sorbitol",
    "aa starv 0.5 h",
    "aa starv 1 h",
    "aa starv 2 h",
    "aa starv 4 h",
    "aa starv 6 h",
    "Nitrogen Depletion 30 min.",
    "Nitrogen Depletion 1 h",
    "Nitrogen Depletion 2 h",
    "Nitrogen Depletion 4 h",
    "Nitrogen Depletion 8 h",
    "Nitrogen Depletion 12 h",
    "Nitrogen Depletion 1 d",
    "Nitrogen Depletion 2 d",
    "Nitrogen Depletion 3 d",
    "Nitrogen Depletion 5 d",
    "Diauxic Shift Timecourse - 0 h",
    "diauxic shift timecourse 9.5 h",
    "diauxic shift timecourse11.5 ",
    "diauxic shift timecourse 13.5 h",
    "diauxic shift timecourse 15.5 h",
    "diauxic shift timecourse 18.5 h",
    "diauxic shift timecourse 20.5 h",
    "YPD 2 h ypd-2",
    "YPD 4 h ypd-2",
    "YPD 6 h ypd-2",
    "YPD 8 h ypd-2",
    "YPD 10 h  ypd-2",
    "YPD 12 h ypd-2",
    "YPD 1 d ypd-2",
    "YPD 2 d ypd-2",
    "YPD 3 d ypd-2",
    "YPD 5 d ypd-2",
    "YPD stationary phase 2 h ypd-1",
    "YPD stationary phase 4 h ypd-1",
    "YPD stationary phase 8 h ypd-1",
    "YPD stationary phase 12 h ypd-1",
    "YPD stationary phase 1 d ypd-1",
    "YPD stationary phase 2 d ypd-1",
    "YPD stationary phase 3 d ypd-1",
    "YPD stationary phase 5 d ypd-1",
    "YPD stationary phase 7 d ypd-1",
    "YPD stationary phase 13 d ypd-1",
    "YPD stationary phase 22 d ypd-1",
    "YPD stationary phase 28 d ypd-1",
    "DBY7286 37degree heat - 20 min",
    "DBYmsn2-4- 37degree heat - 20 min",
    "DBYmsn2/4 (real strain) + 37degrees (20 min)",
    "DBYyap1- 37degree heat - 20 min (redo)",
    "DBYyap1 + 37degree heat (repeat)",
    "DBY7286 + 0.3 mM H2O2 (20 min)",
    "DBYmsn2msn4 (good strain) + 0.32 mM H2O2",
    "DBYmsn2/4 (real strain) + 0.32 mM H2O2 (20 min)",
    "DBYyap1- + 0.3 mM H2O2 (20 min)",
    "DBYyap1 + 0.32 mM H2O2 (20 min)",
    "Msn2 overexpression (repeat)",
    "Msn4 overexpression",
    "YAP1 overexpression",
    "ethanol vs. reference pool car-1",
    "galactose vs. reference pool car-1",
    "glucose vs. reference pool car-1",
    "mannose vs. reference pool  car-1",
    "raffinose vs. reference pool car-1",
    "sucrose vs. reference pool car-1",
    "YP ethanol vs reference pool car-2",
    "YP fructose vs reference pool car-2",
    "YP galactose vs reference pool car-2",
    "YP glucose vs reference pool car-2",
    "YP mannose vs reference pool car-2",
    "YP raffinose vs reference pool car-2",
    "YP sucrose vs reference pool car-2",
    "17 deg growth ct-1",
    "21 deg growth ct-1",
    "25 deg growth ct-1",
    "29 deg growth ct-1",
    "37 deg growth ct-1",
    "steady state 15 dec C ct-2",
    "steady state 17 dec C ct-2",
    "steady state 21 dec C ct-2",
    "steady state 25 dec C ct-2",
    "steady state 29 dec C ct-2",
    "steady state 33 dec C ct-2",
    "steady state 36 dec C ct-2",
    "steady state 36 dec C ct-2 (repeat hyb)",
)

_UIDS = ("YAL001C", "YML007W", "YPR204W")
_NAMES = ("YAL001C   TFC3", "YML007W   YAP1", "YPR204W")
_HELD_OUT_COLUMNS = (105, 106, 107, 108, 109, 110, 111, 146)


def _cells(j: int) -> tuple[str, str, str]:
    """The three synthetic cells of array ``j``; the middle one blank on every fifth."""
    return (f"{j * 0.01 - 0.5:.2f}", "" if j % 5 == 0 else "0.25", "-1.5")


def _quote(header: str) -> str:
    return f'"{header}"' if "," in header else header


def _release_text(headers: tuple[str, ...] = ()) -> str:
    headers = headers or _HEADERS
    lines = ["\t".join(["UID", "NAME", "GWEIGHT", *map(_quote, headers)])]
    for row, (uid, name) in enumerate(zip(_UIDS, _NAMES, strict=True)):
        cells = [_cells(j)[row] for j in range(len(headers))]
        lines.append("\t".join([uid, name, "1", *cells]))
    return "\n".join(lines) + "\n"


def _write_raw(raw: Path) -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / g.RELEASE.name
    path.write_text(_release_text(), encoding="latin-1")
    return path


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Size the release-shape constants to the synthetic three-gene release."""
    monkeypatch.setattr(g, "N_GENES", 3)
    monkeypatch.setattr(g, "N_VALUES", 484)
    monkeypatch.setattr(g, "N_HELD_OUT_VALUES", 22)


def _spec(header: str) -> g.ArraySpec:
    return g.parse_header(_HEADERS.index(header) + 3, header)


# --------------------------------------------------------------------------- #
# reader
# --------------------------------------------------------------------------- #
def test_read_release_keeps_every_value_under_its_released_uid(tmp_path: Path) -> None:
    release = g.read_release(_write_raw(tmp_path))
    assert release.uids == _UIDS
    assert release.names == _NAMES
    assert release.gweights == ("1", "1", "1")
    assert len(release.columns) == 173
    first = release.columns[0]
    assert (first.index, first.header) == (3, "Heat Shock 05 minutes hs-1")
    # a blank cell is not a key
    assert first.values == {"YAL001C": -0.5, "YPR204W": -1.5}
    assert release.columns[1].values == {
        "YAL001C": -0.49,
        "YML007W": 0.25,
        "YPR204W": -1.5,
    }
    # a quoted header (it holds a comma) reads without its quotes, spaces kept
    assert release.columns[20].header == "heat shock 17 to 37, 20 minutes"
    assert release.columns[80].header == "1M sorbitol - 45 min "
    assert sum(len(c.values) for c in release.columns) == 484


def test_read_release_refuses_a_file_off_its_shape(tmp_path: Path) -> None:
    text = _release_text(_HEADERS[:2])
    path = tmp_path / "r.txt"
    path.write_text(text.replace("UID\tNAME", "ID\tNAME"))
    with pytest.raises(g.ReleaseShapeError, match="leading columns are"):
        g.read_release(path)
    path.write_text(text.replace("\t-1.5\t-1.5\n", "\t-1.5\n"))
    with pytest.raises(g.ReleaseShapeError, match="1 rows are off the header width"):
        g.read_release(path)
    path.write_text(text.replace("YPR204W\tYPR204W", "YAL001C\tYPR204W"))
    with pytest.raises(g.ReleaseShapeError, match="a UID is released twice"):
        g.read_release(path)
    path.write_text(text.replace("\t0.25\n", "\tNA\n"))
    with pytest.raises(ValueError, match="could not convert string to float"):
        g.read_release(path)


# --------------------------------------------------------------------------- #
# header parsing
# --------------------------------------------------------------------------- #
_YPD30 = g.Condition(medium="YPD")
_SORB = g.Dose(compound="sorbitol", value=1.0, unit=ConcentrationUnit.molar)


def _mm(compound: g.CompoundKey, value: float) -> g.Dose:
    return g.Dose(compound=compound, value=value, unit=ConcentrationUnit.millimolar)


def _c(
    medium: g.MediumKey = "YPD",
    temperature_c: float = 30.0,
    *doses: g.Dose,
    hours: float | None = None,
) -> g.Condition:
    return g.Condition(
        medium=medium, temperature_c=temperature_c, doses=doses, hours=hours
    )


_BEFORE = "same_culture_before_change"
_PARSED: list[tuple[str, str, str, g.Condition, g.Condition | None, str]] = [
    ("Heat Shock 05 minutes hs-1", "hs-1", "DBY7286", _c("YPD", 37.0, hours=5 / 60), _c("YPD", 25.0), _BEFORE),
    ("Heat Shock 000 minutes hs-2", "hs-2", "DBY7286", _c("YPD", 25.0), None, "reference_pool"),
    ("Heat Shock 030inutes  hs-2", "hs-2", "DBY7286", _c("YPD", 37.0, hours=0.5), None, "reference_pool"),
    ("37C to 25C shock - 90 min", "37C to 25C", "DBY7286", _c("YPD", 25.0, hours=1.5), _c("YPD", 37.0), _BEFORE),
    ("heat shock 17 to 37, 20 minutes", "variable heat to 37C", "DBY7286", _c("YPD", 37.0, hours=20 / 60), _c("YPD", 17.0), _BEFORE),
    ("29C to 33C - 15 minutes", "29C to 33C", "DBY7286", _c("YPD", 33.0, hours=0.25), _c("YPD", 29.0), _BEFORE),
    ("33C vs. 30C - 90 minutes", "33C vs 30C", "DBY7286", _c("YPD", 33.0, hours=1.5), _YPD30, "other_culture"),
    ("29C +1M sorbitol to 33C + 1M sorbitol - 5 minutes", "29C sorbitol to 33C sorbitol", "DBY7286", _c("YPD", 33.0, _SORB, hours=5 / 60), _c("YPD", 29.0, _SORB), _BEFORE),
    ("29C +1M sorbitol to 33C + *NO sorbitol - 30 minutes", "29C sorbitol to 33C no sorbitol", "DBY7286", _c("YPD", 33.0, hours=0.5), _c("YPD", 29.0, _SORB), _BEFORE),
    ("constant 0.32 mM H2O2 (40 min) rescan", "H2O2 constant", "DBY7286", _c("YPD", 30.0, _mm("hydrogen peroxide", 0.32), hours=40 / 60), _YPD30, _BEFORE),
    ("1mM Menadione (40 min) redo", "menadione", "DBY7286", _c("YPD", 30.0, _mm("menadione bisulfite", 1.0), hours=40 / 60), _YPD30, _BEFORE),
    ("2.5mM DTT 180 min dtt-1", "dtt-1", "DBY7286", _c("YPD", 25.0, _mm("dithiothreitol", 2.5), hours=3.0), _c("YPD", 25.0), _BEFORE),
    ("dtt 000 min  dtt-2", "dtt-2", "DBY7286", _c("YPD", 25.0), None, "reference_pool"),
    ("dtt 480 min dtt-2", "dtt-2", "DBY7286", _c("YPD", 25.0, _mm("dithiothreitol", 2.5), hours=8.0), None, "reference_pool"),
    ("1.5 mM diamide (90 min)", "diamide", "DBY7286", _c("YPD", 30.0, _mm("diamide", 1.5), hours=1.5), _YPD30, _BEFORE),
    ("1M sorbitol - 45 min ", "hyper-osmotic", "DBY7286", _c("YPD", 30.0, _SORB, hours=0.75), _YPD30, _BEFORE),
    ("Hypo-osmotic shock - 60 min", "hypo-osmotic", "DBY7286", _c("YPD", 30.0, hours=1.0), _c("YPD", 30.0, _SORB), _BEFORE),
    ("steady-state 1M sorbitol", "hypo-osmotic steady state", "DBY7286", _c("YPD", 30.0, _SORB), None, "unstated"),
    ("aa starv 0.5 h", "amino acid starvation", "DBY7286", _c("YNB-AA", hours=0.5), _c("SCD"), _BEFORE),
    ("Nitrogen Depletion 30 min.", "nitrogen depletion", "DBY7286", _c("YNB-AA-AS", hours=0.5), _c("SCD"), _BEFORE),
    ("Nitrogen Depletion 5 d", "nitrogen depletion", "DBY7286", _c("YNB-AA-AS", hours=120.0), _c("SCD"), _BEFORE),
    ("YPD 10 h  ypd-2", "ypd-2", "DBY7286", _c("YPD", 30.0, hours=10.0), _YPD30, _BEFORE),
    ("YPD stationary phase 28 d ypd-1", "ypd-1", "DBY7286", _c("YPD", 25.0, hours=672.0), _c("YPD", 25.0), _BEFORE),
    ("DBY7286 37degree heat - 20 min", "mutant heat", "DBY7286", _c("YPD", 37.0, hours=20 / 60), _YPD30, _BEFORE),
    ("DBYmsn2/4 (real strain) + 37degrees (20 min)", "mutant heat", "msn2 msn4", _c("YPD", 37.0, hours=20 / 60), _YPD30, _BEFORE),
    ("DBYyap1 + 37degree heat (repeat)", "mutant heat", "yap1", _c("YPD", 37.0, hours=20 / 60), _YPD30, _BEFORE),
    ("DBY7286 + 0.3 mM H2O2 (20 min)", "mutant H2O2", "DBY7286", _c("YPD", 30.0, _mm("hydrogen peroxide", 0.3), hours=20 / 60), _YPD30, _BEFORE),
    ("DBYmsn2msn4 (good strain) + 0.32 mM H2O2", "mutant H2O2", "msn2 msn4", _c("YPD", 30.0, _mm("hydrogen peroxide", 0.32), hours=20 / 60), _YPD30, _BEFORE),
    ("DBYyap1 + 0.32 mM H2O2 (20 min)", "mutant H2O2", "yap1", _c("YPD", 30.0, _mm("hydrogen peroxide", 0.32), hours=20 / 60), _YPD30, _BEFORE),
    ("Msn2 overexpression (repeat)", "MSN2 MSN4 overexpression", "MSN2 overexpression", _c("SC-Ura galactose"), _c("SC-Ura galactose"), "other_culture"),
    ("Msn4 overexpression", "MSN2 MSN4 overexpression", "MSN4 overexpression", _c("SC-Ura galactose"), _c("SC-Ura galactose"), "other_culture"),
    ("mannose vs. reference pool  car-1", "car-1", "DBY7286", _c("YP mannose"), None, "reference_pool"),
    ("YP glucose vs reference pool car-2", "car-2", "DBY7286", _YPD30, None, "reference_pool"),
    ("YP fructose vs reference pool car-2", "car-2", "DBY7286", _c("YP fructose"), None, "reference_pool"),
    ("17 deg growth ct-1", "ct-1", "DBY7286", _c("YPD", 17.0), _c("YPD", 33.0), "other_culture"),
    ("steady state 36 dec C ct-2 (repeat hyb)", "ct-2", "DBY7286", _c("YPD", 36.0), None, "reference_pool"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("header", "series", "strain", "sample", "reference", "kind"), _PARSED
)
def test_parse_header_reads_what_the_released_header_states(
    header: str,
    series: str,
    strain: str,
    sample: g.Condition,
    reference: g.Condition | None,
    kind: str,
) -> None:
    spec = _spec(header)
    assert spec.header == header
    assert (spec.series, spec.strain, spec.reference_kind) == (series, strain, kind)
    assert spec.sample.medium == sample.medium
    assert spec.sample.temperature_c == sample.temperature_c
    assert spec.sample.doses == sample.doses
    assert spec.sample.hours == pytest.approx(sample.hours)
    assert spec.reference == reference


def test_every_released_header_is_stored_or_held_out_once() -> None:
    assert len(_HEADERS) == g.N_ARRAYS == 173
    held = [j for j, h in enumerate(_HEADERS) if g.held_out(h) is not None]
    assert tuple(held) == _HELD_OUT_COLUMNS
    assert [g.held_out(_HEADERS[j]).series for j in held] == [  # type: ignore[union-attr]  # held is the non-None subset
        *["diauxic shift"] * 7,
        "YAP1 overexpression",
    ]
    specs = [
        g.parse_header(j + 3, h)
        for j, h in enumerate(_HEADERS)
        if g.held_out(h) is None
    ]
    assert len(specs) == g.N_STORED == 165
    kinds = [s.reference_kind for s in specs]
    assert {k: kinds.count(k) for k in sorted(set(kinds))} == {
        "other_culture": 8,
        "reference_pool": 35,
        "same_culture_before_change": 121,
        "unstated": 1,
    }
    series = [s.series for s in specs]
    assert {
        s: series.count(s) for s in ("hs-2", "dtt-2", "car-1", "car-2", "ct-2")
    } == {"hs-2": 7, "dtt-2": 7, "car-1": 6, "car-2": 7, "ct-2": 8}
    assert set(g.HEADER_NOTES) <= set(series)
    assert {s.series for s in specs if s.reference_kind == "reference_pool"} == set(
        g.POOLS
    )
    strains = [s.strain for s in specs]
    assert {s: strains.count(s) for s in sorted(set(strains))} == {
        "DBY7286": 155,
        "MSN2 overexpression": 1,
        "MSN4 overexpression": 1,
        "msn2 msn4": 4,
        "yap1": 4,
    }


def test_parse_header_refuses_a_header_it_does_not_read() -> None:
    with pytest.raises(
        g.ReleaseShapeError, match=r"column 7 'cold shock' matches \[\]"
    ):
        g.parse_header(7, "cold shock")
    with pytest.raises(g.ReleaseShapeError, match="unknown carbon source 'xylose'"):
        g.parse_header(3, "YP xylose vs reference pool car-2")
    assert g.held_out("Heat Shock 05 minutes hs-1") is None
    assert g.held_out("diauxic shift timecourse11.5 ") is not None


# --------------------------------------------------------------------------- #
# schema objects
# --------------------------------------------------------------------------- #
def _names(medium: Any) -> list[str]:
    return [c.compound.name for c in medium.components]


def test_media_of_each_key() -> None:
    ypd = g.media("YPD")
    assert ypd.components == YPD_LIQUID.components
    assert ypd.provenance[-1] == g.YPD_STATEMENT
    scd = g.media("SCD")
    assert (scd.base_medium, scd.is_synthetic) == ("SC", True)
    assert scd.provenance[-1] == g.AMINO_ACID_STARVATION

    starved = g.media("YNB-AA")
    assert starved.name.startswith("YNB-AA, 2% glucose, 20 mg/L uracil")  # type: ignore[union-attr]  # the name is stated
    assert (starved.state, starved.is_synthetic, starved.base_medium) == (
        "liquid",
        True,
        "YNB",
    )
    assert _names(starved)[-2:] == ["D-glucose", "uracil"]
    uracil = starved.components[-1]
    assert (uracil.concentration.value, uracil.concentration.unit) == (  # type: ignore[union-attr]  # the dose is stated
        20.0,
        ConcentrationUnit.ug_per_ml,
    )
    depleted = g.media("YNB-AA-AS")
    assert _names(depleted)[-3:] == ["D-glucose", "uracil", "ammonium sulfate"]
    ammonium = depleted.components[-1]
    assert (ammonium.concentration.value, ammonium.concentration.unit) == (  # type: ignore[union-attr]  # the dose is stated
        0.025,
        ConcentrationUnit.percent,
    )
    assert depleted.provenance == [g.NITROGEN_DEPLETION]

    galactose = g.media("SC-Ura galactose")
    assert "D-glucose" not in _names(galactose)
    assert _names(galactose)[-1] == "galactose"
    assert [d.name for d in galactose.dropouts] == ["uracil"]
    assert len(galactose.components) == len(SC_URA.components)

    raffinose = g.media("YP raffinose")
    assert raffinose.name == "YP + 2% (w/v) raffinose, liquid"
    assert _names(raffinose) == ["yeast extract", "peptone", "raffinose"]
    assert raffinose.components[-1].concentration.unit is ConcentrationUnit.percent_w_v  # type: ignore[union-attr]  # the dose is stated
    assert (raffinose.base_medium, raffinose.is_synthetic) == ("YP", False)
    assert sorted(g._MEDIA) == sorted(
        {"SCD", "YNB-AA", "YNB-AA-AS", "SC-Ura galactose", *g._CARBON_MEDIUM.values()}
    )


def test_small_molecule_states_the_vehicle_or_its_gap() -> None:
    sorbitol = g.small_molecule(_SORB)
    assert sorbitol.compound.name == "sorbitol"
    assert (sorbitol.concentration.value, sorbitol.concentration.unit) == (
        1.0,
        ConcentrationUnit.molar,
    )
    assert (sorbitol.solvent, sorbitol.provenance_gaps) == (None, [])
    menadione = g.small_molecule(_mm("menadione bisulfite", 1.0))
    assert menadione.solvent is not None and menadione.solvent.name == "water"
    peroxide = g.small_molecule(_mm("hydrogen peroxide", 0.32))
    assert peroxide.compound.inchikey == "MHAJPDPJQMAIIY-UHFFFAOYSA-N"
    assert peroxide.provenance_gaps == []
    unnamed: tuple[g.CompoundKey, ...] = ("dithiothreitol", "diamide")
    for compound in unnamed:
        dosed = g.small_molecule(_mm(compound, 2.5))
        assert dosed.solvent is None
        assert [gap.field for gap in dosed.provenance_gaps] == ["solvent"]


def test_environment_and_the_three_kinds_of_reference() -> None:
    spec = _spec("2.5mM DTT 180 min dtt-1")
    env = g.environment(spec.sample)
    assert env.temperature is not None and env.temperature.value == 25.0
    assert env.duration_hours == 3.0
    assert [p.compound.name for p in env.perturbations] == ["dithiothreitol"]  # type: ignore[union-attr]  # small molecules
    before = g.reference_environment(spec)
    assert before.temperature is not None and before.temperature.value == 25.0
    assert (before.perturbations, before.duration_hours) == ([], None)
    assert g.reference_basis(spec) == (
        "the same culture before the change (Cy3) "
        "[released column 64: '2.5mM DTT 180 min dtt-1']"
    )

    heat_pool = g.reference_environment(_spec("Heat Shock 000 minutes hs-2"))
    assert heat_pool.media.name == (
        "YPD, liquid; reference RNA pooled in equal mass from the 25 C culture and "
        "its 37 C time points of the hs-2 series"
    )
    assert heat_pool.media.components == YPD_LIQUID.components
    assert heat_pool.temperature is None
    assert [gap.field for gap in heat_pool.provenance_gaps] == ["temperature"]
    carbon_pool = g.reference_environment(_spec("mannose vs. reference pool  car-1"))
    assert _names(carbon_pool.media) == ["yeast extract", "peptone"]
    assert carbon_pool.media.base_medium == "YP"
    assert carbon_pool.temperature is not None
    assert carbon_pool.temperature.value == 30.0
    assert carbon_pool.media.provenance[-1] == g.CARBON_POOL
    assert g.pool_environment("dtt-2").temperature.value == 25.0  # type: ignore[union-attr]  # the pool states it
    assert g.pool_environment("ct-2").temperature is None

    unstated = g.reference_environment(_spec("steady-state 1M sorbitol"))
    assert unstated == g.unstated_environment()
    assert (unstated.media.name, unstated.media.state) == (None, None)
    assert unstated.media.is_synthetic is None
    assert (unstated.temperature, unstated.aerobicity) == (None, None)
    assert [gap.field for gap in unstated.media.provenance_gaps] == [
        "name",
        "state",
        "is_synthetic",
    ]
    assert [gap.field for gap in unstated.provenance_gaps] == [
        "temperature",
        "aerobicity",
    ]


def test_genotype_of_each_strain() -> None:
    assert g.genotype("DBY7286").perturbations == []
    (yap1,) = g.genotype("yap1").perturbations
    assert isinstance(yap1, KanMxDeletionPerturbation)
    assert (yap1.systematic_gene_name, yap1.perturbed_gene_name) == ("YML007W", "YAP1")
    # a Genotype keeps its perturbations in systematic-name order
    msn4, msn2 = g.genotype("msn2 msn4").perturbations
    assert isinstance(msn2, KanMxDeletionPerturbation)
    assert (msn2.systematic_gene_name, msn2.perturbed_gene_name) == ("YMR037C", "MSN2")
    assert isinstance(msn4, MarkerDeletionPerturbation)
    assert (msn4.systematic_gene_name, msn4.marker) == ("YKL062W", "URA3")
    for strain, systematic, construct in (
        ("MSN2 overexpression", "YMR037C", "pTS1"),
        ("MSN4 overexpression", "YKL062W", "pTS2"),
    ):
        (copy,) = g.genotype(strain).perturbations  # type: ignore[arg-type]  # both are StrainKey members
        assert isinstance(copy, GeneAdditionPerturbation)
        assert (copy.systematic_gene_name, copy.construct_name) == (
            systematic,
            construct,
        )
        assert copy.localization is Localization.episomal_replicon
        assert (copy.is_heterologous, copy.placement) == (False, None)
        assert [gap.field for gap in copy.provenance_gaps] == ["placement"]


def test_the_background_is_dby7286_on_s288c_and_the_paper_is_named() -> None:
    background = g.background()
    assert isinstance(background, EukaryoticStrainBackground)
    assert (background.name, background.reference_strain) == ("DBY7286", "S288C")
    assert background.genotype_statement == "MATa ura3-52 GAL2"
    assert (background.mating_type, background.ploidy) == (MatingType.a, "haploid")
    assert background.alleles == []
    assert background.provenance == [g.STRAIN, g.STRAIN_S288C]
    assert g.STRAIN_S288C.provenance.citation_key == g.HOSE2015
    genome = g.genome_reference()
    assert (genome.strain, genome.assembly_set) == (
        "DBY7286",
        "sgd_S288C_R64-4-1_20230830",
    )
    paper = g.publication()
    assert (paper.doi, paper.doi_url) == (
        "10.1091/mbc.11.12.4241",
        "https://doi.org/10.1091/mbc.11.12.4241",
    )
    assert len(g.SOURCED_VALUES) == 50
    assert len({sv.quote for sv in g.SOURCED_VALUES}) == 50


def test_phenotype_holds_the_release_and_the_reference_the_neutral_zero() -> None:
    column = g.ReleaseColumn(
        index=3, header=_HEADERS[0], values={"YAL001C": 1.53, "YAL002W": -0.01}
    )
    spec = g.parse_header(3, _HEADERS[0])
    sample = g.phenotype(column, spec)
    assert sample.expression_log2_ratio == {"YAL001C": 1.53, "YAL002W": -0.01}
    assert sample.measurement_type == "scanalyze_rat2n_normalized_log2_ratio"
    assert sample.array_platform == g.ARRAY_PLATFORM
    assert sample.n_replicates is None
    assert sample.provenance_gaps == [g.N_REPLICATES_GAP]
    zero = g.phenotype(column, spec, reference=True)
    assert zero.expression_log2_ratio == {"YAL001C": 0.0, "YAL002W": 0.0}
    assert zero.reference_basis == sample.reference_basis


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _build(root: Path) -> g.MicroarrayRatioGasch2000Dataset:
    return g.MicroarrayRatioGasch2000Dataset(root=str(root))


def test_process_stores_one_record_per_stored_column(
    synthetic: None, tmp_path: Path, raw_pin_calls: list[Any]
) -> None:
    root = tmp_path / "microarray_ratio_gasch2000"
    _write_raw(root / "raw")
    dataset = _build(root)
    assert len(dataset) == 165
    assert raw_pin_calls[-1] == (
        "gasch2000",
        str(root / "raw"),
        {"complete_dataset.txt": g.RELEASE.sha256},
    )
    assert dataset.experiment_class.__name__ == "MicroarrayExpressionRatioExperiment"
    assert (
        dataset.reference_class.__name__
        == "MicroarrayExpressionRatioExperimentReference"
    )
    assert dataset.organism.value == "scerevisiae"
    assert dataset.preprocess_raw(None) is None
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()

    records = [dataset[i] for i in range(165)]
    first = records[0]["experiment"]
    assert first["genotype"]["perturbations"] == []
    assert first["environment"]["temperature"]["value"] == 37.0
    assert first["environment"]["duration_hours"] == pytest.approx(5 / 60)
    assert first["phenotype"]["expression_log2_ratio"] == {
        "YAL001C": -0.5,
        "YPR204W": -1.5,
    }
    reference = records[0]["reference"]
    assert reference["genome_reference"]["strain"] == "DBY7286"
    assert reference["environment_reference"]["temperature"]["value"] == 25.0
    assert reference["phenotype_reference"]["expression_log2_ratio"] == {
        "YAL001C": 0.0,
        "YPR204W": 0.0,
    }
    # the two columns released under one header are two records
    twins = [
        r["experiment"]["phenotype"]
        for r in records
        if "'Heat Shock 000 minutes  hs-2'"
        in r["experiment"]["phenotype"]["reference_basis"]
    ]
    assert [t["expression_log2_ratio"]["YAL001C"] for t in twins] == [-0.41, -0.4]
    # the eight held-out columns shift the later records: column 146 is record 136
    last_h2o2 = records[136]["experiment"]
    assert last_h2o2["phenotype"]["reference_basis"].endswith(
        "[released column 146: 'DBYyap1 + 0.32 mM H2O2 (20 min)']"
    )
    assert last_h2o2["phenotype"]["expression_log2_ratio"]["YAL001C"] == 0.93
    assert [
        p["systematic_gene_name"] for p in last_h2o2["genotype"]["perturbations"]
    ] == ["YML007W"]
    assert (
        last_h2o2["environment"]["perturbations"][0]["concentration"]["value"] == 0.32
    )
    msn4 = records[138]["experiment"]
    assert msn4["genotype"]["perturbations"][0]["construct_name"] == "pTS2"
    assert records[164]["experiment"]["phenotype"]["expression_log2_ratio"] == {
        "YAL001C": 1.22,
        "YML007W": 0.25,
        "YPR204W": -1.5,
    }

    preprocess = root / "preprocess"
    accounting = json.loads((preprocess / "release_accounting.json").read_text())
    assert accounting["arrays_released"] == 173
    assert accounting["genes_released"] == 3
    assert accounting["values_released"] == 484
    assert accounting["records_stored"] == 165
    assert accounting["values_stored"] == 462
    assert accounting["arrays_held_out"] == 8
    assert accounting["values_held_out"] == 22
    assert [h["column"] for h in accounting["held_out"]] == [
        j + 3 for j in _HELD_OUT_COLUMNS
    ]
    assert accounting["held_out"][-1] == {
        "column": 149,
        "header": "YAP1 overexpression",
        "series": "YAP1 overexpression",
        "values": 3,
        "reason": g.HELD_OUT[1].reason,
        "quote": g.DERISI_YAP1.quote,
    }
    assert accounting["arrays_by_reference_kind"] == {
        "same_culture_before_change": 121,
        "other_culture": 8,
        "reference_pool": 35,
        "unstated": 1,
    }
    assert sum(accounting["arrays_by_series"].values()) == 165
    assert accounting["arrays_by_series"]["ypd-1"] == 12
    assert accounting["arrays"][136]["header"] == "DBYyap1 + 0.32 mM H2O2 (20 min)"
    assert accounting["arrays"][136]["strain"] == "yap1"
    assert accounting["header_notes"] == g.HEADER_NOTES
    assert (preprocess / "gene_annotations.tsv").read_text() == (
        "UID\tNAME\tGWEIGHT\n"
        "YAL001C\tYAL001C   TFC3\t1\n"
        "YML007W\tYML007W   YAP1\t1\n"
        "YPR204W\tYPR204W\t1\n"
    )


def test_check_shape_refuses_a_release_off_the_pinned_counts(
    synthetic: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = g.read_release(_write_raw(tmp_path))
    check = g.MicroarrayRatioGasch2000Dataset._check_shape
    check(release)
    emptied = release.model_copy(
        update={
            "columns": (
                release.columns[0].model_copy(update={"values": {}}),
                *release.columns[1:],
            )
        }
    )
    monkeypatch.setattr(g, "N_VALUES", 482)
    with pytest.raises(g.ReleaseShapeError, match="columns with no value"):
        check(emptied)
    monkeypatch.setattr(g, "N_ARRAYS", 174)
    monkeypatch.setattr(g, "N_HELD_OUT", 7)
    with pytest.raises(g.ReleaseShapeError) as refused:
        check(release)
    assert "'arrays': (173, 174)" in str(refused.value)
    assert "'values': (484, 482)" in str(refused.value)
    assert "'held-out arrays': (8, 7)" in str(refused.value)
    assert "genes" not in str(refused.value)


# --------------------------------------------------------------------------- #
# raw mirror
# --------------------------------------------------------------------------- #
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _staged_mirror(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> g.RawFile:
    """A synthetic raw mirror with its manifest, and the module pin moved onto it."""
    mirror = data_root / g.RAW_DIR_REL
    _write_raw(mirror / "data")
    staged = g.RELEASE.model_copy(update={"sha256": _sha(mirror / g.RELEASE.relpath)})
    monkeypatch.setattr(g, "RELEASE", staged)
    monkeypatch.setattr(g, "RAW_FILES", (staged,))
    manifest = Manifest(
        citation_key=g.CITATION_KEY,
        doi=g.DOI,
        title=g.TITLE,
        files=[
            ArtifactRecord(
                path=staged.relpath,
                role=staged.role,
                bytes=(mirror / staged.relpath).stat().st_size,
                sha256=staged.sha256,
                source=staged.source_url,
            )
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return staged


def test_download_links_the_pinned_file_and_refuses_a_manifest_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _staged_mirror(data_root, monkeypatch)
    assert g.raw_mirror_dir() == data_root / g.RAW_DIR_REL
    with pytest.raises(KeyError, match="data/absent.txt is not in the raw-mirror"):
        g.manifest_sha256(g.load_manifest(), "data/absent.txt")

    cls = g.MicroarrayRatioGasch2000Dataset
    dataset = cls.__new__(cls)
    dataset.root = str(tmp_path / "store")
    assert dataset.raw_file_names == ["complete_dataset.txt"]
    cls.download(dataset)
    raw = tmp_path / "store" / "raw"
    assert os.listdir(raw) == ["complete_dataset.txt"]
    assert os.readlink(raw / g.RELEASE.name) == str(
        data_root / g.RAW_DIR_REL / g.RELEASE.relpath
    )

    (data_root / g.RAW_DIR_REL / g.RELEASE.relpath).rename(tmp_path / "moved.txt")
    (raw / g.RELEASE.name).unlink()
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        cls.download(dataset)

    monkeypatch.setattr(
        g, "RAW_FILES", (g.RELEASE.model_copy(update={"sha256": "0" * 64}),)
    )
    with pytest.raises(ManifestPinMismatchError):
        cls.download(dataset)


def test_main_builds_under_data_root_and_prints_the_accounting(
    synthetic: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    _write_raw(tmp_path / g.DATASET_ROOT / "raw")
    g.main()
    out = capsys.readouterr().out
    assert "len = 165" in out
    assert "'records_stored': 165" in out


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def _staged_quotes(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic paper.md, a Hose 2015 paper.md and a data page, with one quote
    pinned onto each.
    """
    library = data_root / g.LIBRARY_ROOT_REL
    paper = library / g.CITATION_KEY / g.PAPER_MD
    hose = library / g.HOSE2015 / g.PAPER_MD
    page = data_root / g.RAW_DIR_REL / g.DATA_PAGE
    for path, text in (
        (paper, "<td>DBY7286</td><td>MATa ura3-52 GAL2</td>\n"),
        (hose, "derived from S288c (DBY7286)\n"),
        (page, "represented in log2 space (RAT2N).\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(
        g,
        "SOURCED_VALUES",
        (
            g._sv("DBY7286", "<td>DBY7286</td>", uri=g.PAPER_MD, sha=_sha(paper)),
            g._sv(
                "S288C",
                "derived from S288c (DBY7286)",
                uri=g.PAPER_MD,
                sha=_sha(hose),
                key=g.HOSE2015,
            ),
            g._sv(
                "log2",
                "log2 space (RAT2N)",
                uri=f"{g.RAW_DIR_REL}/{g.DATA_PAGE}",
                sha=_sha(page),
            ),
        ),
    )
    return paper


def test_verify_build_rereads_the_release_and_the_quotes(
    synthetic: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    _staged_mirror(data_root, monkeypatch)
    paper = _staged_quotes(data_root, monkeypatch)
    root = data_root / g.DATASET_ROOT
    _write_raw(root / "raw")
    assert len(_build(root)) == 165

    monkeypatch.setenv("DATA_ROOT", str(data_root))
    report = g.verify_build(str(root))
    assert report.dataset_name == "microarray_ratio_gasch2000"
    assert report.provenance == g.VERIFICATION_PROVENANCE
    assert [(r.name, r.passed) for r in report.results] == [
        ("structural", True),
        ("count", True),
        ("ratio_finite", True),
        ("reference_keys_match_experiment", True),
        ("reference_ratio_zero", True),
        ("released_ratio_fidelity", True),
        ("sourced_value_audit", True),
    ]
    by_name = {r.name: r for r in report.results}
    assert by_name["released_ratio_fidelity"].details == {
        "n_released_arrays": 165,
        "n_released_values": 462,
        "n_stored_records": 165,
        "released_not_stored": 0,
        "stored_not_released": 0,
    }
    assert by_name["sourced_value_audit"].details == {"n_sourced": 3, "failed": []}

    # a quote that is not in its pinned file fails the audit, by value
    monkeypatch.setattr(
        g,
        "SOURCED_VALUES",
        (
            *g.SOURCED_VALUES,
            g._sv("W303", "derived from W303", uri=g.PAPER_MD, sha=_sha(paper)),
        ),
    )
    audit = g.verify_build(str(root), str(data_root)).results[-1]
    assert (audit.passed, audit.details) == (
        False,
        {"n_sourced": 4, "failed": ["W303"]},
    )
    assert audit.message == "1/4 quotes not in their file"

    # a quoted file off its pin is refused
    paper.write_text("edited\n", encoding="utf-8")
    with pytest.raises(ValueError, match="paper.md: sha256 .* pinned"):
        g.verify_build(str(root), str(data_root))

    # so is the release off its pin
    monkeypatch.setattr(g, "RELEASE", g.RELEASE.model_copy(update={"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="complete_dataset.txt: sha256"):
        g.verify_build(str(root), str(data_root))


# --------------------------------------------------------------------------- #
# the real mirrors
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_RAW = osp.join(_data_root(), g.RAW_DIR_REL)
_LIBRARY = osp.join(_data_root(), g.LIBRARY_ROOT_REL, g.CITATION_KEY)


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_RAW, "manifest.json")),
    reason="Gasch 2000 raw mirror not on disk",
)
def test_the_release_is_the_pinned_complete_dataset() -> None:
    manifest = g.load_manifest(_data_root())
    assert g.manifest_sha256(manifest, g.RELEASE.relpath) == g.RELEASE.sha256
    assert _sha(Path(_RAW) / g.RELEASE.relpath) == g.RELEASE.sha256
    release = g.read_release(Path(_RAW) / g.RELEASE.relpath)
    g.MicroarrayRatioGasch2000Dataset._check_shape(release)
    assert tuple(c.header for c in release.columns) == _HEADERS
    assert len(release.uids) == g.N_GENES == 6152
    assert sum(len(c.values) for c in release.columns) == g.N_VALUES == 1_032_274
    assert set(release.gweights) == {"1"}
    stored = g.stored_columns(release)
    assert len(stored) == g.N_STORED == 165
    assert sum(len(c.values) for c, _ in stored) == g.N_STORED_VALUES == 984_363
    held = [c for c in release.columns if g.held_out(c.header) is not None]
    assert [(c.index, len(c.values)) for c in held] == [
        (108, 6011),
        (109, 5983),
        (110, 5951),
        (111, 6002),
        (112, 5987),
        (113, 6013),
        (114, 5951),
        (149, 6013),
    ]
    # named records, against the released bytes
    by_header = {c.header: c for c in release.columns}
    first = by_header["Heat Shock 05 minutes hs-1"]
    assert (first.index, len(first.values)) == (3, 5259)
    assert first.values["YAL001C"] == 1.53
    assert first.values["YAL002W"] == -0.01
    assert by_header["Heat Shock 10 minutes hs-1"].values["YAL001C"] == -0.06
    assert "YGR088W" not in by_header["constant 0.32 mM H2O2 (40 min) rescan"].values
    assert by_header["1M sorbitol - 45 min "].values["YDL022W"] == 1.03
    last = by_header["steady state 36 dec C ct-2 (repeat hyb)"]
    assert (last.index, last.values["YPR204W"]) == (175, -0.4)
    # each regulator's own transcript in its own arrays: the columns are not shifted
    assert by_header["Msn2 overexpression (repeat)"].values[g.MSN2[0]] == 3.63
    assert by_header["Msn4 overexpression"].values[g.MSN4[0]] == 4.882
    assert by_header["DBYyap1 + 0.32 mM H2O2 (20 min)"].values[g.YAP1[0]] == -0.51
    # the release's own NAME column carries the gene names the genotypes use
    names = dict(zip(release.uids, release.names, strict=True))
    for systematic, standard in (g.YAP1, g.MSN2, g.MSN4):
        assert names[systematic].split()[:2] == [systematic, standard]


@pytest.mark.data
@pytest.mark.skipif(
    not (osp.isdir(_LIBRARY) and osp.isfile(osp.join(_RAW, "manifest.json"))),
    reason="Gasch 2000 mirrors not on disk",
)
def test_every_quote_reads_from_its_pinned_mirror_file() -> None:
    assert _sha(Path(_LIBRARY, g.PAPER_MD)) == g.PAPER_MD_SHA256
    assert _sha(Path(_LIBRARY, g.SI_MD)) == g.SI_MD_SHA256
    assert _sha(Path(_RAW, g.DATA_PAGE)) == g.DATA_PAGE_SHA256
    for sv in g.SOURCED_VALUES:
        assert sv.quote in g.sourced_value_text(sv, _data_root()), sv.quote
