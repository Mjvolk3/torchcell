# tests/torchcell/datasets/pputida/test_valencia2022.py
# [[tests.torchcell.datasets.pputida.test_valencia2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/pputida/test_valencia2022.py
"""The Valencia 2022 free fatty acid loaders: production titers and FFA degradation.

Synthetic tests run everywhere with no ``$DATA_ROOT``: they exercise the strain/plasmid
genotype builders, the four media, the two environments, the compound resolution, the
phenotype and reference builders, the workbook reader and the two full process() builds
over a tiny synthetic workbook whose expected counts are monkeypatched to the fixture's
size.

The ``@pytest.mark.data`` tests read the real raw mirror under ``$DATA_ROOT``: they pin
the workbook's sha256 against the module constant and build both stores, asserting the
exact released/blank/stored counts and exact values for named records. They are skipped
unless the mirror and the KT2440 genome tier are present.
"""

from __future__ import annotations

import hashlib
import os
import os.path as osp
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.pputida.valencia2022 as v
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    DeletionStrainPerturbation,
    HeterologousPathwayPerturbation,
    MetaboliteExperiment,
    ProductTiterExperiment,
    ReferenceGenome,
    SampleUnit,
)
from torchcell.verification.runners import load_records

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR_XLSX = Path(DATA_ROOT, v.RAW_DIR_REL, v.RAW_XLSX_RELPATH) if DATA_ROOT else None
_PAPER_MD = (
    Path(DATA_ROOT, "torchcell-library", v.CITATION_KEY, v.PAPER_MD_RELPATH)
    if DATA_ROOT
    else None
)
_TIER = (
    Path(DATA_ROOT, "torchcell-genomes", "pputida_KT2440_ASM756v2")
    if DATA_ROOT
    else None
)

requires_mirror = pytest.mark.skipif(
    _MIRROR_XLSX is None or not _MIRROR_XLSX.exists(),
    reason="the Valencia 2022 raw mirror is not deposited under $DATA_ROOT",
)
requires_genome = pytest.mark.skipif(
    _TIER is None or not _TIER.exists(),
    reason="the KT2440 genome tier cache is not present under $DATA_ROOT",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Pure unit tests (no $DATA_ROOT, no build)
# --------------------------------------------------------------------------- #
def test_strain_deletions_match_biology() -> None:
    assert v.STRAIN_DELETIONS["wt"] == ()
    assert v.STRAIN_DELETIONS["PP_0763"] == ("PP_0763",)
    assert v.STRAIN_DELETIONS["PP_4549-50"] == ("PP_4549", "PP_4550")
    assert v.STRAIN_DELETIONS["3KO"] == ("PP_0763", "PP_4549", "PP_4550")


def test_normalize_plasmid() -> None:
    assert v._normalize_plasmid(115) == "115"
    assert v._normalize_plasmid(115.0) == "115"
    assert v._normalize_plasmid("RFP") == "RFP"
    assert v._normalize_plasmid(" 125 ") == "125"


def test_deletion_perturbations_store_released_locus_tags() -> None:
    perts = v._deletion_perturbations("3KO")
    assert [p.systematic_gene_name for p in perts] == ["PP_0763", "PP_4549", "PP_4550"]
    for p in perts:
        assert isinstance(p, DeletionStrainPerturbation)
        assert p.gene_namespace == v.KT2440_NAMESPACE


def test_plasmid_perturbations_tesA_variant_carries_mutation() -> None:
    (gene,) = v._plasmid_perturbations("115")
    assert isinstance(gene, HeterologousPathwayPerturbation)
    assert gene.source_organism == "Escherichia coli"
    assert gene.variant == "M141L, Y145K, L146K"
    assert gene.construct_name == "pBADT-115"
    # placement is a declared absence
    assert gene.placement is None
    assert {g.field for g in gene.provenance_gaps} == {"placement"}


def test_plasmid_125_is_two_genes_tesA_and_mmfamt() -> None:
    genes = v._plasmid_perturbations("125")
    assert len(genes) == 2
    organisms = {g.source_organism for g in genes}
    assert organisms == {"Escherichia coli", "Mycobacterium marinum"}


def test_plasmid_rfp_source_organism_is_a_typed_gap() -> None:
    (gene,) = v._plasmid_perturbations("RFP")
    assert gene.source_organism is None
    assert {g.field for g in gene.provenance_gaps} == {"placement", "source_organism"}


def test_production_genotype_combines_deletions_and_plasmid() -> None:
    g = v._production_genotype("3KO", "125")
    # 3 deletions + 2 plasmid genes
    assert len(g.perturbations) == 5
    g2 = v._production_genotype("wt", "RFP")
    assert len(g2.perturbations) == 1  # no deletions, one RFP gene


def test_product_compound_names() -> None:
    assert v._product_compound("C16", is_fame=False).name == "hexadecanoic acid"
    assert v._product_compound("C8", is_fame=True).name == "methyl octanoate"


def test_titer_phenotype_is_single_replicate_in_g_per_l() -> None:
    p = v._titer_phenotype(
        v._product_compound("C8", is_fame=False), 0.073, "Figure 3b A"
    )
    assert p.titer == 0.073
    assert p.titer_unit == ConcentrationUnit.g_per_l
    assert p.n_samples == 1
    assert p.sample_unit == SampleUnit.biological_replicate
    assert p.replicate_id == "Figure 3b A"
    gap_fields = {g.field for g in p.provenance_gaps}
    assert {"titer_uncertainty", "titer_uncertainty_type"} <= gap_fields


def test_culture_id_is_the_panel_and_the_released_letter() -> None:
    """A titer culture is named by its figure panel and its A/B/C label, both released."""
    assert v._culture_id("Figure 3a", "A") == "Figure 3a A"
    assert v._culture_id("Supplementary Figure 3b", "C") == "Supplementary Figure 3b C"
    with pytest.raises(RuntimeError, match="replicate label 'D'"):
        v._culture_id("Figure 3a", "D")


def test_titer_reference_is_a_declared_absence() -> None:
    r = v._titer_reference_phenotype(v._product_compound("C8", is_fame=False))
    assert r.titer is None
    assert "titer" in {g.field for g in r.provenance_gaps}


def test_degradation_phenotype_stores_residual_concentration() -> None:
    d = v._degradation_phenotype("hexanoic acid", 184.3, "A")
    assert d.metabolite_level == {"hexanoic acid": 184.3}
    assert d.n_replicates == {"hexanoic acid": 1}
    assert d.replicate_id == "A"


def test_degradation_reference_is_blank_mean_and_se() -> None:
    r = v._degradation_reference_phenotype("hexanoic acid", [252.0, 243.0, 243.0])
    assert abs(r.metabolite_level["hexanoic acid"] - 246.0) < 1e-9
    assert r.metabolite_level_se is not None
    assert r.replicate_id is None


def test_media_builders() -> None:
    assert v._ez_rich_glycerol().base_medium == "EZ_RICH_TEKNOVA"
    assert v._terrific_broth().is_synthetic is False
    assert v._sorghum_hydrolysate().is_synthetic is False
    assert v._ez_rich_glucose().base_medium == "EZ_RICH_TEKNOVA"


def test_degradation_environment_spikes_six_ffas() -> None:
    e = v._degradation_environment()
    assert len(e.perturbations) == 6
    assert e.duration_hours == 48.0


def test_production_environment_has_arabinose_inducer() -> None:
    e = v._production_environment(
        "TB", vessel=v.TUBE_VESSEL, volume_ul=v.TUBE_VOLUME_UL, ipm_overlay=True
    )
    assert len(e.perturbations) == 1
    assert e.culture_format is not None


def test_check_thioester_rejects_wrong_label() -> None:
    with pytest.raises(RuntimeError):
        v.FreeFattyAcidTiterValencia2022Dataset._check_thioester(
            {"Thioester": "R3.M4"}, "114", "Figure 3a"
        )
    # correct mapping passes
    v.FreeFattyAcidTiterValencia2022Dataset._check_thioester(
        {"Thioester": "L109P"}, "114", "Figure 3a"
    )


@pytest.mark.skipif(
    _PAPER_MD is None or not _PAPER_MD.exists(),
    reason="paper.md not present under $DATA_ROOT",
)
def test_every_quote_is_verbatim_in_paper_md() -> None:
    assert _PAPER_MD is not None
    text = _PAPER_MD.read_text(encoding="utf-8")
    assert _sha256(_PAPER_MD) == v.PAPER_MD_SHA256
    quotes = [getattr(v, name) for name in dir(v) if name.startswith("_Q_")]
    for quote in quotes:
        assert quote in text, quote
    for fact in v.SOURCED_FACTS.values():
        assert fact.quote in text


# --------------------------------------------------------------------------- #
# Synthetic end-to-end build (no $DATA_ROOT)
# --------------------------------------------------------------------------- #
def _write_synthetic_workbook(path: Path) -> None:
    """A tiny workbook with one titer sheet and the Figure 2 degradation sheet."""
    wb = openpyxl.Workbook()
    titer = wb.active
    titer.title = "SynTiter"
    titer.append(["Strain", "Plasmid", "Media", "Triplicate", "FFA", "Titer (g/L)"])
    titer.append(["3KO", 115, "TB", "A", "C8", 0.073])
    titer.append(["wt", "RFP", "TB", "A", "C16", 0.012])
    titer.append(["Blank Media", "", "TB", "A", "C8", 0.0])

    fig2 = wb.create_sheet("Figure 2")
    fig2.append(["Strain", "Triplicate", "FFA", "Concentration (uM)", "% Remaining"])
    for code in v._DEGRADATION_FFAS:
        fig2.append(["Blank Media", "A", code, 250.0, 100.0])
        fig2.append(["Blank Media", "B", code, 248.0, 99.2])
    fig2.append(["3KO", "A", "C6", 184.0, 73.6])
    fig2.append(["3KO", "B", "C16", 389.0, 155.6])
    wb.save(path)


@pytest.fixture
def synthetic_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake DATA_ROOT whose raw mirror holds a synthetic Valencia workbook.

    ``assembly_reference`` is replaced by the KT2440 reference pin, so no genomes tier
    is needed; the build itself reads only the synthetic workbook.
    """
    mirror = tmp_path / v.RAW_DIR_REL / "data"
    mirror.mkdir(parents=True)
    xlsx = mirror / v.RAW_XLSX_BASENAME
    _write_synthetic_workbook(xlsx)
    monkeypatch.setattr(
        v,
        "assembly_reference",
        lambda strain: ReferenceGenome(
            species="Pseudomonas putida",
            strain="KT2440",
            ploidy="haploid",
            assembly_set="pputida_KT2440_ASM756v2",
            assembly_accession="GCA_000007565.2",
        ),
    )
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(v, "RAW_XLSX_SHA256", _sha256(xlsx))
    return tmp_path


def test_synthetic_titer_build(
    synthetic_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(v, "_TITER_SHEETS", (("SynTiter", False, None),))
    monkeypatch.setattr(v, "EXPECTED_TITER_RELEASED", 3)
    monkeypatch.setattr(v, "EXPECTED_TITER_BLANK", 1)
    monkeypatch.setattr(v, "EXPECTED_TITER_STORED", 2)
    ds = v.FreeFattyAcidTiterValencia2022Dataset(
        root=str(synthetic_env / "titer_store")
    )
    assert len(ds) == 2
    rec = ds[0]
    exp = ProductTiterExperiment.model_validate(rec["experiment"])
    assert exp.phenotype.titer == 0.073
    assert exp.phenotype.titer_unit == ConcentrationUnit.g_per_l
    ds.close_lmdb()
    report = v.verify_build(ds.root, str(synthetic_env), family="titer")
    assert report.passed, report.summary()
    assert osp.exists(osp.join(ds.preprocess_dir, "verification_report.json"))
    by_name = {result.name: result for result in report.results}
    assert by_name["stored_titer_is_the_mirror_workbook_cell"].details["n_overlap"] == 2
    # a store that no longer matches the mirror's cells fails the join, not the count
    records = [dict(record) for record in load_records(ds.root)]
    records[0]["experiment"]["phenotype"]["titer"] += 0.5
    tampered = v.titer_report(records, str(synthetic_env))
    failed = {result.name for result in tampered.results if not result.passed}
    assert failed == {"stored_titer_is_the_mirror_workbook_cell"}
    with pytest.raises(ValueError, match="unknown Valencia 2022 family"):
        v.verify_build(ds.root, str(synthetic_env), family="proteome")


def test_synthetic_degradation_build(
    synthetic_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 6 FFAs x 2 blanks = 12 blank, 2 stored, 14 released
    monkeypatch.setattr(v, "EXPECTED_DEGRADATION_RELEASED", 14)
    monkeypatch.setattr(v, "EXPECTED_DEGRADATION_BLANK", 12)
    monkeypatch.setattr(v, "EXPECTED_DEGRADATION_STORED", 2)
    ds = v.FreeFattyAcidDegradationValencia2022Dataset(
        root=str(synthetic_env / "deg_store")
    )
    assert len(ds) == 2
    rec = ds[0]
    mex = MetaboliteExperiment.model_validate(rec["experiment"])
    assert list(mex.phenotype.metabolite_level.values())[0] in (184.0, 389.0)
    ref = rec["reference"]["phenotype_reference"]
    assert set(ref["metabolite_level"]) == set(mex.phenotype.metabolite_level)
    ds.close_lmdb()
    report = v.verify_build(ds.root, str(synthetic_env), family="degradation")
    assert report.passed, report.summary()
    by_name = {result.name: result for result in report.results}
    assert by_name["stored_level_is_the_mirror_workbook_cell"].details["n_overlap"] == 2
    records = [dict(record) for record in load_records(ds.root)]
    level = records[0]["experiment"]["phenotype"]["metabolite_level"]
    level[next(iter(level))] += 1.0
    tampered = v.degradation_report(records, str(synthetic_env))
    failed = {result.name for result in tampered.results if not result.passed}
    assert failed == {"stored_level_is_the_mirror_workbook_cell"}


# --------------------------------------------------------------------------- #
# Real-mirror build (@pytest.mark.data)
# --------------------------------------------------------------------------- #
@pytest.mark.data
@requires_mirror
def test_raw_workbook_sha256_is_pinned() -> None:
    assert _MIRROR_XLSX is not None
    assert _sha256(_MIRROR_XLSX) == v.RAW_XLSX_SHA256


@pytest.mark.data
@requires_mirror
@requires_genome
def test_real_titer_build_counts_and_values(tmp_path: Any) -> None:
    import pandas as pd

    ds = v.FreeFattyAcidTiterValencia2022Dataset(root=str(tmp_path / "titer"))
    assert len(ds) == v.EXPECTED_TITER_STORED == 2373
    led = pd.read_csv(osp.join(ds.preprocess_dir, "titer_rows.csv"))
    assert len(led) == 2373
    assert (led.strain == "Blank Media").sum() == 0
    row = led[
        (led.sheet == "Figure 3b")
        & (led.strain == "3KO")
        & (led.plasmid == "115")
        & (led.fatty_acid == "C8")
        & (led.triplicate == "A")
    ]
    assert len(row) == 1
    assert abs(float(row.titer_g_per_l.iloc[0]) - 0.0731640726488153) < 1e-12
    assert row.replicate_id.iloc[0] == "Figure 3b A"
    assert set(led.triplicate) == {"A", "B", "C"}
    assert (led.replicate_id == led.sheet + " " + led.triplicate).all()
    # the gate the panel-scoped label exists for: one Experiment content id per record
    from torchcell.provenance.build_manifest import walk_store

    collisions = walk_store(ds.root).content_id_collisions
    assert (collisions.n_records, collisions.n_distinct) == (2373, 2373)
    assert (collisions.n_groups, collisions.n_records_lost) == (0, 0)


def _released_titer_cells() -> list[dict[str, Any]]:
    """Every non-blank titer row of the mirrored workbook, cells verbatim plus its sheet."""
    assert _MIRROR_XLSX is not None
    rows: list[dict[str, Any]] = []
    for sheet, is_fame, fixed in v._TITER_SHEETS:
        header, sheet_rows = v._sheet_records(str(_MIRROR_XLSX), sheet)
        for cells in sheet_rows:
            if str(cells["Strain"]).strip() == v.BLANK_MEDIA:
                continue
            rows.append(
                {
                    "sheet": sheet,
                    "header": header,
                    "cells": cells,
                    "medium": (
                        str(cells["Media"]).strip() if "Media" in header else fixed
                    ),
                    "code": str(cells["FAMES" if is_fame else "FFA"]).strip(),
                    "kind": "FAME" if is_fame else "FFA",
                }
            )
    return rows


def _panel_free_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    """What the loader stored before the panel joined ``replicate_id``."""
    cells = row["cells"]
    return (
        str(cells["Strain"]).strip(),
        v._normalize_plasmid(cells["Plasmid"]),
        row["medium"],
        row["kind"],
        row["code"],
        str(cells["Triplicate"]).strip(),
        float(cells["Titer (g/L)"]),
        "flask" if row["sheet"].startswith("Figure 6") else "tube",
    )


@pytest.mark.data
@requires_mirror
def test_only_the_figure_panel_separates_the_colliding_titer_rows() -> None:
    """The 56 content-id groups are cross-panel rows equal in every shared column.

    Pins the module docstring's measured evidence straight off the pinned workbook: the
    groups never repeat a row inside one sheet, no released column but ``Thioester``
    (printed by some panels and not others) differs inside a group, every member reads
    0.0 g/L, and the panel-scoped culture label makes all 2373 rows distinct.
    """
    from collections import Counter, defaultdict

    rows = _released_titer_cells()
    assert len(rows) == v.EXPECTED_TITER_STORED == 2373

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_panel_free_identity(row)].append(row)
    collided = {key: members for key, members in groups.items() if len(members) > 1}
    assert len(collided) == 56
    assert sum(len(members) - 1 for members in collided.values()) == 67
    assert Counter(len(members) for members in collided.values()) == {2: 45, 3: 11}
    assert {key[6] for key in collided} == {0.0}
    assert all(
        len({member["sheet"] for member in members}) == len(members)
        for members in collided.values()
    )

    differing: Counter[str] = Counter()
    for members in collided.values():
        for column in set().union(*[set(member["header"]) for member in members]):
            values = {
                (
                    str(member["cells"][column]).strip()
                    if column in member["header"]
                    and member["cells"][column] is not None
                    else None
                )
                for member in members
            }
            if len(values) > 1:
                differing[column] += 1
    assert dict(differing) == {"Thioester": 17}

    panel_scoped = [
        (
            *_panel_free_identity(row)[:5],
            v._culture_id(row["sheet"], str(row["cells"]["Triplicate"]).strip()),
        )
        for row in rows
    ]
    assert len(set(panel_scoped)) == len(panel_scoped) == 2373


@pytest.mark.data
@requires_mirror
def test_panels_never_agree_on_a_nonzero_titer() -> None:
    """Two panels reporting one arm are two runs: they agree only at the 0.0 floor."""
    from collections import defaultdict
    from itertools import combinations

    by_sheet: dict[str, dict[tuple[Any, ...], float]] = defaultdict(dict)
    for row in _released_titer_cells():
        key = _panel_free_identity(row)[:6]
        by_sheet[row["sheet"]][key] = float(row["cells"]["Titer (g/L)"])
    shared = agree = agree_nonzero = 0
    for left, right in combinations(sorted(by_sheet), 2):
        for key in by_sheet[left].keys() & by_sheet[right].keys():
            shared += 1
            if by_sheet[left][key] == by_sheet[right][key]:
                agree += 1
                agree_nonzero += by_sheet[left][key] != 0.0
    assert (shared, agree, agree_nonzero) == (882, 137, 0)


@pytest.mark.data
@requires_mirror
def test_figure_2_is_one_panel_so_the_degradation_labels_need_no_scope() -> None:
    """The sibling store's rows come from a single sheet and are already unique."""
    assert _MIRROR_XLSX is not None
    _, rows = v._sheet_records(str(_MIRROR_XLSX), v._DEGRADATION_SHEET)
    keys = [
        (
            str(row["Strain"]).strip(),
            str(row["FFA"]).strip(),
            str(row["Triplicate"]).strip(),
        )
        for row in rows
        if str(row["Strain"]).strip() != v.BLANK_MEDIA
    ]
    assert len(keys) == v.EXPECTED_DEGRADATION_STORED == 108
    assert len(set(keys)) == 108


@pytest.mark.data
@requires_mirror
@requires_genome
def test_real_degradation_build_counts_and_values(tmp_path: Any) -> None:
    import pandas as pd

    ds = v.FreeFattyAcidDegradationValencia2022Dataset(root=str(tmp_path / "deg"))
    assert len(ds) == v.EXPECTED_DEGRADATION_STORED == 108
    led = pd.read_csv(osp.join(ds.preprocess_dir, "degradation_rows.csv"))
    assert len(led) == 108
    row = led[
        (led.strain == "3KO") & (led.fatty_acid == "C6") & (led.replicate_id == "A")
    ]
    assert len(row) == 1
    assert abs(float(row.concentration_um.iloc[0]) - 184.321778410656) < 1e-9
    from torchcell.provenance.build_manifest import walk_store

    collisions = walk_store(ds.root).content_id_collisions
    assert (collisions.n_records, collisions.n_distinct) == (108, 108)
    assert (collisions.n_groups, collisions.n_records_lost) == (0, 0)
