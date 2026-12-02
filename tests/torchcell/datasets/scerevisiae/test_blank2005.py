# tests/torchcell/datasets/scerevisiae/test_blank2005.py
# [[tests.torchcell.datasets.scerevisiae.test_blank2005]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_blank2005.py
"""Blank 2005 net-flux loader: the reader, the schema objects and a hermetic build.

The reader runs on a stub ``xlrd`` book laid out like the release (CI has no mirror).
The ADH3 and HO rows the stub carries are the released cells, so the exact-value
assertions hold on the real file too; the ``data`` tests repeat them on the pinned
workbook and count every sheet.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
import xlrd

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    FluxExperiment,
    FluxExperimentReference,
    KanMxDeletionPerturbation,
)
from torchcell.datasets.scerevisiae import blank2005 as m
from torchcell.literature.manifest import (
    ROLE_SI_DATA,
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
from torchcell.verification.report import Level, LevelResult, VerificationReport
from torchcell.verification.sourced import ProvenanceGapReason

#: Released cells (Additional data file 3): reaction 1 and Biomass of ADH3 and of HO.
ADH3_GLC = (14.09392131471, 0.561738959632627)
ADH3_BIOMASS = (0.3716, 0.0009999815006652)
HO_GLC = (16.7310939502942, 0.654767364808591)
GLC_KEY = "1 GLC + ATP -> G6P"
NADH_KEY = "16 CIT -> OGA + CO2 + NADH"
NADPH_KEY = "16 CIT -> OGA + CO2 + NADPH"


# --------------------------------------------------------------------------- #
# A stub xlrd book with the release's layout
# --------------------------------------------------------------------------- #
class _Sheet:
    def __init__(self, name: str, rows: list[list[Any]]) -> None:
        self.name = name
        self._rows = rows
        self.nrows = len(rows)
        self.ncols = max(len(row) for row in rows)

    def cell_value(self, r: int, c: int) -> Any:
        row = self._rows[r]
        return row[c] if c < len(row) else ""

    def cell_type(self, r: int, c: int) -> int:
        value = self.cell_value(r, c)
        if value == "":
            return int(xlrd.XL_CELL_EMPTY)
        if isinstance(value, str):
            return int(xlrd.XL_CELL_TEXT)
        return int(xlrd.XL_CELL_NUMBER)


class _Book:
    def __init__(self, sheets: list[_Sheet]) -> None:
        self._sheets = {sheet.name: sheet for sheet in sheets}

    def sheet_names(self) -> list[str]:
        return list(self._sheets)

    def sheet_by_name(self, name: str) -> _Sheet:
        return self._sheets[name]


def _blank() -> list[Any]:
    return ["", "", "", "", "", ""]


def _rows(index: int, *, ratios: int = 8, cofactor: str = "NADH") -> list[list[Any]]:
    """One sheet: flux of reaction n is ``index + n``, its error ``n / 100``."""
    rows: list[list[Any]] = [
        ["Net Flux Report", "", "", "", "", ""],
        _blank(),
        ["File:", f"LB{600 + index}", "", "", "", ""],
        ["Model:", "Yeast          ", "", "", "", ""],
        ["PO:", 1.0, "", "", "", ""],
        ["Extracellular fluxes", "mu 0.37 GLC -14.4 0.7", " ", "", "", ""],
        ["REACTIONS", "", "", "", "", ""],
        _blank(),
        ["", "", "", "Flux (mmol/gh)", "Error (mmol/gh)", ""],
    ]
    for n in range(1, 34):
        equation = f"R{n} -> P{n}"
        if n == 1:
            equation = "GLC + ATP -> G6P"
        if n == 16:
            equation = f"CIT -> OGA + CO2 + {cofactor}"
        rows.append(
            [float(n), "r" if n % 3 == 0 else "i", equation, index + n, n / 100, ""]
        )
    rows.append(["", "r", "Biomass", 0.3, 0.001, ""])
    rows += [_blank(), _blank(), ["RATIOS", "", "", "", "", ""]]
    rows.append(["", "", "", "Calculated Netto", "Calculated METAFoR", "Error METAFoR"])
    rows += [
        [float(k), 1.0, f"ratio {k}", 0.5, 0.5, 0.01] for k in range(1, ratios + 1)
    ]
    rows += [_blank(), _blank(), ["METABOLITE BALANCES", "", "", "", "", ""]]
    rows.append(["", "", "", "Production/Consumption Rates (mmol/gh)", "  Biomass", ""])
    rows += [[float(k), 1.0, f"met {k}", 0.0, -0.1, ""] for k in range(1, 31)]
    return rows


def _set_row(rows: list[list[Any]], row: int, flux: float, error: float) -> None:
    rows[row][3], rows[row][4] = flux, error


def _book() -> _Book:
    """All 37 sheets; ADH3 and HO carry released cells, ZWF1 the NADPH equation."""
    sheets = []
    for index, spec in enumerate(m.STRAINS):
        rows = _rows(
            index,
            ratios=9 if spec.sheet == "MLS1" else 8,
            cofactor="NADPH" if spec.sheet == "ZWF1" else "NADH",
        )
        if spec.sheet == "ADH3":
            _set_row(rows, m.FIRST_REACTION_ROW, *ADH3_GLC)
            _set_row(rows, m.BIOMASS_ROW, *ADH3_BIOMASS)
        if spec.sheet == "HO":
            _set_row(rows, m.FIRST_REACTION_ROW, *HO_GLC)
            rows[60].append(2.3)
        sheets.append(_Sheet(spec.sheet, rows))
    return _Book(sheets)


@pytest.fixture
def stub_book(monkeypatch: pytest.MonkeyPatch) -> _Book:
    book = _book()
    monkeypatch.setattr(xlrd, "open_workbook", lambda path: book)
    return book


# --------------------------------------------------------------------------- #
# The roster
# --------------------------------------------------------------------------- #
def test_roster_is_36_mutants_and_the_reference_each_with_one_orf() -> None:
    assert len(m.STRAINS) == m.EXPECTED_RECORDS == 37
    assert m.STRAINS[-1].sheet == m.REFERENCE_SHEET == "HO"
    assert len({s.orf for s in m.STRAINS}) == 37
    by_sheet = m.STRAIN_BY_SHEET
    assert by_sheet["ADH3"].orf == "YMR083W"
    assert by_sheet["SOL3"].orf == "YHR163W"  # Table 1 prints "sol3/ YHR163W"
    assert by_sheet["YGR043C"].orf == "YGR043C"
    assert by_sheet["SOL2"].orf == "YCR073W-A"
    assert by_sheet["SOL2"].orf_source is m.SOURCED_VALUES["sol2_orf"]
    assert by_sheet["HO"].orf == "YDL227C"
    assert by_sheet["HO"].orf_source is None
    sourced = by_sheet["ADH3"].orf_source
    assert sourced is not None
    assert sourced.quote == "adh3/YMR083W"
    assert sourced.provenance.sha256 == m.PAPER_MD_SHA256


# --------------------------------------------------------------------------- #
# The reader
# --------------------------------------------------------------------------- #
def test_reader_keeps_every_flux_and_error_verbatim(stub_book: _Book) -> None:
    sheets = m.read_workbook("unused.xls")
    assert [s.sheet for s in sheets] == [spec.sheet for spec in m.STRAINS]
    assert sum(len(s.reactions) for s in sheets) == 37 * 34 == 1258
    adh3 = sheets[0]
    assert adh3.file_id == "LB600"
    first, last = adh3.reactions[0], adh3.reactions[-1]
    assert (first.key, first.flag, first.flux, first.error) == (GLC_KEY, "i", *ADH3_GLC)
    assert (last.key, last.flag, last.flux, last.error) == (
        "Biomass",
        "r",
        *ADH3_BIOMASS,
    )
    assert adh3.reactions[2].flag == "r"
    assert adh3.reactions[4].flux == 5.0
    assert adh3.reactions[4].error == 0.05
    by_sheet = {s.sheet: s for s in sheets}
    assert NADPH_KEY in {r.key for r in by_sheet["ZWF1"].reactions}
    assert NADH_KEY in {r.key for r in by_sheet["ADH3"].reactions}
    assert (by_sheet["MLS1"].ratio_rows, by_sheet["ADH3"].ratio_rows) == (9, 8)
    assert by_sheet["ADH3"].balance_rows == 30
    assert (by_sheet["HO"].stray_cells, by_sheet["ADH3"].stray_cells) == (1, 0)


def test_not_stored_counts_every_block_the_records_do_not_hold(
    stub_book: _Book,
) -> None:
    ledger = m.not_stored(m.read_workbook("unused.xls"))
    assert [row["count"] for row in ledger] == [36 * 8 + 9, 37 * 30, 37, 37, 1]


def test_reader_refuses_a_sheet_roster_that_is_not_the_pinned_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book = _Book([_Sheet("ADH3", _rows(0)), _Sheet("ADH1", _rows(1))])
    monkeypatch.setattr(xlrd, "open_workbook", lambda path: book)
    with pytest.raises(m.WorkbookFormatError, match="pinned roster"):
        m.read_workbook("unused.xls")


def _mutated(row: int, col: int, value: Any) -> _Sheet:
    rows = _rows(0)
    rows[row][col] = value
    return _Sheet("ADH3", rows)


@pytest.mark.parametrize(
    ("sheet", "match"),
    [
        (_mutated(0, 0, "Gross Flux Report"), "cell A1"),
        (_mutated(8, 4, "SD (mmol/gh)"), "flux header"),
        (_mutated(12, 0, 40.0), "not reaction 4"),
        (_mutated(42, 2, "Growth"), "not Biomass"),
        (_mutated(10, 3, "n.d."), "not a number"),
        (_mutated(45, 0, "FLUX RATIOS"), "block label"),
    ],
)
def test_reader_refuses_what_the_release_does_not_write(
    sheet: _Sheet, match: str
) -> None:
    with pytest.raises(m.WorkbookFormatError, match=match):
        m.read_sheet(sheet)


# --------------------------------------------------------------------------- #
# Schema objects
# --------------------------------------------------------------------------- #
def test_flux_phenotype_carries_the_error_as_bounds_and_gaps_its_level() -> None:
    sheet = m.read_sheet(_book().sheet_by_name("ADH3"))
    phenotype = m.flux_phenotype(sheet)
    assert phenotype.net_flux is not None
    assert phenotype.net_flux_lower is not None
    assert phenotype.net_flux_upper is not None
    assert len(phenotype.net_flux) == 34
    flux, error = ADH3_GLC
    assert phenotype.net_flux[GLC_KEY] == flux
    assert phenotype.net_flux_lower[GLC_KEY] == flux - error == 13.532182355077373
    assert phenotype.net_flux_upper[GLC_KEY] == flux + error == 14.655660274342628
    assert phenotype.net_flux["Biomass"] == 0.3716
    assert phenotype.confidence_level is None
    assert phenotype.n_samples is None
    assert phenotype.measurement_type == "c13_constrained_net_flux_mmol_per_g_per_h"
    gaps = {gap.field: gap.reason for gap in phenotype.provenance_gaps}
    assert gaps == dict.fromkeys(
        ("confidence_level", "n_samples", "sample_unit"),
        ProvenanceGapReason.not_reported_by_primary,
    )


def test_genotype_is_one_kanmx_deletion_named_as_released() -> None:
    (adh3,) = m.genotype(m.STRAIN_BY_SHEET["ADH3"]).perturbations
    assert isinstance(adh3, KanMxDeletionPerturbation)
    assert (adh3.systematic_gene_name, adh3.perturbed_gene_name) == ("YMR083W", "ADH3")
    assert adh3.identifier_mapping is not None
    assert adh3.identifier_mapping.source_identifier == "ADH3"
    assert adh3.identifier_mapping.route == "gene_symbol"
    (orf_named,) = m.genotype(m.STRAIN_BY_SHEET["YGR043C"]).perturbations
    assert isinstance(orf_named, KanMxDeletionPerturbation)
    assert orf_named.systematic_gene_name == orf_named.perturbed_gene_name == "YGR043C"
    assert orf_named.identifier_mapping is None
    (ho,) = m.genotype(m.STRAIN_BY_SHEET["HO"]).perturbations
    assert isinstance(ho, KanMxDeletionPerturbation)
    assert (ho.systematic_gene_name, ho.perturbed_gene_name) == ("YDL227C", "HO")


def test_environment_states_the_three_sourced_components_and_gaps_temperature() -> None:
    environment = m.labeling_environment()
    media = environment.media
    assert (media.name, media.state, media.is_synthetic) == (
        "yeast minimal medium (MM)",
        "liquid",
        True,
    )
    stated = {
        c.compound.name: (c.role.value, c.concentration.value, c.concentration.unit)
        for c in media.components
        if c.concentration is not None
    }
    assert stated == {
        "D-glucose": ("carbon_source", 5.0, ConcentrationUnit.g_per_l),
        "potassium hydrogen phthalate": ("buffer", 100.0, ConcentrationUnit.millimolar),
        "geneticin": ("selection_agent", 300.0, ConcentrationUnit.ug_per_ml),
    }
    assert environment.temperature is None
    assert [gap.field for gap in environment.provenance_gaps] == ["temperature"]
    assert environment.growth_phase is not None
    assert environment.growth_phase.value == "exponential"


def test_host_is_cenpk113_7d_on_its_own_deposited_assembly() -> None:
    genome = m.host_genome()
    assert (genome.strain, genome.ploidy) == ("CEN.PK113-7D", "haploid")
    assert genome.assembly_set == "scerevisiae_CENPK113-7D_ASM257140v2"
    assert genome.assembly_accession == "GCA_002571405.2"
    background = genome.background
    assert background.reference_strain == "CENPK113-7D"
    assert background.genotype_statement == "Mata MAL2-8<sup>c</sup> SUC2"
    assert background.provenance == [m.SOURCED_VALUES["host_strain"]]


# --------------------------------------------------------------------------- #
# Hermetic build
# --------------------------------------------------------------------------- #
@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_book: _Book) -> Any:
    root = tmp_path / "flux_blank2005"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / m.WORKBOOK_NAME).write_bytes(b"placeholder: the reader is stubbed")
    monkeypatch.setattr(m, "verify_raw_files", lambda raw_dir, pins: None)
    dataset = m.FluxBlank2005Dataset(root=str(root))
    yield dataset
    dataset.close_lmdb()


def test_build_writes_one_record_per_sheet_against_the_ho_reference(built: Any) -> None:
    assert len(built) == 37
    assert built.experiment_class is FluxExperiment
    assert built.reference_class is FluxExperimentReference
    assert built.raw_file_names == [m.WORKBOOK_NAME]
    assert m.FluxBlank2005Dataset.organism.value == "scerevisiae"
    first = built[0]
    experiment = FluxExperiment.model_validate(first["experiment"])
    reference = FluxExperimentReference.model_validate(first["reference"])
    (deletion,) = experiment.genotype.perturbations  # type: ignore[union-attr]
    assert deletion.systematic_gene_name == "YMR083W"
    assert experiment.phenotype.net_flux is not None
    assert experiment.phenotype.net_flux[GLC_KEY] == ADH3_GLC[0]
    assert reference.phenotype_reference.net_flux is not None
    assert reference.phenotype_reference.net_flux[GLC_KEY] == HO_GLC[0]
    assert reference.genome_reference.strain == "CEN.PK113-7D"
    last = FluxExperiment.model_validate(built[36]["experiment"])
    (ho,) = last.genotype.perturbations  # type: ignore[union-attr]
    assert ho.perturbed_gene_name == "HO"
    assert last.phenotype.net_flux == reference.phenotype_reference.net_flux
    assert first["publication"]["doi"] == "10.1186/gb-2005-6-6-r49"


def test_build_writes_the_not_stored_ledger_and_the_released_flags(built: Any) -> None:
    preprocess = Path(built.preprocess_dir)
    ledger = json.loads((preprocess / "not_stored.json").read_text())
    assert (ledger["released_sheets"], ledger["stored_records"]) == (37, 37)
    assert ledger["stored_fluxes"] == 1258
    assert [row["count"] for row in ledger["not_stored"]] == [297, 1110, 37, 37, 1]
    flags = json.loads((preprocess / "reaction_flags.json").read_text())
    assert len(flags) == 37
    assert flags["ADH3"]["file_id"] == "LB600"
    assert flags["ADH3"]["flags"][GLC_KEY] == "i"
    assert flags["ZWF1"]["flags"][NADPH_KEY] == "i"


def test_build_refuses_a_workbook_with_a_different_sheet_count(
    built: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "read_workbook", lambda path: [])
    with pytest.raises(RuntimeError, match="0 sheets, expected 37"):
        m.FluxBlank2005Dataset.process.__wrapped__(built)  # type: ignore[attr-defined]


def test_inline_construction_hooks_are_inert(built: Any) -> None:
    assert built.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        built.create_experiment()


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _deposit(data_root: Path, payload: bytes, recorded_sha256: str) -> None:
    mirror = data_root / m.RAW_DIR_REL
    (mirror / "data").mkdir(parents=True)
    (mirror / m.WORKBOOK_RELPATH).write_bytes(payload)
    url = f"https://example.org/{m.WORKBOOK_NAME}"
    manifest = Manifest(
        citation_key=m.CITATION_KEY,
        files=[
            ArtifactRecord(
                path=m.WORKBOOK_RELPATH,
                role=ROLE_SI_DATA,
                bytes=len(payload),
                sha256=recorded_sha256,
                source=url,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.springer_esm,
                    source_url=url,
                    retriever="torchcell.literature.retrieve.springer_esm",
                    params={"url": url},
                    sha256=recorded_sha256,
                    retrieved_at="2026-12-02T00:00:00+00:00",
                ),
            )
        ],
        created_at="2026-12-02T00:00:00+00:00",
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())


def test_download_links_the_pinned_workbook_and_refuses_another_manifest_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"synthetic workbook bytes"
    digest = hashlib.sha256(payload).hexdigest()
    _deposit(tmp_path, payload, digest)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(m, "WORKBOOK_SHA256", digest)
    assert m.manifest_sha256() == digest
    cls = m.FluxBlank2005Dataset
    dataset = cls.__new__(cls)
    raw_dir = tmp_path / "store" / "raw"
    monkeypatch.setattr(cls, "raw_dir", property(lambda self: str(raw_dir)))
    dataset.download()
    assert (raw_dir / m.WORKBOOK_NAME).read_bytes() == payload
    monkeypatch.setattr(m, "WORKBOOK_SHA256", "f" * 64)
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()


# --------------------------------------------------------------------------- #
# The pinned release (needs the mirrors)
# --------------------------------------------------------------------------- #
def _mirror(rel: str) -> Path | None:
    root = os.environ.get("DATA_ROOT")
    if not root:
        return None
    path = Path(root) / rel
    return path if path.exists() else None


_WORKBOOK = _mirror(f"{m.RAW_DIR_REL}/{m.WORKBOOK_RELPATH}")
_CLASSIFICATION = _mirror(f"{m.RAW_DIR_REL}/{m.CLASSIFICATION_RELPATH}")
_PAPER = _mirror(f"{m.LIBRARY_DIR_REL}/{m.PAPER_MD}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.data
@pytest.mark.skipif(_WORKBOOK is None, reason="raw mirror not present")
def test_the_released_workbook_reads_37_sheets_of_34_fluxes() -> None:
    assert _WORKBOOK is not None
    assert _sha256(_WORKBOOK) == m.WORKBOOK_SHA256
    sheets = m.read_workbook(_WORKBOOK)
    assert len(sheets) == 37
    assert sum(len(s.reactions) for s in sheets) == 1258
    assert [row["count"] for row in m.not_stored(sheets)] == [297, 1110, 37, 37, 35]
    by_sheet = {s.sheet: s for s in sheets}
    adh3, ho = by_sheet["ADH3"], by_sheet["HO"]
    assert (adh3.file_id, ho.file_id) == ("LB636", "LB629")
    assert (adh3.reactions[0].key, adh3.reactions[0].flag) == (GLC_KEY, "i")
    assert (adh3.reactions[0].flux, adh3.reactions[0].error) == ADH3_GLC
    assert (adh3.reactions[-1].flux, adh3.reactions[-1].error) == ADH3_BIOMASS
    assert (ho.reactions[0].flux, ho.reactions[0].error) == HO_GLC
    nadph = sorted(s.sheet for s in sheets if NADPH_KEY in {r.key for r in s.reactions})
    assert nadph == ["GPD1", "SER33", "ZWF1"]
    errors = [r.error for s in sheets for r in s.reactions]
    fluxes = [r.flux for s in sheets for r in s.reactions]
    assert min(errors) > 0
    assert sum(1 for flux in fluxes if flux < 0) == 10
    assert by_sheet["PCK1"].file_id == by_sheet["SDH1"].file_id == "LB587"
    # The release carries one flux table under two sheets; both are stored.
    assert by_sheet["PCK1"].reactions == by_sheet["SDH1"].reactions
    tables = [s.reactions for s in sheets]
    assert len(set(tables)) == 36
    for sheet in sheets:
        m.flux_phenotype(sheet)


@pytest.mark.data
@pytest.mark.skipif(_PAPER is None, reason="literature mirror not present")
def test_every_paper_quote_is_verbatim_in_the_pinned_ocr() -> None:
    assert _PAPER is not None
    assert _sha256(_PAPER) == m.PAPER_MD_SHA256
    text = _PAPER.read_text()
    sourced = [*m.SOURCED_VALUES.values()]
    sourced += [s.orf_source for s in m.STRAINS if s.orf_source is not None]
    quotes = [v.quote for v in sourced if v.provenance.source_uri == m.PAPER_MD]
    assert len(quotes) == 14 + 35
    assert [quote for quote in quotes if quote not in text] == []
    assert "sol2/YCRX13W" in text


@pytest.mark.data
@pytest.mark.skipif(_CLASSIFICATION is None, reason="raw mirror not present")
def test_additional_file_1_prints_sol2_as_ycr073w_a() -> None:
    assert _CLASSIFICATION is not None
    assert _sha256(_CLASSIFICATION) == m.CLASSIFICATION_SHA256
    sheet = xlrd.open_workbook(str(_CLASSIFICATION)).sheet_by_index(0)
    orfs = {
        str(sheet.cell_value(row, 1)).strip()
        for row in range(sheet.nrows)
        if str(sheet.cell_value(row, 2)).strip() == "SOL2"
    }
    assert orfs == {"YCR073W-A"}


# --------------------------------------------------------------------------- #
# L0-L4 verification
# --------------------------------------------------------------------------- #
def _stored(built: Any) -> list[dict[str, Any]]:
    from torchcell.verification.runners import load_records

    return load_records(str(built.root))


def test_verifier_rules_pass_on_the_built_store(built: Any, stub_book: _Book) -> None:
    records = _stored(built)
    sheets = m.read_workbook("stubbed")
    by_sheet = {sheet.sheet: sheet for sheet in sheets}
    roster = m._l1_one_record_per_sheet(records)
    assert (roster.passed, roster.details["sheets"]) == (
        True,
        sorted(spec.sheet for spec in m.STRAINS),
    )
    fidelity = m._l2_values_equal_workbook(records, sheets)
    assert (fidelity.passed, fidelity.details["n_values"]) == (True, 37 * 34 * 3)
    reference = m._l3_type_level_gap_and_reference(records, by_sheet["HO"])
    assert reference.passed
    assert reference.details == {"ungapped": [], "off_reference": []}


def test_verifier_rules_name_what_differs(built: Any, stub_book: _Book) -> None:
    records = _stored(built)
    sheets = m.read_workbook("stubbed")
    by_sheet = {sheet.sheet: sheet for sheet in sheets}
    assert not m._l1_one_record_per_sheet(records[1:]).passed

    changed = json.loads(json.dumps(records))
    changed[0]["experiment"]["phenotype"]["net_flux_upper"][GLC_KEY] += 1e-9
    fidelity = m._l2_values_equal_workbook(changed, sheets)
    assert not fidelity.passed
    assert fidelity.details["mismatched"] == [
        f"{m._sheet_of(records[0])}.net_flux_upper"
    ]

    changed = json.loads(json.dumps(records))
    changed[0]["experiment"]["phenotype"]["confidence_level"] = 0.95
    changed[1]["reference"]["phenotype_reference"]["net_flux"][GLC_KEY] = 0.0
    reference = m._l3_type_level_gap_and_reference(changed, by_sheet["HO"])
    assert not reference.passed
    assert reference.details == {
        "ungapped": [m._sheet_of(records[0])],
        "off_reference": [m._sheet_of(records[1])],
    }
    # The ADH3 sheet's map is not the reference map.
    assert not m._l3_type_level_gap_and_reference(records, by_sheet["ADH3"]).passed


def test_sgd_containment_is_a_finding_that_never_gates(built: Any) -> None:
    records = _stored(built)
    orfs = {spec.orf for spec in m.STRAINS}
    held = m._l4_deleted_orfs_in_sgd(records, orfs)
    assert (held.passed, held.details["missing"]) == (True, [])
    absent = m._l4_deleted_orfs_in_sgd(records, orfs - {"YCR073W-A"})
    assert (absent.passed, absent.details["missing"]) == (False, ["YCR073W-A"])
    assert absent.finding_class == "report"
    report = VerificationReport(
        dataset_name="flux_blank2005", provenance=m.VERIFIER_PROVENANCE
    )
    report.add(m._l1_one_record_per_sheet(records)).add(absent)
    assert report.passed
    assert [r.name for r in report.results if r.is_open_finding] == [
        "deleted_gene_containment_sgd"
    ]


def test_sol2_rule_refuses_another_file_before_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / m.RAW_DIR_REL / m.CLASSIFICATION_RELPATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not the pinned workbook")

    def refuse(name: str) -> Any:
        raise AssertionError("an unpinned file must not be opened")

    monkeypatch.setattr(xlrd, "open_workbook", refuse)
    result = m._l3_sol2_orf_in_additional_file_1(str(tmp_path))
    assert (result.passed, result.details) == (False, {"sha256_ok": False, "orfs": []})


def test_sol2_rule_reads_the_orf_cell_of_the_sol2_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / m.RAW_DIR_REL / m.CLASSIFICATION_RELPATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"stand-in bytes")
    monkeypatch.setattr(m, "sha256_file", lambda p: m.CLASSIFICATION_SHA256)

    class _First:
        def __init__(self, sheet: _Sheet) -> None:
            self._sheet = sheet

        def sheet_by_index(self, index: int) -> _Sheet:
            return self._sheet

    def book_with(orf: str) -> _First:
        rows = [["", "ORF", "GENE"], ["", "YMR083W", "ADH3"], ["", f" {orf} ", "SOL2"]]
        return _First(_Sheet("Additional data file 1", rows))

    monkeypatch.setattr(xlrd, "open_workbook", lambda name: book_with("YCR073W-A"))
    assert m._l3_sol2_orf_in_additional_file_1(str(tmp_path)).passed
    monkeypatch.setattr(xlrd, "open_workbook", lambda name: book_with("YCRX13W"))
    result = m._l3_sol2_orf_in_additional_file_1(str(tmp_path))
    assert (result.passed, result.details["orfs"]) == (False, ["YCRX13W"])


def test_verify_build_writes_a_passing_report_beside_the_store(
    built: Any, stub_book: _Book, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every rule runs once per paper quote (14 + 35), with the mirrors stubbed."""
    import torchcell.verification.runners as runners

    audited: list[str] = []

    def audit(value: Any, library_root: Any) -> Any:
        audited.append(str(library_root))
        return LevelResult(
            level=Level.L3, name="provenance_audit", passed=True, message="stub"
        )

    monkeypatch.setattr(m, "audit_sourced_value", audit)
    monkeypatch.setattr(
        m,
        "_l3_sol2_orf_in_additional_file_1",
        lambda base: LevelResult(
            level=Level.L3, name="sol2_orf_sourced_from_additional_file_1",
            passed=True, message=base,
        ),
    )  # fmt: skip
    monkeypatch.setattr(
        runners, "_sgd_gene_set", lambda base: {spec.orf for spec in m.STRAINS}
    )
    report = m.verify_build(str(built.root), data_root="/mirror")
    assert report.passed
    assert report.dataset_name == "flux_blank2005"
    assert audited == ["/mirror/torchcell-library"] * (14 + 35)
    names = [result.name for result in report.results]
    assert [n for n in names if n != "provenance_audit"] == [
        "structural",
        "count",
        "one_record_per_released_sheet",
        "value_fidelity_to_workbook",
        "flux_type_level_gap_and_ho_reference",
        "sol2_orf_sourced_from_additional_file_1",
        "deleted_gene_containment_sgd",
    ]
    written = Path(built.root) / "preprocess" / "verification_report.json"
    assert json.loads(written.read_text())["dataset_name"] == "flux_blank2005"
