# tests/torchcell/datasets/pputida/test_czajka2022.py
# [[tests.torchcell.datasets.pputida.test_czajka2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/pputida/test_czajka2022.py
"""Czajka 2022's three 13C-MFA flux maps: the parser, the records, the text-layer cells.

The hermetic tests build a synthetic three-table OCR text and a synthetic derived
text-layer file in ``tmp_path`` and exercise the parser, the record builders and a full
build; the ``data`` tests read the deposited mirror, assert each raw file's pinned
sha256 and the real flux values.
"""

from __future__ import annotations

import json
import os
import os.path as osp
from pathlib import Path

import pytest

from torchcell.data.experiment_dataset import file_sha256
from torchcell.datamodels.schema import (
    CrisprInterferencePerturbation,
    FluxExperiment,
    FluxExperimentReference,
    FluxPhenotype,
    HeterologousPathwayPerturbation,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
)
from torchcell.datasets.pputida import czajka2022 as m

# --------------------------------------------------------------------------- #
# A synthetic OCR text: three tables, two reactions + the CO2 row + SSR each.
# --------------------------------------------------------------------------- #
_CO2 = "CO2_unlabeled &lt;-> CO2"


def _table(tag: str, co2_ub: str, extra: str = "") -> str:
    rows = [
        f"Table {tag}. INCA Strain Flux Fitting.",
        "",
        "| Reaction | Best Fit | Std Err | LB | UB | Absolute flux |",
        "| --- | --- | --- | --- | --- | --- |",
        "| Glc.ex -> Glc.pp (6.0 \u00b1 0.9 mmol/h) | 100 | 0 | 100 | 100 | 6.00 |",
        "| G6P -> 6PG + NADPH | 119 | 4 | 116 | 123 | 7.17 |",
        f"| {_CO2} | -206 | 7418 | -223 | {co2_ub} | -12.34 |",
    ]
    if extra:
        rows.append(extra)
    rows.append("| SSR | 180 |  | 147 | 221 |  |")
    return "\n".join(rows)


def _ocr_text() -> str:
    """S4 (WT), S5 (Eng, CO2 upper bound is '-'), S6 (PSP, one extra reaction), S7."""
    return "\n".join(
        [
            _table("S4", "-94"),
            "",
            _table("S5", "-"),
            "",
            _table("S6", "-71", extra="| Suc -> Suc.ex | 2 | 0 | 2 | 2 | 0.08 |"),
            "",
            "Table S7. WT Strain amino acids and best fits.",
        ]
    )


_CO2_CELLS = {
    "eng_co2_unlabeled": {"std_err": 220190, "ub": -124},
    "psp_co2_unlabeled": {"std_err": 186820},
}


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def test_parse_keeps_every_reaction_and_both_bounds() -> None:
    lines = _ocr_text().split("\n")
    wt = m.parse_strain_map(lines, "WT", _CO2_CELLS)
    assert len(wt.net_flux) == 3
    assert wt.net_flux["G6P -> 6PG + NADPH"] == 119
    assert wt.net_flux_lower["G6P -> 6PG + NADPH"] == 116
    assert wt.net_flux_upper["G6P -> 6PG + NADPH"] == 123
    # the annotated glucose-uptake reaction keeps its verbatim parenthetical key
    assert "Glc.ex -> Glc.pp (6.0 \u00b1 0.9 mmol/h)" in wt.net_flux
    # the SSR row is not a reaction; it is the fit diagnostic
    assert "SSR" not in wt.net_flux
    assert wt.ssr == {"best": 180, "lower": 147, "upper": 221}


def test_co2_override_fills_the_dash_upper_bound_for_eng() -> None:
    lines = _ocr_text().split("\n")
    eng = m.parse_strain_map(lines, "Eng", _CO2_CELLS)
    # the OCR printed '-' for this UB; the text-layer value is stored
    assert eng.net_flux_upper["CO2_unlabeled <-> CO2"] == -124
    assert eng.std_err["CO2_unlabeled <-> CO2"] == "220190"
    psp = m.parse_strain_map(lines, "PSP", _CO2_CELLS)
    assert psp.std_err["CO2_unlabeled <-> CO2"] == "186820"
    # PSP carries its extra succinate-secretion reaction
    assert "Suc -> Suc.ex" in psp.net_flux
    assert len(psp.net_flux) == 4


def test_html_entities_in_reaction_names_are_unescaped() -> None:
    lines = _ocr_text().split("\n")
    wt = m.parse_strain_map(lines, "WT", _CO2_CELLS)
    assert "CO2_unlabeled <-> CO2" in wt.net_flux
    assert "CO2_unlabeled &lt;-> CO2" not in wt.net_flux


def test_duplicate_reaction_key_is_refused() -> None:
    lines = (
        "Table S4. x\n"
        "| Reaction | Best Fit | Std Err | LB | UB | Absolute flux |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| A -> B | 1 | 0 | 1 | 1 | 0.1 |\n"
        "| A -> B | 2 | 0 | 2 | 2 | 0.2 |\n"
        "| SSR | 1 |  | 1 | 1 |  |\n"
        "Table S7. end\n"
    ).split("\n")
    with pytest.raises(m.WorkbookFormatError, match="appears twice"):
        m.parse_strain_map(lines, "WT", {})


def test_missing_table_is_refused() -> None:
    with pytest.raises(m.WorkbookFormatError, match="not found"):
        m.parse_strain_map(["no tables here"], "WT", {})


# --------------------------------------------------------------------------- #
# The text-layer join (pure, no PDF)
# --------------------------------------------------------------------------- #
def test_co2_cells_from_pages_joins_the_wrapped_digits() -> None:
    # the real pdftotext -layout lines for pages 35 and 40 (CO2_unlabeled row + wrap)
    page35 = [
        "CO2_unlabeled <-> CO2" + " " * 39 + "-148   22019   -168     -   -9.76",
        " " * 72 + "0          124",
    ]
    page40 = [
        "CO2_unlabeled <-> CO2" + " " * 39 + "-106   1868   -134   -71   -5.92",
        " " * 70 + "20",
    ]
    cells = m.co2_cells_from_pages(page35, page40)
    assert cells["eng_co2_unlabeled"] == {"std_err": 220190, "ub": -124}
    assert cells["psp_co2_unlabeled"] == {"std_err": 186820}


def test_co2_row_not_found_is_refused() -> None:
    with pytest.raises(m.WorkbookFormatError, match="not found on page 35"):
        m.co2_cells_from_pages(["nothing here"], ["also nothing"])


# --------------------------------------------------------------------------- #
# Record builders (pure)
# --------------------------------------------------------------------------- #
def test_wt_genotype_is_wild_type_and_eng_carries_the_cassette() -> None:
    assert m.genotype("WT").perturbations == []
    eng = m.genotype("Eng").perturbations
    assert len(eng) == 2
    assert all(isinstance(p, HeterologousPathwayPerturbation) for p in eng)
    assert {p.perturbed_gene_name for p in eng} == {"bpsA", "sfp"}


def test_psp_genotype_adds_thirteen_distinct_crispri_targets() -> None:
    psp = m.genotype("PSP").perturbations
    cassette = [p for p in psp if isinstance(p, HeterologousPathwayPerturbation)]
    crispri = [p for p in psp if isinstance(p, CrisprInterferencePerturbation)]
    assert len(cassette) == 2
    # Czajka prints mqo-II twice; 13 distinct targets are typed
    assert len(crispri) == 13
    tags = {p.systematic_gene_name for p in crispri}
    assert "PP_5085" in tags  # maeB
    assert "PP_1444" in tags  # gcd
    assert all(t.startswith("PP_") for t in tags)


def test_flux_phenotype_carries_the_released_interval_and_gaps_n_samples() -> None:
    sm = m.StrainMap(
        strain="WT",
        net_flux={"A -> B": 10},
        net_flux_lower={"A -> B": 8},
        net_flux_upper={"A -> B": 12},
        ssr={"best": 1, "lower": 1, "upper": 1},
        absolute_flux={"A -> B": "0.6"},
        std_err={"A -> B": "2"},
    )
    ph = m.flux_phenotype(sm)
    assert ph.measurement_type == m.MEASUREMENT_TYPE
    assert ph.confidence_level == 0.95
    assert ph.net_flux == {"A -> B": 10.0}
    assert ph.net_flux_se == {"A -> B": 2.0}
    assert ph.n_samples is None
    assert "n_samples" in ph.gapped_fields()


def test_reference_phenotype_gaps_the_unreleased_map() -> None:
    ref = m.reference_phenotype()
    assert ref.net_flux is None
    assert "net_flux" in ref.gapped_fields()


def test_environment_is_m9_glucose_with_the_two_inducers() -> None:
    env = m.environment()
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.aerobicity == "aerobic"
    compounds = {c.compound.name for c in env.media.components}
    assert "D-glucose" in compounds
    assert len(env.perturbations) == 2  # arabinose and IPTG; kanamycin only on PSP
    assert "duration_hours" in env.gapped_fields()


def test_psp_environment_adds_kanamycin_at_its_released_ug_per_l() -> None:
    env = m.environment("PSP")
    kan = [
        p
        for p in env.perturbations
        if isinstance(p, SmallMoleculePerturbation) and p.compound.name == "kanamycin"
    ]
    assert len(kan) == 1
    concentration = kan[0].concentration
    assert concentration is not None
    assert concentration.value == 50.0
    assert concentration.unit is not None and concentration.unit.value == "ug/L"


def test_strain_background_keeps_the_verbatim_table1_string() -> None:
    bg = m.strain_background("PSP")
    assert bg.name == "PSP"
    assert bg.reference_strain == "KT2440"
    assert "14 gene CRISPRi array" in (bg.genotype_statement or "")


# --------------------------------------------------------------------------- #
# A hermetic build: synthetic OCR + derived cells, no PDF, no pdftotext
# --------------------------------------------------------------------------- #
_REFERENCE = StrainReferenceGenome(
    species="Pseudomonas putida",
    strain="WT",
    assembly_set="pputida_KT2440_ASM756v2",
    assembly_accession="GCA_000007565.2",
    background=m.strain_background("WT"),
)


@pytest.fixture
def mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data root whose raw mirror holds the synthetic OCR text and derived cells."""
    data_root = tmp_path / "data_root"
    raw = data_root / m.RAW_DIR_REL
    (raw / "si").mkdir(parents=True)
    (raw / "derived").mkdir(parents=True)
    ocr = raw / "si" / m.SI4_OCR_FILENAME
    ocr.write_text(_ocr_text(), encoding="utf-8")
    (raw / m.CO2_DERIVED_RELPATH).write_text(
        json.dumps({**_CO2_CELLS, "provenance": {"tool": "pdftotext"}})
    )
    monkeypatch.setattr(m, "SI4_OCR_SHA256", file_sha256(ocr))
    monkeypatch.setattr(
        m, "assembly_reference", lambda strain, background=None: _REFERENCE
    )
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    return data_root


def test_hermetic_build_writes_three_records(mirror: Path) -> None:
    root = mirror / m.DATASET_ROOT_REL
    dataset = m.FluxCzajka2022Dataset(root=str(root))
    assert len(dataset) == m.EXPECTED_RECORDS
    types = {dataset[i]["experiment"]["experiment_type"] for i in range(len(dataset))}
    assert types == {"flux"}
    # The released Std Err column is stored on each record's net_flux_se, including the
    # two CO2_unlabeled cells recovered from the PDF text layer (the fixture labels every
    # record's reference WT, so assert over the maps themselves).
    se_maps = [
        dataset[i]["experiment"]["phenotype"]["net_flux_se"]
        for i in range(len(dataset))
    ]
    co2 = sorted(s["CO2_unlabeled <-> CO2"] for s in se_maps)
    assert co2 == [7418.0, 186820.0, 220190.0]  # WT OCR; PSP, Eng text-layer cells
    assert all(s["G6P -> 6PG + NADPH"] == 4.0 for s in se_maps)
    not_stored = json.loads((root / "preprocess" / "not_stored.json").read_text())
    assert "standard_error_column" not in not_stored
    assert not_stored["ssr_rows"]["values"]["WT"]["best"] == 180


def test_hermetic_build_verifies_and_the_cli_reports_it(
    mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification import runners
    from torchcell.verification.report import Level, LevelResult

    monkeypatch.setattr(
        m,
        "assembly_reference",
        lambda strain, background=None: _REFERENCE.model_copy(
            update={"strain": background.name, "background": background}
        ),
    )
    monkeypatch.setattr(
        runners, "_bacterial_gene_set", lambda assembly, base: {"PP_1444"}
    )
    monkeypatch.setattr(
        m,
        "audit_sourced_value",
        lambda value, root: LevelResult(
            level=Level.L3, name="provenance_audit", passed=True, message="stub"
        ),
    )
    root = mirror / m.DATASET_ROOT_REL
    assert m.main(["--build", "--verify", "--root", str(root)]) == 0
    report = m.verify_build(str(root), str(mirror))
    assert report.passed, report.summary()
    by_name = {level.name: level for level in report.results}
    assert by_name["value_fidelity_to_released_tables"].details["n_values"] == 40
    locus = by_name["perturbed_locus_in_kt2440_annotation"]
    assert locus.passed and len(locus.details["missing"]) == 12
    assert (root / "preprocess" / "verification_report.json").exists()


def _stored(strain: str, best: float, low: float, high: float) -> dict[str, object]:
    """A stored record's dict with one reaction, for the verifier's own rows."""
    return {
        "experiment": {
            "phenotype": {
                "measurement_type": m.MEASUREMENT_TYPE,
                "confidence_level": m.CONFIDENCE_LEVEL,
                "net_flux": {"A -> B": best},
                "net_flux_lower": {"A -> B": low},
                "net_flux_upper": {"A -> B": high},
                "net_flux_se": {},
            },
            "genotype": {"perturbations": []},
        },
        "reference": {
            "genome_reference": {"background": {"name": strain}},
            "phenotype_reference": {"net_flux": None, "provenance_gaps": []},
        },
    }


def test_verifier_rows_fail_on_a_moved_value_a_bad_interval_and_a_missing_gap() -> None:
    records = [_stored(s, 5, 6, 7) for s in ("WT", "Eng", "Eng")]
    assert not m._l1_one_record_per_table(records).passed
    released = m.StrainMap(
        strain="WT",
        net_flux={"A -> B": 4},
        net_flux_lower={"A -> B": 6},
        net_flux_upper={"A -> B": 7},
        ssr={},
        absolute_flux={},
        std_err={},
    )
    fidelity = m._l2_values_equal_tables(records[:1], {"WT": released})
    assert not fidelity.passed
    assert fidelity.details["mismatched"] == ["WT.net_flux"]
    interval = m._l3_interval_and_reference(records[:1])
    assert not interval.passed
    assert interval.details["disordered"] == ["WT: A -> B"]
    assert "0 of 1 references" in interval.message


def test_deposit_writes_the_ocr_text_and_derived_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deposit copies the OCR text, writes the derived cells and the manifest.

    ``pdftotext`` is stubbed on BOTH paths that reach it: the extraction itself, and
    ``_pdftotext_version``, which ``_co2_provenance`` calls to stamp the tool version.
    Stubbing only the first still shelled out to the binary, so this test failed with
    ``FileNotFoundError: 'pdftotext'`` on a runner that has no poppler (CI run
    50462721672). The binary is deliberately NOT made optional: a missing-tool fallback
    would let the provenance record a version it never read. The real extraction and
    the real version are covered by the ``@pytest.mark.data`` tests below, which run
    against the pinned PDF on a machine that has it.
    """
    data_root = tmp_path / "data_root"
    lib = data_root / m.LIBRARY_DIR_REL / Path(m.SI4_OCR_RELPATH).parent
    lib.mkdir(parents=True)
    ocr = data_root / m.LIBRARY_DIR_REL / m.SI4_OCR_RELPATH
    ocr.write_text(_ocr_text(), encoding="utf-8")
    raw = data_root / m.RAW_DIR_REL / "si"
    raw.mkdir(parents=True)
    pdf = data_root / m.RAW_DIR_REL / m.SI4_PDF_RELPATH
    pdf.write_bytes(b"%PDF-1.7 synthetic\n")
    monkeypatch.setattr(m, "SI4_OCR_SHA256", file_sha256(ocr))
    monkeypatch.setattr(m, "SI4_PDF_SHA256", file_sha256(pdf))
    monkeypatch.setattr(
        m, "extract_co2_text_layer_cells", lambda path: dict(_CO2_CELLS)
    )
    monkeypatch.setattr(m, "_pdftotext_version", lambda: "stub-0.0.0")
    monkeypatch.setenv("DATA_ROOT", str(data_root))

    root = m.deposit_raw_mirror()
    assert (root / "si" / m.SI4_OCR_FILENAME).exists()
    cells = m.read_co2_cells()
    assert cells["eng_co2_unlabeled"]["ub"] == -124
    # idempotent: a second deposit with the pinned bytes present does not raise
    assert m.deposit_raw_mirror() == root
    provenance = json.loads((root / m.CO2_DERIVED_RELPATH).read_text())["provenance"]
    # the stub reached the provenance record, so no pdftotext process was started
    assert provenance["tool"] == "pdftotext"
    assert provenance["tool_version"] == "stub-0.0.0"
    assert provenance["ruling"] == {
        "by": "owner",
        "date": "2026-12-18",
        "quote": (
            "approve the pdftotext exception for czajka - I think we can build this "
            "in as extra verification and consensus layer."
        ),
        "scope": "these three cells only",
    }
    manifest = json.loads((root / "flux_manifest.json").read_text())
    derived_file = next(
        f for f in manifest["files"] if f["path"] == m.CO2_DERIVED_RELPATH
    )
    assert derived_file["retrieval"]["params"]["ruling"] == (
        "owner 2026-12-18: approve the pdftotext exception for czajka - I think we "
        "can build this in as extra verification and consensus layer."
    )
    assert {f["path"] for f in manifest["files"]} == {
        f"si/{m.SI4_OCR_FILENAME}",
        m.CO2_DERIVED_RELPATH,
    }


# --------------------------------------------------------------------------- #
# Data tests: the real deposited mirror, pinned shas, real flux values
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ.get("DATA_ROOT", "")


@pytest.mark.data
def test_pinned_shas_match_the_mirror() -> None:
    library = Path(_data_root()) / m.LIBRARY_DIR_REL
    raw = m.raw_mirror_dir(_data_root())
    banerjee = Path(_data_root()) / m.BANERJEE2020_LIBRARY_DIR_REL
    assert file_sha256(library / m.SI4_OCR_RELPATH) == m.SI4_OCR_SHA256
    assert file_sha256(raw / m.SI4_PDF_RELPATH) == m.SI4_PDF_SHA256
    assert (
        file_sha256(banerjee / m.BANERJEE2020_SI5_RELPATH) == m.BANERJEE2020_SI5_SHA256
    )


@pytest.mark.data
def test_real_extraction_recovers_the_three_text_layer_cells() -> None:
    """The pinned PDF's text layer gives the three wrapped cells.

    Runs ``pdftotext`` on the pinned ``si/si4.pdf`` under the owner's ruling of
    2026-12-18, verbatim: "approve the pdftotext exception for czajka - I think we can
    build this in as extra verification and consensus layer." It covers the three
    wrapped ``CO2_unlabeled <-> CO2`` cells of this dataset only.
    """
    cells = m.extract_co2_text_layer_cells(
        m.raw_mirror_dir(_data_root()) / m.SI4_PDF_RELPATH
    )
    assert cells == {
        "eng_co2_unlabeled": {"std_err": 220190, "ub": -124},
        "psp_co2_unlabeled": {"std_err": 186820},
    }


@pytest.mark.data
def test_real_tables_have_the_released_reaction_counts_and_values() -> None:
    """The pinned MinerU text plus the three text-layer cells give the released maps.

    Runs ``pdftotext`` on the pinned ``si/si4.pdf`` under the owner's ruling of
    2026-12-18, verbatim: "approve the pdftotext exception for czajka - I think we can
    build this in as extra verification and consensus layer." It covers the three
    wrapped ``CO2_unlabeled <-> CO2`` cells of this dataset only.
    """
    lines = (
        (Path(_data_root()) / m.LIBRARY_DIR_REL / m.SI4_OCR_RELPATH)
        .read_text(encoding="utf-8")
        .split("\n")
    )
    cells = m.extract_co2_text_layer_cells(
        m.raw_mirror_dir(_data_root()) / m.SI4_PDF_RELPATH
    )
    wt = m.parse_strain_map(lines, "WT", cells)
    eng = m.parse_strain_map(lines, "Eng", cells)
    psp = m.parse_strain_map(lines, "PSP", cells)
    assert (len(wt.net_flux), len(eng.net_flux), len(psp.net_flux)) == (76, 76, 77)
    assert wt.net_flux["G6P -> 6PG + NADPH"] == 119
    assert wt.ssr["best"] == 180 and eng.ssr["best"] == 157 and psp.ssr["best"] == 148
    assert eng.net_flux_upper["CO2_unlabeled <-> CO2"] == -124
    assert "Suc -> Suc.ex" in psp.net_flux  # the PSP succinate overflow reaction
    # The released Std Err column is present for every reaction, with the two
    # text-layer-recovered CO2_unlabeled cells.
    assert (len(wt.std_err), len(eng.std_err), len(psp.std_err)) == (76, 76, 77)
    assert eng.std_err["CO2_unlabeled <-> CO2"] == "220190"
    assert psp.std_err["CO2_unlabeled <-> CO2"] == "186820"
    assert wt.std_err["G6P -> 6PG + NADPH"] == "4"


@pytest.mark.data
def test_real_dev_store_has_three_flux_records() -> None:
    root = osp.join(_data_root(), m.DATASET_ROOT_REL)
    if not osp.isdir(osp.join(root, "processed")):
        pytest.skip("flux_czajka2022 dev store not built")
    dataset = m.FluxCzajka2022Dataset(root=root)
    assert len(dataset) == 3
    assert dataset.experiment_class is FluxExperiment
    assert dataset.reference_class is FluxExperimentReference
    # The store returns the deserialized three-key dict; the stored phenotype
    # must round-trip back to a valid FluxPhenotype.
    stored = dataset[0]["experiment"]["phenotype"]
    assert isinstance(stored, dict)
    phenotype = FluxPhenotype.model_validate(stored)
    assert phenotype.measurement_type == m.MEASUREMENT_TYPE
    assert phenotype.confidence_level == m.CONFIDENCE_LEVEL
    assert phenotype.net_flux is not None and len(phenotype.net_flux) > 0


@pytest.mark.data
def test_dev_store_verifies() -> None:
    root = osp.join(_data_root(), m.DATASET_ROOT_REL)
    if not osp.isdir(osp.join(root, "processed")):
        pytest.skip("flux_czajka2022 dev store not built")
    report = m.verify_build(root, _data_root())
    assert report.passed, report.summary()
