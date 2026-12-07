# tests/torchcell/datasets/scerevisiae/test_mulleder2012.py
# [[tests.torchcell.datasets.scerevisiae.test_mulleder2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_mulleder2012.py
"""Mulleder 2012 loader: Supplementary Table 1 parsed, 32 growth-rate records built.

The expected table below is written out by hand from the supplementary PDF's Table 1
(16 rows: Sample, SC µmax, SC STDEV, SM µmax, SM STDEV). The hermetic tests build a
synthetic ``si1.md`` from it in the shape the MinerU OCR has (the delta after each
marker label as U+F044) and run the whole build; the mirror tests, skipped when the
mirror is not mounted, parse the real pinned OCR and must give the same 16 rows.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from torchcell.data import Organism, RawSha256MismatchError
from torchcell.datamodels.schema import (
    AssayType,
    ComponentDefinition,
    ConcentrationUnit,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    MeasurementType,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import mulleder2012 as m
from torchcell.literature.manifest import ROLE_SI_OCR, ROLE_SI_PDF, Manifest
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

D = ""

#: Supplementary Table 1 as printed: (markers, SC µmax, SC STDEV, SM µmax, SM STDEV).
TABLE_1: list[tuple[tuple[str, ...], float, float, float, float]] = [
    (("leu2", "ura3", "met15", "his3"), 0.170, 0.007, 0.185, 0.004),
    (("leu2", "met15", "his3"), 0.155, 0.004, 0.136, 0.006),
    (("ura3", "met15", "his3"), 0.202, 0.002, 0.186, 0.007),
    (("leu2", "ura3", "met15"), 0.149, 0.004, 0.162, 0.005),
    (("leu2", "ura3", "his3"), 0.132, 0.005, 0.164, 0.003),
    (("met15", "his3"), 0.185, 0.004, 0.161, 0.004),
    (("leu2", "met15"), 0.140, 0.009, 0.140, 0.006),
    (("ura3", "met15"), 0.196, 0.005, 0.165, 0.003),
    (("leu2", "his3"), 0.130, 0.009, 0.173, 0.009),
    (("ura3", "his3"), 0.207, 0.007, 0.185, 0.006),
    (("leu2", "ura3"), 0.123, 0.009, 0.149, 0.001),
    (("met15",), 0.178, 0.009, 0.149, 0.004),
    (("his3",), 0.189, 0.003, 0.166, 0.005),
    (("leu2",), 0.125, 0.003, 0.135, 0.007),
    (("ura3",), 0.202, 0.008, 0.172, 0.004),
    ((), 0.190, 0.007, 0.142, 0.004),
]
TABLE_2 = [
    "NOP10",
    "PCF11",
    "ERG7",
    "NCP1",
    "TAF1",
    "TAF7",
    "PRE5",
    "RLI1",
    "PRE4",
    "PRO3",
    "ERG1",
    "SSY1",
    "SAH1",
]
_SUPPLEMENT = {
    "ura3": ("uracil", 20.0),
    "met15": ("L-methionine", 60.0),
    "leu2": ("L-leucine", 60.0),
    "his3": ("L-histidine", 20.0),
}


def _label(markers: tuple[str, ...]) -> str:
    return " ".join(f"{marker}{D}" for marker in markers) if markers else "prototroph"


def _si_md(
    rows: list[tuple[tuple[str, ...], float, float, float, float]] = TABLE_1,
    header: str = m.TABLE_1_HEADER,
) -> str:
    body = "".join(
        f"<tr><td>{_label(markers)}</td><td>{sc:.3f}</td><td>{sc_sd:.3f}</td>"
        f"<td>{sm:.3f}</td><td>{sm_sd:.3f}</td></tr>"
        for markers, sc, sc_sd, sm, sm_sd in rows
    )
    genes = "".join(f'<tr><td colspan="2">{gene}</td></tr>' for gene in TABLE_2[:11])
    genes += "".join(
        f"<tr><td>{gene}</td><td>Confirmation of previous results</td></tr>"
        for gene in TABLE_2[11:]
    )
    return (
        f"<table><tbody><tr>{header}</tr><tr></tr>{body}</tbody></table>\n\n"
        "Supplementary Table 1. caption\n\n"
        f'<table><tr><td colspan="2">Gene</td></tr>{genes}</table>\n'
    )


def _root(tmp_path: Path, si_md: str | None = None) -> Path:
    root = tmp_path / "auxotrophy_growth_rate_mulleder2012"
    raw = root / "raw"
    raw.mkdir(parents=True)
    (raw / m.SI_PDF).write_bytes(b"%PDF-1.4 stub supplementary bytes")
    (raw / m.SI_MD).write_text(_si_md() if si_md is None else si_md, encoding="utf-8")
    return root


@pytest.fixture
def dataset(tmp_path: Path) -> m.AuxotrophyGrowthRateMulleder2012Dataset:
    return m.AuxotrophyGrowthRateMulleder2012Dataset(root=str(_root(tmp_path)))


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def test_table_1_parses_to_the_sixteen_released_rows() -> None:
    rows = m.parse_table_1(_si_md())
    assert [
        (r.sample, r.sc_mu_max, r.sc_stdev, r.sm_mu_max, r.sm_stdev) for r in rows
    ] == [(_label(k), sc, sc_sd, sm, sm_sd) for k, sc, sc_sd, sm, sm_sd in TABLE_1]
    assert len(rows) == m.N_TABLE_1_ROWS == 16


def test_a_table_with_a_lost_row_or_a_moved_column_is_refused() -> None:
    with pytest.raises(RuntimeError, match="has 15 data rows in si1.md, expected 16"):
        m.parse_table_1(_si_md(rows=TABLE_1[:-1]))
    swapped = m.TABLE_1_HEADER.replace("SC media", "XX").replace("SM media", "SC media")
    with pytest.raises(RuntimeError, match="Supplementary Table 1 header not found"):
        m.parse_table_1(_si_md(header=swapped.replace("XX", "SM media")))


def test_table_2_gene_names_are_counted_from_the_file() -> None:
    assert m.parse_table_2_genes(_si_md()) == TABLE_2
    assert len(TABLE_2) == m.N_TABLE_2_ROWS == 13
    with pytest.raises(RuntimeError, match="Supplementary Table 2 not found"):
        m.parse_table_2_genes("<table></table>")


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
def test_a_label_gives_one_released_deletion_per_marker_token() -> None:
    label = f"leu2{D} ura3{D} met15{D} his3{D}"
    assert m.markers_of(label) == ("leu2", "ura3", "met15", "his3")
    perturbations = m.genotype(label).perturbations
    assert all(isinstance(p, ReleasedIdentifierPerturbation) for p in perturbations)
    assert sorted(p.systematic_gene_name for p in perturbations) == [
        "his3",
        "leu2",
        "met15",
        "ura3",
    ]
    for p in perturbations:
        assert isinstance(p, ReleasedIdentifierPerturbation)
        assert p.released_kind is ReleasedKind.deletion
        assert p.strain_label == "leu2Δ ura3Δ met15Δ his3Δ"
        assert p.gene_namespace == "scerevisiae_s288c_sgd_systematic"
        assert p.identifier_kind == m.IDENTIFIER_KIND


def test_the_prototroph_has_an_empty_genotype() -> None:
    assert m.markers_of("prototroph") == ()
    assert m.genotype("prototroph").perturbations == []


def test_a_token_without_the_delta_is_refused() -> None:
    with pytest.raises(ValueError, match="marker token 'ura3' of .* carries no delta"):
        m.markers_of(f"leu2{D} ura3")
    with pytest.raises(ValueError, match="carries no delta"):
        m.markers_of(D)


# --------------------------------------------------------------------------- #
# Media, environment, phenotype
# --------------------------------------------------------------------------- #
def _components(media: Any) -> list[tuple[str, float | None, ConcentrationUnit | None]]:
    return [
        (
            c.compound.name,
            None if c.concentration is None else c.concentration.value,
            None if c.concentration is None else c.concentration.unit,
        )
        for c in media.components
    ]


_BASE = [
    ("yeast nitrogen base (YNB)", 6.7, ConcentrationUnit.g_per_l),
    ("D-glucose", 20.0, ConcentrationUnit.g_per_l),
]
_UG = ConcentrationUnit.ug_per_ml


def test_a_strain_sm_carries_exactly_the_supplements_of_its_markers() -> None:
    assert _components(m.sm_medium(())) == _BASE
    assert m.sm_medium(()).name == (
        "SM (synthetic minimal, Mulleder 2012: YNB + glucose), no supplement"
    )
    assert _components(m.sm_medium(("leu2", "his3"))) == [
        *_BASE,
        ("L-leucine", 60.0, _UG),
        ("L-histidine", 20.0, _UG),
    ]
    full = m.sm_medium(("leu2", "ura3", "met15", "his3"))
    assert _components(full) == [
        *_BASE,
        ("uracil", 20.0, _UG),
        ("L-methionine", 60.0, _UG),
        ("L-leucine", 60.0, _UG),
        ("L-histidine", 20.0, _UG),
    ]
    assert full.name == (
        "SM (synthetic minimal, Mulleder 2012: YNB + glucose) + uracil + "
        "L-methionine + L-leucine + L-histidine"
    )
    assert full.is_synthetic is True and full.state == "liquid"
    assert full.base_medium == "SD"
    assert all(c.compound.inchikey is not None for c in full.components[1:])
    with pytest.raises(KeyError, match="no SM supplement row for marker 'trp1'"):
        m.sm_medium(("trp1",))


def test_the_sc_recipe_expands_the_csm_into_its_nine_printed_constituents() -> None:
    sc = m.sc_medium()
    assert _components(sc) == [
        *_BASE,
        ("uracil", 20.0, _UG),
        ("adenine hemisulfate", 10.0, _UG),
        ("L-leucine", 60.0, _UG),
        ("L-histidine", 20.0, _UG),
        ("L-tryptophan", 40.0, _UG),
        ("L-arginine HCl", 50.0, _UG),
        ("L-aspartic acid", 80.0, _UG),
        ("L-isoleucine", 50.0, _UG),
        ("L-lysine HCl", 50.0, _UG),
        ("L-methionine", 20.0, _UG),
        ("L-phenylalanine", 50.0, _UG),
        ("L-threonine", 100.0, _UG),
        ("L-tyrosine", 50.0, _UG),
        ("L-valine", 140.0, _UG),
    ]
    assert [c.definition for c in sc.components] == [
        ComponentDefinition.composition_deferred,
        *[ComponentDefinition.defined] * 15,
    ]
    assert sc.base_medium == "SC"
    # The salts stay the salts the recipe prints: no free-base InChIKey is borrowed.
    salts = {c.compound.name: c.compound.inchikey for c in sc.components[7:]}
    assert salts["L-arginine HCl"] is None and salts["L-lysine HCl"] is None
    assert salts["L-valine"] == "KZSNJWFQEVHDMF-BYPYZUCNSA-N"
    # The nine constituents are the only values sourced from the re-OCR text.
    csm = sc.components[7:]
    assert [c.provenance[0] for c in csm] == list(m.CSM_ROWS)
    assert {c.provenance[0].provenance.source_uri for c in csm} == {m.CSM_OCR_REL}
    assert {c.provenance[0].provenance.sha256 for c in csm} == {m.CSM_OCR_SHA256}
    assert m.CSM_ROWS[0].quote == "<td>50</td><td>mg/l</td><td>L-arginine HCl</td>"
    assert m.CSM_ROWS[-1].quote == "<td>140</td><td>mg/l</td><td>L-valine</td>"
    assert sc.provenance[-1].provenance.source_uri == m.CSM_OCR_REL
    assert "4550-122" in sc.provenance[-1].quote
    reocr = [
        v
        for v in vars(m).values()
        if isinstance(v, SourcedValue) and v.provenance.source_uri == m.CSM_OCR_REL
    ]
    assert [v.value for v in reocr] == [
        "complete supplement mixture (CSM)(-Ade-His-Leu-Trp-Ura), MPBio 4550-122"
    ]


def test_temperature_and_oxygen_regime_are_typed_gaps() -> None:
    env = m.environment(m.sc_medium())
    assert env.temperature is None and env.aerobicity is None
    assert sorted(gap.field for gap in env.provenance_gaps) == [
        "aerobicity",
        "temperature",
    ]
    assert all(
        gap.looked_in is not None and gap.looked_in.sha256 == m.SI_MD_SHA256
        for gap in env.provenance_gaps
    )


def test_the_phenotype_is_a_growth_rate_with_the_released_sd_over_five() -> None:
    p = m.phenotype(0.125, 0.003)
    assert p.measurement_type is MeasurementType.growth_rate
    assert p.assay_type is AssayType.liquid_od_growth
    assert p.environment_response == 0.125
    assert p.environment_response_uncertainty == 0.003
    assert p.environment_response_uncertainty_type is UncertaintyType.sample_sd
    assert p.n_samples == 5
    assert p.sample_unit is SampleUnit.technical_replicate
    assert p.environment_response_se == pytest.approx(0.003 / math.sqrt(5))
    assert p.units == m.UNITS


def test_the_sourced_constants_carry_the_values_the_records_use() -> None:
    assert m.N_SAMPLES.value == 5 and "(n=5)" in m.N_SAMPLES.quote
    assert m.STRAIN.value == "S288C"
    assert m.MARKER_KIND.value == "deletion"
    assert m.UNCERTAINTY_TYPE.value == "sample_sd"
    assert m.MEASUREMENT.value == "growth_rate"
    assert m.ASSAY.value == "liquid_od_growth"
    assert m.TABLE_DELTA.value == "Δ" and D in m.TABLE_DELTA.quote


# --------------------------------------------------------------------------- #
# The build
# --------------------------------------------------------------------------- #
def test_the_build_stores_thirty_two_records_in_table_order(
    dataset: m.AuxotrophyGrowthRateMulleder2012Dataset,
) -> None:
    assert len(dataset) == 32
    assert dataset.organism is Organism.scerevisiae
    assert dataset.experiment_class is EnvironmentResponseExperiment
    assert dataset.reference_class is EnvironmentResponseExperimentReference
    observed = []
    for i in range(32):
        experiment = dataset[i]["experiment"]
        phenotype = experiment["phenotype"]
        observed.append(
            (
                sorted(
                    p["systematic_gene_name"]
                    for p in experiment["genotype"]["perturbations"]
                ),
                phenotype["environment_response"],
                phenotype["environment_response_uncertainty"],
            )
        )
    expected = []
    for markers, sc, sc_sd, sm, sm_sd in TABLE_1:
        expected.append((sorted(markers), sc, sc_sd))
        expected.append((sorted(markers), sm, sm_sd))
    assert observed == expected


def test_named_records_carry_their_released_values_and_media(
    dataset: m.AuxotrophyGrowthRateMulleder2012Dataset,
) -> None:
    """The article's own text checks the join: it quotes leu2 at 0.125 +/- 0.003 and
    ura3 his3 at 0.207 +/- 0.007 (both SC cells), and the four-marker strain's SM
    value as 0.185 +/- 0.004.
    """
    # Row 13 (leu2), SC then SM.
    leu2_sc = dataset[26]["experiment"]
    assert [
        p["systematic_gene_name"] for p in leu2_sc["genotype"]["perturbations"]
    ] == ["leu2"]
    assert leu2_sc["genotype"]["perturbations"][0]["strain_label"] == "leu2Δ"
    assert leu2_sc["genotype"]["perturbations"][0]["released_kind"] == "deletion"
    assert leu2_sc["phenotype"]["environment_response"] == 0.125
    assert leu2_sc["phenotype"]["environment_response_uncertainty"] == 0.003
    assert leu2_sc["phenotype"]["n_samples"] == 5
    assert leu2_sc["phenotype"]["measurement_type"] == "growth_rate"
    assert leu2_sc["environment"]["media"]["base_medium"] == "SC"
    leu2_sm = dataset[27]["experiment"]
    assert leu2_sm["phenotype"]["environment_response"] == 0.135
    assert leu2_sm["phenotype"]["environment_response_uncertainty"] == 0.007
    assert [
        c["compound"]["name"] for c in leu2_sm["environment"]["media"]["components"]
    ] == ["yeast nitrogen base (YNB)", "D-glucose", "L-leucine"]
    # Row 9 (ura3 his3), SC.
    ura3_his3 = dataset[18]["experiment"]
    assert ura3_his3["phenotype"]["environment_response"] == 0.207
    assert ura3_his3["phenotype"]["environment_response_uncertainty"] == 0.007
    # Row 0 (all four markers), SM: every supplement of the recipe.
    quadruple_sm = dataset[1]["experiment"]
    assert quadruple_sm["phenotype"]["environment_response"] == 0.185
    assert quadruple_sm["phenotype"]["environment_response_uncertainty"] == 0.004
    names = [
        c["compound"]["name"]
        for c in quadruple_sm["environment"]["media"]["components"]
    ]
    assert names[2:] == [_SUPPLEMENT[k][0] for k in ("ura3", "met15", "leu2", "his3")]
    assert dataset[0]["publication"]["doi"] == "10.1038/nbt.2442"
    assert dataset[0]["publication"]["pubmed_id"] is None


def test_the_prototroph_rows_are_records_and_are_the_two_references(
    dataset: m.AuxotrophyGrowthRateMulleder2012Dataset,
) -> None:
    sc, sm = dataset[30], dataset[31]
    assert sc["experiment"]["genotype"]["perturbations"] == []
    assert sm["experiment"]["genotype"]["perturbations"] == []
    assert sc["experiment"]["phenotype"]["environment_response"] == 0.190
    assert sm["experiment"]["phenotype"]["environment_response"] == 0.142
    for i in range(32):
        reference = dataset[i]["reference"]
        expected = sc if i % 2 == 0 else sm
        assert reference["phenotype_reference"] == expected["experiment"]["phenotype"]
        assert (
            reference["environment_reference"] == expected["experiment"]["environment"]
        )
        assert reference["genome_reference"]["strain"] == "S288C"
    index = json.loads(
        (
            Path(dataset.root) / "preprocess" / "experiment_reference_index.json"
        ).read_text()
    )
    assert sorted(entry["member_indices"] for entry in index) == [
        list(range(0, 32, 2)),
        list(range(1, 32, 2)),
    ]


def test_the_drop_log_counts_table_2_as_released_and_not_stored(
    dataset: m.AuxotrophyGrowthRateMulleder2012Dataset,
) -> None:
    log = json.loads(
        (Path(dataset.root) / "preprocess" / "dropped_records.json").read_text()
    )
    assert log["source_records"] == 45
    assert log["kept_records"] == 32
    assert log["dropped_records"] == 13
    assert [(r["rule"], r["n_records"], r["items"]) for r in log["rules"]] == [
        ("supplementary_table_2_host_genotype_not_stated", 13, TABLE_2)
    ]
    rule = log["rules"][0]
    assert rule["quote"] == m.TABLE_2_HOST.quote
    assert (rule["source_uri"], rule["sha256"]) == (m.SI_MD_REL, m.SI_MD_SHA256)
    assert "Mnaimneh" in rule["description"]


def test_a_table_without_exactly_one_prototroph_row_is_refused(tmp_path: Path) -> None:
    rows = [*TABLE_1[:-1], (("leu2", "ura3", "his3", "met15"), 0.1, 0.1, 0.1, 0.1)]
    with pytest.raises(RuntimeError, match="expected one 'prototroph' row, found 0"):
        m.AuxotrophyGrowthRateMulleder2012Dataset(
            root=str(_root(tmp_path, _si_md(rows=rows)))
        )


def test_the_unused_hooks_behave_as_declared(
    dataset: m.AuxotrophyGrowthRateMulleder2012Dataset,
) -> None:
    assert dataset.raw_file_names == ["si1.pdf", "si1.md"]
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


def test_a_raw_file_off_the_pin_is_refused_at_build_time(
    off_pin_raw: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    staged = off_pin_raw(m, [m.SI_PDF, m.SI_MD])
    raw = staged.root / "raw" / m.SI_PDF
    with pytest.raises(RawSha256MismatchError) as err:
        m.AuxotrophyGrowthRateMulleder2012Dataset(root=str(staged.root))
    assert str(err.value) == (
        f"sha256 mismatch for {raw}: expected {m.SI_PDF_SHA256}, "
        f"observed {staged.observed}"
    )
    assert not (staged.root / "preprocess").exists()


# --------------------------------------------------------------------------- #
# Raw mirror: download and the OCR deposit
# --------------------------------------------------------------------------- #
def _mirror(data_root: Path, *, with_md: bool) -> Path:
    mirror = data_root / m.RAW_DIR_REL
    (mirror / "si").mkdir(parents=True)
    (mirror / m.SI_PDF_REL).write_bytes(b"pdf bytes")
    if with_md:
        (mirror / m.SI_MD_REL).write_text(_si_md(), encoding="utf-8")
    return mirror


def test_download_copies_both_pinned_files_from_the_raw_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = _mirror(tmp_path, with_md=True)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    calls: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        m,
        "copy_verified",
        lambda src, dest, expected: calls.append((str(src), str(dest), expected)),
    )
    dataset = m.AuxotrophyGrowthRateMulleder2012Dataset.__new__(
        m.AuxotrophyGrowthRateMulleder2012Dataset
    )
    dataset.root = str(tmp_path / "store")
    dataset.download()
    raw = os.path.join(str(tmp_path / "store"), "raw")
    assert calls == [
        (str(mirror / "si/si1.pdf"), os.path.join(raw, "si1.pdf"), m.SI_PDF_SHA256),
        (str(mirror / "si/si1.md"), os.path.join(raw, "si1.md"), m.SI_MD_SHA256),
    ]


def test_download_names_a_file_the_mirror_does_not_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = _mirror(tmp_path, with_md=False)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(m, "copy_verified", lambda src, dest, expected: None)
    dataset = m.AuxotrophyGrowthRateMulleder2012Dataset.__new__(
        m.AuxotrophyGrowthRateMulleder2012Dataset
    )
    dataset.root = str(tmp_path / "store")
    with pytest.raises(RuntimeError) as err:
        dataset.download()
    assert str(err.value) == (
        f"required raw artifact missing from mirror: {mirror / 'si/si1.md'}"
    )


def test_the_ocr_deposit_adds_one_manifest_record_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = _mirror(tmp_path, with_md=False)
    manifest = Manifest(citation_key=m.CITATION_KEY, doi=m.DOI, files=[])
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    source = tmp_path / "library_si1.md"
    source.write_text(_si_md(), encoding="utf-8")
    checked: list[str] = []
    monkeypatch.setattr(
        m, "verify_sha256", lambda path, expected: checked.append(str(path))
    )
    dest = m.deposit_si_ocr(source, data_root=str(tmp_path))
    assert dest == mirror / "si/si1.md"
    assert dest.read_text(encoding="utf-8") == _si_md()
    first = (mirror / "manifest.json").read_text()
    records = Manifest.model_validate_json(first).files
    assert [(r.path, r.role, r.sha256) for r in records] == [
        ("si/si1.md", ROLE_SI_OCR, m.SI_MD_SHA256)
    ]
    assert ROLE_SI_PDF == "si_pdf"
    processing = records[0].processing
    assert processing is not None
    assert (processing.tool, processing.version) == ("mineru", "4.2.3")
    assert processing.input_sha256 == [m.SI_PDF_SHA256]
    assert records[0].bytes == len(_si_md().encode("utf-8"))
    # A second deposit re-verifies the file in place and leaves the manifest alone.
    m.deposit_si_ocr(source, data_root=str(tmp_path))
    assert (mirror / "manifest.json").read_text() == first
    assert checked == [str(source), str(source), str(dest)]


# --------------------------------------------------------------------------- #
# Against the real mirror (skipped when it is not mounted)
# --------------------------------------------------------------------------- #
def _library_root() -> Path | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    root = Path(data_root) / "torchcell-library"
    return root if (root / m.CITATION_KEY / m.SI_MD_REL).exists() else None


def test_the_pinned_ocr_parses_to_the_printed_table() -> None:
    root = _library_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    path = root / m.CITATION_KEY / m.SI_MD_REL
    assert hashlib.sha256(path.read_bytes()).hexdigest() == m.SI_MD_SHA256
    text = path.read_text(encoding="utf-8")
    assert [
        (m.markers_of(r.sample), r.sc_mu_max, r.sc_stdev, r.sm_mu_max, r.sm_stdev)
        for r in m.parse_table_1(text)
    ] == TABLE_1
    assert m.parse_table_2_genes(text) == TABLE_2


def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    root = _library_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    values = [value for value in vars(m).values() if isinstance(value, SourcedValue)]
    assert len(values) == 22
    values += list(m.CSM_ROWS)
    failed = [
        (value.value, result.message)
        for value in values
        for result in [audit_sourced_value(value, root)]
        if not result.passed
    ]
    assert failed == []
