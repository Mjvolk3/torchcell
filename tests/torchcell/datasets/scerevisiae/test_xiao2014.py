# tests/torchcell/datasets/scerevisiae/test_xiao2014.py
"""Xiao 2014 loader: the 26-row release, the genotype decomposition, the audits.

The 26 released growth-rate rows are a literal in the loader, so the load-bearing
tests are the audits: every stored cell must equal the cell its pinned source file
prints (Tables 1-2 in ``paper.md``, Tables S3-S4 in ``si/si1.docx``). Synthetic sources
are generated from ``RELEASED_ROWS`` so the parse + audit paths run without the mirror,
and the real mirror (when mounted) is checked cell-exact and quote-verbatim.
"""

from __future__ import annotations

import io
import json
import os
import os.path as osp
import zipfile
from pathlib import Path

import pytest

from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    AssayType,
    GeneAdditionPerturbation,
    Localization,
    MeasurementType,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import xiao2014 as x
from torchcell.verification.sourced import SourcedValue, audit_sourced_value


# --------------------------------------------------------------------------- #
# Synthetic sources generated from the release (so audits run without a mirror)
# --------------------------------------------------------------------------- #
def _article_md(rows: list[x.ReleasedRow]) -> str:
    lines = [
        "| Strain | Maximum specific growth rate (h<sup>-1</sup>) |",
        "| --- | --- |",
    ]
    for row in rows:
        if row.table in ("Table 1", "Table 2"):
            lines.append(
                f"| {row.strain} | {x._fmt(row.growth_rate, row.uncertainty, row.no_growth)} |"
            )
    return "\n".join(lines)


def _tc(text: str) -> str:
    return f"<w:tc><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>"


def _tr(cells: list[str]) -> str:
    return "<w:tr>" + "".join(_tc(c) for c in cells) + "</w:tr>"


def _si_docx_bytes(rows: list[x.ReleasedRow]) -> bytes:
    """A minimal .docx carrying Tables S3 and S4 and the no-growth caption."""
    s3_rows = [["Strain", "Maximum specific growth rate (h-1)"]]
    for row in rows:
        if row.table == "Table S3":
            s3_rows.append(
                [row.strain, x._fmt(row.growth_rate, row.uncertainty, row.no_growth)]
            )
    s4_rows = [
        ["Furfural concentration (g/L)", "Strain", "Maximum specific growth rate (h-1)"]
    ]
    last_dose = ""
    for row in rows:
        if row.table.startswith("Table S4"):
            dose = "1.2" if "1.2" in row.table else "2.0"
            shown = dose if dose != last_dose else ""
            last_dose = dose
            s4_rows.append(
                [
                    shown,
                    row.strain,
                    x._fmt(row.growth_rate, row.uncertainty, row.no_growth),
                ]
            )
    caption = (
        "<w:p><w:r><w:t>For those mutants with no obvious cell growth </w:t></w:r>"
        "<w:r><w:t>observed after 72 h incubation, the maximum specific growth rates "
        "are represented by dash.</w:t></w:r></w:p>"
    )
    body = (
        "<w:tbl>"
        + "".join(_tr(r) for r in s3_rows)
        + "</w:tbl>"
        + caption
        + "<w:tbl>"
        + "".join(_tr(r) for r in s4_rows)
        + "</w:tbl>"
    )
    document = (
        '<?xml version="1.0"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", document)
    return buffer.getvalue()


@pytest.fixture
def si_docx(tmp_path: Path) -> str:
    path = tmp_path / "si1.docx"
    path.write_bytes(_si_docx_bytes(x.RELEASED_ROWS))
    return str(path)


# --------------------------------------------------------------------------- #
# Counts
# --------------------------------------------------------------------------- #
def test_the_release_is_twenty_six_rows_over_four_tables() -> None:
    by_table = {
        "Table 1": 0,
        "Table 2": 0,
        "Table S3": 0,
        "Table S4 (1.2 g/L furfural)": 0,
        "Table S4 (2.0 g/L furfural)": 0,
    }
    for row in x.RELEASED_ROWS:
        by_table[row.table] += 1
    assert by_table == {
        "Table 1": 5,
        "Table 2": 4,
        "Table S3": 7,
        "Table S4 (1.2 g/L furfural)": 5,
        "Table S4 (2.0 g/L furfural)": 5,
    }
    assert len(x.RELEASED_ROWS) == 26


def test_three_rows_are_no_growth_dashes() -> None:
    no_growth = [r for r in x.RELEASED_ROWS if r.no_growth]
    assert {r.strain for r in no_growth} == {"BAD", "gcn4Δ", "GCN4-kd"}
    assert all(r.table == "Table S4 (2.0 g/L furfural)" for r in no_growth)
    assert all(r.growth_rate is None and r.uncertainty is None for r in no_growth)
    assert len([r for r in x.RELEASED_ROWS if not r.no_growth]) == 23


# --------------------------------------------------------------------------- #
# Exact released values for named records
# --------------------------------------------------------------------------- #
def _row(strain: str, table: str) -> x.ReleasedRow:
    return next(r for r in x.RELEASED_ROWS if r.strain == strain and r.table == table)


def test_named_rows_carry_their_exact_numbers() -> None:
    assert (_row("BAD", "Table 1").growth_rate, _row("BAD", "Table 1").uncertainty) == (
        0.15,
        0.00,
    )
    assert (
        _row("siz1Δ", "Table 1").growth_rate,
        _row("siz1Δ", "Table 1").uncertainty,
    ) == (0.26, 0.00)
    assert (_row("siz1Δ-SIZ1", "Table 1").growth_rate) == 0.19
    assert (
        _row("W303a-siz1Δ", "Table 2").growth_rate,
        _row("W303a-siz1Δ", "Table 2").uncertainty,
    ) == (0.30, 0.01)
    assert (
        _row("SIZ1-kd", "Table S3").growth_rate,
        _row("SIZ1-kd", "Table S3").uncertainty,
    ) == (0.39, 0.01)
    assert (_row("GCN4-kd", "Table S4 (1.2 g/L furfural)").growth_rate) == 0.18
    assert (_row("siz1Δ", "Table S4 (2.0 g/L furfural)").growth_rate) == 0.15


# --------------------------------------------------------------------------- #
# Genotype decomposition (every identifier verbatim; no genome consulted)
# --------------------------------------------------------------------------- #
def test_a_deletion_strain_is_machinery_plus_the_released_deletion() -> None:
    perts = x.genotype_for("siz1Δ").perturbations
    additions = [p for p in perts if isinstance(p, GeneAdditionPerturbation)]
    deletions = [p for p in perts if isinstance(p, ReleasedIdentifierPerturbation)]
    assert {p.perturbed_gene_name for p in additions} == {"ago1", "dcr1"}
    assert len(deletions) == 1
    assert deletions[0].released_kind == ReleasedKind.deletion
    assert deletions[0].perturbed_gene_name == "SIZ1"
    assert deletions[0].cassette == "leu2"
    assert deletions[0].strain_id == "BY4741"


def test_a_knockdown_strain_carries_the_rnai_knockdown_kind_and_its_cassette() -> None:
    perts = x.genotype_for("SIZ1-kd").perturbations
    kinds = [
        p.released_kind for p in perts if isinstance(p, ReleasedIdentifierPerturbation)
    ]
    assert kinds == [ReleasedKind.rnai_knockdown]
    kd = next(p for p in perts if isinstance(p, ReleasedIdentifierPerturbation))
    assert kd.perturbed_gene_name == "SIZ1"
    assert kd.strain_label == "SIZ1-kd"
    cassette = next(
        p
        for p in perts
        if isinstance(p, GeneAdditionPerturbation)
        and p.construct_name == "pRS416-TTrcx-siz1"
    )
    assert cassette.perturbed_gene_name == "SIZ1"
    assert cassette.localization == Localization.episomal_replicon


def test_the_double_strain_carries_both_a_deletion_and_a_knockdown() -> None:
    perts = x.genotype_for("siz1Δ-GCN4-kd").perturbations
    rel = [p for p in perts if isinstance(p, ReleasedIdentifierPerturbation)]
    kinds = {p.released_kind for p in rel}
    assert kinds == {ReleasedKind.deletion, ReleasedKind.rnai_knockdown}
    assert {p.perturbed_gene_name for p in rel} == {"SIZ1", "GCN4"}


def test_the_complementation_strain_adds_siz1_back() -> None:
    perts = x.genotype_for("siz1Δ-SIZ1").perturbations
    adds = {p.construct_name for p in perts if isinstance(p, GeneAdditionPerturbation)}
    assert "pRS416e-siz1" in adds
    dels = [p for p in perts if isinstance(p, ReleasedIdentifierPerturbation)]
    assert dels[0].perturbed_gene_name == "SIZ1"


def test_the_empty_vector_control_differs_from_bad_only_by_the_plasmid() -> None:
    bad = x.genotype_for("BAD").perturbations
    bad_p = x.genotype_for("BAD-P").perturbations
    assert len(bad) == 2  # machinery only
    extra = [
        p
        for p in bad_p
        if isinstance(p, GeneAdditionPerturbation)
        and p.construct_name == "pRS416-TTrcx"
    ]
    assert len(extra) == 1
    assert extra[0].perturbed_gene_name == "URA3"


def test_the_pure_parent_backgrounds_have_an_empty_genotype() -> None:
    assert x.genotype_for("HZ848").perturbations == []
    assert x.genotype_for("W303a").perturbations == []


def test_other_background_deletions_keep_their_host_and_marker() -> None:
    hz = x.genotype_for("HZ848-siz1Δ").perturbations
    w = x.genotype_for("W303a-siz1Δ").perturbations
    assert len(hz) == 1 and len(w) == 1
    hz0, w0 = hz[0], w[0]
    assert isinstance(hz0, ReleasedIdentifierPerturbation)
    assert isinstance(w0, ReleasedIdentifierPerturbation)
    assert hz0.strain_id == "HZ848" and hz0.cassette == "ura3"
    assert w0.strain_id == "W303a" and w0.cassette == "hygromycin B"
    # no RNAi machinery in the non-BAD backgrounds
    assert not any(isinstance(p, GeneAdditionPerturbation) for p in hz)


def test_an_unknown_strain_is_refused() -> None:
    with pytest.raises(KeyError):
        x.genotype_for("not-a-strain")


def test_the_machinery_is_the_castellii_pathway_integrated_at_the_delta_site() -> None:
    machinery = x.rnai_machinery()
    assert [p.perturbed_gene_name for p in machinery] == ["ago1", "dcr1"]
    for p in machinery:
        assert p.is_heterologous is True
        assert p.source_organism == "Saccharomyces castellii"
        assert p.localization == Localization.chromosomal_integration
        assert p.integration_locus == "delta-site"
        assert [g.field for g in p.provenance_gaps] == ["placement"]


# --------------------------------------------------------------------------- #
# Environment + phenotype
# --------------------------------------------------------------------------- #
def test_the_furfural_dose_is_the_sourced_concentration() -> None:
    env = x.environment_for(_row("BAD", "Table 1"))
    pert = env.perturbations[0]
    assert isinstance(pert, SmallMoleculePerturbation)
    assert pert.concentration.value == 0.8
    assert pert.compound.name == "furfural"
    pert2 = x.environment_for(
        _row("siz1Δ", "Table S4 (2.0 g/L furfural)")
    ).perturbations[0]
    assert isinstance(pert2, SmallMoleculePerturbation)
    assert pert2.concentration.value == 2.0


def test_the_control_condition_has_no_environmental_perturbation() -> None:
    env = x.environment_for(_row("BAD", "Table S3"))
    assert env.perturbations == []
    assert env.media == SC


def test_a_numeric_phenotype_carries_a_sample_sd_over_three_replicates() -> None:
    ph = x.phenotype_for(_row("siz1Δ", "Table 1"))
    assert ph.measurement_type == MeasurementType.growth_rate
    assert ph.assay_type == AssayType.liquid_od_growth
    assert ph.environment_response == 0.26
    assert ph.environment_response_uncertainty == 0.00
    assert ph.environment_response_uncertainty_type == UncertaintyType.sample_sd
    assert ph.n_samples == 3
    assert ph.sample_unit == SampleUnit.biological_replicate


def test_a_dash_phenotype_is_a_typed_no_growth_call() -> None:
    ph = x.phenotype_for(_row("BAD", "Table S4 (2.0 g/L furfural)"))
    assert ph.environment_response is None
    assert ph.category == ResponseCategory.severely_reduced
    assert ph.category_label == "-"
    assert [g.field for g in ph.provenance_gaps] == ["environment_response"]


def test_the_reference_has_no_released_growth_rate() -> None:
    env = x.environment_for(_row("HZ848-siz1Δ", "Table 2"))
    ref = x.reference_for(env, _row("HZ848-siz1Δ", "Table 2"), "DS")
    assert ref.genome_reference.strain == "HZ848"
    assert ref.phenotype_reference.environment_response is None
    assert [g.field for g in ref.phenotype_reference.provenance_gaps] == [
        "environment_response"
    ]


def test_background_strain_maps_each_row_to_its_host() -> None:
    assert x.background_strain("BAD") == "BY4741"
    assert x.background_strain("W303a-siz1Δ") == "W303a"
    assert x.background_strain("HZ848") == "HZ848"


# --------------------------------------------------------------------------- #
# The audits (synthetic sources generated from the release)
# --------------------------------------------------------------------------- #
def test_the_audit_passes_on_sources_that_match_the_release(si_docx: str) -> None:
    checked = x.audit_released_rows(_article_md(x.RELEASED_ROWS), si_docx)
    assert checked == len(x.RELEASED_ROWS) == 26


def test_the_article_reader_keys_each_strain_to_its_table() -> None:
    tables = x.read_article_tables(_article_md(x.RELEASED_ROWS))
    assert tables["Table 1"]["BAD"] == "0.15 ± 0.00"
    assert tables["Table 2"]["W303a-siz1Δ"] == "0.30 ± 0.01"
    assert "HZ848" not in tables["Table 1"]


def test_the_si_reader_keys_s4_by_dose_and_strain(si_docx: str) -> None:
    tables = x.read_si_tables(si_docx)
    assert tables["Table S3"]["SIZ1-kd"] == "0.39 ± 0.01"
    assert tables["Table S4"]["2.0 | BAD"] == "-"
    assert tables["Table S4"]["1.2 | GCN4-kd"] == "0.18 ± 0.02"


def test_the_audit_refuses_a_shifted_cell(si_docx: str, tmp_path: Path) -> None:
    bad = _article_md(x.RELEASED_ROWS).replace("| BAD | 0.15", "| BAD | 0.99")
    with pytest.raises(RuntimeError, match="Table 1 / BAD"):
        x.audit_released_rows(bad, si_docx)


def test_the_audit_refuses_a_docx_without_the_no_growth_caption(tmp_path: Path) -> None:
    rows = [r for r in x.RELEASED_ROWS]
    path = tmp_path / "no_caption.docx"
    xml = (
        '<?xml version="1.0"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body></w:body></w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", xml)
    path.write_bytes(buffer.getvalue())
    with pytest.raises(RuntimeError, match="no-growth caption"):
        x.audit_released_rows(_article_md(rows), str(path))


# --------------------------------------------------------------------------- #
# Real-mirror checks (skipped when the mirror is not mounted)
# --------------------------------------------------------------------------- #
def _mirror_root() -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    root = osp.join(data_root, "torchcell-library", x.CITATION_KEY)
    return root if osp.isdir(root) else None


def test_every_paper_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None or not osp.isdir(osp.join(data_root, "torchcell-library")):
        pytest.skip("torchcell-library mirror not mounted")
    library_root = osp.join(data_root, "torchcell-library")
    values = [v for v in vars(x).values() if isinstance(v, SourcedValue)]
    values += list(x.FURFURAL_DOSE.values())
    paper_values = [v for v in values if v.provenance.source_uri == x.PAPER_MD]
    assert len(paper_values) >= 8
    for value in paper_values:
        result = audit_sourced_value(value, library_root)
        assert result.passed, f"{value.value!r}: {result.message}"


def test_every_stored_row_is_cell_exact_in_the_pinned_sources() -> None:
    root = _mirror_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    checked = x.audit_released_rows(
        Path(osp.join(root, "paper.md")).read_text(encoding="utf-8"),
        osp.join(root, "si", "si1.docx"),
    )
    assert checked == len(x.RELEASED_ROWS) == 26


def test_the_mirror_helpers_read_the_recorded_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.literature.manifest import ArtifactRecord, Manifest

    mirror = tmp_path / "torchcell-raw" / x.CITATION_KEY
    (mirror / "si").mkdir(parents=True)
    manifest = Manifest(
        citation_key=x.CITATION_KEY,
        doi=x.DOI,
        title="t",
        files=[
            ArtifactRecord(path=rel, role="paper_ocr", bytes=1, sha256=pin)
            for rel, pin, _ in x.raw_files()
        ],
        created_at="2026-12-07T00:00:00+00:00",
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert x.raw_mirror_dir() == osp.join(str(tmp_path), x.RAW_DIR_REL)
    loaded = x.load_manifest()
    assert x.manifest_sha256(loaded, x.PAPER_MD_REL) == x.PAPER_MD_SHA256
    with pytest.raises(KeyError):
        x.manifest_sha256(loaded, "not/a/path")


def test_process_builds_every_row_from_synthetic_raw(tmp_path: Path) -> None:
    """The byte check is the recorder here (conftest), so a synthetic raw/ builds."""
    root = tmp_path / "build"
    raw = root / "raw"
    raw.mkdir(parents=True)
    (raw / x.PAPER_MD).write_text(_article_md(x.RELEASED_ROWS), encoding="utf-8")
    (raw / x.SI_DOCX).write_bytes(_si_docx_bytes(x.RELEASED_ROWS))
    (raw / x.PDF_FILENAME).write_bytes(b"%PDF-1.4 synthetic")
    ds = x.FurfuralToleranceXiao2014Dataset(root=str(root))
    assert len(ds) == 26
    dropped = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert dropped["kept_records"] == 26 and dropped["dropped_records"] == 0
    # Table S5 fermentation parameters are named as a held-out distinct family.
    assert any("Table S5" in str(rule["items"]) for rule in dropped["rules"])


@pytest.mark.data
def test_the_real_build_stores_twenty_six_records(tmp_path: Path) -> None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None or not osp.isdir(
        osp.join(data_root, "torchcell-raw", x.CITATION_KEY)
    ):
        pytest.skip("torchcell-raw mirror not mounted")
    ds = x.FurfuralToleranceXiao2014Dataset(root=str(tmp_path / "build"))
    assert len(ds) == 26
    phenotypes = [ds[i]["experiment"]["phenotype"] for i in range(len(ds))]
    none_responses = [p for p in phenotypes if p["environment_response"] is None]
    assert len(none_responses) == 3
    assert all(p["category"] == "severely_reduced" for p in none_responses)
    numeric = sorted(
        p["environment_response"]
        for p in phenotypes
        if p["environment_response"] is not None
    )
    assert len(numeric) == 23
    assert numeric[0] == 0.15 and numeric[-1] == 0.39
