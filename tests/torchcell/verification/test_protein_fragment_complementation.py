# tests/torchcell/verification/test_protein_fragment_complementation.py
# [[tests.torchcell.verification.test_protein_fragment_complementation]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_protein_fragment_complementation.py
"""The protein-fragment complementation verifier's levels, each on hand-built records (#1457).

The family's identity rule is the variant SEQUENCE in one library and one assay, so the
levels that matter are one record per (protein, assay, variant), the record's own
sequence on its genotype, the released mutation order agreeing with that sequence, the
stored numbers equal to the released row, and a typed gap wherever the release states
no replicate count. The last tests build a nine-record store from a synthetic Table S6
and run the family runner over it, provenance audits included.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.scerevisiae.faure2022 as f
from torchcell.datamodels.schema import ProteinFragmentComplementationExperiment
from torchcell.verification import protein_fragment_complementation as pfc
from torchcell.verification import runners
from torchcell.verification.report import Level, Provenance
from torchcell.verification.sourced import SourcedValue

WILD_TYPE = "TYVQALFDFDPQ"
SINGLE = "AYVQALFDFDPQ"
DOUBLE = "AAVQALFDFDPQ"


def _record(
    aa_seq: str = WILD_TYPE,
    nham: int = 0,
    pca_type: str = "Binding",
    fitness: float = 0.0,
    **phenotype: Any,
) -> dict[str, Any]:
    """One record shaped like a stored one: the loader's own builders, dumped."""
    library = f.LIBRARIES[("GRB2-SH3", pca_type)]
    row = f.Row(
        protein="GRB2-SH3",
        pca_type=pca_type,
        aa_seq=aa_seq,
        nham_aa=nham,
        is_wt=nham == 0,
        fitness=fitness,
        sigma=0.02,
        growth_rate=0.5,
        growth_rate_sigma=0.01,
    )
    experiment = ProteinFragmentComplementationExperiment(
        dataset_name="ProteinFragmentComplementationFaure2022Dataset",
        genotype=f.genotype(library, aa_seq),
        environment=f.environment(),
        phenotype=f.phenotype(row, library),
    ).model_dump()
    experiment["phenotype"].update(phenotype)
    return {"experiment": experiment}


def _library() -> list[dict[str, Any]]:
    return [
        _record(),
        _record(SINGLE, 1, fitness=-1.5),
        _record(DOUBLE, 2, fitness=-0.3),
    ]


def _released(
    records: list[dict[str, Any]],
) -> dict[pfc.VariantKey, pfc.ReleasedValues]:
    out: dict[pfc.VariantKey, pfc.ReleasedValues] = {}
    for record in records:
        p = record["experiment"]["phenotype"]
        out[pfc.variant_key(record)] = (
            p["pca_score"],
            p["pca_score_uncertainty"],
            p["growth_rate"],
            p["growth_rate_uncertainty"],
            p["variant_hamming_distance"],
        )
    return out


_PROVENANCE = Provenance(source_uri="si/si9.xlsx", citation_key="k", sha256="0" * 64)


# --------------------------------------------------------------------------- #
# identity
# --------------------------------------------------------------------------- #
def test_variant_key_is_protein_assay_and_sequence() -> None:
    assert pfc.variant_key(_record(SINGLE, 1)) == ("GRB2-SH3", "binding_pca", SINGLE)
    assert pfc.variant_key(_record(pca_type="Abundance")) == (
        "GRB2-SH3",
        "abundance_pca",
        WILD_TYPE,
    )


def test_uniqueness_counts_a_repeated_key_and_keeps_the_two_assays_apart() -> None:
    keys = [pfc.variant_key(r) for r in [*_library(), _record(pca_type="Abundance")]]
    result = pfc._l1_variant_uniqueness(keys)
    assert (result.level, result.passed) == (Level.L1, True)
    assert result.details == {"n_records": 4, "n_variants": 4, "duplicates": []}
    repeated = pfc._l1_variant_uniqueness([*keys, keys[1]])
    assert repeated.passed is False
    assert repeated.details["n_variants"] == 4
    assert repeated.details["duplicates"] == [["GRB2-SH3", "binding_pca", SINGLE]]
    assert repeated.message == "1 of 5 records repeat a (protein, assay, variant) key"


# --------------------------------------------------------------------------- #
# L3
# --------------------------------------------------------------------------- #
def test_assay_fields_pass_on_both_assays_and_name_each_break() -> None:
    good = pfc._l3_assay_fields_declared([_record(), _record(pca_type="Abundance")])
    assert good.passed is True
    assert good.details == {
        "n_records": 2,
        "assays": {"binding_pca": 1, "abundance_pca": 1},
        "problems": {},
    }
    bad = pfc._l3_assay_fields_declared(
        [
            _record(score_units=" "),
            _record(reporter_enzyme=""),
            _record(score_scale=None),
            _record(interactor_a=""),
            _record(interactor_b=None),
            _record(pca_type="Abundance", interactor_b="GAB2"),
            _record(growth_rate_units=None),
        ]
    )
    assert bad.passed is False
    assert bad.details["problems"] == {
        "score_units unset": 1,
        "reporter_enzyme unset": 1,
        "score_scale unset": 1,
        "interactor_a unset": 1,
        "interactor_b does not follow the assay": 2,
        "growth_rate_units does not follow growth_rate": 1,
    }
    assert bad.message == "7 of 7 records do not"


def test_the_variant_must_ride_on_exactly_one_perturbation() -> None:
    good = pfc._l3_variant_is_the_genotype(_library())
    assert good.passed is True
    assert good.details["sequence_lengths"] == {12: 3}
    none = _record()
    none["experiment"]["genotype"]["perturbations"][0]["variant"] = None
    two = _record()
    two["experiment"]["genotype"]["perturbations"] *= 2
    bad = pfc._l3_variant_is_the_genotype([_record(), none, two])
    assert bad.passed is False
    assert bad.details["problems"] == [
        {"index": 1, "n_with_variant": 0},
        {"index": 2, "n_with_variant": 2},
    ]


def test_the_released_distance_is_the_distance_from_the_wild_type() -> None:
    records = _library()
    good = pfc._l3_hamming_distance_matches_sequence(lambda: records)
    assert good.passed is True
    assert good.details["by_distance"] == {0: 1, 1: 1, 2: 1}
    assert good.details["n_libraries"] == 1


def test_a_wrong_distance_a_missing_one_and_a_length_change_each_fail() -> None:
    records = [
        _record(),
        _record(SINGLE, 2),
        _record(DOUBLE, 2, variant_hamming_distance=None),
        _record(SINGLE + "A", 1),
    ]
    bad = pfc._l3_hamming_distance_matches_sequence(lambda: records)
    assert bad.passed is False
    assert [p["why"] for p in bad.details["problems"]] == [
        "released 2, sequence gives 1",
        "no released distance",
        "the variant and the wild type differ in length",
    ]
    assert bad.message == "3 of 4 records do not"


def test_a_library_needs_exactly_one_wild_type() -> None:
    none = [_record(SINGLE, 1)]
    two = [_record(), _record(SINGLE, 0)]
    assert pfc._l3_hamming_distance_matches_sequence(lambda: none).details[
        "problems"
    ] == [
        {
            "library": ["GRB2-SH3", "binding_pca"],
            "why": "0 wild-type records in the library",
        }
    ]
    result = pfc._l3_hamming_distance_matches_sequence(lambda: two)
    assert result.passed is False
    assert result.details["problems"][0]["why"] == "2 wild-type records in the library"


def test_an_uncertainty_is_typed_or_gapped_never_silent() -> None:
    gapped = _record(
        pca_score_uncertainty=None,
        pca_score_uncertainty_type=None,
        provenance_gaps=[{"field": "pca_score_uncertainty"}],
    )
    good = pfc._l3_uncertainty_is_typed_or_gapped([_record(), gapped])
    assert good.passed is True
    assert (good.details["n_typed"], good.details["n_gapped"]) == (1, 1)
    bad = pfc._l3_uncertainty_is_typed_or_gapped(
        [
            _record(pca_score_uncertainty_type=None),
            _record(pca_score_uncertainty=None, provenance_gaps=[]),
        ]
    )
    assert bad.passed is False
    assert bad.details["n_silent"] == 2


def test_the_sample_size_is_stated_or_gapped_never_silent() -> None:
    stated = _record(
        n_samples=3, sample_unit="biological_replicate", provenance_gaps=[]
    )
    good = pfc._l3_sample_size_is_stated_or_gapped([_record(), stated])
    assert good.passed is True
    assert (good.details["n_gapped"], good.details["n_stated"]) == (1, 1)
    bad = pfc._l3_sample_size_is_stated_or_gapped(
        [
            _record(provenance_gaps=[]),
            _record(provenance_gaps=[{"field": "n_samples"}]),
            _record(n_samples=3),
        ]
    )
    assert bad.passed is False
    assert bad.details["n_silent"] == 3


# --------------------------------------------------------------------------- #
# L2 against the release
# --------------------------------------------------------------------------- #
def test_released_values_pass_when_the_store_is_the_release() -> None:
    records = _library()
    result = pfc.l2_released_values(records, _released(records))
    assert (result.level, result.passed) == (Level.L2, True)
    assert result.message == (
        "all 3 records equal their released row and all 3 released rows are stored"
    )


def test_released_values_fail_on_drift_an_unlisted_record_and_an_unstored_row() -> None:
    records = _library()
    released = _released(records)
    drift = _record(SINGLE, 1, fitness=-1.4)
    extra = _record("QQVQALFDFDPQ", 2)
    result = pfc.l2_released_values([records[0], drift, extra], released)
    assert result.passed is False
    assert result.details["n_not_in_release"] == 1
    assert result.details["not_in_release"] == [
        ["GRB2-SH3", "binding_pca", "QQVQALFDFDPQ"]
    ]
    assert result.details["n_drifted"] == 1
    assert result.details["drifted"][0]["stored"][0] == -1.4
    assert result.details["drifted"][0]["released"][0] == -1.5
    assert result.details["n_released_not_stored"] == 1
    assert result.message == (
        "1 records are not in the release, 1 differ from it and 1 released rows are "
        "not stored"
    )


# --------------------------------------------------------------------------- #
# the streaming gate
# --------------------------------------------------------------------------- #
def test_the_streaming_gate_passes_a_clean_library() -> None:
    records = _library()
    report = pfc.verify_protein_fragment_complementation_dataset_streaming(
        lambda: records,
        dataset_name="ProteinFragmentComplementationFaure2022Dataset",
        provenance=_PROVENANCE,
        expected_count=3,
    )
    assert report.passed is True
    assert [(r.level, r.name) for r in report.results] == [
        (Level.L0, "structural"),
        (Level.L1, "count"),
        (Level.L1, "variant_uniqueness"),
        (Level.L2, "value_fidelity"),
        (Level.L3, "assay_fields_declared"),
        (Level.L3, "variant_is_the_genotype"),
        (Level.L3, "hamming_distance_matches_sequence"),
        (Level.L3, "uncertainty_is_typed_or_gapped"),
        (Level.L3, "sample_size_is_stated_or_gapped"),
    ]


def test_the_streaming_gate_fails_a_wrong_count_and_skips_keys_without_a_variant() -> (
    None
):
    broken = _record()
    broken["experiment"]["genotype"]["perturbations"][0]["variant"] = None
    records = [*_library(), broken]
    report = pfc.verify_protein_fragment_complementation_dataset_streaming(
        lambda: records,
        dataset_name="ProteinFragmentComplementationFaure2022Dataset",
        provenance=_PROVENANCE,
        expected_count=3,
    )
    assert report.passed is False
    names = [r.name for r in report.results]
    assert "variant_uniqueness" not in names
    assert "hamming_distance_matches_sequence" not in names
    failed = {r.name for r in report.results if not r.passed}
    assert failed == {"count", "variant_is_the_genotype"}


# --------------------------------------------------------------------------- #
# provenance audit of a non-text artifact
# --------------------------------------------------------------------------- #
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_docx(path: Path, paragraphs: list[str]) -> None:
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs)
    with zipfile.ZipFile(path, "w") as book:
        book.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{w}"><w:body>{body}</w:body></w:document>',
        )


def _sourced(path: Path, rel: str, quote: str, sha: str | None = None) -> SourcedValue:
    return SourcedValue(
        value="v",
        provenance=Provenance(
            source_uri=rel, citation_key=f.CITATION_KEY, sha256=sha or _sha(path)
        ),
        quote=quote,
    )


def test_audit_quote_in_text_checks_the_hash_then_the_quote(tmp_path: Path) -> None:
    docx = tmp_path / f.CITATION_KEY / "si" / "si1.docx"
    docx.parent.mkdir(parents=True)
    _write_docx(docx, ["grown at 30 C", "200 ug/mL methotrexate"])
    good = pfc.audit_quote_in_text(
        _sourced(docx, "si/si1.docx", "200 ug/mL methotrexate"),
        tmp_path,
        f.docx_paragraphs,
    )
    assert (good.level, good.name, good.passed) == (Level.L3, "provenance_audit", True)
    assert good.message == "value backed by verbatim quote in si1.docx"
    # A quote that spans two paragraphs is not inside one unit.
    absent = pfc.audit_quote_in_text(
        _sourced(docx, "si/si1.docx", "30 C200 ug/mL"), tmp_path, f.docx_paragraphs
    )
    assert absent.passed is False
    assert absent.details["sha256_ok"] is True
    assert absent.message == "quote no longer found in si1.docx"
    drift = pfc.audit_quote_in_text(
        _sourced(docx, "si/si1.docx", "grown at 30 C", sha="1" * 64),
        tmp_path,
        f.docx_paragraphs,
    )
    assert drift.passed is False
    assert drift.details == {
        "citation_key": f.CITATION_KEY,
        "source": "si/si1.docx",
        "value": "'v'",
        "sha256_ok": False,
        "quote_present": False,
    }
    with pytest.raises(FileNotFoundError, match="source artifact not found"):
        pfc.audit_quote_in_text(
            _sourced(docx, "si/missing.docx", "x"), tmp_path, f.docx_paragraphs
        )


# --------------------------------------------------------------------------- #
# the family runner over a built store
# --------------------------------------------------------------------------- #
SYNTH_ROWS: list[tuple[Any, ...]] = [
    ("GRB2-SH3", "Binding", WILD_TYPE, 0, True, 0.0, 0.02, 0.5, 0.01),
    ("GRB2-SH3", "Binding", SINGLE, 1, "NA", -1.5, 0.08, 0.2, 0.03),
    ("GRB2-SH3", "Binding", DOUBLE, 2, "NA", -0.3, 0.05, 0.4, 0.02),
    ("GRB2-SH3", "Abundance", WILD_TYPE, 0, True, 0.0, 0.03, 0.6, 0.01),
    ("GRB2-SH3", "Abundance", SINGLE, 1, "NA", -2.0, 0.09, 0.1, 0.04),
    ("PSD95-PDZ3", "Binding", "PRRIVIHRGSTG", 0, True, 0.0, 0.04, 0.7, 0.02),
    ("PSD95-PDZ3", "Binding", "ARRIVIHRGSTG", 1, "NA", -0.9, 0.06, 0.3, 0.03),
    ("PSD95-PDZ3", "Abundance", "PRRIVIHRGSTG", 0, True, 0.0, 0.05, 0.8, 0.02),
    ("PSD95-PDZ3", "Abundance", "ARRIVIHRGSTG", 1, "NA", -1.1, 0.07, 0.25, 0.03),
    ("GB1", "Binding", "QYKLILNGKTLK", 0, True, 0.01, 0.018, "NA", "NA"),
]
NAME = "protein_fragment_complementation_faure2022"


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A DATA_ROOT holding a synthetic Table S6, its built store and a library mirror."""
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    mirror = root / "torchcell-raw" / f.CITATION_KEY / "si"
    mirror.mkdir(parents=True)
    workbook = mirror / f.TABLE_S6_NAME
    book = openpyxl.Workbook()
    readme = book.active
    readme.title = f.TABLE_S6_README_SHEET
    readme.append(["sigma", "Fitness standard error"])
    sheet = book.create_sheet(f.TABLE_S6_SHEET)
    sheet.append(list(f.TABLE_S6_COLUMNS))
    for row in SYNTH_ROWS:
        sheet.append(list(row))
    book.save(workbook)
    sha = _sha(workbook)
    monkeypatch.setattr(f, "TABLE_S6_SHA256", sha)
    monkeypatch.setattr(f, "RAW_FILES", {f.TABLE_S6_NAME: sha})
    monkeypatch.setattr(f, "EXPECTED_ROWS", len(SYNTH_ROWS))
    monkeypatch.setattr(f, "EXPECTED_RECORDS", len(SYNTH_ROWS) - 1)
    monkeypatch.setattr(f, "EXPECTED_HELD_OUT_ROWS", 1)
    monkeypatch.setattr(
        f,
        "EXPECTED_BY_LIBRARY",
        {
            ("GRB2-SH3", "Binding"): 3,
            ("GRB2-SH3", "Abundance"): 2,
            ("PSD95-PDZ3", "Binding"): 2,
            ("PSD95-PDZ3", "Abundance"): 2,
        },
    )
    f.ProteinFragmentComplementationFaure2022Dataset(root=str(root / "store"))

    library = root / "torchcell-library" / f.CITATION_KEY
    (library / "si").mkdir(parents=True)
    paper = library / "paper.md"
    paper.write_text("Saccharomyces cerevisiae BY4742\n", encoding="utf-8")
    docx = library / "si" / "si1.docx"
    _write_docx(docx, ["200 ug/mL methotrexate"])
    readme_book = library / "si" / f.TABLE_S6_NAME
    readme_book.write_bytes(workbook.read_bytes())
    monkeypatch.setattr(
        f,
        "SOURCED_VALUES",
        {
            "strain": _sourced(paper, "paper.md", "cerevisiae BY4742"),
            "drug": _sourced(docx, "si/si1.docx", "200 ug/mL methotrexate"),
            "error": _sourced(readme_book, f.TABLE_S6_REL, "Fitness standard error"),
        },
    )
    spec = dict(runners.PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS[NAME])
    spec["root"] = "store"
    spec["expected_count"] = 9
    monkeypatch.setitem(runners.PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS, NAME, spec)
    return root


def test_the_family_runner_passes_the_built_store_and_audits_each_artifact(
    built: Path,
) -> None:
    """L2 re-reads the store's own ``raw/``; the three audits read md, docx and xlsx."""
    report = runners.verify_protein_fragment_complementation_dataset(NAME, str(built))
    assert report.passed is True
    assert report.dataset_name == "ProteinFragmentComplementationFaure2022Dataset"
    by_name = {r.name: r for r in report.results}
    assert by_name["count"].passed is True
    assert by_name["released_values"].details["n_records"] == 9
    assert by_name["released_values"].details["n_released"] == 9
    assert by_name["hamming_distance_matches_sequence"].details["by_distance"] == {
        0: 4,
        1: 4,
        2: 1,
    }
    audits = [r for r in report.results if r.name == "provenance_audit"]
    assert [a.details["source"] for a in audits] == [
        "paper.md",
        "si/si1.docx",
        f.TABLE_S6_REL,
    ]
    assert all(a.passed for a in audits)


def test_the_family_runner_fails_a_store_with_the_wrong_count(
    built: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = dict(runners.PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS[NAME])
    spec["expected_count"] = 10
    monkeypatch.setitem(runners.PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS, NAME, spec)
    report = runners.verify_protein_fragment_complementation_dataset(
        NAME, str(built), abs_root=str(built / "store")
    )
    assert report.passed is False
    assert [r.name for r in report.results if not r.passed] == ["count"]


def test_run_writes_the_report_beside_the_store(
    built: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert runners.run_protein_fragment_complementation(str(built)) is True
    reports = list((built / "store" / "preprocess").glob("*verification*"))
    assert len(reports) == 1
    assert "ProteinFragmentComplementationFaure2022Dataset" in capsys.readouterr().out
