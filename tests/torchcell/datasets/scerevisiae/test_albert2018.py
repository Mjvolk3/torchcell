# tests/torchcell/datasets/scerevisiae/test_albert2018.py
# [[tests.torchcell.datasets.scerevisiae.test_albert2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_albert2018.py
"""Albert 2018 loader built end to end on a synthetic three-segregant release.

The synthetic release has the shape of the three eLife source-data files: a zip of one
tab-separated expression member whose header row has no label over the row names, a
covariates workbook, and a zip of one tab-separated genotype member. Released
expression values are chosen so ``2 ** x - 0.5`` is exact (``-1 -> 0``, ``0 -> 0.5``,
``1 -> 1.5``, ``2 -> 3.5``, ``3 -> 7.5``). The mirror-backed tests (``--data``,
``--slow``) pin the real release: 1,012 segregants, 5,720 transcripts, 42,052 markers.
"""

from __future__ import annotations

import hashlib
import math
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import pytest

from tests.torchcell.datasets.scerevisiae._boocock2025_release import (
    _S288C_SHA,
    _TAR_SHA,
    _genome,
    _raw_records,
    _write_genomes_tier,
)
from torchcell.datamodels.identity import media_identity
from torchcell.datamodels.media import SM
from torchcell.datamodels.schema import (
    HaplotypeBlock,
    SegregantRNASeqExpressionExperiment,
    SegregantRNASeqExpressionExperimentReference,
)
from torchcell.datasets.scerevisiae import albert2018 as m
from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs
from torchcell.literature.manifest import ROLE_RAW_DATA, ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason

_TRANSCRIPTS = ["YAL062W", "YKL001C", "Q0140"]
_SAMPLES = [
    "A01_01-A01-A1-BYxRM_eQTL_10-H6",
    "A01_02-A01-A2-BYxRM_eQTL_11-F3",
    "A01_03-A01-A3-BYxRM_eQTL_11-B2",
]
_RELEASED = [["1", "-1", "3"], ["2", "0", "-1"], ["0", "1", "2"]]
_TPM = [[1.5, 0.0, 7.5], [3.5, 0.5, 0.0], [0.5, 1.5, 3.5]]
_MARKERS = ["chrI:100_A/T", "chrI:200_C/G", "chrI:300_GA/G", "chrIII:150_A/G"]
_SEGREGANTS = ["A01_01", "A01_02", "A01_03"]
_CALLS = [["1", "1", "-1", "-1"], ["-1", "-1", "-1", "1"], ["1", "1", "1", "1"]]
_COVARIATES = [
    ("A01_01-BYxRM_eQTL_10", 10, 0.2),
    ("A01_02-BYxRM_eQTL_11", 11, 0.255),
    ("A01_03-BYxRM_eQTL_11", 11, 0.328),
]


def _table(header: list[str], labels: list[str], rows: list[list[str]]) -> str:
    lines = ["\t".join(header)]
    lines += ["\t".join([label, *row]) for label, row in zip(labels, rows)]
    return "\n".join(lines) + "\n"


def _write_zip(path: Path, member: str, text: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, text)


def _write_covariates(
    path: Path,
    rows: list[tuple[str, int, float]],
    header: tuple[str, ...] = m.COVARIATES_HEADER,
) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = m.COVARIATES_SHEET
    sheet.append(list(header))
    for row in rows:
        sheet.append(list(row))
    workbook.save(path)


def _write_raw(
    raw: Path,
    *,
    transcripts: list[str] = _TRANSCRIPTS,
    samples: list[str] = _SAMPLES,
    released: list[list[str]] = _RELEASED,
    markers: list[str] = _MARKERS,
    segregants: list[str] = _SEGREGANTS,
    calls: list[list[str]] = _CALLS,
    covariates: list[tuple[str, int, float]] = _COVARIATES,
) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    _write_zip(
        raw / m.EXPRESSION_FILENAME,
        m.EXPRESSION_MEMBER,
        _table(transcripts, samples, released),
    )
    _write_zip(
        raw / m.GENOTYPES_FILENAME,
        m.GENOTYPES_MEMBER,
        _table(markers, segregants, calls),
    )
    _write_covariates(raw / m.COVARIATES_FILENAME, covariates)


def _shape(monkeypatch: pytest.MonkeyPatch, n: int = 3, t: int = 3, k: int = 4) -> None:
    monkeypatch.setattr(m, "N_SEGREGANTS", n)
    monkeypatch.setattr(m, "N_TRANSCRIPTS", t)
    monkeypatch.setattr(m, "N_MARKERS", k)
    monkeypatch.setattr(m, "EXPECTED_RECORDS", n)


def _build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **raw: object
) -> m.SegregantRNASeqAlbert2018Dataset:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_genomes_tier(data_root)
    root = tmp_path / "albert2018"
    _write_raw(root / "raw", **raw)  # type: ignore[arg-type]
    return m.SegregantRNASeqAlbert2018Dataset(root=str(root), genome=_genome())


@pytest.fixture
def dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> m.SegregantRNASeqAlbert2018Dataset:
    _shape(monkeypatch)
    return _build(tmp_path, monkeypatch)


def _exp(
    dataset: m.SegregantRNASeqAlbert2018Dataset, i: int
) -> SegregantRNASeqExpressionExperiment:
    return SegregantRNASeqExpressionExperiment.model_validate(dataset[i]["experiment"])


def _block(chrom: str, start: int, end: int, parent: int, n: int) -> HaplotypeBlock:
    return HaplotypeBlock(
        chromosome=chrom,
        start=start,
        end=end,
        parent=parent,  # type: ignore[arg-type]
        posterior=1.0,
        n_markers=n,
    )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def test_one_record_per_released_segregant_in_release_order(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
) -> None:
    assert len(dataset) == 3
    assert dataset.experiment_class is SegregantRNASeqExpressionExperiment
    assert dataset.reference_class is SegregantRNASeqExpressionExperimentReference
    experiments = [_exp(dataset, i) for i in range(3)]
    assert [e.genotype.segregant_id for e in experiments] == _SEGREGANTS
    assert {e.experiment_type for e in experiments} == {"segregant_rnaseq_expression"}
    assert {e.dataset_name for e in experiments} == {"SegregantRNASeqAlbert2018Dataset"}
    assert dataset[0]["publication"]["doi"] == "10.7554/eLife.35471"


def test_phenotype_is_tpm_inverted_from_the_released_logarithm(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
) -> None:
    for i, tpm in enumerate(_TPM):
        phenotype = _exp(dataset, i).phenotype
        assert dict(phenotype.expression_tpm) == dict(zip(_TRANSCRIPTS, tpm))
        assert phenotype.expression_count is None
        assert phenotype.measurement_type == (
            "rnaseq_tpm_from_released_log2_tpm_plus_half"
        )
        assert phenotype.n_mapped_reads is None
        assert phenotype.replicate_id is None
        assert phenotype.provenance_gaps == [m.COUNT_GAP]
    assert m.COUNT_GAP.field == "expression_count"
    assert m.COUNT_GAP.reason is ProvenanceGapReason.not_reported_by_primary
    assert m.COUNT_GAP.looked_in is not None
    assert m.COUNT_GAP.looked_in.sha256 == m.EXPRESSION_SHA256


def test_genotype_is_the_released_hard_call_run_length_encoded(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
) -> None:
    """Released -1 is parent 1 (BY), released 1 is parent 2 (RM)."""
    expected = [
        [_block("chrI", 100, 200, 2, 2), _block("chrI", 300, 300, 1, 1)]
        + [_block("chrIII", 150, 150, 1, 1)],
        [_block("chrI", 100, 300, 1, 3), _block("chrIII", 150, 150, 2, 1)],
        [_block("chrI", 100, 300, 2, 3), _block("chrIII", 150, 150, 2, 1)],
    ]
    for i, blocks in enumerate(expected):
        genotype = _exp(dataset, i).genotype
        assert genotype.blocks == blocks
        assert genotype.cross == "BYxRM"
        assert genotype.call_method == m.CALL_METHOD
        assert genotype.marker_matrix_sha256 == m.GENOTYPES_SHA256


def test_parents_are_by_on_s288c_and_rm_on_its_1011_member(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
) -> None:
    genotype = _exp(dataset, 0).genotype
    by, rm = genotype.parent_1, genotype.parent_2
    assert (by.name, by.peter_strain_id, by.assembly_ref.sha256) == (
        "BY",
        None,
        _S288C_SHA,
    )
    assert by.engineered_background == (
        "MATa; derived from a cross between BY4716 and BY4700"
    )
    assert (rm.name, rm.peter_strain_id, rm.assembly_ref.sha256) == (
        "RM",
        "AAA",
        _TAR_SHA,
    )
    assert rm.assembly_ref.member == "GENOMES_ASSEMBLED/AAA_6.re.fa"
    assert rm.engineered_background == (
        "MATa hoD::hphMX4 flo8D::natMX4 AMN1-BY; derived from RM11-1a"
    )


def test_environment_is_liquid_ynb_glucose_at_30(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
) -> None:
    environment = _exp(dataset, 1).environment
    assert media_identity(environment.media) == media_identity(SM)
    assert environment.media.components == SM.components
    assert environment.media.name == SM.name
    assert environment.media.provenance[-1] == m.SOURCED["medium"]
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.aerobicity == "aerobic"
    assert environment.perturbations == []


def test_reference_is_the_panel_mean_tpm(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
) -> None:
    reference = SegregantRNASeqExpressionExperimentReference.model_validate(
        dataset[2]["reference"]
    )
    assert dict(reference.phenotype_reference.expression_tpm) == {
        "YAL062W": 5.5 / 3,
        "YKL001C": 2.0 / 3,
        "Q0140": 11.0 / 3,
    }
    assert reference.phenotype_reference.expression_count is None
    assert reference.phenotype_reference.provenance_gaps == [m.COUNT_GAP]
    assert reference.genome_reference.strain == "S288C"
    assert reference.environment_reference == _exp(dataset, 2).environment
    assert reference.experiment_reference_type == "segregant_rnaseq_expression"


def test_side_files_keep_the_released_labels_and_covariates(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
) -> None:
    index = pd.read_csv(Path(dataset.preprocess_dir) / "data.csv")
    assert index.to_dict("records") == [
        {
            "segregant_id": segregant,
            "expression_sample": sample,
            "covariate_sample": covariate[0],
            "batch": covariate[1],
            "OD_covariate": covariate[2],
            "n_blocks": n_blocks,
        }
        for segregant, sample, covariate, n_blocks in zip(
            _SEGREGANTS, _SAMPLES, _COVARIATES, [3, 2, 2]
        )
    ]
    # chrI markers span 100..300 and chrIII 150..150; the stub genome's YAL002W
    # (chrI 400..500) and YDL001W (chrIV) lie outside.
    assert sorted(dataset.gene_set) == ["YAL001C", "YCL001W"]
    assert dataset.marker_spans() == {"chrI": (100, 300), "chrIII": (150, 150)}


def test_genotype_is_stored_inline_and_the_reference_interned(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
) -> None:
    raw = _raw_records(dataset.root)
    assert len(raw) == 3
    assert all("$ref" in record["reference"] for record in raw)
    assert all("blocks" in record["experiment"]["genotype"] for record in raw)


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #
def test_the_build_refuses_a_release_of_another_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shape(monkeypatch, n=4)
    with pytest.raises(ValueError) as err:
        _build(tmp_path, monkeypatch)
    assert str(err.value) == (
        "release holds (segregants, transcripts, markers) = (3, 3, 4), "
        "expected (4, 3, 4)"
    )


def test_the_build_refuses_a_wrong_record_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shape(monkeypatch)
    monkeypatch.setattr(m, "EXPECTED_RECORDS", 5)
    with pytest.raises(ValueError, match="wrote 3 records, expected 5"):
        _build(tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        (
            {"segregants": ["A01_01", "A01_03", "A01_02"]},
            "rows disagree: expression 'A01_02-A01-A2-BYxRM_eQTL_11-F3', genotype "
            "'A01_03', covariate 'A01_02-BYxRM_eQTL_11' (batch 11)",
        ),
        (
            {"covariates": [_COVARIATES[0], ("A01_02-BYxRM_eQTL_11", 12, 0.255)]},
            "3 expression rows, 3 genotype rows, 2 covariate rows",
        ),
        (
            {
                "covariates": [
                    _COVARIATES[0],
                    ("A01_02-BYxRM_eQTL_11", 12, 0.255),
                    _COVARIATES[2],
                ]
            },
            "rows disagree: expression 'A01_02-A01-A2-BYxRM_eQTL_11-F3', genotype "
            "'A01_02', covariate 'A01_02-BYxRM_eQTL_11' (batch 12)",
        ),
        (
            {"samples": ["A01_01", *_SAMPLES[1:]]},
            "unexpected sample label 'A01_01'/'A01_01-BYxRM_eQTL_10'",
        ),
        (
            {"calls": [["1", "0", "-1", "-1"], *_CALLS[1:]]},
            "genotype release holds a call outside {-1, 1}",
        ),
        (
            {"markers": ["chrI:200_C/G", "chrI:100_A/T", *_MARKERS[2:]]},
            "genotype markers are not in strict chromosome/position order",
        ),
        (
            {"markers": ["chrI_100_A_T_1", *_MARKERS[1:]]},
            "marker 'chrI_100_A_T_1' is not chr:pos_ref/alt",
        ),
        (
            {"released": [["1", "-1.5", "3"], *_RELEASED[1:]]},
            "released log2(TPM + 0.5) value -1.5 is not a TPM",
        ),
        (
            {"released": [["1", "nan", "3"], *_RELEASED[1:]]},
            "released log2(TPM + 0.5) value nan is not a TPM",
        ),
        (
            {"released": [["19", "19", "3"], *_RELEASED[1:]]},
            "A01_01-A01-A1-BYxRM_eQTL_10-H6: TPM sums to 1048582.5, over one "
            "million; the released values are not log2(TPM + 0.5)",
        ),
        (
            {"released": [["1", "-1"], *_RELEASED[1:]]},
            "expression row 0: 2 values for 3 transcripts",
        ),
        (
            {"calls": [["1", "1", "-1"], *_CALLS[1:]]},
            "genotype row 0: 3 calls for 4 markers",
        ),
        (
            {"transcripts": ["YAL062W", "YAL062W", "Q0140"]},
            "expression transcripts: repeated names in the release",
        ),
        (
            {"segregants": ["A01_01", "A01_01", "A01_03"]},
            "genotype segregants: repeated names in the release",
        ),
    ],
)
def test_the_build_refuses_a_release_it_cannot_state(
    override: dict[str, object],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _shape(monkeypatch)
    with pytest.raises(ValueError) as err:
        _build(tmp_path, monkeypatch, **override)
    assert str(err.value) == message


def test_readers_refuse_an_unexpected_member_or_header(tmp_path: Path) -> None:
    archive = tmp_path / "other.zip"
    _write_zip(archive, "other.txt", "x\n")
    with pytest.raises(ValueError, match=r"members \['other.txt'\]"):
        m.read_expression(archive)
    workbook = tmp_path / "covariates.xlsx"
    _write_covariates(workbook, _COVARIATES, header=("segregant", "batch", "OD"))
    with pytest.raises(ValueError, match="covariate columns"):
        m.read_covariates(workbook)


def test_a_missing_genome_and_a_missing_peter_id_are_refused(
    dataset: m.SegregantRNASeqAlbert2018Dataset, tmp_path: Path
) -> None:
    dataset.genome = None
    with pytest.raises(RuntimeError, match="requires a genome"):
        dataset.compute_gene_set()
    with pytest.raises(NotImplementedError):
        dataset.extract_systematic_gene_names({})
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    refs = ParentAssemblyRefs.from_tier(os.environ["DATA_ROOT"])
    with pytest.raises(RuntimeError, match="Peter id AAA is not in"):
        m.build_parents(refs.model_copy(update={"index": {}}))


# --------------------------------------------------------------------------- #
# The released quantity
# --------------------------------------------------------------------------- #
def test_tpm_inversion_is_exact_on_dyadic_values_and_round_trips() -> None:
    assert [m.tpm_from_released(x) for x in (-1.0, 0.0, 1.0, 2.0, 3.0)] == [
        0.0,
        0.5,
        1.5,
        3.5,
        7.5,
    ]
    # A01_01 / YAL062W of the real release.
    tpm = m.tpm_from_released(4.87132798215739)
    assert tpm == 2.0**4.87132798215739 - 0.5
    assert tpm == pytest.approx(28.769536241345715, rel=0, abs=1e-12)
    assert abs(m.released_from_tpm(tpm) - 4.87132798215739) <= 2.3e-16
    assert m.released_from_tpm(0.0) == -1.0


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def test_every_module_quote_is_verbatim_in_the_mirrored_paper() -> None:
    """The quotes are substrings of the bytes ``PAPER_MD_SHA256`` pins (skipped when
    the library mirror is not mounted).
    """
    path = Path(os.environ["DATA_ROOT"]) / m.LIBRARY_DIR_REL / "paper.md"
    if not path.exists():
        pytest.skip("library mirror not mounted")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == m.PAPER_MD_SHA256
    text = path.read_text(encoding="utf-8")
    assert [key for key, sv in m.SOURCED.items() if sv.quote not in text] == []
    assert len(m.sourced_values()) == (
        len(m.SOURCED)
        + len(m.MEDIUM.provenance)
        + sum(len(c.provenance) for c in m.MEDIUM.components)
    )
    assert m.SOURCED["medium"] in m.sourced_values()


def test_download_links_the_three_files_from_the_verified_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shape(monkeypatch)
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_genomes_tier(data_root)
    mirror = m.raw_mirror_dir(str(data_root))
    _write_raw(mirror / "data")
    records = []
    for prefix in ("EXPRESSION", "COVARIATES", "GENOTYPES"):
        rel = getattr(m, f"{prefix}_REL")
        digest = hashlib.sha256((mirror / rel).read_bytes()).hexdigest()
        monkeypatch.setattr(m, f"{prefix}_SHA256", digest)
        records.append(
            ArtifactRecord(
                path=rel,
                role=ROLE_RAW_DATA,
                bytes=(mirror / rel).stat().st_size,
                sha256=digest,
            )
        )
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=m.CITATION_KEY, files=records, provenance_complete=True
        ).model_dump_json()
    )
    dataset = m.SegregantRNASeqAlbert2018Dataset(
        root=str(tmp_path / "albert2018"), genome=_genome()
    )
    raw = Path(dataset.raw_dir)
    assert sorted(p.name for p in raw.iterdir()) == sorted(dataset.raw_file_names)
    assert all(
        (raw / name).resolve() == (mirror / "data" / name).resolve()
        for name in dataset.raw_file_names
    )
    assert len(dataset) == 3
    assert _exp(dataset, 0).genotype.marker_matrix_sha256 == m.GENOTYPES_SHA256
    with pytest.raises(KeyError, match="is not in the raw-mirror manifest"):
        m.manifest_sha256(m.load_manifest(str(data_root)), "data/absent.zip")


# --------------------------------------------------------------------------- #
# The real release
# --------------------------------------------------------------------------- #
def _mirror() -> Path:
    mirror = m.raw_mirror_dir(os.environ["DATA_ROOT"])
    if not (mirror / m.EXPRESSION_REL).exists():
        pytest.skip("raw mirror not mounted")
    return mirror


@pytest.mark.data
def test_the_released_files_hold_1012_segregants_5720_transcripts_42052_markers() -> (
    None
):
    """Counts and named cells of the three pinned files, and their row alignment."""
    mirror = _mirror()
    for prefix in ("EXPRESSION", "COVARIATES", "GENOTYPES"):
        path = mirror / getattr(m, f"{prefix}_REL")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == getattr(
            m, f"{prefix}_SHA256"
        )
    expression = m.read_expression(mirror / m.EXPRESSION_REL)
    genotypes = m.read_genotypes(mirror / m.GENOTYPES_REL)
    covariates = m.read_covariates(mirror / m.COVARIATES_REL)
    m.align_samples(expression, genotypes, covariates)
    assert expression.values.shape == (1012, 5720)
    assert genotypes.calls.shape == (1012, 42052)
    assert len(covariates) == 1012
    assert (m.N_SEGREGANTS, m.N_TRANSCRIPTS, m.N_MARKERS) == (1012, 5720, 42052)

    assert expression.samples[0] == "A01_01-A01-A1-BYxRM_eQTL_10-H6"
    assert expression.samples[-1] == "A11_96-A11-H12-BYxRM_eQTL_13-C7"
    assert expression.transcripts[:2] == ["YAL062W", "YAL061W"]
    assert expression.transcripts[-2:] == ["Q0130", "Q0140"]
    assert expression.values[0, :2].tolist() == [4.87132798215739, 4.43878005123448]
    assert expression.values[-1, -1] == 1.15248688109992
    assert float(expression.values.min()) == -1.0
    assert int((expression.values == -1.0).sum()) == 39079
    assert not np.isnan(expression.values).any()

    assert (genotypes.segregants[0], genotypes.segregants[-1]) == ("A01_01", "A11_96")
    first, last = genotypes.markers[0], genotypes.markers[-1]
    assert (first.chromosome, first.position, first.ref, first.alt) == (
        "chrI",
        33040,
        "A",
        "G",
    )
    assert (last.chromosome, last.position) == ("chrXVI", 929870)
    assert genotypes.calls[0, :3].tolist() == [1, 1, 1]
    assert genotypes.calls[1, :3].tolist() == [-1, -1, -1]
    assert int((genotypes.calls == -1).sum()) == 21111423
    assert int((genotypes.calls == 1).sum()) == 21445201
    # The paper's 11,530 "unique markers" are the distinct columns of this matrix.
    assert np.unique(genotypes.calls, axis=1).shape[1] == 11530

    assert covariates[0] == m.Covariate(
        sample="A01_01-BYxRM_eQTL_10", batch=10, od_covariate=0.2
    )
    assert covariates[-1] == m.Covariate(
        sample="A11_96-BYxRM_eQTL_13", batch=13, od_covariate=0.351
    )
    assert len({c.batch for c in covariates}) == 13

    tpm = m.SegregantRNASeqAlbert2018Dataset.tpm_matrix(expression)
    assert tpm[0, 0] == 2.0**4.87132798215739 - 0.5
    assert float(tpm.min()) == 0.0
    assert int((tpm == 0.0).sum()) == 39079
    totals = tpm.sum(axis=1)
    assert 990_000 < float(totals.min()) and float(totals.max()) < 1_000_000
    worst = float(np.abs(np.log2(tpm + 0.5) - expression.values).max())
    assert worst <= 2.3e-16


# --------------------------------------------------------------------------- #
# Verification (the RNA-seq family gate, keyed on the segregant)
# --------------------------------------------------------------------------- #
def _verify(
    dataset: m.SegregantRNASeqAlbert2018Dataset,
    monkeypatch: pytest.MonkeyPatch,
    expected_count: int,
) -> dict[str, Any]:
    from torchcell.verification import runners

    monkeypatch.setattr(runners, "_sgd_gene_set", lambda root: set(_TRANSCRIPTS))
    monkeypatch.setitem(
        runners.RNASEQ_DATASETS["segregant_rnaseq_albert2018"],
        "expected_count",
        expected_count,
    )
    dataset.close_lmdb()
    report = m.verify_build(str(dataset.root), data_root=os.environ["DATA_ROOT"])
    return {r.name: r for r in report.results}


def test_verify_build_passes_the_rnaseq_family_gate_keyed_on_the_segregant(
    dataset: m.SegregantRNASeqAlbert2018Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A segregant has no perturbations, so the strain is its ``segregant_id``."""
    results = _verify(dataset, monkeypatch, 3)
    assert list(results) == [
        "structural",
        "count",
        "strain_uniqueness",
        "tpm_value_fidelity",
        "count_value_fidelity",
        "measurement_type_consistent",
        "reference_finite",
        "gene_containment_sgd",
    ]
    assert [name for name, r in results.items() if not r.passed] == []
    assert results["strain_uniqueness"].details == {
        "n_records": 3,
        "n_strains": 3,
        "n_duplicated": 0,
        "n_missing": 0,
    }
    # 3 segregants x 3 transcripts; no read counts are released (typed gap)
    assert results["tpm_value_fidelity"].details["n_values"] == 9
    assert results["count_value_fidelity"].details == {"n_values": 0, "n_bad": 0}
    assert results["measurement_type_consistent"].details == {
        "measurement_types": [m.MEASUREMENT_TYPE]
    }
    assert results["gene_containment_sgd"].details["n_measured"] == 3


def test_verify_build_fails_the_count_against_the_registry_oracle(
    dataset: m.SegregantRNASeqAlbert2018Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registry pins the released 1,012 rows; a 3-record store fails L1 count."""
    from torchcell.verification import runners

    spec = runners.RNASEQ_DATASETS["segregant_rnaseq_albert2018"]
    assert spec["expected_count"] == 1012
    assert spec["provenance"].sha256 == m.EXPRESSION_SHA256
    assert spec["provenance"].citation_key == m.CITATION_KEY
    results = _verify(dataset, monkeypatch, 1012)
    assert [name for name, r in results.items() if not r.passed] == ["count"]


@pytest.mark.slow
def test_the_real_build_stores_one_record_per_released_segregant(
    tmp_path: Path,
) -> None:
    """1,012 released rows, 1,012 stored records, no difference."""
    import os.path as osp

    from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome

    _mirror()
    data_root = os.environ["DATA_ROOT"]
    genome = SCerevisiaeGenome(
        genome_root=osp.join(data_root, "data/sgd/genome"),
        go_root=osp.join(data_root, "data/go"),
        overwrite=False,
    )
    dataset = m.SegregantRNASeqAlbert2018Dataset(
        root=str(tmp_path / "albert2018"), genome=genome
    )
    assert len(dataset) == 1012
    index = pd.read_csv(Path(dataset.preprocess_dir) / "data.csv")
    assert len(index) == 1012
    assert index["segregant_id"].is_unique
    assert int(index["n_blocks"].sum()) == 73835
    assert (int(index["n_blocks"].min()), int(index["n_blocks"].max())) == (46, 118)

    first = _exp(dataset, 0)
    assert first.genotype.segregant_id == "A01_01"
    assert len(first.genotype.blocks) == 77
    assert first.genotype.blocks[0] == _block("chrI", 33040, 69822, 2, 278)
    assert sum(b.n_markers for b in first.genotype.blocks) == 42052
    assert len(first.phenotype.expression_tpm) == 5720
    assert first.phenotype.expression_tpm["YAL062W"] == 2.0**4.87132798215739 - 0.5
    assert math.log2(first.phenotype.expression_tpm["YAL061W"] + 0.5) == (
        pytest.approx(4.43878005123448, rel=0, abs=2.3e-16)
    )
    last = _exp(dataset, 1011)
    assert last.genotype.segregant_id == "A11_96"
    assert len(last.genotype.blocks) == 64
    assert last.phenotype.expression_tpm["Q0140"] == 2.0**1.15248688109992 - 0.5
    assert len(dataset.gene_set) == 6308
