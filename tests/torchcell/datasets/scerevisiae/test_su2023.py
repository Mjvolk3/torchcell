# tests/torchcell/datasets/scerevisiae/test_su2023.py
# [[tests.torchcell.datasets.scerevisiae.test_su2023]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_su2023.py
"""Su 2023 (GEO GSE201387): the readers, the treatment media and a hermetic build.

Hermetic tests write a seven-library release (TPM matrix, count archive and the two
per-platform series matrices) in ``tmp_path``; ``data`` tests read the mirrored
release, the paper OCR and, when built, the dev stores.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import os.path as osp
import tarfile
from collections import Counter
from pathlib import Path

import pytest

from torchcell.data import Organism
from torchcell.data.experiment_dataset import file_sha256
from torchcell.datamodels.schema import (
    ComponentDefinition,
    MediaComponentRole,
    RNASeqExpressionExperiment,
    RNASeqExpressionExperimentReference,
)
from torchcell.datasets.scerevisiae import su2023 as m
from torchcell.verification.runners import load_records
from torchcell.verification.sourced import ProvenanceGapReason

FEATURES = ["ERCC-00002", "Q0020", "YAL001C"]
#: (library, GSM, treatment, sample type, platform, TPM per feature, count per feature)
LIBRARIES: list[tuple[str, str, str, str, str, list[float], list[int]]] = [
    ("C1", "GSM1", "isotonic", "single-cell", "GPL13821", [1.0, 0.0, 10.5], [3, 0, 7]),
    ("C2", "GSM2", "isotonic", "single-cell", "GPL17342", [3.0, 2.0, 0.0], [9, 4, 0]),
    ("C3", "GSM3", "GS", "single-cell", "GPL13821", [0.0, 0.0, 4.25], [0, 0, 2]),
    ("C4", "GSM4", "AAS", "single-cell", "GPL17342", [5.0, 1.0, 2.0], [8, 1, 1]),
    ("C5", "GSM5", "hypotonic", "single-cell", "GPL17342", [7.0, 0.5, 0.25], [6, 1, 1]),
    ("B1", "GSM6", "AAS", "bulk", "GPL13821", [100.0, 0.0, 20.0], [50, 0, 11]),
    ("B2", "GSM7", "AAS", "bulk", "GPL17342", [300.0, 4.0, 40.0], [70, 2, 21]),
]
INSTRUMENT = {"GPL13821": "Illumina HiSeq 2000", "GPL17342": "Illumina HiSeq 2500"}
SUMMARY = {
    "no_feature": "12",
    "ambiguous": "3",
    "too_low_aQual": "NA",
    "not_aligned": "0",
    "alignment_not_unique": "44",
}
GROUPS = {
    ("single-cell", "isotonic"): 2,
    ("single-cell", "GS"): 1,
    ("single-cell", "AAS"): 1,
    ("single-cell", "hypotonic"): 1,
    ("bulk", "AAS"): 2,
}


def write_tpm(path: Path, lines: list[str] | None = None) -> Path:
    if lines is None:
        lines = ["\t".join(lib[0] for lib in LIBRARIES)]
        for i, feature in enumerate(FEATURES):
            lines.append("\t".join([feature, *(str(lib[5][i]) for lib in LIBRARIES)]))
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def write_matrix(path: Path, platform: str, *, title_treatment: str = "") -> Path:
    libs = [lib for lib in LIBRARIES if lib[4] == platform]

    def row(key: str, cells: list[str]) -> str:
        return "\t".join([key, *(f'"{c}"' for c in cells)])

    lines = [
        '!Series_title\t"Gene expression profile of yeast cells under stress"',
        row(
            "!Sample_title",
            [f"{lib[0]} {title_treatment or lib[2]} {lib[3]}" for lib in libs],
        ),
        row("!Sample_geo_accession", [lib[1] for lib in libs]),
        row("!Sample_characteristics_ch1", [f"treatment: {lib[2]}" for lib in libs]),
        row("!Sample_characteristics_ch1", ["strain: s288c" for _ in libs]),
        row("!Sample_characteristics_ch1", [f"sample type: {lib[3]}" for lib in libs]),
        row("!Sample_platform_id", [platform for _ in libs]),
        row("!Sample_instrument_model", [INSTRUMENT[platform] for _ in libs]),
        "!series_matrix_table_begin",
    ]
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def count_member(
    counts: list[int],
    *,
    features: list[str] | None = None,
    summary: dict[str, str] | None = None,
) -> bytes:
    rows = [f"{f}\t{c}" for f, c in zip(features or FEATURES, counts, strict=True)]
    rows += [f"{k}\t{v}" for k, v in (SUMMARY if summary is None else summary).items()]
    return gzip.compress(("\n".join(rows) + "\n").encode())


def write_counts(path: Path, members: dict[str, bytes] | None = None) -> Path:
    if members is None:
        members = {
            f"{lib[1]}_{lib[0]}{m.COUNT_MEMBER_SUFFIX}": count_member(lib[6])
            for lib in LIBRARIES
        }
    with tarfile.open(path, "w") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return path


def write_release(raw: Path) -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    write_tpm(raw / m.TPM_FILENAME)
    write_counts(raw / m.COUNTS_FILENAME)
    write_matrix(raw / m.MATRIX_GPL13821_FILENAME, "GPL13821")
    write_matrix(raw / m.MATRIX_GPL17342_FILENAME, "GPL17342")
    return raw


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def test_readers_parse_the_release(tmp_path: Path) -> None:
    release = m.read_release(write_release(tmp_path))
    assert [lib.name for lib in release.libraries] == [
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "B1",
        "B2",
    ]
    assert release.libraries[0] == m.Library(
        name="C1",
        gsm="GSM1",
        treatment="isotonic",
        sample_type="single-cell",
        platform="GPL13821",
        instrument="Illumina HiSeq 2000",
    )
    assert release.tpm["C1"] == {"ERCC-00002": 1.0, "Q0020": 0.0, "YAL001C": 10.5}
    assert release.counts["B2"] == {"ERCC-00002": 70, "Q0020": 2, "YAL001C": 21}
    assert release.htseq_summary["C3"] == SUMMARY


def test_read_tpm_refuses_a_repeated_library_or_feature(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="repeats a library name"):
        m.read_tpm(write_tpm(tmp_path / "a.gz", ["C1\tC1", "YAL001C\t1\t2"]))
    with pytest.raises(ValueError, match="repeats feature YAL001C"):
        m.read_tpm(
            write_tpm(tmp_path / "b.gz", ["C1\tC2", "YAL001C\t1\t2", "YAL001C\t3\t4"])
        )
    with pytest.raises(ValueError, match="zip"):
        m.read_tpm(write_tpm(tmp_path / "c.gz", ["C1\tC2", "YAL001C\t1"]))


def test_series_matrix_title_must_agree_with_its_characteristics(
    tmp_path: Path,
) -> None:
    path = write_matrix(tmp_path / "m.gz", "GPL13821", title_treatment="GS")
    with pytest.raises(ValueError, match="'C1 GS single-cell' disagrees"):
        m.read_series_matrix(path)


def test_read_counts_refuses_an_unexpected_or_repeated_member(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unexpected archive member readme.txt"):
        m.read_counts(write_counts(tmp_path / "a.tar", {"readme.txt": b"x"}))
    path = tmp_path / "b.tar"
    payload = count_member([1, 2, 3])
    with tarfile.open(path, "w") as archive:
        for gsm in ("GSM1", "GSM9"):
            info = tarfile.TarInfo(f"{gsm}_C1{m.COUNT_MEMBER_SUFFIX}")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="unreadable or repeated member GSM9_C1"):
        m.read_counts(path)


def test_read_counts_refuses_a_repeated_row(tmp_path: Path) -> None:
    repeated_feature = count_member([1, 2], features=["YAL001C", "YAL001C"])
    with pytest.raises(ValueError, match="GSM1_C1.* repeats row YAL001C"):
        m.read_counts(
            write_counts(
                tmp_path / "a.tar",
                {f"GSM1_C1{m.COUNT_MEMBER_SUFFIX}": repeated_feature},
            )
        )
    repeated_summary = gzip.compress(b"YAL001C\t1\nno_feature\t2\nno_feature\t3\n")
    with pytest.raises(ValueError, match="repeats row no_feature"):
        m.read_counts(
            write_counts(
                tmp_path / "b.tar",
                {f"GSM1_C1{m.COUNT_MEMBER_SUFFIX}": repeated_summary},
            )
        )


def _members(**replace: bytes) -> dict[str, bytes]:
    members = {
        f"{lib[1]}_{lib[0]}{m.COUNT_MEMBER_SUFFIX}": count_member(lib[6])
        for lib in LIBRARIES
    }
    for name, payload in replace.items():
        gsm = next(lib[1] for lib in LIBRARIES if lib[0] == name)
        members[f"{gsm}_{name}{m.COUNT_MEMBER_SUFFIX}"] = payload
    return members


def test_read_release_refuses_files_that_do_not_join(tmp_path: Path) -> None:
    raw = write_release(tmp_path)
    members = _members()
    del members[f"GSM7_B2{m.COUNT_MEMBER_SUFFIX}"]
    write_counts(raw / m.COUNTS_FILENAME, members)
    with pytest.raises(ValueError, match="libraries differ"):
        m.read_release(raw)

    members = _members()
    members[f"GSM99_B2{m.COUNT_MEMBER_SUFFIX}"] = members.pop(
        f"GSM7_B2{m.COUNT_MEMBER_SUFFIX}"
    )
    write_counts(raw / m.COUNTS_FILENAME, members)
    with pytest.raises(ValueError, match="B2: count file GSM99 is not GSM7"):
        m.read_release(raw)

    write_counts(
        raw / m.COUNTS_FILENAME,
        _members(C1=count_member([3, 0, 7], features=["ERCC-00002", "Q0020", "YXX"])),
    )
    with pytest.raises(ValueError, match="C1: count and TPM feature ids differ"):
        m.read_release(raw)

    write_counts(
        raw / m.COUNTS_FILENAME,
        _members(C1=count_member([3, 0, 7], summary={"no_feature": "1"})),
    )
    with pytest.raises(ValueError, match="C1: HTSeq summary rows are"):
        m.read_release(raw)


def test_check_release_shape_refuses_off_pin_groups_and_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = m.read_release(write_release(tmp_path))
    with pytest.raises(RuntimeError, match="are not the pinned release"):
        m.check_release_shape(release)
    monkeypatch.setattr(m, "EXPECTED_GROUPS", GROUPS)
    monkeypatch.setattr(m, "EXPECTED_LIBRARIES", 7)
    with pytest.raises(RuntimeError, match="pinned feature count"):
        m.check_release_shape(release)
    monkeypatch.setattr(m, "EXPECTED_FEATURES", 3)
    m.check_release_shape(release)


def test_pinned_counts_are_the_release() -> None:
    assert sum(m.EXPECTED_GROUPS.values()) == m.EXPECTED_LIBRARIES == 176
    assert sum(n for (kind, _), n in m.EXPECTED_GROUPS.items() if kind == "bulk") == 59
    assert m.EXPECTED_FEATURES == 6512
    assert m.SOURCED_VALUES["cells"].value == {
        t: n for (kind, t), n in m.EXPECTED_GROUPS.items() if kind == "single-cell"
    }
    assert m.SOURCED_VALUES["bulk"].value == 59


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def _components(treatment: str) -> dict[str, tuple[str, float | None, str | None]]:
    return {
        c.compound.name: (
            c.role.value,
            None if c.concentration is None else c.concentration.value,
            None
            if c.concentration is None or c.concentration.unit is None
            else c.concentration.unit.value,
        )
        for c in m.medium(treatment).components
    }


def test_medium_is_the_s_medium_less_the_treatment_ingredient() -> None:
    full = {
        "yeast nitrogen base": ("other", None, None),
        "HEPES-KOH": ("buffer", 50.0, "mM"),
        "D-glucose": ("carbon_source", 2.0, "percent"),
        "amino acids": ("amino_acid", None, None),
        "sorbitol": ("other", 1.0, "M"),
    }
    assert _components("isotonic") == full
    assert _components("AAS") == {k: v for k, v in full.items() if k != "amino acids"}
    assert _components("GS") == {k: v for k, v in full.items() if k != "D-glucose"}
    assert _components("hypotonic") == {
        k: v for k, v in full.items() if k != "sorbitol"
    }

    isotonic = m.medium("isotonic")
    assert (isotonic.dropouts, isotonic.dropout_roles) == ([], [])
    assert isotonic.name == (
        "Su 2023 spheroplast (S) medium, isotonic treatment: S medium"
    )
    assert (isotonic.state, isotonic.is_synthetic, isotonic.base_medium) == (
        "liquid",
        True,
        "YNB",
    )
    deferred = {
        c.compound.name
        for c in isotonic.components
        if c.definition is ComponentDefinition.composition_deferred
    }
    assert deferred == {"yeast nitrogen base", "amino acids"}
    assert m.medium("AAS").dropout_roles == [MediaComponentRole.amino_acid]
    assert m.medium("AAS").dropouts == []
    assert [c.name for c in m.medium("GS").dropouts] == ["D-glucose"]
    assert [c.name for c in m.medium("hypotonic").dropouts] == ["sorbitol"]
    assert m.medium("GS").dropout_roles == []
    with pytest.raises(ValueError, match="unknown treatment 'heat'"):
        m.medium("heat")


def test_environment_gaps_temperature_aerobicity_and_duration() -> None:
    env = m.environment("GS")
    assert env.temperature is None
    assert env.aerobicity is None
    assert env.duration_hours is None
    assert [(g.field, g.reason) for g in env.provenance_gaps] == [
        ("temperature", ProvenanceGapReason.not_reported_by_primary),
        ("aerobicity", ProvenanceGapReason.not_reported_by_primary),
        ("duration_hours", ProvenanceGapReason.not_reported_by_primary),
    ]
    # the gap note quotes the one exposure range the Methods state, verbatim
    assert m.DURATION_GAP.note is not None
    quoted = m.DURATION_GAP.note.split("'")[1]
    assert quoted == (
        "Cells were exposed to the treatment for 0.5 \\~ 2.0\xa0h before manual harvest"
    )
    assert quoted in m.SOURCED_VALUES["treatments"].quote


def test_phenotypes_carry_tpm_counts_and_the_library_name() -> None:
    record = m.phenotype(
        {"YAL001C": 1.5, "Q0020": 0.0}, {"YAL001C": 3, "Q0020": 0}, "A23", "x"
    )
    assert dict(record.expression_tpm) == {"Q0020": 0.0, "YAL001C": 1.5}
    assert record.expression_count is not None
    assert dict(record.expression_count) == {"Q0020": 0, "YAL001C": 3}
    assert (record.replicate_id, record.measurement_type) == ("A23", "x")
    assert record.provenance_gaps == []

    reference = m.reference_phenotype(
        [{"YAL001C": 1.0, "Q0020": 0.0}, {"YAL001C": 4.0, "Q0020": 3.0}], "x"
    )
    assert dict(reference.expression_tpm) == {"Q0020": 1.5, "YAL001C": 2.5}
    assert reference.expression_count is None
    assert reference.replicate_id is None
    assert [g.field for g in reference.provenance_gaps] == ["expression_count"]


def test_sourced_values_point_at_the_paper_ocr() -> None:
    assert sorted(m.SOURCED_VALUES) == [
        "annotation",
        "bulk",
        "bulk_source",
        "cells",
        "quantification",
        "s_medium",
        "strain",
        "treatments",
    ]
    for value in m.SOURCED_VALUES.values():
        assert value.provenance.source_uri == "paper.md"
        assert value.provenance.sha256 == m.PAPER_MD_SHA256
        assert value.provenance.citation_key == m.CITATION_KEY
        assert value.quote


def test_manifest_sha256_names_a_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    mirror = m.raw_mirror_dir()
    assert mirror == tmp_path / "torchcell-raw" / m.CITATION_KEY
    mirror.mkdir(parents=True)
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": m.CITATION_KEY,
                "files": [
                    {"path": "data/a", "role": "raw_data", "bytes": 1, "sha256": "ab"}
                ],
            }
        )
    )
    manifest = m.load_manifest()
    assert m.manifest_sha256(manifest, "data/a") == "ab"
    with pytest.raises(KeyError, match="data/b is not in the raw-mirror manifest"):
        m.manifest_sha256(manifest, "data/b")


def test_dataset_classes_declare_their_split() -> None:
    sc, bulk = m.ScRnaseqSu2023Dataset, m.BulkDilutionRnaseqSu2023Dataset
    assert sc.organism is Organism.scerevisiae
    assert bulk.organism is Organism.scerevisiae
    assert (sc.SAMPLE_TYPE, sc.MEASUREMENT_TYPE, sc.REFERENCE_TREATMENT) == (
        "single-cell",
        "scrnaseq_full_length_tpm",
        "isotonic",
    )
    assert (bulk.SAMPLE_TYPE, bulk.MEASUREMENT_TYPE, bulk.REFERENCE_TREATMENT) == (
        "bulk",
        "rnaseq_tpm",
        "AAS",
    )


def test_hermetic_build_stores_one_record_per_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    mirror = data_root / m.RAW_DIR_REL
    write_release(mirror / "data")
    raw_files = tuple(
        (name, rel, file_sha256(str(mirror / rel))) for name, rel, _ in m.RAW_FILES
    )
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": m.CITATION_KEY,
                "files": [
                    {
                        "path": rel,
                        "role": "raw_data",
                        "bytes": (mirror / rel).stat().st_size,
                        "sha256": sha,
                    }
                    for _, rel, sha in raw_files
                ],
            }
        )
    )
    monkeypatch.setattr(m, "RAW_FILES", raw_files)
    monkeypatch.setattr(m, "RAW_PINS", {name: sha for name, _, sha in raw_files})
    monkeypatch.setattr(m, "EXPECTED_GROUPS", GROUPS)
    monkeypatch.setattr(m, "EXPECTED_LIBRARIES", 7)
    monkeypatch.setattr(m, "EXPECTED_FEATURES", 3)
    monkeypatch.setenv("DATA_ROOT", str(data_root))

    sc_root = data_root / "data/torchcell/scrnaseq_su2023"
    dataset = m.ScRnaseqSu2023Dataset(root=str(sc_root))
    assert len(dataset) == 5
    assert dataset.experiment_class is RNASeqExpressionExperiment
    assert dataset.reference_class is RNASeqExpressionExperimentReference
    assert dataset.preprocess_raw("df") == "df"
    with pytest.raises(NotImplementedError, match="built in process"):
        dataset.create_experiment()
    records = load_records(str(sc_root))
    by_id = {r["experiment"]["phenotype"]["replicate_id"]: r for r in records}
    assert sorted(by_id) == ["C1", "C2", "C3", "C4", "C5"]
    c1 = by_id["C1"]["experiment"]
    assert dict(c1["phenotype"]["expression_tpm"]) == {
        "ERCC-00002": 1.0,
        "Q0020": 0.0,
        "YAL001C": 10.5,
    }
    assert dict(c1["phenotype"]["expression_count"]) == {
        "ERCC-00002": 3,
        "Q0020": 0,
        "YAL001C": 7,
    }
    assert c1["phenotype"]["measurement_type"] == "scrnaseq_full_length_tpm"
    assert c1["genotype"]["perturbations"] == []
    assert Counter(
        r["experiment"]["environment"]["media"]["name"].split(", ")[1].split(" ")[0]
        for r in records
    ) == {"isotonic": 2, "GS": 1, "AAS": 1, "hypotonic": 1}
    reference = by_id["C1"]["reference"]
    assert dict(reference["phenotype_reference"]["expression_tpm"]) == {
        "ERCC-00002": 2.0,
        "Q0020": 1.0,
        "YAL001C": 5.25,
    }
    assert reference["phenotype_reference"]["expression_count"] is None
    assert reference["genome_reference"]["strain"] == "S288C"
    assert reference["environment_reference"]["media"]["name"].endswith(
        "isotonic treatment: S medium"
    )
    ledger = json.loads((sc_root / "preprocess" / "libraries.json").read_text())
    assert (ledger["released_libraries"], ledger["stored_libraries"]) == (7, 5)
    assert ledger["htseq_summary_not_stored"]["C4"] == SUMMARY
    assert ledger["libraries"][3]["platform"] == "GPL17342"

    bulk_root = data_root / "data/torchcell/bulk_dilution_rnaseq_su2023"
    bulk = m.BulkDilutionRnaseqSu2023Dataset(root=str(bulk_root))
    assert len(bulk) == 2
    records = load_records(str(bulk_root))
    stored = {
        r["experiment"]["phenotype"]["replicate_id"]: (
            r["experiment"]["phenotype"]["expression_tpm"]["YAL001C"],
            r["experiment"]["phenotype"]["expression_count"]["YAL001C"],
            r["experiment"]["phenotype"]["measurement_type"],
        )
        for r in records
    }
    assert stored == {"B1": (20.0, 11, "rnaseq_tpm"), "B2": (40.0, 21, "rnaseq_tpm")}
    reference = records[0]["reference"]
    assert dict(reference["phenotype_reference"]["expression_tpm"]) == {
        "ERCC-00002": 200.0,
        "Q0020": 2.0,
        "YAL001C": 30.0,
    }
    assert reference["environment_reference"]["media"]["name"].endswith(
        "AAS treatment: S medium without amino acids"
    )


# --------------------------------------------------------------------------- #
# The mirrored release
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ.get("DATA_ROOT", "")


@pytest.mark.data
def test_release_counts_and_named_values() -> None:
    raw = m.raw_mirror_dir(_data_root()) / "data"
    for name, _, sha in m.RAW_FILES:
        assert file_sha256(str(raw / name)) == sha
    release = m.read_release(raw)
    m.check_release_shape(release)
    assert len(release.libraries) == 176
    assert Counter(lib.sample_type for lib in release.libraries) == {
        "single-cell": 117,
        "bulk": 59,
    }
    assert Counter(
        lib.treatment for lib in release.libraries if lib.sample_type == "single-cell"
    ) == {"AAS": 20, "GS": 47, "isotonic": 38, "hypotonic": 12}
    assert Counter(lib.platform for lib in release.libraries) == {
        "GPL13821": 100,
        "GPL17342": 76,
    }
    assert {len(v) for v in release.tpm.values()} == {6512}
    assert {len(v) for v in release.counts.values()} == {6512}
    features = list(release.tpm["A23"])
    assert sum(f.startswith("ERCC-") for f in features) == 92
    assert (features[0], features[-1]) == ("ERCC-00002", "tY(GUA)Q")
    assert release.libraries[0].name == "A23"
    assert release.tpm["A23"]["YAL001C"] == 18.77
    assert release.tpm["A23"]["YFL039C"] == 4007.49
    assert release.tpm["A23"]["YGR192C"] == 48701.18
    assert release.tpm["Y5p9"]["tY(GUA)Q"] == 0.0
    assert release.tpm["H6P11"]["ERCC-00002"] == 315.44
    assert release.counts["H6P11"]["ERCC-00002"] == 1192
    h6p11 = next(lib for lib in release.libraries if lib.name == "H6P11")
    assert (h6p11.gsm, h6p11.treatment, h6p11.sample_type) == (
        "GSM6062375",
        "AAS",
        "bulk",
    )
    assert release.htseq_summary["H6P11"] == {
        "no_feature": "150073",
        "ambiguous": "70595",
        "too_low_aQual": "NA",
        "not_aligned": "0",
        "alignment_not_unique": "767216",
    }
    for column in release.tpm.values():
        assert abs(sum(column.values()) - 1e6) < 1.0


@pytest.mark.data
def test_quotes_are_verbatim_in_the_paper_ocr() -> None:
    paper = Path(_data_root()) / "torchcell-library" / m.CITATION_KEY / m.PAPER_MD
    data = paper.read_bytes()
    assert hashlib.sha256(data).hexdigest() == m.PAPER_MD_SHA256
    text = data.decode("utf-8")
    for key, value in m.SOURCED_VALUES.items():
        assert value.quote in text, key


@pytest.mark.data
@pytest.mark.parametrize(
    ("cls", "sample_type", "n", "reference_treatment"),
    [
        (m.ScRnaseqSu2023Dataset, "single-cell", 117, "isotonic"),
        (m.BulkDilutionRnaseqSu2023Dataset, "bulk", 59, "AAS"),
    ],
)
def test_store_holds_one_record_per_released_library(
    cls: type[m._Su2023Dataset], sample_type: str, n: int, reference_treatment: str
) -> None:
    """``SU2023_STORE_ROOT`` points at a scratch ``DATA_ROOT``; default the dev tree."""
    base = os.environ.get("SU2023_STORE_ROOT", _data_root())
    root = {
        "ScRnaseqSu2023Dataset": osp.join(base, "data/torchcell/scrnaseq_su2023"),
        "BulkDilutionRnaseqSu2023Dataset": osp.join(
            base, "data/torchcell/bulk_dilution_rnaseq_su2023"
        ),
    }[cls.__name__]
    if not osp.isdir(osp.join(root, "processed")):
        pytest.skip(f"{osp.basename(root)} store not built")
    release = m.read_release(m.raw_mirror_dir(_data_root()) / "data")
    libraries = [lib for lib in release.libraries if lib.sample_type == sample_type]
    records = load_records(root)
    assert len(records) == n == len(libraries)
    ids = [r["experiment"]["phenotype"]["replicate_id"] for r in records]
    assert sorted(ids) == sorted(lib.name for lib in libraries)
    assert len(set(ids)) == n
    treatment = {lib.name: lib.treatment for lib in libraries}
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        name = phenotype["replicate_id"]
        assert dict(phenotype["expression_tpm"]) == release.tpm[name]
        assert dict(phenotype["expression_count"]) == release.counts[name]
        environment = record["experiment"]["environment"]
        assert environment["media"]["name"] == m.medium(treatment[name]).name
        assert [g["field"] for g in environment["provenance_gaps"]] == [
            "temperature",
            "aerobicity",
            "duration_hours",
        ]
    group = [
        release.tpm[lib.name]
        for lib in libraries
        if lib.treatment == reference_treatment
    ]
    reference = records[0]["reference"]["phenotype_reference"]["expression_tpm"]
    assert (
        max(
            abs(reference[f] - sum(lib[f] for lib in group) / len(group))
            for f in group[0]
        )
        < 1e-6
    )
