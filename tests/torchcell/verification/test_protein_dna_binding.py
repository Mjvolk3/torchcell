# tests/torchcell/verification/test_protein_dna_binding.py
# [[tests.torchcell.verification.test_protein_dna_binding]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_protein_dna_binding.py
"""The protein-DNA binding verifier's levels, each on the record set it is about (#1452).

The family's label is a list of called genomic locations per sample, so the levels that
matter are the ones a gene-keyed family has no equivalent of: one record per sample
accession, the stored accessions being exactly the release's peak files (with the
members that are not peak files counted), the stored rows equal to the released BED
rows, and the chromosome names reported against the named build. The end-to-end run
over a built store is in ``tests/torchcell/datasets/scerevisiae/test_rossi2021.py``;
this module holds each level against hand-built records, so a failure names the rule
rather than the dataset.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
from pathlib import Path
from typing import Any

import pytest

from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    CultureEnvironment,
    Genotype,
    ProteinDnaBindingAssay,
    ProteinDnaBindingExperiment,
    ProteinDnaBindingPhenotype,
    Temperature,
)
from torchcell.verification import protein_dna_binding as pdb
from torchcell.verification.report import FindingClass, Level, Provenance

Record = dict[str, Any]

ROWS: list[pdb.PeakRow] = [("chrXII", 490245, 490246, 1000), ("chrI", 10, 11, 66)]


def _peaks(rows: list[pdb.PeakRow]) -> list[dict[str, Any]]:
    return [{"chromosome": c, "start": s, "end": e, "score": v} for c, s, e, v in rows]


def _phenotype(rows: list[pdb.PeakRow], **fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "target": "Reb1",
        "assay": "chip_exo",
        "antibody": "TAP-tag: Sigma i5006",
        "peak_caller": "ChExMix version: 0.3",
        "genome_build": "sacCer3",
        "peaks": _peaks(rows),
        "sample_id": "101",
        "sample_accession": "GSM1",
        "replicate_id": "rep1",
    }
    base.update(fields)
    return base


def _record(
    rows: list[pdb.PeakRow] | None = None,
    *,
    perturbations: list[dict[str, Any]] | None = None,
    reference: dict[str, Any] | None = None,
    **fields: Any,
) -> Record:
    """One record shaped like a stored one, with the phenotype fields overridden."""
    phenotype = _phenotype(ROWS if rows is None else rows, **fields)
    control = {
        **phenotype,
        "peaks": [],
        "sample_id": None,
        "sample_accession": None,
        "replicate_id": None,
    }
    control.update(reference or {})
    return {
        "experiment": {
            "phenotype": phenotype,
            "genotype": {
                "perturbations": (
                    [
                        {
                            "perturbation_type": "released_identifier",
                            "released_kind": "affinity_tag",
                        }
                    ]
                    if perturbations is None
                    else perturbations
                )
            },
        },
        "reference": {"phenotype_reference": control},
    }


def _bed(rows: list[pdb.PeakRow]) -> bytes:
    text = "".join(f"{c}\t{s}\t{e}\tChExMix\t{v}\n" for c, s, e, v in rows)
    return gzip.compress(text.encode("ascii"))


def _tar(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_read_released_peaks_reads_bed_rows_and_names_the_other_members(
    tmp_path: Path,
) -> None:
    """Peak files are parsed per accession; every other member is returned by name."""
    archive = _tar(
        tmp_path / "r.tar",
        {
            "GSM1_101_Reb1_rep1_peaks.bed.gz": _bed(ROWS),
            "GSM2_102_Reb1_rep2_peaks.bed.gz": _bed([]),
            "GSM7_107_NoTag_BY4741.bw": b"bigwig",
        },
    )
    peaks, others = pdb.read_released_peaks(archive, "_peaks.bed.gz")
    assert peaks == {"GSM1": ROWS, "GSM2": []}
    assert others == ["GSM7_107_NoTag_BY4741.bw"]


def test_read_released_peaks_refuses_two_files_for_one_sample(tmp_path: Path) -> None:
    archive = _tar(
        tmp_path / "r.tar",
        {"GSM1_a_peaks.bed.gz": _bed(ROWS), "GSM1_b_peaks.bed.gz": _bed(ROWS)},
    )
    with pytest.raises(RuntimeError) as err:
        pdb.read_released_peaks(archive, "_peaks.bed.gz")
    assert str(err.value) == f"GSM1 has two peak files in {archive}"


def test_read_released_peaks_refuses_a_member_that_is_not_a_file(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "r.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo("GSM1_a_peaks.bed.gz")
        info.type = tarfile.DIRTYPE
        tar.addfile(info)
    with pytest.raises(RuntimeError) as err:
        pdb.read_released_peaks(archive, "_peaks.bed.gz")
    assert str(err.value) == "GSM1_a_peaks.bed.gz is not a regular file"


def test_sample_uniqueness_is_by_accession() -> None:
    """Two replicates of one target are two samples; a repeated accession is not."""
    passing = pdb._l1_sample_uniqueness(["GSM1", "GSM2"])
    assert passing.passed
    assert passing.details == {"n_records": 2, "n_samples": 2, "duplicates": []}
    failing = pdb._l1_sample_uniqueness(["GSM1", "GSM2", "GSM1"])
    assert not failing.passed
    assert failing.message == "1 of 3 records repeat a sample accession"
    assert failing.details["duplicates"] == ["GSM1"]


def test_released_samples_accounted_counts_what_the_store_does_not_hold() -> None:
    """The members that are not peak files are counted and named, and do not fail."""
    result = pdb.l1_released_samples_accounted(
        ["GSM1", "GSM2"], ["GSM1", "GSM2"], ["GSM7_107_NoTag_BY4741.bw"]
    )
    assert result.passed and result.level is Level.L1
    assert result.message == (
        "all 2 released peak files are stored; 1 released members are not peak files "
        "and are not stored"
    )
    assert result.details == {
        "n_released_members": 3,
        "n_released_peak_files": 2,
        "n_stored": 2,
        "n_not_peak_files": 1,
        "not_peak_files": ["GSM7_107_NoTag_BY4741.bw"],
        "missing": [],
        "extra": [],
    }


def test_released_samples_accounted_refuses_a_missing_or_an_extra_sample() -> None:
    result = pdb.l1_released_samples_accounted(["GSM1", "GSM9"], ["GSM1", "GSM2"], [])
    assert not result.passed
    assert result.message == (
        "1 released peak files are not stored and 1 stored samples have no released "
        "peak file"
    )
    assert (result.details["missing"], result.details["extra"]) == (["GSM2"], ["GSM9"])


def test_released_peaks_holds_when_every_row_is_the_released_row() -> None:
    """Order and integers both count; a sample with no location is a result."""
    records = [_record(), _record([], sample_accession="GSM2")]
    result = pdb.l2_released_peaks(records, {"GSM1": ROWS, "GSM2": []})
    assert result.passed
    assert result.details == {
        "n_records": 2,
        "n_locations": 2,
        "n_samples_without_location": 1,
        "drifted": [],
    }


def test_released_peaks_refuses_a_reordered_a_changed_and_an_unreleased_sample() -> (
    None
):
    records = [
        _record(list(reversed(ROWS))),
        _record([("chrXII", 490245, 490246, 999), ROWS[1]], sample_accession="GSM2"),
        _record(sample_accession="GSM3"),
    ]
    result = pdb.l2_released_peaks(records, {"GSM1": ROWS, "GSM2": ROWS})
    assert not result.passed
    assert result.message == "3 of 3 records differ from their released file"
    assert result.details["drifted"] == [
        {
            "sample_accession": "GSM1",
            "why": "2 stored locations differ from the 2 released rows",
        },
        {
            "sample_accession": "GSM2",
            "why": "2 stored locations differ from the 2 released rows",
        },
        {
            "sample_accession": "GSM3",
            "why": "the release holds no peak file for this sample",
        },
    ]


def test_labels_declared_counts_assays_callers_and_builds() -> None:
    assays = frozenset({"chip_exo", "mnase_chip_seq"})
    records = [_record(), _record(assay="mnase_chip_seq", sample_accession="GSM2")]
    result = pdb._l3_labels_declared(records, assays)
    assert result.passed
    assert result.details["assay"] == {"chip_exo": 1, "mnase_chip_seq": 1}
    assert result.details["peak_caller"] == {"ChExMix version: 0.3": 2}
    assert result.details["genome_build"] == {"sacCer3": 2}


def test_labels_declared_refuses_an_unset_label_and_an_assay_off_the_list() -> None:
    records = [
        _record(antibody="", replicate_id=None),
        _record(assay="chip_seq", sample_accession="GSM2"),
    ]
    result = pdb._l3_labels_declared(records, frozenset({"chip_exo"}))
    assert not result.passed
    assert result.details["problems"] == [
        {"sample_accession": "GSM1", "why": "unset: antibody, replicate_id"},
        {"sample_accession": "GSM2", "why": "assay 'chip_seq' is not an allowed one"},
    ]


def test_reference_is_the_empty_control_of_the_same_target() -> None:
    assert pdb._l3_reference_is_the_empty_control([_record()]).passed
    records = [
        _record(reference={"peaks": _peaks(ROWS[:1])}),
        _record(reference={"target": "Cbf1", "antibody": "x"}),
    ]
    result = pdb._l3_reference_is_the_empty_control(records)
    assert not result.passed
    assert [p["why"] for p in result.details["problems"]] == [
        "the reference holds 1 locations",
        "the reference differs in target, antibody",
    ]


def test_tag_kind_is_stated_or_gapped_and_never_a_silent_none() -> None:
    gapped = {
        "perturbation_type": "released_identifier",
        "released_kind": None,
        "provenance_gaps": [{"field": "released_kind"}],
    }
    silent = {"perturbation_type": "released_identifier", "released_kind": None}
    other = {"perturbation_type": "deletion"}
    passing = pdb._l3_tag_kind_is_stated_or_gapped(
        [_record(), _record(perturbations=[gapped, other]), _record(perturbations=[])]
    )
    assert passing.passed
    assert passing.details == {
        "n_records": 3,
        "kinds": {"affinity_tag": 1},
        "n_gapped": 1,
        "n_unperturbed": 1,
        "silent": [],
    }
    failing = pdb._l3_tag_kind_is_stated_or_gapped([_record(perturbations=[silent])])
    assert not failing.passed
    assert failing.details["silent"] == ["GSM1"]


def test_chromosome_names_are_a_report_finding_not_a_gate() -> None:
    """A name the build lacks, or a build with no table, is listed and never fails."""
    passing = pdb.l4_assembly_pin_chromosome_names([_record()])
    assert passing.passed and passing.level is Level.L4
    assert passing.finding_class is FindingClass.report
    assert passing.details["chromosome_names"] == {"chrI": 1, "chrXII": 1}
    outside = pdb.l4_assembly_pin_chromosome_names(
        [_record([("2-micron", 1, 2, 5), ROWS[0]]), _record(genome_build="sacCer2")]
    )
    assert not outside.passed and outside.is_open_finding
    assert outside.details["outside_build"] == {"2-micron": 1}
    assert outside.details["unknown_builds"] == {"sacCer2": 1}
    assert outside.message == (
        "1 of 4 locations sit on 1 names the named build does not carry; 1 records "
        "name a build with no name table"
    )
    assert pdb.BUILD_CHROMOSOMES["sacCer3"] >= {"chrI", "chrXVI", "chrM"}
    assert len(pdb.BUILD_CHROMOSOMES["sacCer3"]) == 17


def test_gzipped_source_quotes_checks_the_pin_and_every_quote(tmp_path: Path) -> None:
    path = tmp_path / "family.soft.gz"
    path.write_bytes(gzip.compress(b"!Sample_a = one\n!Sample_b = two\n"))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    passing = pdb.l3_gzipped_source_quotes(path, sha, ["!Sample_a = one", "= two"])
    assert passing.passed
    assert passing.message == "all 2 quotes read verbatim from family.soft.gz"
    absent = pdb.l3_gzipped_source_quotes(path, sha, ["!Sample_a = one", "three"])
    assert not absent.passed
    assert absent.message == "1 of 2 quotes are not in family.soft.gz"
    assert absent.details["absent"] == ["three"]
    drift = pdb.l3_gzipped_source_quotes(path, "0" * 64, ["!Sample_a = one"])
    assert not drift.passed
    assert drift.message == "sha256 drift on family.soft.gz"


def _valid_record(accession: str, rows: list[pdb.PeakRow]) -> Record:
    """A schema-valid record, dumped like the loader dumps it."""
    phenotype = ProteinDnaBindingPhenotype(
        **{
            **_phenotype(rows, sample_accession=accession),
            "assay": ProteinDnaBindingAssay.chip_exo,
        }
    )
    experiment = ProteinDnaBindingExperiment(
        dataset_name="test",
        genotype=Genotype(perturbations=[]),
        environment=CultureEnvironment(
            media=YPD_LIQUID, temperature=Temperature(value=25)
        ),
        phenotype=phenotype,
    )
    control = phenotype.model_copy(
        update={
            "peaks": [],
            "sample_id": None,
            "sample_accession": None,
            "replicate_id": None,
        }
    )
    return {
        "experiment": experiment.model_dump(mode="json"),
        "reference": {"phenotype_reference": control.model_dump(mode="json")},
    }


def test_the_whole_gate_passes_a_faithful_store_and_fails_a_short_one() -> None:
    """Every rule runs once, in level order, and the two oracles gate the totals."""
    records = [_valid_record("GSM1", ROWS), _valid_record("GSM2", [])]
    provenance = Provenance(source_uri="r.tar", citation_key="k", sha256="0" * 64)
    report = pdb.verify_protein_dna_binding_records(
        lambda: iter(records),
        dataset_name="test",
        provenance=provenance,
        expected_count=2,
        expected_locations=2,
        released={"GSM1": ROWS, "GSM2": []},
        other_members=["GSM7.bw"],
        assays=frozenset({"chip_exo"}),
    )
    assert report.passed
    assert [(r.level.name, r.name) for r in report.results] == [
        ("L0", "structural"),
        ("L1", "count"),
        ("L1", "sample_uniqueness"),
        ("L1", "released_samples_accounted"),
        ("L1", "location_count"),
        ("L2", "released_peaks"),
        ("L3", "labels_declared"),
        ("L3", "reference_is_the_empty_control"),
        ("L3", "tag_kind_is_stated_or_gapped"),
        ("L4", "assembly_pin_chromosome_names"),
    ]
    short = pdb.verify_protein_dna_binding_records(
        lambda: iter(records),
        dataset_name="test",
        provenance=provenance,
        expected_count=3,
        expected_locations=5,
        released={"GSM1": ROWS, "GSM2": [], "GSM3": ROWS},
        other_members=[],
        assays=frozenset({"chip_exo"}),
    )
    assert not short.passed
    assert [r.name for r in short.results if not r.passed] == [
        "count",
        "released_samples_accounted",
        "location_count",
    ]
    by_name = {r.name: r for r in short.results}
    assert by_name["location_count"].message == "2 stored locations, expected 5"
