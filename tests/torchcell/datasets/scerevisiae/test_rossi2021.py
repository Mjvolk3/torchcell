# tests/torchcell/datasets/scerevisiae/test_rossi2021
# [[tests.torchcell.datasets.scerevisiae.test_rossi2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_rossi2021
"""Tests for the Rossi 2021 protein-DNA binding loader.

The synthetic release is seven GEO samples that exercise every strain rule (TAP
collection, HA collection, a specific antibody the Methods name, an antibody they do
not name), both heat-shock treatments, both assays, and one sample whose only
supplementary file is a bigWig track (held out, counted). The ``data`` tests read the
real mirror and are skipped without ``DATA_ROOT``.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import logging
import os
import tarfile
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from pydantic import ValidationError

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    BindingPeak,
    CultureEnvironment,
    ProteinDnaBindingAssay,
    ProteinDnaBindingExperiment,
    ProteinDnaBindingExperimentReference,
    ProteinDnaBindingPhenotype,
    ReleasedKind,
    Temperature,
)
from torchcell.datasets.scerevisiae import rossi2021 as r
from torchcell.literature.manifest import Manifest
from torchcell.verification.runners import load_records
from torchcell.verification.sourced import ProvenanceGapReason

_PROCESSING = (
    "!Sample_data_processing = Library strategy: ChIP-exo",
    r._Q_SOFT_PEAKS,
    r._Q_SOFT_BUILD,
)
_TAP = "TAP-tag: Sigma i5006"
_HA = "HA-tag: Santa Cruz sc-7392"

#: (gsm, title, antibody, treatment, supplementary file)
_SAMPLES: tuple[tuple[str, str, str, str | None, str], ...] = (
    ("GSM1", "101_Reb1_rep1_ChIP-exo", _TAP, None, "GSM1_101_Reb1_rep1_peaks.bed.gz"),
    (
        "GSM2",
        "102_Reb1_rep2_ChIP-exo",
        _TAP,
        "6 min heat shock",
        "GSM2_102_Reb1_rep2_peaks.bed.gz",
    ),
    ("GSM3", "103_Cbf1_rep1_ChIP-exo", _HA, None, "GSM3_103_Cbf1_rep1_peaks.bed.gz"),
    (
        "GSM4",
        "104_H3K4me3_rep1_MNase-ChIP-seq",
        "Abcam ab8580",
        None,
        "GSM4_104_H3K4me3_rep1_peaks.bed.gz",
    ),
    (
        "GSM5",
        "105_Taf1_rep1_ChIP-exo",
        "Weil Lab",
        None,
        "GSM5_105_Taf1_rep1_peaks.bed.gz",
    ),
    (
        "GSM6",
        "106_Spt15_rep2_ChIP-exo",
        "Abcam ab61411",
        "3 min heat shock",
        "GSM6_106_Spt15_rep2_peaks.bed.gz",
    ),
    ("GSM7", "107_NoTag_BY4741_ChIP-exo", _TAP, None, "GSM7_107_NoTag_BY4741.bw"),
)
_PEAKS: dict[str, str] = {
    "GSM1": "chrXII\t490245\t490246\tChExMix\t1000\nchrVIII\t214606\t214607\tChExMix\t177\n",
    "GSM2": "chrI\t10\t11\tChExMix\t66\n",
    "GSM3": "chrIV\t5\t6\tChExMix\t500\n",
    "GSM4": "chrII\t7\t8\tChExMix\t900\nchrII\t9\t10\tChExMix\t901\n",
    "GSM5": "chrV\t1\t2\tChExMix\t300\n",
    "GSM6": "",
}


def _block(
    gsm: str, title: str, antibody: str, treatment: str | None, supplementary: str
) -> list[str]:
    assay = title.rsplit("_", 1)[1]
    lines = [
        f"^SAMPLE = {gsm}",
        f"!Sample_title = {title}",
        f"!Sample_characteristics_ch1 = antibody: {antibody}",
        "!Sample_characteristics_ch1 = growthmedia: YPD",
        f"!Sample_characteristics_ch1 = assaytype: {assay}",
    ]
    if treatment is not None:
        lines.append(f"!Sample_characteristics_ch1 = treatment: {treatment}")
    lines += [
        r._Q_SOFT_GROWTH,
        *_PROCESSING,
        f"!Sample_supplementary_file_1 = ftp://host/suppl/{supplementary}",
    ]
    return lines


def _soft_text(edit: tuple[str, str] | None = None, extra: str | None = None) -> str:
    lines = ["^DATABASE = GeoMiame", "!Database_name = GEO", "^SERIES = GSE147927"]
    for sample in _SAMPLES:
        lines += _block(*sample)
    text = "\n".join(lines) + "\n"
    if edit is not None:
        assert text.count(edit[0]) >= 1, edit[0]
        text = text.replace(edit[0], edit[1], 1)
    if extra is not None:
        text += extra
    return text


def _write_soft(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    return path


def _write_tar(path: Path, drop: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for gsm, _, _, _, name in _SAMPLES:
            if name == drop:
                continue
            data = gzip.compress(_PEAKS[gsm].encode()) if gsm in _PEAKS else b"bigwig"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def _si_rows() -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for index, (gsm, title, _, _, _) in enumerate(_SAMPLES):
        sample_id, target, replicate, assay = title.split("_")
        rows.append(
            (assay, gsm, f"SRX{index}", replicate, int(sample_id), target, None)
        )
    return rows


def _write_si(
    path: Path,
    rows: list[tuple[Any, ...]] | None = None,
    header: tuple[str, ...] = r.SI_SAMPLE_HEADER,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.Workbook()
    workbook.active.title = "Supplementary Data 4"
    sheet = workbook.create_sheet(r.SI_SAMPLE_SHEET)
    sheet.append(list(header))
    for row in _si_rows() if rows is None else rows:
        sheet.append(list(row))
    sheet.append([None] * 6)
    workbook.save(path)
    return path


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the module's release-size constant at the synthetic release."""
    monkeypatch.setattr(r, "N_GEO_SAMPLES", len(_SAMPLES))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _samples(tmp_path: Path) -> list[r.GeoSample]:
    return r.read_soft(_write_soft(tmp_path / "s.soft.gz", _soft_text()))


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def test_read_soft_reads_every_sample_as_its_block_states_it(
    synthetic: None, tmp_path: Path
) -> None:
    samples = _samples(tmp_path)
    assert [s.gsm for s in samples] == [f"GSM{i}" for i in range(1, 8)]
    assert samples[1] == r.GeoSample(
        gsm="GSM2",
        title="102_Reb1_rep2_ChIP-exo",
        sample_id="102",
        target="Reb1",
        replicate="rep2",
        assay="ChIP-exo",
        antibody=_TAP,
        treatment="6 min heat shock",
        supplementary_file="GSM2_102_Reb1_rep2_peaks.bed.gz",
    )
    assert samples[0].treatment is None
    assert [s.has_peak_file for s in samples] == [True] * 6 + [False]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            ("101_Reb1_rep1_ChIP-exo", "101_Reb1_ChIP-exo"),
            "GSM1: title '101_Reb1_ChIP-exo' is not <id>_<target>_<rep>_<assay>",
        ),
        (
            ("growthmedia: YPD", "antibody: other"),
            "GSM1: characteristic 'antibody' is stated twice",
        ),
        (
            ("growthmedia: YPD", "strain: BY4741"),
            "GSM1: unknown characteristics ['antibody', 'assaytype', 'strain']",
        ),
        (("growthmedia: YPD", "growthmedia: SC"), "GSM1: growthmedia is not YPD"),
        (
            ("assaytype: ChIP-exo", "assaytype: MNase-ChIP-seq"),
            "GSM1: assaytype disagrees with the title '101_Reb1_rep1_ChIP-exo'",
        ),
        (
            ("Genome_build: sacCer3", "Genome_build: sacCer2"),
            f"GSM1: missing data-processing line {r._Q_SOFT_BUILD!r}",
        ),
        (("at 25°C.", "at 30°C."), "GSM1: growth protocol is not the series protocol"),
        (
            (f"!Sample_characteristics_ch1 = antibody: {_TAP}\n", ""),
            "GSM1: no antibody characteristic",
        ),
        (
            ("!Sample_supplementary_file_1 = ftp://host/suppl/GSM1", "!Sample_x = 1"),
            "GSM1: expected one !Sample_supplementary_file_1 line, found 0",
        ),
    ],
)
def test_read_soft_refuses_a_sample_off_the_series_design(
    synthetic: None, tmp_path: Path, edit: tuple[str, str], message: str
) -> None:
    with pytest.raises(ValueError) as err:
        r.read_soft(_write_soft(tmp_path / "s.soft.gz", _soft_text(edit)))
    assert str(err.value) == message


def test_read_soft_refuses_a_release_of_the_wrong_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as err:
        r.read_soft(_write_soft(tmp_path / "s.soft.gz", _soft_text()))
    assert str(err.value) == "the SOFT file holds 7 samples, expected 1251"


def test_read_soft_closes_a_sample_block_at_the_next_entity(
    synthetic: None, tmp_path: Path
) -> None:
    text = _soft_text(extra="^PLATFORM = GPL19756\n!Sample_title = ignored\n")
    samples = r.read_soft(_write_soft(tmp_path / "s.soft.gz", text))
    assert len(samples) == 7
    assert samples[-1].title == "107_NoTag_BY4741_ChIP-exo"


def test_read_si_samples_reads_the_sample_sheet_and_refuses_another_shape(
    synthetic: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    si = r.read_si_samples(_write_si(tmp_path / "si7.xlsx"))
    assert len(si) == 7
    assert si[3] == r.SiSample(
        assay="MNase-ChIP-seq",
        accession="GSM4",
        sra_accession="SRX3",
        replicate="rep1",
        sample_id="104",
        target="H3K4me3",
    )
    bad_header = ("Assay", "GEO", "SRA Accession", "Replicate", "Sample ID", "Target")
    with pytest.raises(ValueError) as err:
        r.read_si_samples(_write_si(tmp_path / "bad.xlsx", header=bad_header))
    assert str(err.value) == f"sheet {r.SI_SAMPLE_SHEET} has header {bad_header}"
    monkeypatch.setattr(r, "N_GEO_SAMPLES", 8)
    with pytest.raises(ValueError) as err:
        r.read_si_samples(tmp_path / "si7.xlsx")
    assert str(err.value) == "Supplementary Data 4 lists 7 samples, expected 8"


def test_check_si_agrees_refuses_a_list_that_differs_from_geo(
    synthetic: None, tmp_path: Path
) -> None:
    samples = _samples(tmp_path)
    si = r.read_si_samples(_write_si(tmp_path / "si7.xlsx"))
    r.check_si_agrees(samples, si)
    with pytest.raises(ValueError) as err:
        r.check_si_agrees([*samples, samples[0]], si)
    assert str(err.value) == "the SOFT file repeats a sample accession"
    with pytest.raises(ValueError) as err:
        r.check_si_agrees(samples, si[:-1])
    assert str(err.value) == "Supplementary Data 4 and GSE147927 list different samples"
    renamed = [si[0].model_copy(update={"target": "Abf1"}), *si[1:]]
    with pytest.raises(ValueError) as err:
        r.check_si_agrees(samples, renamed)
    assert str(err.value) == (
        "GSM1: Supplementary Data 4 says (101, Abf1, ChIP-exo), GEO says "
        "'101_Reb1_rep1_ChIP-exo'"
    )


def test_read_peaks_keeps_the_bed_columns_as_printed() -> None:
    peaks = r.read_peaks(gzip.compress(_PEAKS["GSM1"].encode()), "a.bed.gz")
    assert peaks == [
        BindingPeak(chromosome="chrXII", start=490245, end=490246, score=1000),
        BindingPeak(chromosome="chrVIII", start=214606, end=214607, score=177),
    ]
    assert r.read_peaks(gzip.compress(b""), "empty.bed.gz") == []
    for line in ("chrI\t1\t2\tMACS\t5", "chrI\t1\t2\tChExMix"):
        with pytest.raises(ValueError) as err:
            r.read_peaks(gzip.compress(f"{line}\n".encode()), "b.bed.gz")
        assert str(err.value) == f"b.bed.gz line 1 is not a ChExMix BED row: {line!r}"


# --------------------------------------------------------------------------- #
# record parts
# --------------------------------------------------------------------------- #
def test_strain_of_follows_the_antibody_line_and_the_methods(
    synthetic: None, tmp_path: Path
) -> None:
    samples = _samples(tmp_path)
    calls = [r.strain_of(s) for s in samples]
    assert [(c.strain, c.ploidy, c.basis) for c in calls] == [
        ("BY4741", "haploid", "TAP-tagged collection"),
        ("BY4741", "haploid", "TAP-tagged collection"),
        ("Y800", "diploid", "HA-tagged collection"),
        ("BY4741", "haploid", "specific antibody in BY4741"),
        ("S288C", "haploid", "strain not stated"),
        ("S288C", "haploid", "strain deferred to refs 23 and 36"),
        ("BY4741", "haploid", "untagged parent negative control"),
    ]
    tap = calls[0].perturbations[0]
    assert (
        tap.systematic_gene_name,
        tap.perturbed_gene_name,
        tap.gene_namespace,
        tap.identifier_kind,
        tap.released_kind,
        tap.collection,
        tap.provenance_gaps,
    ) == (
        "Reb1",
        "Reb1",
        "scerevisiae_s288c_sgd_systematic",
        "GEO sample title target token",
        ReleasedKind.affinity_tag,
        "tandem affinity purification (TAP)-tagged S. cerevisiae strains",
        [],
    )
    ha = calls[2].perturbations[0]
    assert (ha.systematic_gene_name, ha.released_kind, ha.collection) == (
        "Cbf1",
        ReleasedKind.affinity_tag,
        "HA-tagged collection",
    )
    assert calls[3].perturbations == [] and calls[6].perturbations == []
    unstated = calls[4].perturbations[0]
    assert (
        unstated.systematic_gene_name,
        unstated.released_kind,
        unstated.collection,
        unstated.provenance_gaps,
    ) == ("Taf1", None, None, [r.STRAIN_NOT_STATED_GAP])
    deferred = calls[5].perturbations[0]
    assert (
        deferred.systematic_gene_name,
        deferred.released_kind,
        deferred.collection,
        deferred.provenance_gaps,
    ) == ("Spt15", None, None, [r.STRAIN_DEFERRED_GAP])
    assert (
        r.STRAIN_NOT_STATED_GAP.reason,
        r.STRAIN_DEFERRED_GAP.reason,
        r.HEAT_SHOCK_3_MIN_TEMPERATURE_GAP.reason,
    ) == (
        ProvenanceGapReason.not_reported_by_primary,
        ProvenanceGapReason.deferred_pending_source_review,
        ProvenanceGapReason.deferred_pending_source_review,
    )
    assert r.STRAIN_NOT_STATED_GAP.resolve_with is None
    assert r.STRAIN_DEFERRED_GAP.resolve_with is not None
    assert r.STRAIN_DEFERRED_GAP.resolve_with.source_uri == (
        "https://doi.org/10.1101/gad.268896.115 ; https://doi.org/10.1101/gr.226761.117"
    )
    assert r.HEAT_SHOCK_3_MIN_TEMPERATURE_GAP.resolve_with is not None
    assert r.HEAT_SHOCK_3_MIN_TEMPERATURE_GAP.resolve_with.source_uri == (
        "https://doi.org/10.1101/gr.226761.117"
    )


def test_strain_of_refuses_an_antibody_it_has_no_rule_for(
    synthetic: None, tmp_path: Path
) -> None:
    sample = _samples(tmp_path)[0]
    with pytest.raises(ValueError) as err:
        r.strain_of(sample.model_copy(update={"antibody": "Acme 1"}))
    assert str(err.value) == "GSM1: unknown antibody 'Acme 1'"
    with pytest.raises(ValueError) as err:
        r.strain_of(sample.model_copy(update={"antibody": "-"}))
    assert str(err.value) == "GSM1: no antibody on a target sample"
    with pytest.raises(ValueError) as err:
        r.strain_of(sample.model_copy(update={"antibody": "Abcam ab56"}))
    assert str(err.value) == (
        "GSM1: 'Abcam ab56' on 'Reb1', a target the Methods do not name as "
        "previously published"
    )


def test_environment_is_ypd_at_25_or_the_heat_shock_after_log_phase_growth(
    synthetic: None, tmp_path: Path
) -> None:
    samples = _samples(tmp_path)
    plain = r.environment_of(samples[0])
    assert plain.pre_culture is None and plain.duration_hours is None
    assert (plain.media, plain.temperature, plain.provenance_gaps) == (
        YPD_LIQUID,
        Temperature(value=25.0),
        [],
    )
    six = r.environment_of(samples[1])
    assert isinstance(six, CultureEnvironment)
    assert (six.temperature, six.duration_hours, six.provenance_gaps) == (
        Temperature(value=37.0),
        0.1,
        [],
    )
    assert six.pre_culture is not None
    assert (
        six.pre_culture.source.value,
        six.pre_culture.medium,
        six.pre_culture.od600_at_transfer,
        six.pre_culture.source_label,
    ) == ("log_phase_culture", YPD_LIQUID, 0.8, "6 min heat shock")
    three = r.environment_of(samples[5])
    assert (three.temperature, three.duration_hours, three.provenance_gaps) == (
        None,
        0.05,
        [r.HEAT_SHOCK_3_MIN_TEMPERATURE_GAP],
    )
    with pytest.raises(ValueError) as err:
        r.environment_of(samples[0].model_copy(update={"treatment": "cold"}))
    assert str(err.value) == "GSM1: unknown treatment 'cold'"


def test_phenotype_and_reference_hold_the_sample_and_the_empty_control(
    synthetic: None, tmp_path: Path
) -> None:
    sample = _samples(tmp_path)[3]
    peaks = r.read_peaks(gzip.compress(_PEAKS["GSM4"].encode()), "x")
    phenotype = r.phenotype_of(sample, peaks)
    assert phenotype.model_dump(exclude={"provenance_gaps"}) == {
        "graph_level": "global",
        "label_name": "peaks",
        "label_statistic_name": None,
        "target": "H3K4me3",
        "assay": ProteinDnaBindingAssay.mnase_chip_seq,
        "antibody": "Abcam ab8580",
        "peak_caller": "ChExMix version: 0.3",
        "genome_build": "sacCer3",
        "peaks": [
            {"chromosome": "chrII", "start": 7, "end": 8, "score": 900},
            {"chromosome": "chrII", "start": 9, "end": 10, "score": 901},
        ],
        "sample_id": "104",
        "sample_accession": "GSM4",
        "replicate_id": "rep1",
    }
    assert repr(phenotype) == (
        "ProteinDnaBindingPhenotype(target='H3K4me3', assay='mnase_chip_seq', "
        "peaks=2, sample_id='104')"
    )
    reference = r.reference_phenotype(sample)
    assert (reference.target, reference.peaks, reference.sample_id) == (
        "H3K4me3",
        [],
        None,
    )
    assert reference.sample_accession is None and reference.replicate_id is None


# --------------------------------------------------------------------------- #
# the schema leaf
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"start": -1}, "BindingPeak needs 0 <= start < end, got -1..6"),
        ({"end": 5}, "BindingPeak needs 0 <= start < end, got 5..5"),
        ({"chromosome": ""}, "BindingPeak needs a verbatim chromosome name, got ''"),
        (
            {"chromosome": "chrI "},
            "BindingPeak needs a verbatim chromosome name, got 'chrI '",
        ),
    ],
)
def test_binding_peak_is_a_bed_interval_on_a_named_chromosome(
    fields: dict[str, Any], message: str
) -> None:
    base: dict[str, Any] = {"chromosome": "chrI", "start": 5, "end": 6, "score": 1}
    with pytest.raises(ValidationError) as err:
        BindingPeak(**{**base, **fields})
    assert message in str(err.value)
    assert BindingPeak(chromosome="chrI", start=0, end=1).score is None


@pytest.mark.parametrize("field", ["target", "antibody", "genome_build", "sample_id"])
def test_binding_phenotype_refuses_a_blank_or_padded_label(field: str) -> None:
    base: dict[str, Any] = {
        "target": "Reb1",
        "assay": "chip_exo",
        "antibody": _TAP,
        "peak_caller": "ChExMix version: 0.3",
        "genome_build": "sacCer3",
        "peaks": [],
        "sample_id": "1",
    }
    for value in ("", " x"):
        with pytest.raises(ValidationError) as err:
            ProteinDnaBindingPhenotype(**{**base, field: value})
        assert f"{field} must be a non-empty verbatim string" in str(err.value)


def test_the_binding_family_is_registered_under_its_own_tag() -> None:
    assert EXPERIMENT_TYPE_MAP["protein_dna_binding"] is ProteinDnaBindingExperiment
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["protein_dna_binding"]
        is ProteinDnaBindingExperimentReference
    )
    assert [a.value for a in ProteinDnaBindingAssay] == ["chip_exo", "mnase_chip_seq"]


# --------------------------------------------------------------------------- #
# process
# --------------------------------------------------------------------------- #
def _raw_root(tmp_path: Path, drop: str | None = None) -> Path:
    root = tmp_path / "protein_dna_binding_rossi2021"
    _write_soft(root / "raw" / "GSE147927_family.soft.gz", _soft_text())
    _write_tar(root / "raw" / "GSE147927_RAW.tar", drop)
    _write_si(root / "raw" / "si7.xlsx")
    return root


def test_process_stores_one_record_per_peak_file_and_counts_the_rest(
    synthetic: None, tmp_path: Path, raw_pin_calls: list[Any]
) -> None:
    root = _raw_root(tmp_path)
    dataset = r.ProteinDnaBindingRossi2021Dataset(root=str(root))
    assert len(dataset) == 6
    assert raw_pin_calls[-1] == (
        "rossi2021",
        str(root / "raw"),
        {
            "GSE147927_family.soft.gz": r.SOFT.sha256,
            "GSE147927_RAW.tar": r.RAW_TAR.sha256,
            "si7.xlsx": r.SI_SAMPLES.sha256,
        },
    )
    assert dataset.experiment_class is ProteinDnaBindingExperiment
    assert dataset.reference_class is ProteinDnaBindingExperimentReference
    assert dataset.preprocess_raw("df") == "df"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    dataset.close_lmdb()
    records = load_records(str(root))
    by_gsm = {
        rec["experiment"]["phenotype"]["sample_accession"]: rec for rec in records
    }
    assert sorted(by_gsm) == ["GSM1", "GSM2", "GSM3", "GSM4", "GSM5", "GSM6"]

    gsm1 = by_gsm["GSM1"]
    assert gsm1["experiment"]["experiment_type"] == "protein_dna_binding"
    phenotype = gsm1["experiment"]["phenotype"]
    assert (
        phenotype["target"],
        phenotype["assay"],
        phenotype["antibody"],
        phenotype["sample_id"],
        phenotype["replicate_id"],
        phenotype["genome_build"],
        phenotype["peak_caller"],
    ) == ("Reb1", "chip_exo", _TAP, "101", "rep1", "sacCer3", "ChExMix version: 0.3")
    assert phenotype["peaks"] == [
        {"chromosome": "chrXII", "start": 490245, "end": 490246, "score": 1000},
        {"chromosome": "chrVIII", "start": 214606, "end": 214607, "score": 177},
    ]
    perturbation = gsm1["experiment"]["genotype"]["perturbations"][0]
    assert (
        perturbation["systematic_gene_name"],
        perturbation["perturbation_type"],
        perturbation["released_kind"],
    ) == ("Reb1", "released_identifier", "affinity_tag")
    assert gsm1["experiment"]["environment"]["temperature"]["value"] == 25.0
    reference = gsm1["reference"]
    assert (
        reference["genome_reference"]["strain"],
        reference["genome_reference"]["ploidy"],
        reference["phenotype_reference"]["peaks"],
        reference["phenotype_reference"]["target"],
    ) == ("BY4741", "haploid", [], "Reb1")
    assert gsm1["publication"]["doi"] == "10.1038/s41586-021-03314-8"

    # the two replicates of Reb1 are two records, the second under heat shock
    gsm2 = by_gsm["GSM2"]
    assert gsm2["experiment"]["phenotype"]["replicate_id"] == "rep2"
    assert (
        gsm2["experiment"]["environment"]["temperature"]["value"],
        gsm2["experiment"]["environment"]["duration_hours"],
        gsm2["experiment"]["environment"]["pre_culture"]["source_label"],
    ) == (37.0, 0.1, "6 min heat shock")
    assert by_gsm["GSM3"]["reference"]["genome_reference"] == {
        **gsm1["reference"]["genome_reference"],
        "strain": "Y800",
        "ploidy": "diploid",
    }
    # a specific antibody in BY4741 is no edit to the strain
    gsm4 = by_gsm["GSM4"]
    assert gsm4["experiment"]["genotype"]["perturbations"] == []
    assert gsm4["experiment"]["phenotype"]["assay"] == "mnase_chip_seq"
    gsm5 = by_gsm["GSM5"]["experiment"]["genotype"]["perturbations"][0]
    assert (gsm5["systematic_gene_name"], gsm5["released_kind"]) == ("Taf1", None)
    assert [(g["field"], g["reason"]) for g in gsm5["provenance_gaps"]] == [
        ("released_kind", "not_reported_by_primary")
    ]
    # a peak file with no location is a stored result
    gsm6 = by_gsm["GSM6"]["experiment"]
    assert gsm6["phenotype"]["peaks"] == []
    assert gsm6["environment"]["temperature"] is None
    assert [
        (g["field"], g["reason"]) for g in gsm6["environment"]["provenance_gaps"]
    ] == [("temperature", "deferred_pending_source_review")]
    gsm6_tag = gsm6["genotype"]["perturbations"][0]
    assert [(g["field"], g["reason"]) for g in gsm6_tag["provenance_gaps"]] == [
        ("released_kind", "deferred_pending_source_review")
    ]

    held = json.loads((root / "preprocess" / "held_out_samples.json").read_text())
    assert (
        held["released_samples"],
        held["stored_records"],
        held["held_out_samples"],
        held["stored_peaks"],
    ) == (7, 6, 1, 7)
    assert [(x["rule"], x["n_samples"], x["items"]) for x in held["rules"]] == [
        (r.HELD_OUT_BIGWIG, 1, ["107_NoTag_BY4741_ChIP-exo"])
    ]
    with open(root / "preprocess" / "sample_table.csv") as handle:
        table = list(csv.DictReader(handle))
    assert [
        (t["gsm"], t["stored"], t["strain_basis"], t["n_peaks"]) for t in table
    ] == [
        ("GSM1", "True", "TAP-tagged collection", "2"),
        ("GSM2", "True", "TAP-tagged collection", "1"),
        ("GSM3", "True", "HA-tagged collection", "1"),
        ("GSM4", "True", "specific antibody in BY4741", "2"),
        ("GSM5", "True", "strain not stated", "1"),
        ("GSM6", "True", "strain deferred to refs 23 and 36", "0"),
        ("GSM7", "False", "", ""),
    ]
    assert table[1]["treatment"] == "6 min heat shock"


def test_the_family_verifier_passes_the_built_store_and_counts_the_held_out_sample(
    synthetic: None,
    tmp_path: Path,
    raw_pin_calls: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``run_verification`` re-reads the store's own ``raw/`` and writes the report.

    The synthetic release is six peak files (7 locations) and one bigWig member; the
    registry oracles and the SOFT pin are pointed at it, and the paper audits are
    skipped because the temporary data root holds no library mirror.
    """
    from torchcell.verification import runners

    name = "protein_dna_binding_rossi2021"
    root = tmp_path / r.DATASET_ROOT
    soft = _write_soft(root / "raw" / "GSE147927_family.soft.gz", _soft_text())
    _write_tar(root / "raw" / "GSE147927_RAW.tar")
    _write_si(root / "raw" / "si7.xlsx")
    r.ProteinDnaBindingRossi2021Dataset(root=str(root)).close_lmdb()
    spec = {
        **runners.PROTEIN_DNA_BINDING_DATASETS[name],
        "expected_count": 6,
        "expected_locations": 7,
    }
    monkeypatch.setitem(runners.PROTEIN_DNA_BINDING_DATASETS, name, spec)
    monkeypatch.setattr(r, "SOFT", r.SOFT.model_copy(update={"sha256": _sha(soft)}))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))

    report = r.run_verification()
    assert report.passed, report.summary()
    assert report.dataset_name == name
    by_name = {result.name: result for result in report.results}
    assert list(by_name) == [
        "structural",
        "count",
        "sample_uniqueness",
        "released_samples_accounted",
        "location_count",
        "released_peaks",
        "labels_declared",
        "reference_is_the_empty_control",
        "tag_kind_is_stated_or_gapped",
        "assembly_pin_chromosome_names",
        "released_metadata_quotes_are_verbatim",
    ]
    accounted = by_name["released_samples_accounted"].details
    assert (
        accounted["n_released_members"],
        accounted["n_stored"],
        accounted["not_peak_files"],
    ) == (7, 6, ["GSM7_107_NoTag_BY4741.bw"])
    assert by_name["released_peaks"].details["n_locations"] == 7
    assert by_name["tag_kind_is_stated_or_gapped"].details == {
        "n_records": 6,
        "kinds": {"affinity_tag": 3},
        "n_gapped": 2,
        "n_unperturbed": 1,
        "silent": [],
    }
    assert by_name["released_metadata_quotes_are_verbatim"].details["n_quotes"] == 4
    assert (root / "preprocess" / "verification_report.json").exists()

    # the family runner reads the same registry, and an explicit data root wins
    assert runners.run_protein_dna_binding(str(tmp_path)) is True
    # a store one location short of the oracle fails the gate
    monkeypatch.setitem(
        runners.PROTEIN_DNA_BINDING_DATASETS, name, {**spec, "expected_locations": 8}
    )
    short = r.run_verification(str(tmp_path))
    assert not short.passed
    assert [x.name for x in short.results if not x.passed] == ["location_count"]
    assert runners.run_protein_dna_binding(str(tmp_path)) is False


def test_process_refuses_an_archive_that_is_not_the_samples_files(
    synthetic: None, tmp_path: Path
) -> None:
    root = _raw_root(tmp_path, drop="GSM7_107_NoTag_BY4741.bw")
    with pytest.raises(RuntimeError) as err:
        r.ProteinDnaBindingRossi2021Dataset(root=str(root))
    assert (
        str(err.value)
        == "the archive's members are not the samples' supplementary files"
    )


def test_process_refuses_a_peak_member_that_is_not_a_file(
    synthetic: None, tmp_path: Path
) -> None:
    root = _raw_root(tmp_path, drop="GSM1_101_Reb1_rep1_peaks.bed.gz")
    with tarfile.open(root / "raw" / "GSE147927_RAW.tar", "a") as tar:
        info = tarfile.TarInfo("GSM1_101_Reb1_rep1_peaks.bed.gz")
        info.type = tarfile.DIRTYPE
        tar.addfile(info)
    with pytest.raises(RuntimeError) as err:
        r.ProteinDnaBindingRossi2021Dataset(root=str(root))
    assert str(err.value) == "GSM1_101_Reb1_rep1_peaks.bed.gz is not a file"


# --------------------------------------------------------------------------- #
# raw mirror
# --------------------------------------------------------------------------- #
def _staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, str | Path], Path]:
    """Synthetic bytes for the mirror files, pins repointed, the SI file deposited."""
    data_root = tmp_path / "dr"
    mirror = data_root / "torchcell-raw" / r.CITATION_KEY
    staged: dict[str, r.RawFile] = {}
    sources: dict[str, str | Path] = {}
    for name in ("SOFT", "RAW_TAR", "SI_SAMPLES"):
        raw: r.RawFile = getattr(r, name)
        path = tmp_path / "staged" / raw.relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"synthetic {raw.relpath}".encode())
        staged[name] = raw.model_copy(update={"sha256": _sha(path)})
        monkeypatch.setattr(r, name, staged[name])
        sources[raw.relpath] = path
    monkeypatch.setattr(r, "RAW_FILES", tuple(staged.values()))
    monkeypatch.setattr(r, "GEO_FILES", (staged["SOFT"], staged["RAW_TAR"]))
    si = staged["SI_SAMPLES"]
    (mirror / "data").mkdir(parents=True)
    (mirror / si.relpath).write_bytes(Path(sources.pop(si.relpath)).read_bytes())
    manifest = Manifest(
        citation_key=r.CITATION_KEY,
        doi=r.DOI,
        title=r.TITLE,
        files=[r._artifact_record(si, mirror / si.relpath, "2026-12-05")],
        si_data_sources=[si.source_url],
        si_expected=["si7.xlsx"],
        provenance_complete=True,
        created_at="2026-12-05T00:00:00+00:00",
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return sources, data_root


def test_deposit_adds_the_geo_files_and_keeps_the_existing_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources, data_root = _staged(tmp_path, monkeypatch)
    before = r.load_manifest(str(data_root)).files[0]
    root = r.deposit_geo_files(sources, data_root=str(data_root))
    assert root == data_root / "torchcell-raw" / r.CITATION_KEY
    manifest = r.load_manifest(str(data_root))
    assert [f.path for f in manifest.files] == [
        "data/si7.xlsx",
        "data/GSE147927_family.soft.gz",
        "data/GSE147927_RAW.tar",
    ]
    assert manifest.files[0] == before
    tar = manifest.files[2]
    assert tar.retrieval is not None
    assert (
        tar.retrieval.method.value,
        tar.retrieval.retriever,
        tar.retrieval.source_url,
        tar.original_filename,
    ) == (
        "direct_url",
        "torchcell.literature.retrieve.direct_url",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE147nnn/GSE147927/suppl/"
        "GSE147927_RAW.tar",
        "GSE147927_RAW.tar",
    )
    assert manifest.si_data_sources == [
        r.SI_SAMPLES.source_url,
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE147927",
        r.SOFT.source_url,
        r.RAW_TAR.source_url,
    ]
    assert manifest.si_expected == ["si7.xlsx", *r.SI_EXPECTED_GEO]
    assert r.manifest_sha256(manifest, "data/GSE147927_RAW.tar") == r.RAW_TAR.sha256
    with pytest.raises(KeyError):
        r.manifest_sha256(manifest, "absent.txt")
    # a second deposit of the same bytes changes no record; other bytes are refused
    r.deposit_geo_files(sources, data_root=str(data_root))
    again = r.load_manifest(str(data_root))
    assert again.files == manifest.files
    assert again.si_data_sources == manifest.si_data_sources
    (root / r.SOFT.relpath).write_bytes(b"edited")
    with pytest.raises(RuntimeError) as err:
        r.deposit_geo_files(sources, data_root=str(data_root))
    assert (
        str(err.value)
        == f"{root / r.SOFT.relpath} exists with a different sha256; refusing"
    )
    del sources[r.RAW_TAR.relpath]
    with pytest.raises(RuntimeError) as err:
        r.deposit_geo_files(sources, data_root=str(data_root))
    assert str(err.value) == "no source given for data/GSE147927_RAW.tar"


def test_download_links_the_pinned_files_and_refuses_a_manifest_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources, data_root = _staged(tmp_path, monkeypatch)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    r.deposit_geo_files(sources)
    dataset = r.ProteinDnaBindingRossi2021Dataset.__new__(
        r.ProteinDnaBindingRossi2021Dataset
    )
    dataset.root = str(tmp_path / "store")
    r.ProteinDnaBindingRossi2021Dataset.download(dataset)
    raw = tmp_path / "store" / "raw"
    assert sorted(os.listdir(raw)) == [
        "GSE147927_RAW.tar",
        "GSE147927_family.soft.gz",
        "si7.xlsx",
    ]
    mirror = data_root / "torchcell-raw" / r.CITATION_KEY
    assert os.readlink(raw / "si7.xlsx") == str(mirror / "data/si7.xlsx")
    (mirror / r.RAW_TAR.relpath).rename(mirror / "data/moved.tar")
    (raw / "GSE147927_RAW.tar").unlink()
    with pytest.raises(RuntimeError) as err:
        r.ProteinDnaBindingRossi2021Dataset.download(dataset)
    assert str(err.value) == (
        f"required raw artifact missing from mirror: {mirror / r.RAW_TAR.relpath}"
    )
    monkeypatch.setattr(
        r, "RAW_FILES", (r.SOFT.model_copy(update={"sha256": "0" * 64}),)
    )
    with pytest.raises(ManifestPinMismatchError):
        r.ProteinDnaBindingRossi2021Dataset.download(dataset)


def test_main_builds_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    built: list[str] = []

    class _Stub:
        def __init__(self, root: str) -> None:
            built.append(root)

        def __len__(self) -> int:
            return 3

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(r, "ProteinDnaBindingRossi2021Dataset", _Stub)
    with caplog.at_level(logging.INFO, logger=r.log.name):
        r.main()
    assert built == [str(tmp_path / r.DATASET_ROOT)]
    assert [rec.getMessage() for rec in caplog.records if rec.name == r.log.name] == [
        "Rossi2021: 3 records"
    ]


def test_every_antibody_rule_is_disjoint_and_sourced() -> None:
    named = set(r.SPECIFIC_ANTIBODIES)
    assert len(named) == 14
    assert named.isdisjoint(r.UNNAMED_ANTIBODIES)
    assert r.WEIL_ANTIBODIES.isdisjoint(r.PUBLISHED_ANTIBODIES)
    assert r.UNNAMED_ANTIBODIES == {
        "Weil Lab",
        "Abcam ab56",
        "Abcam 18181",
        "Abcam ab61411",
    }
    assert {r.TAP_ANTIBODY.value, r.HA_ANTIBODY.value}.isdisjoint(
        named | r.UNNAMED_ANTIBODIES
    )
    assert {v.provenance.sha256 for v in r.SOURCED_VALUES} == {
        r.PAPER_MD_SHA256,
        r.SOFT.sha256,
    }
    assert [g.field for g in r.PROVENANCE_GAPS] == [
        "released_kind",
        "released_kind",
        "temperature",
    ]
    assert (r.EXPECTED_RECORDS + r.EXPECTED_HELD_OUT, r.N_GEO_SAMPLES) == (1251, 1251)


# --------------------------------------------------------------------------- #
# the real mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ.get("DATA_ROOT", "")


def _mirror_file(raw: r.RawFile) -> Path:
    return Path(_data_root()) / r.RAW_DIR_REL / raw.relpath


@pytest.mark.data
@pytest.mark.skipif(
    not _mirror_file(r.RAW_TAR).exists(), reason="Rossi 2021 raw mirror not present"
)
def test_the_release_is_the_pinned_gse147927() -> None:
    for raw in r.RAW_FILES:
        assert _mirror_file(raw).stat().st_size == raw.bytes
        assert _sha(_mirror_file(raw)) == raw.sha256
    samples = r.read_soft(_mirror_file(r.SOFT))
    r.check_si_agrees(samples, r.read_si_samples(_mirror_file(r.SI_SAMPLES)))
    with_peaks = [s for s in samples if s.has_peak_file]
    assert (len(samples), len(with_peaks)) == (1251, r.EXPECTED_RECORDS)
    assert len(samples) - len(with_peaks) == r.EXPECTED_HELD_OUT
    n_peaks = 0
    bases: dict[str, int] = {}
    with tarfile.open(_mirror_file(r.RAW_TAR)) as tar:
        assert set(tar.getnames()) == {s.supplementary_file for s in samples}
        for sample in with_peaks:
            member = tar.extractfile(sample.supplementary_file)
            assert member is not None
            peaks = r.read_peaks(member.read(), sample.supplementary_file)
            n_peaks += len(peaks)
            if sample.gsm == "GSM4449150":
                assert (sample.title, len(peaks)) == ("14449_Aap1_rep1_ChIP-exo", 30)
                assert peaks[0] == BindingPeak(
                    chromosome="chrXII", start=490245, end=490246, score=1000
                )
            basis = r.strain_of(sample).basis
            bases[basis] = bases.get(basis, 0) + 1
            r.environment_of(sample)
    assert n_peaks == r.EXPECTED_PEAKS
    assert bases == {
        "TAP-tagged collection": 1060,
        "HA-tagged collection": 40,
        "specific antibody in BY4741": 27,
        "strain not stated": 24,
        "strain deferred to refs 23 and 36": 11,
    }


@pytest.mark.data
@pytest.mark.skipif(
    not (
        Path(_data_root()) / "torchcell-library" / r.CITATION_KEY / r.PAPER_MD
    ).exists(),
    reason="Rossi 2021 library mirror not present",
)
def test_every_quote_reads_from_its_pinned_source() -> None:
    paper_path = Path(_data_root()) / "torchcell-library" / r.CITATION_KEY / r.PAPER_MD
    assert _sha(paper_path) == r.PAPER_MD_SHA256
    paper = paper_path.read_text(encoding="utf-8")
    with gzip.open(_mirror_file(r.SOFT), "rt", encoding="utf-8") as handle:
        soft = handle.read()
    for value in r.SOURCED_VALUES:
        text = paper if value.provenance.source_uri == r.PAPER_MD else soft
        assert value.quote in text, value.quote
    assert r._Q_GENOME in paper
    assert r._Q_PUBLISHED_DATASETS in paper
    assert r._Q_HEAT_SHOCK_DEFERRAL in paper
