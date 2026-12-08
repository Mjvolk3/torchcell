# tests/torchcell/datasets/ecoli/test_reyes2011.py
# [[tests.torchcell.datasets.ecoli.test_reyes2011]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/ecoli/test_reyes2011.py
"""Reyes 2011 GSE26223: the SOFT parser, the record builders, the counts, the pins.

Hermetic tests build a store from a small synthetic family SOFT file; ``data`` tests
read the deposited ``GSE26223_family.soft.gz`` and the paper's pinned OCR text.
"""

from __future__ import annotations

import gzip
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from torchcell.data.experiment_dataset import file_sha256
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    GeneAdditionPerturbation,
    Localization,
    MeasurementType,
    ReferenceGenome,
    SampleUnit,
    SmallMoleculePerturbation,
)
from torchcell.datasets.ecoli import reyes2011 as m
from torchcell.literature.manifest import Manifest
from torchcell.verification.sourced import audit_sourced_value

REFERENCE = ReferenceGenome(
    species="Escherichia coli",
    strain="BW25113",
    assembly_set="ecoli_K12_BW25113_ASM75055v1",
    assembly_accession="GCA_000750555.1",
)
PROBE = m.Probe(
    platform_id="2669", probe_name="A_07_P000001", orf="b0593", gene_symbol="entC"
)
SAMPLE = m.Sample(
    accession="GSM643835",
    title="Butanol_Challenge_Step_3-1",
    arm="Butanol_Challenge",
    step=3,
    replicate=1,
    cells=(("2669", "1.02348"),),
)

PLATFORM_ROWS = (
    ("1", "GE_BrightCorner", "", ""),
    ("27", "A_07_P005810", "b3786", "rffE"),
    ("36", "A_07_P010040", "c_0042", "yaaX"),
    ("39", "A_07_P017232", "Z1234", "setC"),
)
SAMPLE_TABLES = (
    ("GSM1", "Butanol_Challenge_Step_1-1", ("0.46286", "1.47312", "")),
    ("GSM2", "Control_Step_1-1", ("0.50617", "", "1.421")),
    ("GSM3", "Butanol_Challenge_Step_4-2", ("-0.08202", "-0.27217", "-0.01964")),
)


def soft_text(
    tables: tuple[tuple[str, str, tuple[str, ...]], ...] = SAMPLE_TABLES,
    platform_header: str = "ID\tCOL\tNAME\tORF\tGENE_SYMBOL",
    sample_header: str = "ID_REF\tVALUE",
    ids: tuple[str, ...] = ("27", "36", "39"),
) -> str:
    lines = ["^SERIES = GSE26223", "^PLATFORM = GPL8984", "!platform_table_begin"]
    lines.append(platform_header)
    lines += [f"{i}\t9\t{name}\t{orf}\t{sym}" for i, name, orf, sym in PLATFORM_ROWS]
    lines.append("!platform_table_end")
    for accession, title, values in tables:
        lines += [
            f"^SAMPLE = {accession}",
            f"!Sample_title = {title}",
            "#ID_REF = ",
            "!sample_table_begin",
            sample_header,
        ]
        lines += [f"{i}\t{v}" for i, v in zip(ids, values, strict=True)]
        lines.append("!sample_table_end")
    return "\n".join(lines) + "\n"


def write_soft(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    return path


# --------------------------------------------------------------------------- #
# Record builders
# --------------------------------------------------------------------------- #
def test_genotype_is_a_plasmid_borne_copy_under_the_released_identifier() -> None:
    (perturbation,) = m.genotype(PROBE).perturbations
    assert isinstance(perturbation, GeneAdditionPerturbation)
    assert perturbation.systematic_gene_name == "b0593"
    assert perturbation.perturbed_gene_name == "entC"
    assert perturbation.gene_namespace == "ecoli_k12_mg1655_bnumber"
    assert perturbation.localization is Localization.episomal_replicon
    assert perturbation.is_heterologous is False
    assert perturbation.construct_name == "pSMART-LC Kan"
    assert perturbation.placement is None
    assert [g.field for g in perturbation.provenance_gaps] == ["placement"]


@pytest.mark.parametrize("orf", ["c_0042", "Z1234", "ECs0001", "ABE-0000001"])
def test_a_probe_of_another_strain_keeps_its_released_identifier(orf: str) -> None:
    probe = PROBE.model_copy(update={"orf": orf})
    assert m.genotype(probe).perturbations[0].systematic_gene_name == orf


@pytest.mark.parametrize(("step", "percent"), [(1, 0.5), (2, 0.9), (3, 1.3), (4, 1.7)])
def test_challenge_step_carries_its_butanol_concentration(
    step: int, percent: float
) -> None:
    env = m.environment("Butanol_Challenge", step)
    (perturbation,) = env.perturbations
    assert isinstance(perturbation, SmallMoleculePerturbation)
    # The paper writes "n-butanol"; the loader passes that label as the lookup key and
    # the record carries butan-1-ol's identity. The molecule is pinned here, not a
    # spelling: ``Compound.name`` is the table row's canonical name, which is the
    # curator's to choose (compound_identity.py, "Canonical-name policy").
    assert perturbation.compound.pubchem_cid == 263
    assert perturbation.compound.inchikey == "LRHPLDYGYMQRHN-UHFFFAOYSA-N"
    assert perturbation.compound.chebi_id == "CHEBI:28885"
    assert perturbation.compound.provenance_gaps == []
    assert perturbation.concentration.value == percent
    assert perturbation.concentration.unit is ConcentrationUnit.percent_v_v
    assert env.media.base_medium == "M9"
    glucose = env.media.components[0].concentration
    assert glucose is not None and glucose.value == 5.0
    assert env.temperature is None
    assert [g.field for g in env.provenance_gaps] == ["temperature"]


def test_control_step_has_no_butanol() -> None:
    assert m.environment("Control", 2).perturbations == []


def test_reference_is_the_unchallenged_library_in_lb_at_37() -> None:
    env = m.reference_environment()
    assert env.media.base_medium == "LB"
    assert env.temperature is not None and env.temperature.value == 37.0
    assert m.reference_phenotype().environment_response == 0.0


def test_phenotype_is_one_array_value_with_its_step_and_array() -> None:
    phenotype = m.phenotype(1.02348, SAMPLE)
    assert phenotype.measurement_type is MeasurementType.log2_ratio
    assert phenotype.assay_type is AssayType.other
    assert phenotype.environment_response == 1.02348
    assert phenotype.n_samples == 1
    assert phenotype.sample_unit is SampleUnit.technical_replicate
    assert phenotype.screen_id == "Butanol_Challenge_Step_3"
    assert phenotype.replicate_id == "Butanol_Challenge_Step_3-1"
    assert phenotype.environment_response_uncertainty is None
    assert {g.field for g in phenotype.provenance_gaps} == {
        "environment_response_uncertainty",
        "environment_response_se",
    }


# --------------------------------------------------------------------------- #
# The SOFT parser
# --------------------------------------------------------------------------- #
def test_read_soft_keeps_every_cell_and_only_the_used_platform_rows(
    tmp_path: Path,
) -> None:
    release = m.read_soft(write_soft(tmp_path / "f.soft.gz", soft_text()))
    assert list(release.probes) == ["27", "36", "39"]
    assert release.probes["36"].orf == "c_0042"
    assert release.probes["27"].probe_name == "A_07_P005810"
    assert [(s.accession, s.arm, s.step, s.replicate) for s in release.samples] == [
        ("GSM1", "Butanol_Challenge", 1, 1),
        ("GSM2", "Control", 1, 1),
        ("GSM3", "Butanol_Challenge", 4, 2),
    ]
    assert release.samples[0].cells == (
        ("27", "0.46286"),
        ("36", "1.47312"),
        ("39", ""),
    )
    assert release.samples[2].screen == "Butanol_Challenge_Step_4"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"platform_header": "ID\tCOL\tNAME\tORF\tSYMBOL"}, "lacks columns"),
        ({"sample_header": "ID_REF\tVALUE\tFLAG"}, "sample table header"),
        ({"tables": (("GSM1", "Step_1", ("1", "2", "3")),)}, "unreadable sample title"),
        ({"ids": ("27", "36", "99")}, "unknown platform ids"),
    ],
)
def test_read_soft_refuses_a_layout_it_does_not_pin(
    tmp_path: Path, kwargs: dict[str, object], message: str
) -> None:
    path = write_soft(tmp_path / "f.soft.gz", soft_text(**kwargs))  # type: ignore[arg-type]
    with pytest.raises(m.SoftFormatError, match=message):
        m.read_soft(path)


# --------------------------------------------------------------------------- #
# Hermetic build
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data root whose raw mirror holds the synthetic SOFT file and its manifest."""
    data_root = tmp_path / "data_root"
    soft = write_soft(m.raw_mirror_dir(str(data_root)) / m.SOFT_RELPATH, soft_text())
    sha = file_sha256(soft)
    manifest = Manifest(
        citation_key=m.CITATION_KEY,
        doi=m.PAPER_DOI,
        title="t",
        files=[],
        created_at="2026-12-07T00:00:00+00:00",
    )
    (m.raw_mirror_dir(str(data_root)) / "manifest.json").write_text(
        manifest.model_dump_json()
    )
    monkeypatch.setattr(m, "SOFT_SHA256", sha)
    monkeypatch.setattr(m, "EXPECTED_SAMPLES", 3)
    monkeypatch.setattr(m, "EXPECTED_PROBES", 3)
    monkeypatch.setattr(m, "EXPECTED_CELLS", 9)
    monkeypatch.setattr(m, "EXPECTED_EMPTY_CELLS", 2)
    monkeypatch.setattr(m, "EXPECTED_RECORDS", 7)
    monkeypatch.setattr(m, "assembly_reference", lambda strain: REFERENCE)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    m.deposit_soft(soft, str(data_root))
    return data_root


def test_deposit_soft_records_the_retrieval_and_is_idempotent(
    fake_mirror: Path, tmp_path: Path
) -> None:
    soft = m.raw_mirror_dir(str(fake_mirror)) / m.SOFT_RELPATH
    m.deposit_soft(soft, str(fake_mirror))
    manifest = m.load_manifest(str(fake_mirror))
    (record,) = manifest.files
    assert record.path == m.SOFT_RELPATH
    assert record.sha256 == m.SOFT_SHA256
    assert record.retrieval is not None and record.retrieval.source_url == m.SOFT_URL
    assert manifest.si_data_sources == [m.SOFT_URL]
    assert m.manifest_sha256(manifest, m.SOFT_RELPATH) == m.SOFT_SHA256
    with pytest.raises(KeyError):
        m.manifest_sha256(manifest, "geo/absent.gz")
    other = write_soft(tmp_path / "other.soft.gz", soft_text(ids=("27", "36", "1")))
    with pytest.raises(RuntimeError, match="not the pinned"):
        m.deposit_soft(other, str(fake_mirror))


def test_deposit_soft_refuses_to_overwrite_different_bytes(
    fake_mirror: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = write_soft(tmp_path / "other.soft.gz", soft_text(ids=("27", "36", "1")))
    monkeypatch.setattr(m, "SOFT_SHA256", file_sha256(other))
    with pytest.raises(RuntimeError, match="different sha256"):
        m.deposit_soft(other, str(fake_mirror))


def test_hermetic_build_stores_every_numeric_cell(fake_mirror: Path) -> None:
    root = fake_mirror / m.DATASET_ROOT_REL
    dataset = m.ButanolLibraryEnrichmentReyes2011Dataset(root=str(root))
    assert dataset.organism.value == "ecoli"
    assert dataset.raw_file_names == [m.SOFT_NAME]
    assert len(dataset) == 7
    records = [dataset[i] for i in range(len(dataset))]
    keyed = {
        (
            r["experiment"]["genotype"]["perturbations"][0]["systematic_gene_name"],
            r["experiment"]["phenotype"]["replicate_id"],
        ): r
        for r in records
    }
    assert len(keyed) == 7
    record = keyed[("c_0042", "Butanol_Challenge_Step_4-2")]
    assert record["experiment"]["phenotype"]["environment_response"] == -0.27217
    assert record["experiment"]["phenotype"]["screen_id"] == "Butanol_Challenge_Step_4"
    dose = record["experiment"]["environment"]["perturbations"][0]["concentration"]
    assert dose["value"] == 1.7
    assert record["reference"]["phenotype_reference"]["environment_response"] == 0.0
    assert record["reference"]["genome_reference"]["strain"] == "BW25113"
    control = keyed[("Z1234", "Control_Step_1-1")]
    assert control["experiment"]["phenotype"]["environment_response"] == 1.421
    assert control["experiment"]["environment"]["perturbations"] == []
    assert ("Z1234", "Butanol_Challenge_Step_1-1") not in keyed

    ledger = json.loads((root / "preprocess" / "not_stored.json").read_text())
    assert ledger["released_cells"] == 9
    assert ledger["stored_records"] == 7
    assert ledger["not_stored"][0]["cells"] == 2
    assert ledger["not_stored"][0]["orfs_by_sample"] == {
        "GSM1": ["Z1234"],
        "GSM2": ["c_0042"],
        "GSM3": [],
    }
    sourced = json.loads((root / "preprocess" / "sourced_values.json").read_text())
    assert set(sourced) == {"paper", "geo_soft"}
    assert dataset.preprocess_raw(None) is None
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


def test_build_refuses_a_release_count_that_is_not_pinned(
    fake_mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "EXPECTED_CELLS", 10)
    with pytest.raises(RuntimeError, match="3 samples, 3 probes and 9 cells"):
        m.ButanolLibraryEnrichmentReyes2011Dataset(
            root=str(fake_mirror / m.DATASET_ROOT_REL)
        )


def test_build_refuses_a_record_count_that_is_not_pinned(
    fake_mirror: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "EXPECTED_RECORDS", 8)
    with pytest.raises(RuntimeError, match="wrote 7 records and skipped 2"):
        m.ButanolLibraryEnrichmentReyes2011Dataset(
            root=str(fake_mirror / m.DATASET_ROOT_REL)
        )


# --------------------------------------------------------------------------- #
# The deposited release
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ.get("DATA_ROOT", "")


@pytest.mark.data
def test_raw_file_is_the_pinned_one() -> None:
    soft = m.raw_mirror_dir(_data_root()) / m.SOFT_RELPATH
    assert file_sha256(soft) == (
        "b8702b543d961005dd9f7097dc4db297c6810f4d3daa6f59f53de8cb92a001be"
    )
    assert m.manifest_sha256(m.load_manifest(_data_root()), m.SOFT_RELPATH) == (
        m.SOFT_SHA256
    )


@pytest.mark.data
def test_release_counts_and_named_values() -> None:
    release = m.read_soft(m.raw_mirror_dir(_data_root()) / m.SOFT_RELPATH)
    assert len(release.samples) == 16
    assert len(release.probes) == 4062
    assert all(len(s.cells) == 4062 for s in release.samples)
    cells = [text for s in release.samples for _, text in s.cells]
    assert len(cells) == 64992
    assert sum(text == "" for text in cells) == 1276
    assert len(cells) - 1276 == m.EXPECTED_RECORDS == 63716
    assert {s.accession: sum(t == "" for _, t in s.cells) for s in release.samples} == {
        "GSM643831": 6,
        "GSM643832": 3,
        "GSM643833": 198,
        "GSM643834": 98,
        "GSM643835": 5,
        "GSM643836": 3,
        "GSM643837": 2,
        "GSM643838": 92,
        "GSM643839": 27,
        "GSM643840": 29,
        "GSM643841": 41,
        "GSM643842": 36,
        "GSM643843": 24,
        "GSM643844": 51,
        "GSM643845": 643,
        "GSM643846": 18,
    }
    assert Counter((s.arm, s.step) for s in release.samples) == Counter(
        {
            (arm, step): 2
            for arm in ("Butanol_Challenge", "Control")
            for step in range(1, 5)
        }
    )
    orfs = [p.orf for p in release.probes.values()]
    assert len(set(orfs)) == 4062
    assert sum(o.startswith("b") for o in orfs) == 3551
    assert sum(o.startswith("c_") for o in orfs) == 304
    assert sum(o.startswith("Z") for o in orfs) == 183
    assert sum(o.startswith("ECs") for o in orfs) == 23
    assert sum(o.startswith("ABE-") for o in orfs) == 1

    by_title = {s.title: dict(s.cells) for s in release.samples}
    by_symbol = {p.gene_symbol: p for p in release.probes.values()}
    assert by_symbol["entC"].orf == "b0593"
    assert by_symbol["feoA"].orf == "b3408"
    ent_c, ast_e = by_symbol["entC"].platform_id, by_symbol["astE"].platform_id
    assert by_title["Butanol_Challenge_Step_1-1"][ent_c] == "-0.88417"
    assert by_title["Butanol_Challenge_Step_3-1"][ent_c] == "1.02348"
    assert by_title["Control_Step_3-1"][ent_c] == "-0.52134"
    assert by_title["Butanol_Challenge_Step_4-2"][ent_c] == "1.06343"
    assert by_title["Butanol_Challenge_Step_1-1"][ast_e] == "-1.20473"
    assert by_title["Butanol_Challenge_Step_1-2"][ast_e] == ""
    assert by_title["Butanol_Challenge_Step_1-1"]["27"] == "0.46286"


@pytest.mark.data
def test_every_quote_is_verbatim_in_its_pinned_source() -> None:
    library = Path(_data_root()) / "torchcell-library"
    assert all(audit_sourced_value(v, library).passed for v in m.PAPER_SOURCED.values())
    soft = m.raw_mirror_dir(_data_root()) / m.SOFT_RELPATH
    with gzip.open(soft, "rt", encoding="utf-8") as handle:
        text = handle.read()
    assert all(v.quote in text for v in m.SOFT_SOURCED.values())


# --------------------------------------------------------------------------- #
# Verification entry point
# --------------------------------------------------------------------------- #
def test_registry_entry_states_the_released_counts() -> None:
    from torchcell.verification import runners

    spec = runners.ENVIRONMENT_RESPONSE_DATASETS[m.REGISTRY_NAME]
    assert spec["root"] == m.DATASET_ROOT_REL
    assert spec["expected_count"] == m.EXPECTED_RECORDS == 63716
    assert spec["provenance"].sha256 == m.SOFT_SHA256
    assert spec["provenance"].citation_key == m.CITATION_KEY


def test_verify_build_runs_the_family_gate_on_the_registered_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification import runners
    from torchcell.verification.report import Provenance, VerificationReport

    report = VerificationReport(
        dataset_name=m.REGISTRY_NAME, provenance=Provenance(source_uri="stand-in")
    )
    calls: list[tuple[str, str]] = []

    def entry(name: str, data_root: str) -> VerificationReport:
        calls.append((name, data_root))
        return report

    monkeypatch.setattr(runners, "verify_environment_response_entry", entry)
    root = tmp_path / m.DATASET_ROOT_REL
    assert m.verify_build(str(root), data_root=str(tmp_path)) is report
    assert calls == [(m.REGISTRY_NAME, str(tmp_path))]
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert m.verify_build(str(root)) is report
    with pytest.raises(ValueError, match="is not the registered store"):
        m.verify_build(str(tmp_path / "elsewhere"), data_root=str(tmp_path))
