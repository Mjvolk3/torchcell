# tests/torchcell/datasets/scerevisiae/test_goldstein2025.py
# [[tests.torchcell.datasets.scerevisiae.test_goldstein2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_goldstein2025.py
"""Goldstein 2025 loader, built end to end on a hand-written synthetic deposit.

The deposit reuses the Hale 2024 synthetic segregant table, genotype matrix and
genomes-tier sets (``_hale2024_synthetic``: barcodes GBY -> x_BY_BYx, GA1 and GA2 ->
segA, GB1 -> segB, GC1 -> segC). Guides: gA (YAL001C, AAA1), gB (YBL001C, gene_name NA),
control gRNAs c1 and c2 (gene_orf NA). Released rows (geno_bc, guide_bc, guide, fitness,
error), in file order:

    R_ATC (Supplemental Information 10)      R_CON (Supplemental Information 11)
    GA1 b1 gA  -0.30  0.050   record 0       GA1 b1 gA   0.10  0.040   record 4
    GA2 b2 gA  -0.28  0.051   record 1       GA1 b3 gB   0.06  0.041   record 5
    GB1 b4 gB  -0.10  0.052   record 2       GB1 b4 gB  -0.05  0.042   record 6
    GBY b5 gB   0.02  0.053   record 3       GBY b5 gB   0.00  0.043   record 7
    GB1 b6 c1   0.01  0.054   control        GC1 b9 gA   0.03  0.044   record 8
    GA1 b7 c2  -0.02  0.055   control        GB1 b6 c1  -0.14  0.045   control

12 released rows, 9 records, 3 control lineages ledgered (2 + 1). Lineages b1, b4 and b5
are in both assays; b2 only in R_ATC; b3 and b9 only in R_CON (segC has records only in
R_CON, as BYa_1C_D8 does in the release).
"""

from __future__ import annotations

import hashlib
import io
import os
import pickle
import zipfile
from pathlib import Path
from typing import Any

import lmdb
import pandas as pd
import pytest

from tests.torchcell.datasets.scerevisiae import _hale2024_synthetic as syn
from torchcell.data import ManifestPinMismatchError, Organism
from torchcell.datamodels.media import SC_URA
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    CrisprInterferencePerturbation,
    MeasurementType,
    MediaComponentRole,
    PerturbedSegregantGenotype,
    SampleUnit,
    SegregantPerturbationExperiment,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import goldstein2025 as g
from torchcell.datasets.scerevisiae import hale2024
from torchcell.literature.manifest import ROLE_SI_DATA, ArtifactRecord, Manifest
from torchcell.verification.sourced import audit_sourced_value

#: (geno_bc, guide_bc, guide, fitness, error)
ROWS: dict[str, list[tuple[str, str, str, float, float]]] = {
    "R_ATC": [
        ("GA1", "b1", "gA", -0.30, 0.050),
        ("GA2", "b2", "gA", -0.28, 0.051),
        ("GB1", "b4", "gB", -0.10, 0.052),
        ("GBY", "b5", "gB", 0.02, 0.053),
        ("GB1", "b6", "c1", 0.01, 0.054),
        ("GA1", "b7", "c2", -0.02, 0.055),
    ],
    "R_CON": [
        ("GA1", "b1", "gA", 0.10, 0.040),
        ("GA1", "b3", "gB", 0.06, 0.041),
        ("GB1", "b4", "gB", -0.05, 0.042),
        ("GBY", "b5", "gB", 0.00, 0.043),
        ("GC1", "b9", "gA", 0.03, 0.044),
        ("GB1", "b6", "c1", -0.14, 0.045),
    ],
}
ORF = {"gA": "YAL001C", "gB": "YBL001C", "c1": "NA", "c2": "NA"}
GENE_NAME = {"gA": "AAA1", "gB": "NA", "c1": "NA", "c2": "NA"}
CODE = {
    "data_processing/EIGHT_fitseq.job": b"fitseq.py -i in.csv -t 0 2 4 6 -m 200\n",
    "analysis_scripts/2_R_BAR_flasknorm_V20.R": b"atc$fitness = atc$raw_fitness\n",
    "analysis_scripts/1_R_BAR_CLEAN_V20.R": b"third <- list(100, 2, 5)\n",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lineage_csv(screen: str, rows: list[tuple[str, str, str, float, float]]) -> bytes:
    """The released column layout, leading unnamed R row-name column included."""
    out = [
        {
            "": i + 1, "geno_bc": bc, "guide_bc": gbc, "T0": 10.0, "T1": 9.0,
            "T2": 8.0, "T3": 7.0, "raw_fitness": fit + 0.1, "error": err,
            "log_likelihood": 20.0, "seg_name": syn.SEG_NAME_OF[bc],
            "genotype": syn.GENOTYPE_OF[bc], "guide_seq": guide,
            "gene_orf": ORF[guide], "gene_name": GENE_NAME[guide],
            "guide_category": "E", "fitness": fit,
        }
        for i, (bc, gbc, guide, fit, err) in enumerate(rows)
    ]  # fmt: skip
    buffer = io.StringIO()
    pd.DataFrame(out).to_csv(buffer, index=False)
    return buffer.getvalue().encode()


def _source_data() -> dict[str, bytes]:
    table = pd.DataFrame(
        [(n, bc, bc[::-1], geno, flag) for n, bc, geno, flag in syn.SEGREGANTS],
        columns=["seg_name", "geno_bc", "rev_geno_bc", "genotype", "genotype_data"],
    )
    matrix = pd.DataFrame(syn.MARKERS, columns=["c", "p"])
    matrix.insert(2, "gp", matrix["p"] + (matrix["c"] - 1) * 1000)
    for name, calls in syn.CALLS.items():
        matrix[name] = calls
    return {
        f"source_data/{g.SEGREGANT_TABLE}": table.to_csv(index=False).encode(),
        f"source_data/{g.MATRIX}": matrix.to_csv(
            sep="\t", index=False, na_rep="NA"
        ).encode(),
    }


def _zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def write_deposit(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: dict[str, list[tuple[str, str, str, float, float]]] | None = None,
    source_data: dict[str, bytes] | None = None,
) -> Path:
    """Write the figshare deposit as mirrored (zips + manifest) and repoint the pins."""
    rows = rows or ROWS
    members = {**(source_data or _source_data()), **CODE}
    syn.write_release(root)  # the genomes-tier sets both parents pin
    mirror = root / g.RAW_DIR_REL
    (mirror / "data").mkdir(parents=True)
    for spec in g.ASSAYS:
        _zip(
            mirror / "data" / spec.released_file,
            {spec.zip_member: _lineage_csv(spec.screen_id, rows[spec.screen_id])},
        )
    for container in g.CONTAINER_SHA256:
        prefix = Path(container).name.removesuffix(".zip") + "/"
        _zip(
            mirror / container,
            {k: v for k, v in members.items() if k.startswith(prefix)},
        )
    deposited = [f"data/{g.SI10}", f"data/{g.SI11}", *g.CONTAINER_SHA256]
    sha = {rel: _sha((mirror / rel).read_bytes()) for rel in deposited}
    manifest = Manifest(
        citation_key=g.CITATION_KEY,
        doi=g.PAPER_DOI,
        files=[
            ArtifactRecord(
                path=rel,
                role=ROLE_SI_DATA,
                bytes=(mirror / rel).stat().st_size,
                sha256=sha[rel],
                source=f"https://example.org/{Path(rel).name}",
            )
            for rel in deposited
        ],
        provenance_complete=True,
        created_at="2026-12-06T00:00:00+00:00",
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    zip_members = {
        rel: m.model_copy(update={"sha256": _sha(members[m.member])})
        for rel, m in g.ZIP_MEMBERS.items()
    }
    monkeypatch.setenv("DATA_ROOT", str(root))
    monkeypatch.setattr(
        g, "CONTAINER_SHA256", {rel: sha[rel] for rel in g.CONTAINER_SHA256}
    )
    monkeypatch.setattr(g, "ZIP_MEMBERS", zip_members)
    monkeypatch.setattr(
        g,
        "RAW_FILES",
        {
            name: raw.model_copy(
                update={
                    "sha256": sha[raw.relpath]
                    if raw.relpath in sha
                    else zip_members[raw.relpath].sha256
                }
            )
            for name, raw in g.RAW_FILES.items()
        },
    )
    released = {k: len(v) for k, v in rows.items()}
    gene = {k: sum(ORF[r[2]] != "NA" for r in v) for k, v in rows.items()}
    monkeypatch.setattr(
        g,
        "ASSAYS",
        [
            a.model_copy(
                update={
                    "released_rows": released[a.screen_id],
                    "gene_rows": gene[a.screen_id],
                }
            )
            for a in g.ASSAYS
        ],
    )
    monkeypatch.setattr(g, "EXPECTED_RECORDS", sum(gene.values()))
    monkeypatch.setattr(g, "COMMIT_EVERY", 4)
    return mirror


def _build(root: Path) -> g.CrispriSegregantGoldstein2025Dataset:
    g.deposit_zip_members()
    return g.CrispriSegregantGoldstein2025Dataset(
        root=str(root / "store"),
        genome=syn.StubGenome(),  # type: ignore[arg-type]
    )


@pytest.fixture
def built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> g.CrispriSegregantGoldstein2025Dataset:
    write_deposit(tmp_path, monkeypatch)
    return _build(tmp_path)


def _typed(dataset: g.CrispriSegregantGoldstein2025Dataset, idx: int) -> Any:
    return dataset.transform_item(dataset[idx])


# --------------------------------------------------------------------------- #
# Release shape and sourced constants
# --------------------------------------------------------------------------- #
def test_released_stored_and_held_out_counts_add_up() -> None:
    assert [(a.screen_id, a.released_rows, a.gene_rows) for a in g.ASSAYS] == [
        ("R_ATC", 3101845, 3063933),
        ("R_CON", 3039903, 3003157),
    ]
    assert g.RELEASED_ROWS == 6141748
    assert g.EXPECTED_RECORDS == 6067090
    assert g.CONTROL_LINEAGES == 37912 + 36746 == 74658
    assert g.RELEASED_ROWS == g.EXPECTED_RECORDS + g.CONTROL_LINEAGES
    assert g.PRE_QC_ROWS_NOT_RELEASED_AS_LINEAGES == (
        (7149294 - 3101845) + (6646048 - 3039903)
    )
    assert g.CrispriSegregantGoldstein2025Dataset.organism is Organism.scerevisiae
    assert list(g.RAW_FILES) == [g.SI10, g.SI11, g.MATRIX, g.SEGREGANT_TABLE]


def test_the_respiratory_medium_is_sc_ura_with_glucose_replaced() -> None:
    medium = g.SC_URA_GLYCEROL_ETHANOL
    carbon = [
        (c.compound.name, c.concentration.value, c.concentration.unit)
        for c in medium.components
        if c.role is MediaComponentRole.carbon_source and c.concentration is not None
    ]
    assert carbon == [
        ("glycerol", 2.0, ConcentrationUnit.percent),
        ("ethanol", 2.0, ConcentrationUnit.percent),
    ]
    names = [c.compound.name for c in medium.components]
    assert "D-glucose" not in names
    assert len(names) == len(SC_URA.components) + 1
    assert [d.name for d in medium.dropouts] == ["uracil"]
    assert medium.provenance[-1] is g.RESPIRATORY_MEDIUM


def test_environments_differ_only_in_the_inducer() -> None:
    induced = g.CrispriSegregantGoldstein2025Dataset.environment_for(True)
    control = g.CrispriSegregantGoldstein2025Dataset.environment_for(False)
    (atc,) = induced.perturbations
    assert atc.compound.name == "anhydrotetracycline"  # type: ignore[union-attr]
    assert atc.concentration.value == 0.25  # type: ignore[union-attr]
    assert atc.concentration.unit.value == "ug/mL"  # type: ignore[union-attr]
    assert control.perturbations == []
    for environment in (induced, control):
        assert environment.temperature is not None
        assert environment.temperature.value == 30.0
        assert environment.aerobicity == "aerobic"
        assert environment.duration_hours == 72.0
        assert environment.duration_generations == 6.0
        assert environment.media.name == g.SC_URA_GLYCEROL_ETHANOL.name
    assert g.FITSEQ_TIME_AXIS.value == [0.0, 2.0, 4.0, 6.0]
    assert [sv.value for sv in g.DEFERRED_TO_HALE[:2]] == [
        "dCas9-Mxi1",
        UncertaintyType.standard_error,
    ]


# --------------------------------------------------------------------------- #
# Zip-member deposit
# --------------------------------------------------------------------------- #
def test_deposit_extracts_each_member_once_and_records_its_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = write_deposit(tmp_path, monkeypatch)
    assert g.deposit_zip_members() == list(g.ZIP_MEMBERS)
    manifest = g.load_manifest()
    assert len(manifest.files) == 5 + 5
    record = g.manifest_record(manifest, g.FITSEQ_JOB_REL)
    assert (mirror / g.FITSEQ_JOB_REL).read_bytes() == (
        b"fitseq.py -i in.csv -t 0 2 4 6 -m 200\n"
    )
    assert record.sha256 == _sha(CODE["data_processing/EIGHT_fitseq.job"])
    assert record.bytes == 38
    assert record.retrieval is not None
    assert record.retrieval.retriever == "torchcell.literature.retrieve.zip_member"
    assert record.retrieval.params == {
        "url": "https://example.org/data_processing.zip",
        "member": "data_processing/EIGHT_fitseq.job",
        "container_sha256": g.CONTAINER_SHA256[g.DATA_PROCESSING_ZIP_REL],
    }
    # A second run finds every file and every record in place and adds nothing.
    assert g.deposit_zip_members() == []
    assert len(g.load_manifest().files) == 10
    with pytest.raises(KeyError, match="data/nothing.txt is not in the raw-mirror"):
        g.manifest_record(manifest, "data/nothing.txt")


def test_deposit_refuses_drifted_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = write_deposit(tmp_path, monkeypatch)
    (mirror / "code").mkdir()
    (mirror / g.FITSEQ_JOB_REL).write_bytes(b"edited\n")
    with pytest.raises(RuntimeError, match="exists with a different sha256"):
        g.deposit_zip_members()
    trashed = mirror / "code" / "edited.job"
    (mirror / g.FITSEQ_JOB_REL).rename(trashed)
    job = g.ZIP_MEMBERS[g.FITSEQ_JOB_REL]
    monkeypatch.setattr(
        g,
        "ZIP_MEMBERS",
        {
            **g.ZIP_MEMBERS,
            g.FITSEQ_JOB_REL: job.model_copy(update={"sha256": "0" * 64}),
        },
    )
    with pytest.raises(
        RuntimeError, match="EIGHT_fitseq.job: sha256 .* != pinned 0000"
    ):
        g.deposit_zip_members()
    monkeypatch.setattr(
        g, "CONTAINER_SHA256", {**g.CONTAINER_SHA256, g.SOURCE_DATA_ZIP_REL: "f" * 64}
    )
    with pytest.raises(ManifestPinMismatchError):
        g.deposit_zip_members()


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def test_build_writes_one_record_per_gene_targeting_lineage_per_assay(
    built: g.CrispriSegregantGoldstein2025Dataset,
) -> None:
    assert len(built) == 9
    first = _typed(built, 0)["experiment"]
    assert isinstance(first, SegregantPerturbationExperiment)
    genotype = first.genotype
    assert isinstance(genotype, PerturbedSegregantGenotype)
    assert genotype.background.segregant_id == "segA"
    assert genotype.background.cross == "BYx3S"
    assert genotype.background_role == "segregant"
    assert [b.n_markers for b in genotype.background.blocks] == [1, 2, 1, 1]
    assert genotype.background.marker_matrix_sha256 == g.RAW_FILES[g.MATRIX].sha256
    (pert,) = genotype.perturbations
    assert isinstance(pert, CrisprInterferencePerturbation)
    assert (pert.systematic_gene_name, pert.perturbed_gene_name) == ("YAL001C", "AAA1")
    assert (pert.crispr.guide_sequence, pert.crispr.effector) == ("gA", "dCas9-Mxi1")
    phenotype = first.phenotype
    assert phenotype.environment_response == -0.30
    assert phenotype.environment_response_uncertainty == 0.050
    assert (
        phenotype.environment_response_uncertainty_type
        is UncertaintyType.standard_error
    )
    assert phenotype.measurement_type is MeasurementType.relative_fitness
    assert phenotype.sample_unit is SampleUnit.biological_replicate
    assert phenotype.n_samples == 1
    assert (phenotype.screen_id, phenotype.replicate_id) == ("R_ATC", "GA1_b1")
    assert len(first.environment.perturbations) == 1

    by = _typed(built, 3)["experiment"]
    assert by.genotype.background.segregant_id == "x_BY_BYx"
    assert by.genotype.background_role == "parent_1"
    # gB's released gene_name cell is NA, so the ORF stands in for it.
    assert by.genotype.perturbations[0].perturbed_gene_name == "YBL001C"
    assert by.phenotype.environment_response == 0.02
    assert by.phenotype.replicate_id == "GBY_b5"

    # The same lineage in the uninduced assay is its own record.
    con = _typed(built, 4)["experiment"]
    assert con.environment.perturbations == []
    assert (con.phenotype.screen_id, con.phenotype.replicate_id) == ("R_CON", "GA1_b1")
    assert con.phenotype.environment_response == 0.10
    assert con.phenotype.environment_response_uncertainty == 0.040
    last = _typed(built, 8)
    assert last["experiment"].genotype.background.segregant_id == "segC"
    assert last["experiment"].phenotype.replicate_id == "GC1_b9"
    assert last["experiment"].phenotype.environment_response == 0.03
    assert last["reference"].phenotype_reference.environment_response == 0.0
    assert last["reference"].phenotype_reference.screen_id == "R_CON"
    assert last["reference"].genome_reference.strain == "S288C"
    assert last["publication"].doi == "10.1093/genetics/iyaf136"


def test_build_writes_the_ledger_summary_index_and_gene_set(
    built: g.CrispriSegregantGoldstein2025Dataset,
) -> None:
    pre = Path(built.preprocess_dir)
    (control,) = syn.read_json(pre / "dropped_records.json")
    assert control["rule"] == "control_guide_targets_no_gene"
    assert (control["n_records"], control["per_assay"]) == (3, {"R_ATC": 2, "R_CON": 1})
    assert control["items"] == ["c1", "c2"]
    summary = syn.read_json(pre / "summary.json")
    assert summary["records"] == 9
    assert summary["member_ranges"] == {"R_ATC": [0, 4], "R_CON": [4, 9]}
    assert summary["lineages_per_assay"] == {"R_ATC": 4, "R_CON": 5}
    assert (summary["lineages_in_all_assays"], summary["lineages_in_any_assay"]) == (
        3,
        6,
    )
    assert summary["backgrounds_with_records"] == ["segA", "segB", "segC", "x_BY_BYx"]
    assert syn.read_json(pre / "block_counts.json") == {
        "segA": 4,
        "segB": 4,
        "segC": 3,
        "x_BY_BYx": 3,
    }
    assert syn.read_json(pre / "target_genes.json") == ["YAL001C", "YBL001C"]
    assert sorted(built.gene_set) == ["YAL001C", "YBL001C"]
    index = built.experiment_reference_index
    assert index is not None
    assert [eri.member_indices for eri in index] == [[0, 1, 2, 3], [4, 5, 6, 7, 8]]
    frame = pd.DataFrame({"a": [1]})
    assert built.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError, match="builds records in process"):
        built.create_experiment()
    assert built.experiment_class is SegregantPerturbationExperiment
    assert built.reference_class.__name__ == "SegregantPerturbationExperimentReference"


def test_constants_are_interned(built: g.CrispriSegregantGoldstein2025Dataset) -> None:
    built.close_lmdb()
    env = lmdb.open(str(Path(built.processed_dir) / "lmdb"), readonly=True, lock=False)
    with env.begin() as txn:
        stored = txn.get(b"0")
        assert stored is not None
        raw: dict[str, Any] = pickle.loads(stored)
    env.close()
    genotype = raw["experiment"]["genotype"]
    assert genotype["background"]["name"] == "segA"
    for pointer in (
        genotype["background"],
        genotype["perturbations"][0],
        raw["publication"],
        raw["reference"],
        raw["experiment"]["environment"],
    ):
        assert set(pointer) == {"$ref", "name"}


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #
def test_a_table_with_another_row_count_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_deposit(tmp_path, monkeypatch)
    short = g.ASSAYS[0].model_copy(update={"released_rows": 7})
    assert (short.screen_id, short.released_rows, short.gene_rows) == ("R_ATC", 7, 4)
    monkeypatch.setattr(g, "ASSAYS", [short, g.ASSAYS[1]])
    with pytest.raises(ValueError, match="R_ATC: 6 released rows, expected 7"):
        _build(tmp_path)


def test_a_gene_row_count_off_the_pin_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_deposit(tmp_path, monkeypatch)
    extra = g.ASSAYS[0].model_copy(update={"gene_rows": 5})
    assert (extra.screen_id, extra.released_rows, extra.gene_rows) == ("R_ATC", 6, 5)
    monkeypatch.setattr(g, "ASSAYS", [extra, g.ASSAYS[1]])
    with pytest.raises(ValueError, match="R_ATC: wrote 4 records, expected 5"):
        _build(tmp_path)


def test_a_total_off_the_pin_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_deposit(tmp_path, monkeypatch)
    monkeypatch.setattr(g, "EXPECTED_RECORDS", 10)
    with pytest.raises(ValueError, match="wrote 9 records, expected 10"):
        _build(tmp_path)


def test_a_lineage_released_twice_in_one_assay_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = {**ROWS, "R_ATC": [*ROWS["R_ATC"], ("GA1", "b1", "gA", -0.31, 0.06)]}
    write_deposit(tmp_path, monkeypatch, rows=rows)
    with pytest.raises(ValueError, match="R_ATC: lineage GA1_b1 twice"):
        _build(tmp_path)


def test_a_barcode_of_another_segregant_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source_data()
    key = f"source_data/{g.SEGREGANT_TABLE}"
    source[key] = source[key].replace(b"GA2,2AG,segA", b"GA2,2AG,segB")
    write_deposit(tmp_path, monkeypatch, source_data=source)
    with pytest.raises(ValueError, match="segregant barcode GA2 is 'segB' in the"):
        _build(tmp_path)


def test_a_segregant_with_no_matrix_column_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source_data()
    key = f"source_data/{g.MATRIX}"
    source[key] = source[key].replace(b"\tsegC\n", b"\tsegZ\n")
    write_deposit(tmp_path, monkeypatch, source_data=source)
    with pytest.raises(ValueError, match="segC: no column in genotype_array_HMM"):
        _build(tmp_path)


def test_release_shape_refusals_in_a_lineage_table(
    built: g.CrispriSegregantGoldstein2025Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = g.ASSAYS[0]
    good = hale2024.read_lineage_table(
        os.path.join(built.raw_dir, spec.released_file), spec.zip_member
    )
    assert list(good["gene_orf"].isna()) == [False, False, False, False, True, True]
    assert built.read_assay(spec).equals(good)
    other = good.copy()
    other.loc[0, "guide_category"] = "NE"
    monkeypatch.setattr(hale2024, "read_lineage_table", lambda *a: other)
    with pytest.raises(ValueError, match="non-essential-library rows present"):
        built.read_assay(spec)
    nan = good.copy()
    nan.loc[1, "error"] = float("nan")
    monkeypatch.setattr(hale2024, "read_lineage_table", lambda *a: nan)
    with pytest.raises(ValueError, match="NaN fitness or error in the release"):
        built.read_assay(spec)


def test_a_missing_mirror_file_and_an_empty_gene_set_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = write_deposit(tmp_path, monkeypatch)
    g.deposit_zip_members()
    (mirror / "data" / "source_data" / g.MATRIX).rename(mirror / "moved.txt")
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        g.CrispriSegregantGoldstein2025Dataset(root=str(tmp_path / "store"))
    (mirror / "moved.txt").rename(mirror / "data" / "source_data" / g.MATRIX)
    dataset = _build(tmp_path)
    (Path(dataset.preprocess_dir) / "target_genes.json").write_text("[]")
    with pytest.raises(ValueError, match="no target gene was served"):
        dataset.compute_gene_set()


# --------------------------------------------------------------------------- #
# Real mirror (skipped where it is not mounted)
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


#: Read once at import: the build tests repoint ``DATA_ROOT`` at a temporary tree.
_DATA_ROOT = _data_root()
_MIRROR = Path(_DATA_ROOT, g.RAW_DIR_REL)


@pytest.mark.data
@pytest.mark.skipif(
    not Path(_DATA_ROOT, g.LIBRARY_DIR_REL, "paper.md").is_file(),
    reason="Goldstein 2025 literature mirror not on disk",
)
def test_every_paper_quote_is_in_the_pinned_ocr() -> None:
    for sv in g.SOURCED_VALUES:
        result = audit_sourced_value(sv, Path(_DATA_ROOT, "torchcell-library"))
        assert result.passed, (sv.quote, result.message)


@pytest.mark.data
@pytest.mark.skipif(
    not (_MIRROR / g.FITSEQ_JOB_REL).is_file(),
    reason="Goldstein 2025 raw mirror (with its zip members) not on disk",
)
def test_every_deposit_quote_and_pin_is_in_the_raw_mirror() -> None:
    for sv in g.RAW_SOURCED_VALUES:
        result = audit_sourced_value(sv, Path(_DATA_ROOT, "torchcell-raw"))
        assert result.passed, (sv.quote, result.message)
    manifest = Manifest.model_validate_json((_MIRROR / "manifest.json").read_text())
    recorded = {record.path: record.sha256 for record in manifest.files}
    for raw in g.RAW_FILES.values():
        assert recorded[raw.relpath] == raw.sha256
    for rel, sha in g.CONTAINER_SHA256.items():
        assert recorded[rel] == sha
    for rel, member in g.ZIP_MEMBERS.items():
        assert recorded[rel] == member.sha256
    # The genotype tables are the bytes Hale 2024 released as Supplemental Data 2 and 1.
    hale = hale2024.RELEASED_FILES
    assert g.RAW_FILES[g.MATRIX].sha256 == hale[hale2024.SD2].sha256
    assert g.RAW_FILES[g.SEGREGANT_TABLE].sha256 == hale[hale2024.SD1].sha256
