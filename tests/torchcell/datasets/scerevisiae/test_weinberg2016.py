# tests/torchcell/datasets/scerevisiae/test_weinberg2016.py
# [[tests.torchcell.datasets.scerevisiae.test_weinberg2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_weinberg2016.py
"""Weinberg 2016 loader: five released RPKM tables, five records, every value kept.

Everything outside the last block runs with NO network and NO real ``$DATA_ROOT``: the
five tables are synthesized into a tmp raw mirror (two bare ``.txt.gz`` files and a tar
of three), with the module pins pointed at the synthetic bytes. The last block reads
the real mirror when it is mounted and pins the released row counts, zero counts and
named values of the real files.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import pytest

from torchcell.data import ManifestPinMismatchError, Organism
from torchcell.datamodels.schema import (
    Experiment,
    Genotype,
    Phenotype,
    RibosomeFootprintExperiment,
    RibosomeFootprintExperimentReference,
    RNASeqRPKMExpressionExperiment,
    RNASeqRPKMExpressionExperimentReference,
)
from torchcell.datasets.scerevisiae import weinberg2016 as w
from torchcell.literature.manifest import ArtifactRecord, Manifest

#: Synthetic tables, in the release's own format and its own two name spellings.
ROWS: dict[str, tuple[tuple[str, str], ...]] = {
    "rpf": (("YAL001C", "18.12"), ("YAL034W-A", "0.00"), ("YER109C", "3.50")),
    "ribo_zero": (("YAL001C", "37.80"), ("YAL034WA", "14.47")),
    "unselected": (("YAL001C", "37.17"), ("YAL034WA", "0.00")),
    "dynabeads": (("YAL001C", "32.66"), ("YAL034WA", "34.24")),
    "ribominus": (("YAL001C", "51.03"), ("YAL034WA", "19.26")),
}
SELECTIONS = {
    "ribo_zero": "rrna_depleted_ribo_zero_gold",
    "unselected": "total_rna_unselected",
    "dynabeads": "poly_a_selected_dynabeads_oligo_dt25",
    "ribominus": "rrna_depleted_ribominus",
}


def gz_table(rows: tuple[tuple[str, str], ...]) -> bytes:
    """One table as GEO ships it: ``name<TAB>value`` lines, gzipped, no header."""
    text = "".join(f"{name}\t{value}\n" for name, value in rows)
    return gzip.compress(text.encode("ascii"), mtime=0)


def tar_of(members: dict[str, bytes]) -> bytes:
    """A tar holding the given files."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- #
# The parser
# --------------------------------------------------------------------------- #
def test_a_table_is_read_under_the_names_and_values_it_prints() -> None:
    assert w.read_rpkm_table(gz_table(ROWS["rpf"])) == {
        "YAL001C": 18.12,
        "YAL034W-A": 0.0,
        "YER109C": 3.5,
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("YAL001C\t1.00\textra\n", "line 1: 3 fields, not 2"),
        ("YAL001C 1.00\n", "line 1: 1 fields, not 2"),
        ("YAL001C\t1.00\nYAL001C\t2.00\n", "line 2: empty or repeated gene name"),
        ("\t1.00\n", "line 1: empty or repeated gene name"),
        ("YAL001C\tNA\n", "could not convert string to float"),
    ],
)
def test_a_line_of_any_other_shape_stops_the_read(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        w.read_rpkm_table(gzip.compress(text.encode("ascii")))


# --------------------------------------------------------------------------- #
# Constants and record parts
# --------------------------------------------------------------------------- #
def test_the_release_is_five_tables_and_26467_values() -> None:
    assert [spec.key for spec in w.LIBRARIES] == [
        "rpf",
        "ribo_zero",
        "unselected",
        "dynabeads",
        "ribominus",
    ]
    assert [spec.rows for spec in w.LIBRARIES] == [5295, 5293, 5293, 5293, 5293]
    assert sum(spec.rows for spec in w.LIBRARIES) == 26467
    assert [spec.zero_values for spec in w.LIBRARIES] == [43, 29, 43, 24, 89]
    assert [s.key for s in w.libraries(w.LibraryKind.ribosome_footprint)] == ["rpf"]
    assert len(w.libraries(w.LibraryKind.rnaseq)) == 4
    assert {s.key: s.selection.value for s in w.LIBRARIES if s.selection} == SELECTIONS
    assert {s.raw_file for s in w.LIBRARIES} == set(w.RAW_PINS)
    assert w.REFERENCE_LIBRARY == "ribo_zero"
    assert w.REFERENCE_SELECTION.value == SELECTIONS[w.REFERENCE_LIBRARY]


def test_every_quote_is_bound_to_a_pinned_ocr_file() -> None:
    values = w.text_sourced_values()
    assert len(values) == 13
    assert {sv.provenance.citation_key for sv in values} == {w.CITATION_KEY}
    assert {(sv.provenance.source_uri, sv.provenance.sha256) for sv in values} == {
        (w.PAPER_TEXT_REL, w.PAPER_TEXT_SHA256),
        (w.SI_TEXT_REL, w.SI_TEXT_SHA256),
    }
    assert w.TE_IS_DERIVED.provenance.source_uri == w.SI_TEXT_REL


def test_the_environment_is_liquid_ypd_at_30_with_the_papers_sentence() -> None:
    env = w.environment()
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.media.base_medium == "YPD"
    assert env.media.state == "liquid"
    assert env.media.provenance[-1] == w.MEDIUM
    assert w.TEMPERATURE_C.quote == (
        "was grown at 30\x04C in 500 ml YPD to OD<sub>600</sub> 0.5"
    )


def test_the_host_is_by4741_on_the_s288c_release_and_the_paper_is_this_one() -> None:
    reference = w.genome_reference()
    assert reference.species == "Saccharomyces cerevisiae"
    assert reference.strain == "BY4741"
    assert reference.assembly_set == "sgd_S288C_R64-4-1_20230830"
    pub = w.publication()
    assert pub.doi == "10.1016/j.celrep.2016.01.043"
    assert pub.pubmed_id == "26876183"
    assert pub.doi_url == "https://doi.org/10.1016/j.celrep.2016.01.043"


def test_the_phenotypes_carry_the_released_unit_and_the_selection() -> None:
    footprint = w.footprint_phenotype({"YAL001C": 18.12})
    assert footprint.footprint_rpkm == {"YAL001C": 18.12}
    assert footprint.measurement_type == "ribosome_profiling_rpf_rpkm"
    spec = w.libraries(w.LibraryKind.rnaseq)[2]
    mrna = w.rnaseq_phenotype(spec, {"YAL001C": 32.66})
    assert mrna.expression_rpkm == {"YAL001C": 32.66}
    assert mrna.rna_selection == "poly_a_selected_dynabeads_oligo_dt25"
    assert mrna.measurement_type == "rnaseq_rpkm"
    with pytest.raises(ValueError, match="rpf is not an RNA-seq library"):
        w.rnaseq_phenotype(w.LIBRARIES[0], {"YAL001C": 1.0})


def test_the_accounting_counts_the_vector_each_built_record_carries() -> None:
    env = w.environment()
    footprint = RibosomeFootprintExperiment(
        dataset_name="d",
        genotype=Genotype(perturbations=[]),
        environment=env,
        phenotype=w.footprint_phenotype({"YAL001C": 18.12, "YAL034W-A": 0.0}),
    )
    assert w.stored_vector(footprint) == {"YAL001C": 18.12, "YAL034W-A": 0.0}
    spec = w.libraries(w.LibraryKind.rnaseq)[0]
    mrna = RNASeqRPKMExpressionExperiment(
        dataset_name="d",
        genotype=Genotype(perturbations=[]),
        environment=env,
        phenotype=w.rnaseq_phenotype(spec, {"YAL034WA": 14.47}),
    )
    assert w.stored_vector(mrna) == {"YAL034WA": 14.47}
    # A base phenotype is never built by the loader; construct it unvalidated.
    other = Experiment.model_construct(phenotype=Phenotype.model_construct())
    with pytest.raises(TypeError, match="Phenotype is not a Weinberg 2016 phenotype"):
        w.stored_vector(other)


def test_the_accounting_refuses_a_lost_record_or_a_lost_value() -> None:
    good = w.BuildAccounting(
        dataset="d",
        released_tables=1,
        stored_records=1,
        released_values={"rpf": 3},
        stored_values={"rpf": 3},
        stored_zero_values={"rpf": 1},
    )
    good.check()
    with pytest.raises(RuntimeError, match="0 records for 1 tables"):
        good.model_copy(update={"stored_records": 0}).check()
    with pytest.raises(RuntimeError, match="stored {'rpf': 2} != released {'rpf': 3}"):
        good.model_copy(update={"stored_values": {"rpf": 2}}).check()


def test_the_classes_declare_their_organism_schema_pair_and_raw_files() -> None:
    rpf = w.RibosomeFootprintWeinberg2016Dataset.__new__(
        w.RibosomeFootprintWeinberg2016Dataset
    )
    mrna = w.RnaSeqRpkmWeinberg2016Dataset.__new__(w.RnaSeqRpkmWeinberg2016Dataset)
    assert rpf.organism is Organism.scerevisiae
    assert mrna.organism is Organism.scerevisiae
    assert rpf.has_gene_perturbations is False
    assert rpf.experiment_class is RibosomeFootprintExperiment
    assert rpf.reference_class is RibosomeFootprintExperimentReference
    assert mrna.experiment_class is RNASeqRPKMExpressionExperiment
    assert mrna.reference_class is RNASeqRPKMExpressionExperimentReference
    assert rpf.raw_file_names == ["GSE75897_RPF_RPKMs.txt.gz"]
    assert mrna.raw_file_names == ["GSE75897_RiboZero_RPKMs.txt.gz", "GSE75897_RAW.tar"]
    assert rpf.preprocess_raw("df") == "df"
    with pytest.raises(NotImplementedError, match="builds records in process"):
        rpf.create_experiment()
    with pytest.raises(NotImplementedError):
        w._Weinberg2016Dataset._records(rpf, {})


# --------------------------------------------------------------------------- #
# A synthetic mirror and the builds from it
# --------------------------------------------------------------------------- #
@pytest.fixture
def mirrored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tmp ``DATA_ROOT`` holding the synthetic mirror, with the synthetic pins."""
    data_root = tmp_path / "data_root"
    mirror = data_root / w.RAW_DIR_REL
    mirror.mkdir(parents=True)
    tables = {key: gz_table(rows) for key, rows in ROWS.items()}
    members = {
        spec.tar_member: tables[spec.key] for spec in w.LIBRARIES if spec.tar_member
    }
    files = {
        w.RPF_FILENAME: tables["rpf"],
        w.RIBOZERO_FILENAME: tables["ribo_zero"],
        w.RAW_TAR_FILENAME: tar_of(members),
    }
    for name, data in files.items():
        (mirror / name).write_bytes(data)
        monkeypatch.setitem(w.RAW_PINS, name, sha(data))
    manifest = Manifest(
        citation_key=w.CITATION_KEY,
        files=[
            ArtifactRecord(
                path=name,
                role="raw_data",
                bytes=len(data),
                sha256=sha(data),
                source="synthetic",
            )
            for name, data in files.items()
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    monkeypatch.setattr(
        w,
        "LIBRARIES",
        tuple(
            spec.model_copy(
                update={
                    "table_sha256": sha(tables[spec.key]),
                    "rows": len(ROWS[spec.key]),
                    "zero_values": sum(1 for _, v in ROWS[spec.key] if v == "0.00"),
                }
            )
            for spec in w.LIBRARIES
        ),
    )
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    return data_root


def _records(dataset: Any) -> list[dict[str, Any]]:
    return [dataset[index] for index in range(len(dataset))]


def test_the_footprint_class_stores_the_one_rpf_table_whole(
    mirrored: Path, tmp_path: Path
) -> None:
    dataset = w.RibosomeFootprintWeinberg2016Dataset(root=str(tmp_path / "rpf"))
    records = _records(dataset)
    assert len(records) == 1
    experiment = records[0]["experiment"]
    assert experiment["experiment_type"] == "ribosome_footprint"
    assert experiment["genotype"]["perturbations"] == []
    assert experiment["environment"]["temperature"]["value"] == 30.0
    assert experiment["environment"]["media"]["base_medium"] == "YPD"
    assert experiment["phenotype"]["footprint_rpkm"] == {
        "YAL001C": 18.12,
        "YAL034W-A": 0.0,
        "YER109C": 3.5,
    }
    assert experiment["phenotype"]["measurement_type"] == "ribosome_profiling_rpf_rpkm"
    reference = records[0]["reference"]
    assert reference["genome_reference"]["strain"] == "BY4741"
    assert (
        reference["phenotype_reference"]["footprint_rpkm"]
        == experiment["phenotype"]["footprint_rpkm"]
    )
    assert records[0]["publication"]["pubmed_id"] == "26876183"
    accounting = json.loads(
        (Path(dataset.preprocess_dir) / "build_accounting.json").read_text()
    )
    assert accounting == {
        "dataset": "RibosomeFootprintWeinberg2016Dataset",
        "released_tables": 1,
        "stored_records": 1,
        "released_values": {"rpf": 3},
        "stored_values": {"rpf": 3},
        "stored_zero_values": {"rpf": 1},
    }


def test_the_rnaseq_class_stores_one_record_per_enrichment(
    mirrored: Path, tmp_path: Path
) -> None:
    dataset = w.RnaSeqRpkmWeinberg2016Dataset(root=str(tmp_path / "rnaseq"))
    records = _records(dataset)
    assert len(records) == 4
    by_selection = {
        r["experiment"]["phenotype"]["rna_selection"]: r["experiment"] for r in records
    }
    assert list(by_selection) == list(SELECTIONS.values())
    assert {
        selection: experiment["phenotype"]["expression_rpkm"]
        for selection, experiment in by_selection.items()
    } == {
        "rrna_depleted_ribo_zero_gold": {"YAL001C": 37.8, "YAL034WA": 14.47},
        "total_rna_unselected": {"YAL001C": 37.17, "YAL034WA": 0.0},
        "poly_a_selected_dynabeads_oligo_dt25": {"YAL001C": 32.66, "YAL034WA": 34.24},
        "rrna_depleted_ribominus": {"YAL001C": 51.03, "YAL034WA": 19.26},
    }
    for experiment in by_selection.values():
        assert experiment["experiment_type"] == "rnaseq_rpkm_expression"
        assert experiment["genotype"]["perturbations"] == []
        assert experiment["phenotype"]["measurement_type"] == "rnaseq_rpkm"
        # The hyphen-less spelling the RNA-seq tables print is kept as printed.
        assert "YAL034W-A" not in experiment["phenotype"]["expression_rpkm"]
    for record in records:
        reference = record["reference"]["phenotype_reference"]
        assert reference["rna_selection"] == "rrna_depleted_ribo_zero_gold"
        assert reference["expression_rpkm"] == {"YAL001C": 37.8, "YAL034WA": 14.47}
    accounting = json.loads(
        (Path(dataset.preprocess_dir) / "build_accounting.json").read_text()
    )
    assert accounting["stored_records"] == accounting["released_tables"] == 4
    assert accounting["stored_values"] == {key: 2 for key in SELECTIONS}
    assert accounting["stored_zero_values"] == {
        "ribo_zero": 0,
        "unselected": 1,
        "dynabeads": 0,
        "ribominus": 0,
    }


def test_download_refuses_a_manifest_that_records_another_digest(
    mirrored: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(w.RAW_PINS, w.RPF_FILENAME, "0" * 64)
    with pytest.raises(ManifestPinMismatchError):
        w.RibosomeFootprintWeinberg2016Dataset(root=str(tmp_path / "rpf"))
    with pytest.raises(KeyError, match="absent.gz is not in the raw-mirror manifest"):
        w.manifest_sha256(w.load_manifest(), "absent.gz")


def test_a_table_off_its_own_pin_or_count_stops_the_build(
    mirrored: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = w.raw_mirror_dir()
    spec = w.LIBRARIES[2]
    assert w.library_values(raw_dir, spec) == {"YAL001C": 37.17, "YAL034WA": 0.0}
    with pytest.raises(RuntimeError, match="unselected: table sha256 .* is not"):
        w.table_bytes(raw_dir, spec.model_copy(update={"table_sha256": "0" * 64}))
    with pytest.raises(
        RuntimeError, match="unselected: 2 rows and 1 zeros, not the pinned 3 and 1"
    ):
        w.library_values(raw_dir, spec.model_copy(update={"rows": 3}))
    with pytest.raises(
        RuntimeError, match="unselected: 2 rows and 1 zeros, not the pinned 2 and 0"
    ):
        w.library_values(raw_dir, spec.model_copy(update={"zero_values": 0}))


def test_a_tar_member_that_is_not_a_file_stops_the_read(tmp_path: Path) -> None:
    spec = w.LIBRARIES[2]
    assert spec.tar_member is not None
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo(spec.tar_member)
        info.type = tarfile.DIRTYPE
        archive.addfile(info)
    (tmp_path / spec.raw_file).write_bytes(buffer.getvalue())
    with pytest.raises(RuntimeError, match="is not a file in GSE75897_RAW.tar"):
        w.table_bytes(tmp_path, spec)


def test_the_quote_audit_names_a_quote_that_is_not_in_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = tmp_path / w.LIBRARY_DIR_REL / w.CITATION_KEY / w.PAPER_TEXT_REL
    paper.parent.mkdir(parents=True)
    paper.write_bytes(w.STRAIN.quote.encode() + b"\n")
    pin = {"sha256": sha(paper.read_bytes())}

    def repinned(sv: Any) -> Any:
        return sv.model_copy(
            update={"provenance": sv.provenance.model_copy(update=pin)}
        )

    monkeypatch.setattr(
        w, "text_sourced_values", lambda: (repinned(w.STRAIN), repinned(w.MEDIUM))
    )
    assert w.audit_quotes(str(tmp_path)) == [w.MEDIUM.quote]


# --------------------------------------------------------------------------- #
# The real mirror, when it is mounted
# --------------------------------------------------------------------------- #
def _real_root() -> Path | None:
    data_root = os.environ.get("DATA_ROOT")
    if not data_root:
        return None
    root = Path(data_root)
    raw = root / w.RAW_DIR_REL / w.RAW_TAR_FILENAME
    paper = root / w.LIBRARY_DIR_REL / w.CITATION_KEY / w.PAPER_TEXT_REL
    return root if raw.exists() and paper.exists() else None


needs_mirror = pytest.mark.skipif(
    _real_root() is None, reason="the Weinberg 2016 mirrors are not mounted"
)

#: (library, gene) -> released RPKM, read off the pinned files. HAC1 (YFL031W) and GCN4
#: (YEL009C) are the paper's two named translational-control outliers: abundant mRNAs
#: with few footprints.
NAMED: dict[tuple[str, str], float] = {
    ("rpf", "YAL001C"): 18.12,
    ("rpf", "YFL031W"): 17.10,
    ("rpf", "YEL009C"): 27.76,
    ("rpf", "YLR044C"): 23902.10,
    ("rpf", "YPR201W"): 2.02,
    ("ribo_zero", "YAL001C"): 37.80,
    ("ribo_zero", "YFL031W"): 1201.83,
    ("ribo_zero", "YEL009C"): 894.09,
    ("ribo_zero", "YAL034WA"): 14.47,
    ("unselected", "YAL003W"): 4378.39,
    ("unselected", "YAL034WA"): 19.95,
    ("dynabeads", "YEL009C"): 1483.64,
    ("dynabeads", "YLR110C"): 21897.73,
    ("ribominus", "YAL003W"): 1582.82,
    ("ribominus", "YFL031W"): 2449.85,
}


@needs_mirror
def test_the_released_tables_hold_the_pinned_counts_and_named_values() -> None:
    root = _real_root()
    assert root is not None
    raw_dir = root / w.RAW_DIR_REL
    for name, pin in w.RAW_PINS.items():
        assert sha((raw_dir / name).read_bytes()) == pin
    values = {spec.key: w.library_values(raw_dir, spec) for spec in w.LIBRARIES}
    assert {key: len(v) for key, v in values.items()} == {
        "rpf": 5295,
        "ribo_zero": 5293,
        "unselected": 5293,
        "dynabeads": 5293,
        "ribominus": 5293,
    }
    assert sum(len(v) for v in values.values()) == 26467
    for (key, gene), value in NAMED.items():
        assert values[key][gene] == value, (key, gene)
    # The RPF table hyphenates suffixed ORFs and the four RNA-seq tables do not.
    assert "YAL034W-A" in values["rpf"] and "YAL034WA" not in values["rpf"]
    rnaseq_names = set(values["ribo_zero"])
    assert all(set(values[key]) == rnaseq_names for key in SELECTIONS)
    assert "YAL034W-A" not in rnaseq_names
    assert sorted(
        n for n in values["rpf"] if "-" not in n and n not in rnaseq_names
    ) == ["YER109C", "YOR031W"]
    assert len(set(values["rpf"]) - rnaseq_names) == 205
    assert len(rnaseq_names - set(values["rpf"])) == 203
    assert {n.replace("-", "") for n in values["rpf"]} >= rnaseq_names


@needs_mirror
def test_every_quote_is_verbatim_in_the_real_mirror() -> None:
    root = _real_root()
    assert root is not None
    assert w.audit_quotes(str(root)) == []
