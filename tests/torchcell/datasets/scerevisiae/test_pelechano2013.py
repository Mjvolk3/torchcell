# tests/torchcell/datasets/scerevisiae/test_pelechano2013.py
# [[tests.torchcell.datasets.scerevisiae.test_pelechano2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_pelechano2013.py
"""Pelechano 2013 loader: the schema leaf, the pure builders, a slice build, the mirror.

The pure half runs anywhere. The slice build zips five released rows of each table
(copied here verbatim, not contiguous in the release) into a temporary raw mirror and
builds a real store from them, so ``download()`` and ``process()`` run without the
mirror. The ``data``-marked half reads the two released zips out of the raw mirror and
asserts the row counts and named rows the module docstring states, so a re-released
table fails here instead of silently changing the store.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import os.path as osp
import zipfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from torchcell.data import ManifestPinMismatchError, Organism
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    CultureGrowthPhase,
    TranscriptIsoformCall,
    TranscriptIsoformExperiment,
    TranscriptIsoformExperimentReference,
    TranscriptIsoformPhenotype,
    TranscriptIsoformSetKind,
)
from torchcell.datasets.scerevisiae import pelechano2013 as p
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason


def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_REAL_DATA_ROOT = _data_root()
_RAW = osp.join(_REAL_DATA_ROOT, p.RAW_DIR_REL)
_LIBRARY = osp.join(_REAL_DATA_ROOT, "torchcell-library")
_HAS_RAW = all(osp.isfile(osp.join(_RAW, t.relpath)) for t in p.RELEASED_TABLES)

#: Five rows of Supplementary Data 1 (S1_TIFs.txt), bytes as released: rows 1, 2 and
#: 4, an unnamed row (the release prints a trailing space) and a SUT row.
TIF_SLICE = (
    "chr strand t5 t3 ypd gal type name\n"
    "1 - 101168 100009 1 0 Covering one intact ORF YAL025C\n"
    "1 - 101151 100022 8 0 Covering one intact ORF YAL025C\n"
    "1 - 101170 100022 28 16 Covering one intact ORF YAL025C\n"
    "1 - 100652 100038 2 0 Overlap 3' of one ORF \n"
    "1 - 34357 32940 1 0 SUT SUT435\n"
)
#: The first five rows of Supplementary Data 2 (S2_tcd_mTIFAnno.txt), bytes as released.
MTIF_SLICE = (
    "chr strand t5 t3 ypd gal type name\n"
    "1 - 4455 3514 6 0 Intergenic transcripts NA\n"
    "1 - 5312 4996 0 3 Intergenic transcripts NA\n"
    "1 - 7013 6518 0 3 Intergenic transcripts NA\n"
    "1 - 9049 7013 0 2 Covering one intact ORF YAL067C\n"
    "1 - 8000 7018 3 0 Overlap 3' of one ORF YAL067C\n"
)


def _call(
    t5: int,
    t3: int,
    reads: int,
    annotation_class: str | None = "Covering one intact ORF",
    feature: str | None = "YAL025C",
    strand: str = "-",
    chromosome: str = "1",
) -> TranscriptIsoformCall:
    return TranscriptIsoformCall.model_validate(
        {
            "chromosome": chromosome,
            "strand": strand,
            "five_prime_end": t5,
            "three_prime_end": t3,
            "read_count": reads,
            "annotation_class": annotation_class,
            "annotated_feature": feature,
        }
    )


def _rows(text: str) -> list[p.ReleasedRow]:
    return p.parse_table(text, text.count("\n") - 1, "slice")


# --------------------------------------------------------------------------- #
# The schema leaf
# --------------------------------------------------------------------------- #
def test_a_call_keeps_the_released_columns_verbatim() -> None:
    assert _call(101168, 100009, 1).model_dump() == {
        "chromosome": "1",
        "strand": "-",
        "five_prime_end": 101168,
        "three_prime_end": 100009,
        "read_count": 1,
        "annotation_class": "Covering one intact ORF",
        "annotated_feature": "YAL025C",
    }
    bare = TranscriptIsoformCall(
        chromosome="1", strand="+", five_prime_end=5, three_prime_end=50, read_count=0
    )
    assert (bare.annotation_class, bare.annotated_feature) == (None, None)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chromosome": ""}, "verbatim chromosome name"),
        ({"chromosome": " 1"}, "verbatim chromosome name"),
        ({"strand": "."}, "Input should be '\\+' or '-'"),
        ({"five_prime_end": -1}, "five_prime_end must be non-negative"),
        ({"three_prime_end": -1}, "three_prime_end must be non-negative"),
        ({"read_count": -1}, "read_count must be non-negative"),
        ({"annotation_class": ""}, "annotation_class must be a non-empty verbatim"),
        ({"annotated_feature": "SUT435 "}, "annotated_feature must be a non-empty"),
    ],
)
def test_a_call_refuses_a_blank_label_a_bad_strand_and_a_negative_number(
    kwargs: dict[str, str | int], message: str
) -> None:
    fields: dict[str, str | int] = {
        "chromosome": "1",
        "strand": "-",
        "five_prime_end": 101168,
        "three_prime_end": 100009,
        "read_count": 1,
    }
    with pytest.raises(ValidationError, match=message):
        TranscriptIsoformCall.model_validate({**fields, **kwargs})


def test_a_table_phenotype_round_trips_and_summarizes_itself() -> None:
    phenotype = p.table_phenotype(p.TIF_TABLE, p.GAL_CONDITION, _rows(TIF_SLICE))
    assert (phenotype.graph_level, phenotype.label_name) == ("global", "isoforms")
    assert phenotype.label_statistic_name is None
    assert (phenotype.n_samples, phenotype.n_libraries) == (4, 8)
    assert phenotype.growth_phase is CultureGrowthPhase.exponential
    assert repr(phenotype) == (
        "TranscriptIsoformPhenotype(isoform_set_kind='unique', "
        "genome_build='SGD R64', isoforms=5)"
    )
    again = TranscriptIsoformPhenotype.model_validate_json(phenotype.model_dump_json())
    assert again == phenotype
    assert repr(p.reference_phenotype(TranscriptIsoformSetKind.major)) == (
        "TranscriptIsoformPhenotype(isoform_set_kind='major', "
        "genome_build='SGD R64', isoforms=None)"
    )


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"genome_build": " SGD R64"}, "genome_build must be a non-empty verbatim"),
        ({"isoforms": None}, "isoforms is unset and carries no ProvenanceGap"),
        ({"isoforms": []}, "isoforms is unset and carries no ProvenanceGap"),
        ({"n_samples": 0}, "n_samples must be at least 1"),
        ({"n_libraries": 0}, "n_libraries must be at least 1"),
    ],
)
def test_a_phenotype_refuses_a_blank_build_a_silent_none_and_a_zero_count(
    update: dict[str, object], message: str
) -> None:
    fields: dict[str, object] = {
        "isoform_set_kind": "unique",
        "genome_build": "SGD R64",
        "isoforms": [_call(101168, 100009, 1).model_dump()],
    }
    with pytest.raises(ValidationError, match=message):
        TranscriptIsoformPhenotype.model_validate({**fields, **update})


def test_the_experiment_pair_is_registered_under_its_type_tag() -> None:
    assert EXPERIMENT_TYPE_MAP["transcript_isoform"] is TranscriptIsoformExperiment
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["transcript_isoform"]
        is TranscriptIsoformExperimentReference
    )
    assert [kind.value for kind in TranscriptIsoformSetKind] == ["unique", "major"]


# --------------------------------------------------------------------------- #
# Pins and plan
# --------------------------------------------------------------------------- #
def test_the_module_pins_two_tables_four_records_and_every_released_value() -> None:
    assert p.CITATION_KEY == "pelechanoExtensiveTranscriptionalHeterogeneity2013"
    assert p.TranscriptIsoformPelechano2013Dataset.organism is Organism.scerevisiae
    assert [(t.relpath, t.member, t.n_rows) for t in p.RELEASED_TABLES] == [
        ("si/si6.zip", "S1_TIFs.txt", 1881560),
        ("si/si7.zip", "S2_tcd_mTIFAnno.txt", 371087),
    ]
    assert [(t.isoform_set_kind.value, c.column) for t, c in p.RECORD_PLAN] == [
        ("unique", "ypd"),
        ("unique", "gal"),
        ("major", "ypd"),
        ("major", "gal"),
    ]
    assert (p.N_RELEASED_ROWS, p.N_RECORDS, p.N_STORED_CALLS) == (2252647, 4, 4505294)
    assert len(p.ANNOTATION_CLASSES) == len(set(p.ANNOTATION_CLASSES)) == 9
    assert sum(n for _, n in p.DERIVED_SI_TABLES.values()) == 11250
    assert len(p.DERIVED_SI_TABLES) == 8


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def test_parse_table_keeps_every_row_and_reads_an_empty_name_as_none() -> None:
    rows = _rows(TIF_SLICE)
    assert len(rows) == 5
    assert rows[2] == p.ReleasedRow(
        chromosome="1",
        strand="-",
        t5=101170,
        t3=100022,
        ypd=28,
        gal=16,
        annotation_class="Covering one intact ORF",
        name="YAL025C",
    )
    assert (rows[3].annotation_class, rows[3].name) == ("Overlap 3' of one ORF", None)
    assert (rows[4].annotation_class, rows[4].name) == ("SUT", "SUT435")
    assert (rows[2].count("ypd"), rows[2].count("gal")) == (28, 16)
    with pytest.raises(KeyError, match="no count column 'lypd'"):
        rows[2].count("lypd")
    mtif = _rows(MTIF_SLICE)
    assert (mtif[0].annotation_class, mtif[0].name) == ("Intergenic transcripts", "NA")


def test_split_annotation_reads_each_printed_form() -> None:
    assert p.split_annotation("CUT/XUT XUT_1R-16", 2) == ("CUT/XUT", "XUT_1R-16")
    assert p.split_annotation("Covering >=2 ORFs NA", 2) == ("Covering >=2 ORFs", "NA")
    assert p.split_annotation("Covering >=2 ORFs ", 2) == ("Covering >=2 ORFs", None)
    assert p.split_annotation("Internal transcripts", 2) == (
        "Internal transcripts",
        None,
    )


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("1 - 5 4 1 0", "line 7 has 6 fields"),
        ("1 - x 4 1 0 SUT SUT435", "line 7 has a non-integer t5 'x'"),
        ("1 - 5 4 1 -2 SUT SUT435", "line 7 has a non-integer gal '-2'"),
        ("1 . 5 4 1 0 SUT SUT435", "line 7 has strand '.'"),
        ("1 - 5 4 1 0 Antisense YAL025C", "annotation class outside the pinned nine"),
        ("1 - 5 4 1 0 SUT SUT435 SUT434", "more than one name token"),
        ("", "line 7 has 1 fields"),
    ],
)
def test_parse_row_refuses_a_line_outside_the_pinned_shape(
    line: str, message: str
) -> None:
    with pytest.raises(p.ReleaseShapeError, match=message):
        p.parse_row(line, 7)


def test_parse_table_refuses_a_wrong_header_a_missing_newline_and_a_wrong_count() -> (
    None
):
    with pytest.raises(p.ReleaseShapeError, match="slice header is 'chr strand'"):
        p.parse_table("chr strand\n", 0, "slice")
    with pytest.raises(p.ReleaseShapeError, match="does not end with a newline"):
        p.parse_table(TIF_SLICE.rstrip("\n"), 5, "slice")
    with pytest.raises(p.ReleaseShapeError, match="holds 5 rows, the loader pins 6"):
        p.parse_table(TIF_SLICE, 6, "slice")


def _zip_bytes(member: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, text)
    return buffer.getvalue()


def test_read_table_pins_the_member_name_and_size(tmp_path: Path) -> None:
    path = tmp_path / "si6.zip"
    path.write_bytes(_zip_bytes("S1_TIFs.txt", TIF_SLICE))
    table = p.TIF_TABLE.model_copy(update={"member_bytes": len(TIF_SLICE), "n_rows": 5})
    assert len(p.read_table(path, table)) == 5
    with pytest.raises(p.ReleaseShapeError, match="expected \\['other.txt'\\]"):
        p.read_table(path, table.model_copy(update={"member": "other.txt"}))
    with pytest.raises(
        p.ReleaseShapeError, match="S1_TIFs.txt is 275 bytes, the loader pins 1"
    ):
        p.read_table(path, table.model_copy(update={"member_bytes": 1}))


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def test_the_strain_is_the_unperturbed_diploid_with_a_gapped_mating_type() -> None:
    assert p.wild_type_genotype().perturbations == []
    genome = p.reference_genome()
    assert (genome.strain, genome.ploidy) == ("SLS045", "diploid")
    background = p.sls045_background()
    assert background.genotype_statement == "MATa/a GAL2/GAL2"
    assert background.alleles == []
    assert background.mating_type is None
    assert [(g.field, g.reason) for g in background.provenance_gaps] == [
        ("mating_type", ProvenanceGapReason.deferred_pending_source_review)
    ]
    assert background.provenance == [p.SOURCED_VALUES["strain"]]
    assert list(p.TranscriptIsoformPelechano2013Dataset.compute_gene_set()) == []


def test_each_condition_has_its_own_liquid_medium_and_two_typed_gaps() -> None:
    ypd = p.condition_environment(p.YPD_CONDITION)
    gal = p.condition_environment(p.GAL_CONDITION)
    assert (ypd.media.base_medium, ypd.media.state) == ("YPD", "liquid")
    assert (gal.media.base_medium, gal.media.state) == ("YP", "liquid")
    assert gal.media.name == "YPGal (yeast extract / peptone / galactose), liquid"
    assert [
        (c.compound.name, c.concentration.value if c.concentration else None)
        for c in gal.media.components
    ] == [("yeast extract", 1.0), ("peptone", 2.0), ("galactose", 2.0)]
    assert ypd.media.provenance[-1] == p.SOURCED_VALUES["ypd"]
    assert gal.media.provenance[-1] == p.SOURCED_VALUES["ypgal"]
    for environment in (ypd, gal):
        assert environment.temperature is None
        assert environment.aerobicity is None
        assert sorted(gap.field for gap in environment.provenance_gaps) == [
            "aerobicity",
            "temperature",
        ]


def test_a_row_becomes_one_call_per_condition_with_that_conditions_count() -> None:
    row = _rows(TIF_SLICE)[2]
    assert p.row_call(row, p.YPD_CONDITION) == _call(101170, 100022, 28)
    assert p.row_call(row, p.GAL_CONDITION) == _call(101170, 100022, 16)
    unnamed = _rows(TIF_SLICE)[3]
    assert p.row_call(unnamed, p.GAL_CONDITION) == _call(
        100652, 100038, 0, "Overlap 3' of one ORF", None
    )


def test_the_reference_phenotype_gaps_the_isoforms() -> None:
    reference = p.reference_phenotype(TranscriptIsoformSetKind.unique)
    assert reference.isoforms is None
    assert [(g.field, g.reason) for g in reference.provenance_gaps] == [
        ("isoforms", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert p.publication().doi == "10.1038/nature12121"


def test_every_sourced_value_names_the_citation_key_and_a_pinned_ocr_file() -> None:
    pins = {p.PAPER_MD: p.PAPER_MD_SHA256, p.SI_MD: p.SI_MD_SHA256}
    assert len(p.SOURCED_VALUES) == 17
    for name, sv in p.SOURCED_VALUES.items():
        assert sv.provenance.citation_key == p.CITATION_KEY, name
        assert sv.provenance.source_uri is not None, name
        assert sv.provenance.sha256 == pins[sv.provenance.source_uri], name
        assert sv.quote and sv.quote == sv.quote.strip(), name
    assert p.SOURCED_VALUES["ypd_replicates"].value == 2
    assert p.SOURCED_VALUES["gal_replicates"].value == 4
    assert p.SOURCED_VALUES["growth_phase"].value == "exponential"
    assert p.SOURCED_VALUES["genome_build"].value == "SGD R64"
    assert p.SOURCED_VALUES["geo"].value == "GSE39128"


# --------------------------------------------------------------------------- #
# Ledgers
# --------------------------------------------------------------------------- #
def _entry(index: int = 0) -> p.RecordLedger:
    rows = _rows(TIF_SLICE)
    return p.record_ledger(
        index,
        p.TIF_TABLE,
        p.YPD_CONDITION,
        rows,
        p.table_phenotype(p.TIF_TABLE, p.YPD_CONDITION, rows),
    )


def test_a_record_ledger_counts_reads_and_classes_and_refuses_a_missing_row() -> None:
    entry = _entry()
    assert (entry.released_rows, entry.stored_calls) == (5, 5)
    assert (entry.total_reads, entry.calls_with_reads, entry.max_reads) == (40, 5, 28)
    assert entry.annotation_classes == {
        "Covering one intact ORF": 3,
        "Overlap 3' of one ORF": 1,
        "SUT": 1,
    }
    assert entry.calls_without_name == 1
    rows = _rows(TIF_SLICE)
    short = p.table_phenotype(p.TIF_TABLE, p.YPD_CONDITION, rows[:4])
    with pytest.raises(ValidationError, match="5 released rows but 4 stored calls"):
        p.record_ledger(0, p.TIF_TABLE, p.YPD_CONDITION, rows, short)
    with pytest.raises(ValidationError, match="per-class counts do not sum"):
        p.RecordLedger.model_validate(
            {**entry.model_dump(), "annotation_classes": {"SUT": 1}}
        )


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"released_values": 6}, "released_values is not the sum"),
        ({"stored_calls": 6}, "stored_calls is not the sum"),
        ({"stored_records": 2}, "one ledger entry per record"),
        ({"withheld_values": 1}, "withheld_values is released minus stored"),
    ],
)
def test_the_release_ledger_refuses_totals_that_do_not_add_up(
    update: dict[str, int], message: str
) -> None:
    fields = {
        "citation_key": p.CITATION_KEY,
        "records": [_entry()],
        "released_rows": 5,
        "released_values": 5,
        "stored_calls": 5,
        "stored_records": 1,
        "withheld_values": 0,
        "derived_si_tables_not_stored": {},
    }
    assert p.ReleaseLedger.model_validate(fields).withheld_values == 0
    with pytest.raises(ValidationError, match=message):
        p.ReleaseLedger.model_validate({**fields, **update})


def test_manifest_sha256_refuses_a_file_the_manifest_does_not_record() -> None:
    manifest = Manifest(
        citation_key=p.CITATION_KEY, doi=p.PAPER_DOI, title=p.PAPER_TITLE, files=[]
    )
    with pytest.raises(KeyError, match="si/si6.zip is not in the raw-mirror manifest"):
        p.manifest_sha256(manifest, "si/si6.zip")


# --------------------------------------------------------------------------- #
# A slice build: download() and process() over five released rows per table
# --------------------------------------------------------------------------- #
def _stage_slice(
    data_root: Path, monkeypatch: pytest.MonkeyPatch, *, manifest_digest: str | None
) -> tuple[p.ReleasedTable, ...]:
    """Write the two five-row zips and their manifest under ``data_root``."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = p.raw_mirror_dir(str(data_root))
    tables: list[p.ReleasedTable] = []
    records: list[ArtifactRecord] = []
    for table, text in ((p.TIF_TABLE, TIF_SLICE), (p.MTIF_TABLE, MTIF_SLICE)):
        data = _zip_bytes(table.member, text)
        dest = mirror / table.relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        tables.append(
            table.model_copy(
                update={"sha256": digest, "member_bytes": len(text), "n_rows": 5}
            )
        )
        records.append(
            ArtifactRecord(
                path=table.relpath,
                role="si_data",
                bytes=len(data),
                sha256=manifest_digest or digest,
                source="test slice",
            )
        )
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=p.CITATION_KEY,
            doi=p.PAPER_DOI,
            title=p.PAPER_TITLE,
            files=records,
        ).model_dump_json()
    )
    staged = tuple(tables)
    monkeypatch.setattr(p, "RELEASED_TABLES", staged)
    return staged


def test_a_slice_build_stores_one_record_per_table_and_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    staged = _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    root = tmp_path / "data/torchcell/transcript_isoform_pelechano2013"
    dataset = p.TranscriptIsoformPelechano2013Dataset(root=str(root))
    assert dataset.raw_file_names == ["si6.zip", "si7.zip"]
    assert dataset.experiment_class is TranscriptIsoformExperiment
    assert dataset.reference_class is TranscriptIsoformExperimentReference
    assert len(dataset) == 4

    records = [
        TranscriptIsoformExperiment.model_validate(dataset[i]["experiment"])
        for i in range(4)
    ]
    assert [
        (r.phenotype.isoform_set_kind.value, r.environment.media.base_medium)
        for r in records
    ] == [("unique", "YPD"), ("unique", "YP"), ("major", "YPD"), ("major", "YP")]
    assert records[0].phenotype.isoforms == [
        _call(101168, 100009, 1),
        _call(101151, 100022, 8),
        _call(101170, 100022, 28),
        _call(100652, 100038, 2, "Overlap 3' of one ORF", None),
        _call(34357, 32940, 1, "SUT", "SUT435"),
    ]
    assert [c.read_count for c in records[1].phenotype.isoforms or []] == [
        0,
        0,
        16,
        0,
        0,
    ]
    assert [c.read_count for c in records[2].phenotype.isoforms or []] == [
        6,
        0,
        0,
        0,
        3,
    ]
    assert (records[3].phenotype.isoforms or [])[3] == _call(
        9049, 7013, 2, feature="YAL067C"
    )
    assert (records[3].phenotype.isoforms or [])[0] == _call(
        4455, 3514, 0, "Intergenic transcripts", "NA"
    )
    for index, experiment in enumerate(records):
        assert experiment.experiment_type == "transcript_isoform"
        assert experiment.dataset_name == "TranscriptIsoformPelechano2013Dataset"
        assert experiment.genotype.perturbations == []
        assert experiment.environment.temperature is None
        assert experiment.phenotype.n_samples == (2 if index % 2 == 0 else 4)
        assert experiment.phenotype.n_libraries == 8
        assert experiment.phenotype.genome_build == "SGD R64"

    reference = TranscriptIsoformExperimentReference.model_validate(
        dataset[3]["reference"]
    )
    assert reference.phenotype_reference.isoforms is None
    assert reference.phenotype_reference.isoform_set_kind is (
        TranscriptIsoformSetKind.major
    )
    assert reference.genome_reference.strain == "SLS045"
    assert reference.environment_reference.media.base_medium == "YP"
    assert dataset[0]["publication"]["doi"] == "10.1038/nature12121"

    ledger = p.ReleaseLedger.model_validate(
        json.loads(Path(dataset.preprocess_dir, "release_ledger.json").read_text())
    )
    assert (
        ledger.released_rows,
        ledger.released_values,
        ledger.stored_calls,
        ledger.stored_records,
        ledger.withheld_values,
    ) == (10, 20, 20, 4, 0)
    assert [entry.sha256 for entry in ledger.records] == [
        staged[0].sha256,
        staged[0].sha256,
        staged[1].sha256,
        staged[1].sha256,
    ]
    assert [entry.total_reads for entry in ledger.records] == [40, 16, 9, 8]
    assert sum(ledger.derived_si_tables_not_stored.values()) == 11250
    assert Path(dataset.preprocess_dir, "data.csv").read_text().splitlines() == [
        "record_index,isoform_set_kind,supplementary_data,medium,released_rows,"
        "stored_calls,total_reads",
        "0,unique,Supplementary Data 1,YPD,5,5,40",
        "1,unique,Supplementary Data 1,YPGal,5,5,16",
        "2,major,Supplementary Data 2,YPD,5,5,9",
        "3,major,Supplementary Data 2,YPGal,5,5,8",
    ]

    assert dataset.preprocess_raw(None) is None  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        dataset.create_experiment()

    dataset.close_lmdb()
    p.main()
    printed = capsys.readouterr().out
    assert "len = 4" in printed
    assert "isoforms=5)" in printed


def test_the_family_runner_verifies_a_slice_store_against_its_own_raw_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_verification`` is what the slurm build's ``--verify`` calls.

    The runner re-reads both zips from the store's ``raw/`` and compares every stored
    call with them. Of the five unique isoforms of the slice, three have at least two
    reads over YPD and YPGal (rows 2, 3 and 4), which stands in for the paper's count.
    """
    from torchcell.verification import runners

    _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    monkeypatch.setattr(p, "PAPER_TIFS_WITH_TWO_READS", 3)
    root = tmp_path / "data/torchcell/transcript_isoform_pelechano2013"
    p.TranscriptIsoformPelechano2013Dataset(root=str(root))
    report = p.run_verification()
    assert report.passed, [r.message for r in report.results if not r.passed]
    assert report.dataset_name == "transcript_isoform_pelechano2013"
    by_name = {r.name: r for r in report.results}
    assert by_name["count"].details == {"observed": 4, "expected": 4}
    assert by_name["calls_match_release"].details == {"n_calls": 20, "mismatched": []}
    assert by_name["isoforms_with_min_reads"].details["observed"] == 3
    assert (root / "preprocess" / "verification_report.json").is_file()

    monkeypatch.setattr(p, "PAPER_TIFS_WITH_TWO_READS", p.TIF_TABLE.n_rows)
    monkeypatch.setattr(
        runners, "_write_report", lambda report, report_dir: "unwritten"
    )
    assert runners.run_transcript_isoform(str(tmp_path)) is False


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _stage_slice(tmp_path, monkeypatch, manifest_digest="0" * 64)
    dataset = p.TranscriptIsoformPelechano2013Dataset.__new__(
        p.TranscriptIsoformPelechano2013Dataset
    )
    dataset.root = str(tmp_path / "build")
    with pytest.raises(ManifestPinMismatchError) as err:
        dataset.download()
    assert str(err.value) == (
        f"raw-mirror manifest records sha256 {'0' * 64} for si/si6.zip, but the "
        f"loader pins {staged[0].sha256}"
    )


# --------------------------------------------------------------------------- #
# The released tables in the raw mirror
# --------------------------------------------------------------------------- #
_NEEDS_RAW = pytest.mark.skipif(
    not _HAS_RAW, reason="Pelechano 2013 raw mirror not on disk"
)


@pytest.mark.data
@_NEEDS_RAW
def test_the_mirror_manifest_records_the_two_pinned_zips() -> None:
    manifest = p.load_manifest(_REAL_DATA_ROOT)
    assert manifest.citation_key == p.CITATION_KEY
    for table in p.RELEASED_TABLES:
        assert p.manifest_sha256(manifest, table.relpath) == table.sha256
        digest = hashlib.sha256(Path(_RAW, table.relpath).read_bytes()).hexdigest()
        assert digest == table.sha256


@pytest.mark.data
@_NEEDS_RAW
def test_the_mtif_table_is_371087_rows_with_the_named_rows_in_place() -> None:
    rows = p.read_table(Path(_RAW, p.MTIF_TABLE.relpath), p.MTIF_TABLE)
    assert len(rows) == 371087
    assert [
        f"{r.chromosome} {r.strand} {r.t5} {r.t3} {r.ypd} {r.gal} "
        f"{r.annotation_class} {r.name}"
        for r in rows[:5]
    ] == MTIF_SLICE.splitlines()[1:]
    assert p.row_call(rows[1000], p.YPD_CONDITION) == _call(
        110446, 108737, 5, feature="YAL022C"
    )
    assert p.row_call(rows[200000], p.GAL_CONDITION) == _call(
        276623, 276143, 9, "Overlap 3' of one ORF", "YBR019C", chromosome="2"
    )
    assert p.row_call(rows[-1], p.YPD_CONDITION) == _call(
        436608, 436961, 2, "Intergenic transcripts", "NA", strand="+", chromosome="9"
    )
    ypd = p.record_ledger(
        2,
        p.MTIF_TABLE,
        p.YPD_CONDITION,
        rows,
        p.table_phenotype(p.MTIF_TABLE, p.YPD_CONDITION, rows),
    )
    assert (ypd.total_reads, ypd.calls_with_reads, ypd.max_reads) == (
        8563005,
        249399,
        372756,
    )
    assert ypd.annotation_classes == {
        "Intergenic transcripts": 16824,
        "Covering one intact ORF": 184473,
        "Overlap 3' of one ORF": 135806,
        "CUT/XUT": 1675,
        "SUT": 3631,
        "Covering >=2 ORFs": 4140,
        "Overlap >=2 ORFs": 4096,
        "Overlap 5' of one ORF": 16761,
        "Internal transcripts": 3681,
    }
    assert ypd.calls_without_name == 0
    assert sum(1 for r in rows if r.name == "NA") == 34129
    gal = [r.gal for r in rows]
    assert (sum(gal), sum(1 for v in gal if v > 0), max(gal)) == (
        9353858,
        287551,
        208191,
    )
    assert len({(r.chromosome, r.strand, r.t5, r.t3) for r in rows}) == 371087
    assert all((r.t5 < r.t3) == (r.strand == "+") for r in rows)


@pytest.mark.data
@_NEEDS_RAW
def test_the_tif_table_is_1881560_rows_with_the_named_rows_in_place() -> None:
    rows = p.read_table(Path(_RAW, p.TIF_TABLE.relpath), p.TIF_TABLE)
    assert len(rows) == 1881560
    slice_rows = _rows(TIF_SLICE)
    assert rows[:2] == slice_rows[:2]
    assert rows[3] == slice_rows[2]
    assert slice_rows[3] in rows[:2000]
    assert rows[1000000] == p.ReleasedRow(
        chromosome="2",
        strand="-",
        t5=60139,
        t3=59743,
        ypd=2,
        gal=0,
        annotation_class="Overlap 3' of one ORF",
        name=None,
    )
    assert rows[-1] == p.ReleasedRow(
        chromosome="9",
        strand="+",
        t5=97858,
        t3=98419,
        ypd=0,
        gal=2,
        annotation_class="Overlap 3' of one ORF",
        name=None,
    )
    ypd = [r.ypd for r in rows]
    gal = [r.gal for r in rows]
    assert (sum(ypd), sum(1 for v in ypd if v > 0), max(ypd)) == (
        9036666,
        1009350,
        205288,
    )
    assert (sum(gal), sum(1 for v in gal if v > 0), max(gal)) == (
        9984883,
        1249713,
        111116,
    )
    classes: dict[str, int] = {}
    for row in rows:
        classes[row.annotation_class] = classes.get(row.annotation_class, 0) + 1
    assert classes == {
        "Covering one intact ORF": 1013631,
        "Overlap 3' of one ORF": 645700,
        "Overlap 5' of one ORF": 70793,
        "Intergenic transcripts": 70716,
        "Covering >=2 ORFs": 21180,
        "Overlap >=2 ORFs": 20014,
        "Internal transcripts": 17588,
        "SUT": 15148,
        "CUT/XUT": 6790,
    }
    assert sum(1 for r in rows if r.name is None) == 845991
    # The paper's own count of TIFs supported by at least two reads.
    assert sum(1 for r in rows if r.ypd + r.gal >= 2) == 776874
    assert len({(r.chromosome, r.strand, r.t5, r.t3) for r in rows}) == 1881560


@pytest.mark.data
@_NEEDS_RAW
def test_the_derived_si_tables_hold_the_row_counts_the_module_states() -> None:
    for relpath, (_, n_rows) in p.DERIVED_SI_TABLES.items():
        data = Path(_RAW, relpath).read_bytes()
        lines = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
        assert sum(1 for line in lines if line.strip()) - 1 == n_rows, relpath


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, p.CITATION_KEY)),
    reason="Pelechano 2013 library mirror not on disk",
)
def test_every_quote_reads_back_from_the_sha256_pinned_ocr() -> None:
    from torchcell.verification.sourced import audit_sourced_value

    for name, sv in p.SOURCED_VALUES.items():
        audit = audit_sourced_value(sv, Path(_LIBRARY))
        assert audit.passed, f"{name}: {audit.message}"
