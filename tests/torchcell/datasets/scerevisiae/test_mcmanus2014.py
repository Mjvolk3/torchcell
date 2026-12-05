# tests/torchcell/datasets/scerevisiae/test_mcmanus2014.py
# [[tests.torchcell.datasets.scerevisiae.test_mcmanus2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_mcmanus2014.py
"""McManus 2014 ribosome profiling loader: layout, reader, records, ledger, pins.

The build tests run ``process()`` for real under ``tmp_path`` on a three-gene workbook
written with the pinned Table S5 header. The tests marked ``data`` read the released
workbook from the raw mirror and assert its exact row count and named values.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.scerevisiae.mcmanus2014 as module
from torchcell.data import ManifestPinMismatchError, Organism
from torchcell.data.experiment_dataset import RawSha256MismatchError, verify_raw_files
from torchcell.datamodels.identity import media_identity
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    Environment,
    Genotype,
    ReferenceGenome,
    RibosomeProfilingTranslationExperiment,
    RibosomeProfilingTranslationExperimentReference,
    RibosomeProfilingTranslationPhenotype,
    Temperature,
)
from torchcell.datasets.scerevisiae.mcmanus2014 import (
    COUNT_COLUMNS,
    SOURCED,
    CountColumn,
    RibosomeProfilingMcManus2014Dataset,
    TableRow,
    build_ledger,
    column,
    read_table_s5,
)
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

NAME = "RibosomeProfilingMcManus2014Dataset"
MEASUREMENT_TYPE = "ribosome_profiling_allele_specific_downsampled_orf_read_count"

#: Three gene rows: sixteen counts each, then 24 derived cells. The second row carries
#: a zero count and a p-value the workbook stores as text, as the release does.
GENES = ("YAL001C", "YBR020W", "YML048W-A")
COUNTS: tuple[tuple[int, ...], ...] = (
    tuple(range(101, 117)),
    (0, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216),
    tuple(range(301, 317)),
)
DERIVED: tuple[tuple[Any, ...], ...] = (
    tuple(0.5 + i for i in range(24)),
    ("2.47032822920623E-322", *(0.25 for _ in range(23))),
    tuple(1.5 for _ in range(24)),
)


def _workbook(
    path: Path,
    *,
    header: tuple[tuple[str | None, ...], ...] = module.HEADER,
    counts: tuple[tuple[Any, ...], ...] = COUNTS,
    genes: tuple[Any, ...] = GENES,
) -> Path:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = module.TABLE_S5_SHEET
    sheet.append([module.TABLE_LEGEND + ' "Eff" denotes translation efficiency.'])
    for _ in range(3):
        sheet.append([])
    for row in header:
        sheet.append(list(row))
    for gene, count_cells, derived in zip(genes, counts, DERIVED, strict=True):
        sheet.append([gene, *count_cells, *derived])
    workbook.save(path)
    return path


def _rows(tmp_path: Path) -> list[TableRow]:
    return read_table_s5(_workbook(tmp_path / module.TABLE_S5_NAME))


@pytest.fixture
def built(tmp_path: Path) -> RibosomeProfilingMcManus2014Dataset:
    root = tmp_path / "ribosome_profiling_mcmanus2014"
    (root / "raw").mkdir(parents=True)
    _workbook(root / "raw" / module.TABLE_S5_NAME)
    return RibosomeProfilingMcManus2014Dataset(root=str(root))


# ---- layout ---------------------------------------------------------------------- #
def test_count_columns_follow_the_three_header_rows() -> None:
    assert [
        (c.index, c.sample, c.library, c.species, c.replicate) for c in COUNT_COLUMNS
    ] == [
        (1, "parental", "rpf", "S. cerevisiae", "A"),
        (2, "parental", "rpf", "S. cerevisiae", "B"),
        (3, "parental", "rpf", "S. paradoxus", "A"),
        (4, "parental", "rpf", "S. paradoxus", "B"),
        (5, "parental", "mrna", "S. cerevisiae", "A"),
        (6, "parental", "mrna", "S. cerevisiae", "B"),
        (7, "parental", "mrna", "S. paradoxus", "A"),
        (8, "parental", "mrna", "S. paradoxus", "B"),
        (9, "f1_hybrid", "rpf", "S. cerevisiae", "A"),
        (10, "f1_hybrid", "rpf", "S. cerevisiae", "B"),
        (11, "f1_hybrid", "rpf", "S. paradoxus", "A"),
        (12, "f1_hybrid", "rpf", "S. paradoxus", "B"),
        (13, "f1_hybrid", "mrna", "S. cerevisiae", "A"),
        (14, "f1_hybrid", "mrna", "S. cerevisiae", "B"),
        (15, "f1_hybrid", "mrna", "S. paradoxus", "A"),
        (16, "f1_hybrid", "mrna", "S. paradoxus", "B"),
    ]
    assert isinstance(COUNT_COLUMNS[0], CountColumn)
    assert (module.N_COLUMNS, module.N_COUNT_COLUMNS, module.N_DERIVED_COLUMNS) == (
        41,
        16,
        24,
    )


def test_header_rows_are_full_width_and_name_each_count_column() -> None:
    groups, species, columns = module.HEADER
    assert [len(row) for row in module.HEADER] == [41, 41, 41]
    assert groups[1] == "Mixed Parental RPF (ribosome occupancy) read counts"
    assert groups[5] == "Mixed Parental mRNA read counts"
    assert groups[9] == "F1 hybrid RPF (ribosome occupancy) read counts"
    assert groups[13] == "F1 hybrid mRNA read counts"
    assert [i for i, cell in enumerate(species) if cell == "S. cerevisiae"] == [
        1,
        5,
        9,
        13,
    ]
    assert [i for i, cell in enumerate(species) if cell == "S. paradoxus"] == [
        3,
        7,
        11,
        15,
    ]
    assert columns[0] == "Gene"
    assert columns[1:17] == ("Rep A", "Rep B") * 8
    assert columns[17:26] == ("RPF", "mRNA", "Eff") * 3
    assert columns[26:] == (
        "Rep A",
        "Rep B",
        "Rep A",
        "Rep B",
        "Combined",
        "Rep A",
        "Rep B",
        "Rep A",
        "Rep B",
        "Combined",
        "Trans_eff_padj",
        "RPF_trans_padj",
        "mRNA_trans_padj",
        "S. cer",
        "S. par",
    )


def test_column_finds_a_count_column_and_refuses_an_unknown_one() -> None:
    assert column("parental", "rpf", "S. cerevisiae", "A") == 0
    assert column("parental", "mrna", "S. cerevisiae", "B") == 5
    assert column("f1_hybrid", "mrna", "S. paradoxus", "B") == 15
    with pytest.raises(KeyError):
        column("parental", "rpf", "S. cerevisiae", "C")  # type: ignore[arg-type]


# ---- reader ---------------------------------------------------------------------- #
def test_reader_returns_every_gene_row_in_sheet_order(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    assert [(r.row_index, r.gene, r.counts, r.n_derived_cells) for r in rows] == [
        (8, "YAL001C", COUNTS[0], 24),
        (9, "YBR020W", COUNTS[1], 24),
        (10, "YML048W-A", COUNTS[2], 24),
    ]


def test_reader_refuses_a_header_that_is_not_the_pinned_layout(tmp_path: Path) -> None:
    groups, species, columns = module.HEADER
    moved = (groups, species, ("ORF", *columns[1:]))
    path = _workbook(tmp_path / "bad.xlsx", header=moved)
    with pytest.raises(ValueError, match="header row 7 is not the pinned layout"):
        read_table_s5(path)


def test_reader_refuses_a_count_cell_that_is_not_an_integer(tmp_path: Path) -> None:
    counts = (COUNTS[0], (1.5, *COUNTS[1][1:]), COUNTS[2])
    path = _workbook(tmp_path / "float.xlsx", counts=counts)
    with pytest.raises(ValueError) as err:
        read_table_s5(path)
    assert str(err.value) == (
        "Table S5 row 9 (YBR020W) has a count cell 1.5 that is not an integer"
    )


def test_reader_refuses_a_gene_cell_that_is_not_a_string(tmp_path: Path) -> None:
    path = _workbook(tmp_path / "gene.xlsx", genes=("YAL001C", 7, "YML048W-A"))
    with pytest.raises(ValueError) as err:
        read_table_s5(path)
    assert str(err.value) == "Table S5 row 9 has gene cell 7"


def test_reader_refuses_a_gene_printed_on_two_rows(tmp_path: Path) -> None:
    path = _workbook(tmp_path / "dup.xlsx", genes=("YAL001C", "YBR020W", "YAL001C"))
    with pytest.raises(ValueError) as err:
        read_table_s5(path)
    assert str(err.value) == (
        "Table S5 row 10 repeats gene 'YAL001C' of row 8; a gene-keyed phenotype "
        "cannot hold both rows"
    )


# ---- ledger ---------------------------------------------------------------------- #
def test_ledger_ties_stored_and_held_out_to_released(tmp_path: Path) -> None:
    ledger = build_ledger(_rows(tmp_path), NAME)
    assert ledger.model_dump() == {
        "dataset_name": NAME,
        "n_gene_rows": 3,
        "n_duplicate_gene_rows": 0,
        "n_count_columns": 16,
        "n_count_cells_released": 48,
        "n_derived_cells_released": 72,
        "n_sample_records_released": 6,
        "n_records_stored": 2,
        "n_count_cells_stored": 12,
        "held_out": [
            {
                "what": "S. paradoxus parental RPF and mRNA counts, Rep A and Rep B",
                "n_columns": 4,
                "n_cells": 12,
                "n_sample_records": 2,
                "rule": module.HELD_OUT_PARADOXUS_RULE,
            },
            {
                "what": "F1 hybrid RPF and mRNA counts, both alleles, Rep A and Rep B",
                "n_columns": 8,
                "n_cells": 24,
                "n_sample_records": 2,
                "rule": module.HELD_OUT_HYBRID_RULE,
            },
            {
                "what": "derived columns R to AO",
                "n_columns": 24,
                "n_cells": 72,
                "n_sample_records": 0,
                "rule": module.HELD_OUT_DERIVED_RULE,
            },
        ],
    }


def test_ledger_check_refuses_arithmetic_that_does_not_close(tmp_path: Path) -> None:
    ledger = build_ledger(_rows(tmp_path), NAME)
    cells = ledger.model_copy(update={"n_count_cells_stored": 11})
    with pytest.raises(RuntimeError, match="count cells stored plus held out"):
        cells.check()
    records = ledger.model_copy(update={"n_records_stored": 3})
    with pytest.raises(RuntimeError, match="records stored plus held out"):
        records.check()


# ---- record builders ------------------------------------------------------------- #
_AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=module.AEROBICITY_GAP.looked_in,
    note="the paper and its Supplemental Methods give the culture volume, medium, "
    "temperature and harvest density, and no vessel, shaking or oxygen regime",
)


def _environment() -> Environment:
    return Environment(
        media=module.MCMANUS_YPD,
        temperature=Temperature(value=30.0),
        aerobicity=None,
        provenance_gaps=[_AEROBICITY_GAP],
    )


def _expected(replicate: str) -> tuple[dict[str, Any], dict[str, Any]]:
    rpf, mrna = (0, 4) if replicate == "A" else (1, 5)
    phenotype = RibosomeProfilingTranslationPhenotype(
        ribosome_footprint_count={
            gene: counts[rpf] for gene, counts in zip(GENES, COUNTS, strict=True)
        },
        mrna_count={
            gene: counts[mrna] for gene, counts in zip(GENES, COUNTS, strict=True)
        },
        measurement_type=MEASUREMENT_TYPE,
        replicate_id=replicate,
    )
    experiment = RibosomeProfilingTranslationExperiment(
        dataset_name=NAME,
        genotype=Genotype(perturbations=[]),
        environment=_environment(),
        phenotype=phenotype,
    )
    reference = RibosomeProfilingTranslationExperimentReference(
        dataset_name=NAME,
        genome_reference=ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="GSY83",
            ploidy="diploid",
            assembly_set="sgd_S288C_R64-4-1_20230830",
            assembly_accession="GCA_000146045.2",
        ),
        environment_reference=_environment(),
        phenotype_reference=phenotype,
    )
    return experiment.model_dump(), reference.model_dump()


def test_environment_is_library_ypd_at_thirty_with_a_typed_oxygen_gap() -> None:
    env = module.environment()
    assert media_identity(env.media) == media_identity(YPD_LIQUID)
    assert env.media.provenance[-1] == SOURCED["medium"]
    assert len(env.media.provenance) == len(YPD_LIQUID.provenance) + 1
    assert env.temperature == Temperature(value=30.0)
    assert env.aerobicity is None
    assert env.gapped_fields() == {"aerobicity"}
    assert env.perturbations == []
    assert env.model_dump() == _environment().model_dump()


def test_phenotype_takes_the_cerevisiae_parental_columns(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    rep_a = module.phenotype(rows, "A")
    rep_b = module.phenotype(rows, "B")
    assert rep_a.ribosome_footprint_count == {
        "YAL001C": 101,
        "YBR020W": 0,
        "YML048W-A": 301,
    }
    assert rep_a.mrna_count == {"YAL001C": 105, "YBR020W": 205, "YML048W-A": 305}
    assert rep_b.ribosome_footprint_count == {
        "YAL001C": 102,
        "YBR020W": 202,
        "YML048W-A": 302,
    }
    assert rep_b.mrna_count == {"YAL001C": 106, "YBR020W": 206, "YML048W-A": 306}
    assert (rep_a.replicate_id, rep_b.replicate_id) == ("A", "B")
    assert rep_a.measurement_type == MEASUREMENT_TYPE
    assert repr(rep_a) == (
        "RibosomeProfilingTranslationPhenotype(footprint_genes=3, mrna_genes=3, "
        "replicate_id='A')"
    )


def test_publication_is_the_paper_by_doi() -> None:
    pub = module.publication()
    assert (pub.doi, pub.doi_url, pub.pubmed_id) == (
        "10.1101/gr.164996.113",
        "https://doi.org/10.1101/gr.164996.113",
        None,
    )


def test_class_declares_its_organism_and_no_gene_perturbations() -> None:
    assert RibosomeProfilingMcManus2014Dataset.organism is Organism.scerevisiae
    assert RibosomeProfilingMcManus2014Dataset.has_gene_perturbations is False
    assert module.CITATION_KEY == "mcmanusRibosomeProfilingReveals2013"
    assert EXPERIMENT_TYPE_MAP["ribosome_profiling_translation"] is (
        RibosomeProfilingTranslationExperiment
    )
    assert EXPERIMENT_REFERENCE_TYPE_MAP["ribosome_profiling_translation"] is (
        RibosomeProfilingTranslationExperimentReference
    )


# ---- the phenotype leaf ---------------------------------------------------------- #
def _phenotype_fields() -> dict[str, Any]:
    return {
        "ribosome_footprint_count": {"YAL001C": 3, "YBR020W": 0},
        "mrna_count": {"YAL001C": 5, "YBR020W": 7},
        "measurement_type": MEASUREMENT_TYPE,
    }


def test_phenotype_leaf_labels_and_defaults() -> None:
    phenotype = RibosomeProfilingTranslationPhenotype(**_phenotype_fields())
    assert (
        phenotype.graph_level,
        phenotype.label_name,
        phenotype.label_statistic_name,
        phenotype.replicate_id,
    ) == ("node", "ribosome_footprint_count", None, None)
    assert phenotype.ribosome_footprint_count["YBR020W"] == 0


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"ribosome_footprint_count": {}}, "ribosome_footprint_count cannot be empty"),
        (
            {"ribosome_footprint_count": {"YAL001C": -1, "YBR020W": 0}},
            "ribosome_footprint_count for YAL001C must be non-negative",
        ),
        (
            {"mrna_count": {"YAL001C": 5, "YBR020W": -2}},
            "mrna_count for YBR020W must be non-negative",
        ),
        (
            {"mrna_count": {"YAL001C": 5}},
            "mrna_count must have the same keys as ribosome_footprint_count",
        ),
        ({"mrna_count": None}, "mrna_count is None without a ProvenanceGap on it"),
    ],
)
def test_phenotype_leaf_refuses(update: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RibosomeProfilingTranslationPhenotype(**{**_phenotype_fields(), **update})


def test_phenotype_leaf_accepts_a_typed_gap_for_an_absent_mrna_library() -> None:
    gap = ProvenanceGap(
        field="mrna_count",
        reason=ProvenanceGapReason.not_reported_by_primary,
        note="no matched mRNA library",
    )
    phenotype = RibosomeProfilingTranslationPhenotype(
        **{**_phenotype_fields(), "mrna_count": None, "provenance_gaps": [gap]}
    )
    assert phenotype.mrna_count is None
    assert repr(phenotype) == (
        "RibosomeProfilingTranslationPhenotype(footprint_genes=2, mrna_genes=0, "
        "replicate_id=None)"
    )


# ---- end-to-end build ------------------------------------------------------------ #
def test_build_stores_one_record_per_cerevisiae_parental_replicate(
    built: RibosomeProfilingMcManus2014Dataset,
) -> None:
    assert len(built) == 2
    assert built.experiment_class is RibosomeProfilingTranslationExperiment
    assert built.reference_class is RibosomeProfilingTranslationExperimentReference
    assert built.raw_file_names == ["TableS5.xlsx"]
    assert built.preprocess_raw("frame") == "frame"
    for index, replicate in enumerate(("A", "B")):
        experiment, reference = _expected(replicate)
        record = built[index]
        assert record["experiment"] == experiment
        assert record["reference"] == reference
        assert record["publication"] == module.publication().model_dump()
    assert built[1]["experiment"]["phenotype"]["ribosome_footprint_count"] == {
        "YAL001C": 102,
        "YBR020W": 202,
        "YML048W-A": 302,
    }
    assert built[0]["experiment"]["genotype"]["perturbations"] == []


def test_build_writes_the_ledger_the_sourced_values_and_the_side_files(
    built: RibosomeProfilingMcManus2014Dataset, tmp_path: Path
) -> None:
    preprocess = Path(built.root) / "preprocess"
    ledger = json.loads((preprocess / "build_ledger.json").read_text())
    assert ledger == build_ledger(_rows(tmp_path), NAME).model_dump()
    assert (ledger["n_records_stored"], ledger["n_sample_records_released"]) == (2, 6)
    sourced = json.loads((preprocess / "sourced_values.json").read_text())
    assert list(sourced) == sorted(SOURCED)
    assert sourced["temperature_c"]["value"] == 30.0
    assert sourced["medium"]["quote"] == (
        "All strains were grown in 650 mL cultures to an OD600 of 0.6 to 0.9 in rich "
        "medium (YEP+D) at 30°C."
    )
    assert json.loads((preprocess / "gene_set.json").read_text()) == []
    index = json.loads((preprocess / "experiment_reference_index.json").read_text())
    assert [entry["member_indices"] for entry in index] == [[0], [1]]


def test_a_raw_file_off_the_pin_is_refused_at_build_time(off_pin_raw: Any) -> None:
    staged = off_pin_raw(module, [module.TABLE_S5_NAME])
    raw = staged.root / "raw" / module.TABLE_S5_NAME
    with pytest.raises(RawSha256MismatchError) as excinfo:
        RibosomeProfilingMcManus2014Dataset(root=str(staged.root))
    assert str(excinfo.value) == (
        f"sha256 mismatch for {raw}: expected "
        "1024c86d42d60fc1374d926a29b5ccf0141fb6975669a8a486fa084a46070ed3, "
        f"observed {staged.observed}"
    )
    assert os.listdir(staged.root / "processed") == []


# ---- retrieval ------------------------------------------------------------------- #
def _mirror(data_root: Path, recorded: str | None = None) -> Path:
    mirror = module.raw_mirror_dir(str(data_root))
    mirror.mkdir(parents=True)
    source = _workbook(mirror / module.TABLE_S5_NAME)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": module.CITATION_KEY,
                "files": [
                    {
                        "path": module.TABLE_S5_NAME,
                        "role": "si_data",
                        "bytes": source.stat().st_size,
                        "sha256": recorded or digest,
                    }
                ],
            }
        )
    )
    return source


def test_download_links_the_verified_mirror_file_and_builds_from_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "verify_raw_files", verify_raw_files)
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    source = _mirror(data_root)
    monkeypatch.setattr(
        module, "TABLE_S5_SHA256", hashlib.sha256(source.read_bytes()).hexdigest()
    )
    dataset = RibosomeProfilingMcManus2014Dataset(root=str(tmp_path / "ds"))
    link = tmp_path / "ds" / "raw" / module.TABLE_S5_NAME
    assert link.is_symlink()
    assert os.readlink(link) == str(source)
    assert len(dataset) == 2
    assert module.load_manifest().citation_key == module.CITATION_KEY


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _mirror(data_root, recorded="0" * 64)
    with pytest.raises(ManifestPinMismatchError) as err:
        RibosomeProfilingMcManus2014Dataset(root=str(tmp_path / "ds"))
    assert (err.value.relpath, err.value.recorded, err.value.pin) == (
        "TableS5.xlsx",
        "0" * 64,
        "1024c86d42d60fc1374d926a29b5ccf0141fb6975669a8a486fa084a46070ed3",
    )


def test_manifest_lookup_refuses_a_file_the_manifest_does_not_list(
    tmp_path: Path,
) -> None:
    _mirror(tmp_path)
    manifest = module.load_manifest(str(tmp_path))
    with pytest.raises(KeyError, match="Supplemental_Methods.doc"):
        module.manifest_sha256(manifest, module.METHODS_NAME)


# ---- provenance ------------------------------------------------------------------ #
def test_sourced_values_carry_the_pin_of_the_file_they_quote() -> None:
    pins = {
        "paper.md": "4c05dced0a5d017d2b62670f01d4ef7502ad798c9848a7049aeb524037fb978f",
        "Supplemental_Methods.doc": (
            "b3d42e60215c93731f1d81801f3730f0c768edca0b27ab63bf5b51ae29aeaf94"
        ),
        "TableS5.xlsx": (
            "1024c86d42d60fc1374d926a29b5ccf0141fb6975669a8a486fa084a46070ed3"
        ),
    }
    assert {v.provenance.source_uri for v in SOURCED.values()} == set(pins)
    for key, sourced in SOURCED.items():
        assert sourced.provenance.sha256 == pins[sourced.provenance.source_uri], key
        assert sourced.provenance.citation_key == module.CITATION_KEY
    assert sorted(
        key for key, v in SOURCED.items() if v.provenance.source_uri != "paper.md"
    ) == [
        "cycloheximide",
        "gene_gate",
        "harvest",
        "medium",
        "table_legend",
        "temperature_c",
    ]


def _mirror_file(tree: str, name: str) -> Path:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        pytest.skip("DATA_ROOT is not set")
    path = Path(data_root) / tree / module.CITATION_KEY / name
    if not path.exists():
        pytest.skip(f"{tree} is not mounted on this machine")
    return path


def test_every_quote_is_verbatim_in_its_pinned_mirror_file() -> None:
    paper_path = _mirror_file("torchcell-library", module.PAPER_MD)
    methods_path = _mirror_file("torchcell-raw", module.METHODS_NAME)
    table_path = _mirror_file("torchcell-raw", module.TABLE_S5_NAME)
    assert hashlib.sha256(paper_path.read_bytes()).hexdigest() == module.PAPER_MD_SHA256
    assert (
        hashlib.sha256(methods_path.read_bytes()).hexdigest() == module.METHODS_SHA256
    )
    sheet = openpyxl.load_workbook(table_path, read_only=True)[module.TABLE_S5_SHEET]
    legend = next(sheet.iter_rows(values_only=True))[0]
    texts = {
        module.PAPER_MD: paper_path.read_text(),
        module.METHODS_NAME: methods_path.read_bytes().decode(
            module.METHODS_ENCODING, errors="replace"
        ),
        module.TABLE_S5_NAME: str(legend),
    }
    for key, sourced in SOURCED.items():
        assert sourced.quote in texts[sourced.provenance.source_uri], key


# ---- the released workbook ------------------------------------------------------- #
@pytest.mark.data
def test_released_table_has_4864_gene_rows_and_the_named_values() -> None:
    path = _mirror_file("torchcell-raw", module.TABLE_S5_NAME)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == module.TABLE_S5_SHA256
    rows = read_table_s5(path)
    assert len(rows) == 4864
    assert len({row.gene for row in rows}) == 4864
    assert (rows[0].row_index, rows[0].gene, rows[0].counts) == (
        8,
        "YKR046C",
        (428, 317, 2948, 2421, 356, 338, 2155, 2210)
        + (702, 875, 1684, 2324, 750, 1203, 1949, 2673),
    )
    assert (rows[-1].row_index, rows[-1].gene, rows[-1].counts[:8]) == (
        4871,
        "YOR341W",
        (8035, 3807, 11031, 6032, 2013, 1805, 6054, 4851),
    )
    assert [sum(row.counts[i] for row in rows) for i in range(16)] == [
        8906604,
        6124417,
        8902456,
        6114273,
        7082930,
        7173717,
        7079048,
        7173303,
        6808707,
        7622982,
        6800590,
        7613491,
        6915125,
        6435641,
        6901999,
        6430702,
    ]
    ledger = build_ledger(rows, NAME)
    assert (
        ledger.n_count_cells_released,
        ledger.n_count_cells_stored,
        ledger.n_derived_cells_released,
        [item.n_cells for item in ledger.held_out],
    ) == (77824, 19456, 116736, [19456, 38912, 116736])
    rep_b = module.phenotype(rows, "B")
    assert rep_b.ribosome_footprint_count["YKR046C"] == 317
    assert rep_b.mrna_count is not None
    assert rep_b.mrna_count["YKR046C"] == 338
    assert sum(rep_b.ribosome_footprint_count.values()) == 6124417
    rep_a = module.phenotype(rows, "A")
    assert rep_a.ribosome_footprint_count["YHR071W"] == 99
    assert rep_a.mrna_count is not None
    assert rep_a.mrna_count["YHR071W"] == 367


# ---- verification entry points ---------------------------------------------------- #
#: The store's key in ``runners.RIBOSOME_PROFILING_DATASETS``: its root's basename.
REGISTRY_NAME = "ribosome_profiling_mcmanus2014"
FAMILY_RULES = [
    ("L0", "structural"),
    ("L1", "count"),
    ("L1", "one_record_per_sample"),
    ("L1", "reference_gene_keys_match"),
    ("L2", "counts_are_integers"),
    ("L3", "measurement_type_consistent"),
    ("L2", "released_counts"),
]


def test_verify_build_reruns_the_family_gate_and_rereads_the_table(
    built: RibosomeProfilingMcManus2014Dataset, tmp_path: Path
) -> None:
    # tmp_path holds no torchcell-library, so the paper audits are skipped.
    report = module.verify_build(built.root, data_root=str(tmp_path))
    assert report.dataset_name == REGISTRY_NAME
    assert [(r.level.name, r.name) for r in report.results] == FAMILY_RULES
    assert report.passed
    released = {r.name: r for r in report.results}["released_counts"]
    # 3 genes x 2 libraries x 2 replicates
    assert released.details == {"n_values": 12, "mismatches": []}


def test_verify_build_reads_data_root_from_the_environment(
    built: RibosomeProfilingMcManus2014Dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert module.verify_build(built.root).passed


def test_verify_build_fails_when_the_raw_table_differs_from_the_store(
    built: RibosomeProfilingMcManus2014Dataset, tmp_path: Path
) -> None:
    changed = ((999, *COUNTS[0][1:]), *COUNTS[1:])
    _workbook(Path(built.root) / "raw" / module.TABLE_S5_NAME, counts=changed)
    report = module.verify_build(built.root, data_root=str(tmp_path))
    assert not report.passed
    released = {r.name: r for r in report.results}["released_counts"]
    assert released.details == {
        "n_values": 12,
        "mismatches": ["A:ribosome_footprint_count:YAL001C"],
    }


def test_verify_build_audits_the_paper_quotes_when_the_library_is_mounted(
    built: RibosomeProfilingMcManus2014Dataset, tmp_path: Path
) -> None:
    # A paper.md whose bytes are not the pinned ones: every paper quote reads drift.
    library = tmp_path / "torchcell-library" / module.CITATION_KEY
    library.mkdir(parents=True)
    (library / module.PAPER_MD).write_text("not the mirrored OCR")
    report = module.verify_build(built.root, data_root=str(tmp_path))
    audits = [r for r in report.results if r.name == "provenance_audit"]
    n_paper = sum(v.provenance.source_uri == module.PAPER_MD for v in SOURCED.values())
    assert n_paper > 0
    assert len(audits) == n_paper == len(report.results) - len(FAMILY_RULES)
    assert all(not r.passed and not r.details["sha256_ok"] for r in audits)
    assert not report.passed


def test_family_runner_verifies_the_registry_root_and_writes_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from torchcell.verification import runners

    spec = runners.RIBOSOME_PROFILING_DATASETS[REGISTRY_NAME]
    assert spec["expected_count"] == 2
    assert spec["provenance"].sha256 == module.TABLE_S5_SHA256
    assert spec["provenance"].citation_key == module.CITATION_KEY
    root = tmp_path / spec["root"]
    (root / "raw").mkdir(parents=True)
    _workbook(root / "raw" / module.TABLE_S5_NAME)
    RibosomeProfilingMcManus2014Dataset(root=str(root))
    assert runners.run_ribosome_profiling(str(tmp_path)) is True
    written = json.loads((root / "preprocess" / "verification_report.json").read_text())
    assert written["dataset_name"] == REGISTRY_NAME
    assert [r["name"] for r in written["results"]] == [name for _, name in FAMILY_RULES]
    assert "verification_report.json" in capsys.readouterr().out
