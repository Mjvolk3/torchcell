# tests/torchcell/datasets/scerevisiae/test_domingo2018.py
# [[tests.torchcell.datasets.scerevisiae.test_domingo2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_domingo2018.py
"""``TrnaFitnessDomingo2018Dataset``: hermetic build from five released rows, then the mirror.

The synthetic Supplementary Table 1 is written with openpyxl in the released layout (four
legend rows, a blank row, the header, the data rows) and carries five rows copied from
the pinned file: the wild type, ``G1A``, ``U2C``, ``A70G,C71U`` and the last row, the
ten-substitution genotype. Expected records are built by hand from the schema, not
through the loader's helpers. The mirror-backed tests skip when ``$DATA_ROOT`` holds no
copy of the release.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC, dropout
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    MeasurementType,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import domingo2018 as d
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

WT = "GUUCCGUUGGCGUAAUGGUAACGCGUCUCCCUCCUAAGGAGAAGACUGCGGGUUCGAGUCCCGUACGGAACG"
PAPER_SHA = "8b2cff561981d356cc972fc34a1d444272a7b8c03b2a4eded4baf2e511c5495e"

_LEGEND = [
    "Supplementary table 1 Fitness measurements for 4,176 variants",
    "# seq=tRNA genotype; num_vars=Number of mutations compared to S. cerevisiae WT "
    "genotype; pos_vars=Position of the mutation/s; ntd_vars=Nucleotide substitutions;  "
    "ntd_wt=WT nucleotides",
    '# columns with "reads" in the headers correspond to raw input reads (after '
    "filtering, see Methods); fitness=ln(fitness) values relative to the S. Cerevisiae "
    "WT genotype, SE=standard error of the fitness estimate",
    "# culture optical densities for each of the parallel competition experiments: "
    "OD_initial=0.015, OD_out_11=1.39, OD_out_12=1.21, OD_out_13=1.30, OD_out_21=1.17, "
    "OD_out_22=1.23, OD_out_23=1.14",
]
_HEADER = [
    "seq",
    "num_vars",
    "pos_vars",
    "ntd_vars",
    "ntd_wt",
    "reads_IN_1",
    "reads_IN_2",
    "reads_OUT_11",
    "reads_OUT_12",
    "reads_OUT_13",
    "reads_OUT_21",
    "reads_OUT_22",
    "reads_OUT_23",
    "id",
    "fitness",
    "SE",
]
#: Five rows of the pinned Supplementary Table 1. ``fitness`` and ``SE`` are the released
#: values rounded to six decimals: openpyxl writes 16 significant digits, so the
#: release's 17-digit doubles do not survive a synthetic file. ``_RELEASED_VALUES``
#: holds them exactly, for the mirror-backed tests.
_ROWS: list[list[Any]] = [
    [
        WT,
        0,
        0,
        "-",
        "-",
        230479,
        222556,
        362419,
        373496,
        295267,
        293600,
        295486,
        338856,
        None,
        0,
        0.000539,
    ],
    [
        "A" + WT[1:],
        1,
        1,
        "A",
        "G",
        3378,
        3505,
        4947,
        4802,
        4118,
        4520,
        3702,
        4535,
        "G1A",
        -0.02329,
        0.00297,
    ],
    [
        "GC" + WT[2:],
        1,
        2,
        "C",
        "U",
        3047,
        3019,
        5213,
        5316,
        4033,
        4952,
        3886,
        5012,
        "U2C",
        0.017488,
        0.002982,
    ],
    [
        WT[:69] + "GUG",
        2,
        "70,71",
        "G,U",
        "A,C",
        3128,
        3408,
        3576,
        3711,
        2815,
        3359,
        3099,
        3649,
        "A70G,C71U",
        -0.073919,
        0.003282,
    ],
    [
        "AGUCCUUUGGCGUAAUGGUAACGCGUUUCCCUCCUAAGGAGACGAUUGCGGGUUCGAGUCCCGUAUGGGUUG",
        10,
        "1,2,6,27,43,46,66,69,70,71",
        "A,G,U,U,C,U,U,G,U,U",
        "G,U,G,C,A,C,C,A,A,C",
        97,
        110,
        31,
        48,
        41,
        16,
        8,
        14,
        "G1A,U2G,G6U,C27U,A43C,C46U,C66U,A69G,A70U,C71U",
        -0.433631,
        0.036232,
    ],
]
_VARIANTS = [row[13] for row in _ROWS]
_VALUES = [(float(row[14]), float(row[15])) for row in _ROWS]
_RELEASED_VALUES = [
    (0.0, 0.0005389458224234058),
    (-0.023290046613338913, 0.0029704300908301247),
    (0.017487830435808555, 0.002981563642796684),
    (-0.07391947697901254, 0.0032823757110699817),
    (-0.4336309068329943, 0.036232495487103146),
]


def _write_table(
    path: Path, rows: list[list[Any]] | None = None, header: list[str] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "Sheet1"
    for line in _LEGEND:
        sheet.append([line])
    sheet.append([])
    sheet.append(_HEADER if header is None else header)
    for row in _ROWS if rows is None else rows:
        sheet.append(row)
    book.save(path)


def _root(tmp_path: Path, rows: list[list[Any]] | None = None) -> Path:
    root = tmp_path / "trna_fitness_domingo2018"
    _write_table(root / "raw" / "si2.xlsx", rows)
    return root


@pytest.fixture
def dataset(tmp_path: Path) -> d.TrnaFitnessDomingo2018Dataset:
    return d.TrnaFitnessDomingo2018Dataset(root=str(_root(tmp_path)))


def _looked_in(page: str) -> Provenance:
    return Provenance(
        source_uri="paper.md",
        citation_key="domingoPairwiseHigherorderGenetic2018",
        sha256=PAPER_SHA,
        method="MinerU OCR of the article PDF (torchcell-library mirror)",
        page=page,
    )


_ENVIRONMENT = Environment(
    media=dropout(
        SC,
        "L-histidine",
        name="SC-His (synthetic complete minus histidine; HIS3 plasmid selection)",
    ),
    temperature=Temperature(value=37.0),
    perturbations=[
        SmallMoleculePerturbation(
            compound=resolved_compound("sodium chloride"),
            concentration=Concentration(value=1.0, unit=ConcentrationUnit.molar),
        )
    ],
    aerobicity=None,
    duration_hours=26.5,
    duration_generations=6.5,
    provenance_gaps=[
        ProvenanceGap(
            field="aerobicity",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_looked_in("Methods, 'Competition assay'"),
            note="the competition is described as 500 ml cultures at 37 C; no shaking, "
            "vessel or oxygen regime is stated",
        )
    ],
)


def _phenotype(fitness: float, se: float) -> EnvironmentResponsePhenotype:
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.relative_fitness,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=fitness,
        environment_response_uncertainty=se,
        environment_response_uncertainty_type=UncertaintyType.standard_error,
        n_samples=6,
        sample_unit=SampleUnit.biological_replicate,
        units=d.UNITS,
    )


def _experiment(
    variant: str | None, fitness: float, se: float
) -> EnvironmentResponseExperiment:
    return EnvironmentResponseExperiment(
        dataset_name="TrnaFitnessDomingo2018Dataset",
        genotype=Genotype(
            perturbations=[
                ReleasedIdentifierPerturbation(
                    systematic_gene_name="HSX1",
                    gene_namespace="scerevisiae_s288c_sgd_systematic",
                    perturbed_gene_name="HSX1",
                    identifier_kind="gene name, as the Methods write it",
                    released_kind=ReleasedKind.deletion,
                    cassette="natMX4",
                    strain_id="BY4742",
                ),
                GeneAdditionPerturbation(
                    systematic_gene_name="HSX1",
                    gene_namespace="scerevisiae_s288c_sgd_systematic",
                    perturbed_gene_name="HSX1",
                    source_organism="Saccharomyces cerevisiae",
                    is_heterologous=False,
                    localization=Localization.episomal_replicon,
                    replicon_statement="yeast centromeric plasmid pRS413 (HIS3 marker)",
                    construct_name="pJD001",
                    placement=None,
                    variant=variant,
                    provenance_gaps=[
                        ProvenanceGap(
                            field="placement",
                            reason=ProvenanceGapReason.not_released_by_primary,
                            looked_in=_looked_in(
                                "Methods, 'Plasmid library construction'"
                            ),
                            note="pJD001 is described (pRS413 carrying HSX1 with 218 "
                            "bp upstream and 202 bp downstream) and no plasmid "
                            "sequence or accession is released",
                        )
                    ],
                ),
            ]
        ),
        environment=_ENVIRONMENT,
        phenotype=_phenotype(fitness, se),
    )


_REFERENCE = EnvironmentResponseExperimentReference(
    dataset_name="TrnaFitnessDomingo2018Dataset",
    genome_reference=ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="BY4742",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    ),
    environment_reference=_ENVIRONMENT,
    phenotype_reference=_phenotype(0.0, 0.000539),
)
_PUBLICATION = Publication(
    pubmed_id="29849145",
    pubmed_url="https://pubmed.ncbi.nlm.nih.gov/29849145/",
    doi="10.1038/s41586-018-0170-7",
    doi_url="https://doi.org/10.1038/s41586-018-0170-7",
)


# --------------------------------------------------------------------------- #
# Hermetic build
# --------------------------------------------------------------------------- #
def test_build_stores_one_record_per_released_row_wild_type_included(
    dataset: d.TrnaFitnessDomingo2018Dataset,
) -> None:
    """Five rows in, five records out, in file order, each equal to a hand-built one.

    The wild-type row is stored with ``variant`` None and the released 0; the released
    negative ln(fitness) values are stored as released, not clamped; ``U2C`` keeps its
    positive value; the released SE is the uncertainty and the derived SE.
    """
    assert len(dataset) == 5
    assert [dataset[i]["experiment"] for i in range(5)] == [
        _experiment(variant, fitness, se).model_dump()
        for variant, (fitness, se) in zip(_VARIANTS, _VALUES, strict=True)
    ]
    stored = [dataset[i]["experiment"]["phenotype"] for i in range(5)]
    assert [
        (p["environment_response"], p["environment_response_se"]) for p in stored
    ] == [
        (0.0, 0.000539),
        (-0.02329, 0.00297),
        (0.017488, 0.002982),
        (-0.073919, 0.003282),
        (-0.433631, 0.036232),
    ]
    additions = [
        next(
            p
            for p in dataset[i]["experiment"]["genotype"]["perturbations"]
            if p["perturbation_type"] == "gene_addition"
        )
        for i in range(5)
    ]
    assert [p["variant"] for p in additions] == [
        None,
        "G1A",
        "U2C",
        "A70G,C71U",
        "G1A,U2G,G6U,C27U,A43C,C46U,C66U,A69G,A70U,C71U",
    ]


def test_reference_is_the_wild_type_row_and_publication_is_pinned(
    dataset: d.TrnaFitnessDomingo2018Dataset,
) -> None:
    """One environment gives one reference: 0.0 with the wild-type row's released SE."""
    assert [dataset[i]["reference"] for i in range(5)] == [_REFERENCE.model_dump()] * 5
    assert dataset[0]["publication"] == _PUBLICATION.model_dump()
    assert dataset.experiment_class is EnvironmentResponseExperiment
    assert dataset.reference_class is EnvironmentResponseExperimentReference
    assert dataset.raw_file_names == ["si2.xlsx"]
    assert d.TrnaFitnessDomingo2018Dataset.organism.value == "scerevisiae"


def test_drop_log_records_no_dropped_row(
    dataset: d.TrnaFitnessDomingo2018Dataset,
) -> None:
    """The retention ledger: 5 source rows, 5 kept, 0 dropped, one rule named none."""
    log = json.loads(
        (Path(dataset.preprocess_dir) / "dropped_records.json").read_text()
    )
    assert (log["source_records"], log["kept_records"], log["dropped_records"]) == (
        5,
        5,
        0,
    )
    assert [(r["rule"], r["n_records"]) for r in log["rules"]] == [("none", 0)]


def test_build_refuses_a_table_without_exactly_one_wild_type_row(
    tmp_path: Path,
) -> None:
    """No blank-id row means no reference value, so the build stops."""
    with pytest.raises(ValueError, match="exactly one wild-type row .* found 0"):
        d.TrnaFitnessDomingo2018Dataset(root=str(_root(tmp_path, _ROWS[1:])))


def test_create_experiment_is_not_a_separate_step(
    dataset: d.TrnaFitnessDomingo2018Dataset,
) -> None:
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


# --------------------------------------------------------------------------- #
# Table reading and the row audit
# --------------------------------------------------------------------------- #
def test_read_table_returns_the_data_rows_under_the_released_header(
    tmp_path: Path,
) -> None:
    path = tmp_path / "t.xlsx"
    _write_table(path)
    frame = d.read_table(path)
    assert tuple(frame.columns) == tuple(_HEADER)
    assert len(frame) == 5
    assert frame["reads_OUT_23"].tolist() == [338856, 4535, 5012, 3649, 14]
    assert pd.isna(frame["id"].iloc[0])


def test_read_table_refuses_another_header(tmp_path: Path) -> None:
    path = tmp_path / "t.xlsx"
    _write_table(path, header=[*_HEADER[:-1], "sem"])
    with pytest.raises(ValueError, match="Supplementary Table 1 header is"):
        d.read_table(path)


def test_apply_variant_rebuilds_the_released_sequences() -> None:
    assert d.WT_SEQUENCE == WT
    assert d.apply_variant(None) == WT
    assert d.apply_variant("G1A") == "A" + WT[1:]
    assert d.apply_variant("A70G,C71U") == WT[:69] + "GUG"
    assert d.apply_variant(_VARIANTS[4]) == _ROWS[4][0]
    assert d.variant_of(float("nan")) is None
    assert d.variant_of("U2C") == "U2C"


def test_apply_variant_refuses_a_wrong_wild_type_base_or_an_unreadable_token() -> None:
    with pytest.raises(ValueError, match="'A1G' names wild-type base A at position 1"):
        d.apply_variant("A1G")
    with pytest.raises(ValueError, match="unreadable substitution 'G1'"):
        d.apply_variant("G1")


def _frame(rows: list[list[Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=_HEADER)


def test_audit_rows_accepts_the_released_rows() -> None:
    assert d.audit_rows(_frame(_ROWS)) is None  # type: ignore[func-returns-value]


def test_audit_rows_stops_on_a_sequence_that_is_not_wt_plus_its_id() -> None:
    bad = [list(row) for row in _ROWS]
    bad[1][0] = WT
    with pytest.raises(ValueError, match="seq of row id='G1A' is not WT"):
        d.audit_rows(_frame(bad))


def test_audit_rows_stops_on_mutation_columns_that_disagree_with_id() -> None:
    bad = [list(row) for row in _ROWS]
    bad[3][1] = 3
    with pytest.raises(ValueError, match="mutation columns of row id='A70G,C71U'"):
        d.audit_rows(_frame(bad))
    bad = [list(row) for row in _ROWS]
    bad[0][3] = "A"
    with pytest.raises(ValueError, match="mutation columns of row id=None"):
        d.audit_rows(_frame(bad))


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _mirror(tmp_path: Path, recorded: str | None = None) -> tuple[Path, str]:
    mirror = tmp_path / "data" / "torchcell-raw" / d.CITATION_KEY
    _write_table(mirror / "si" / "si2.xlsx")
    digest = hashlib.sha256((mirror / "si" / "si2.xlsx").read_bytes()).hexdigest()
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": d.CITATION_KEY,
                "files": [{"path": "si/si2.xlsx", "sha256": recorded or digest}],
            }
        )
    )
    return tmp_path / "data", digest


def test_download_links_the_table_after_checking_manifest_and_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, digest = _mirror(tmp_path)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(d, "TABLE_SHA256", digest)
    assert d.raw_mirror_dir() == data_root / "torchcell-raw" / d.CITATION_KEY
    assert d.load_manifest() == {"si/si2.xlsx": digest}
    dataset = d.TrnaFitnessDomingo2018Dataset(root=str(tmp_path / "build"))
    linked = Path(dataset.raw_dir) / "si2.xlsx"
    assert linked.resolve() == (data_root / d.RAW_DIR_REL / "si" / "si2.xlsx").resolve()
    assert len(dataset) == 5


def test_download_refuses_a_manifest_recording_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, _ = _mirror(tmp_path, recorded="0" * 64)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    with pytest.raises(ManifestPinMismatchError) as err:
        d.TrnaFitnessDomingo2018Dataset(root=str(tmp_path / "build"))
    assert (err.value.relpath, err.value.recorded, err.value.pin) == (
        "si/si2.xlsx",
        "0" * 64,
        "2a65f5a128e914371ab7c5a70f3cde7c6970eee80acf7fb827daf5d81ac5f75b",
    )


def test_download_refuses_a_mirror_without_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, digest = _mirror(tmp_path)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(d, "TABLE_SHA256", digest)
    os.remove(data_root / d.RAW_DIR_REL / "si" / "si2.xlsx")
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        d.TrnaFitnessDomingo2018Dataset(root=str(tmp_path / "build"))


def test_manifest_sha256_names_a_file_the_manifest_does_not_carry() -> None:
    assert d.manifest_sha256({"si/si2.xlsx": "ab"}, "si/si2.xlsx") == "ab"
    with pytest.raises(KeyError, match="si/si9.xlsx is not in the raw-mirror manifest"):
        d.manifest_sha256({"si/si2.xlsx": "ab"}, "si/si9.xlsx")


# --------------------------------------------------------------------------- #
# Sourced constants
# --------------------------------------------------------------------------- #
def test_sourced_constants_carry_their_values_and_pins() -> None:
    assert (d.HOST_STRAIN.value, d.DELETION_CASSETTE.value) == ("BY4742", "natMX4")
    assert (d.PLASMID.value, d.MEDIUM.value) == ("pJD001", "SC-HIS")
    assert (d.NACL_MOLAR.value, d.TEMPERATURE_C.value) == (1.0, 37.0)
    assert (d.DURATION_HOURS.value, d.DURATION_GENERATIONS.value) == (26.5, 6.5)
    assert (d.N_SAMPLES.value, d.UNCERTAINTY_TYPE.value) == (6, "standard_error")
    assert d.HOST_STRAIN.provenance.sha256 == PAPER_SHA
    assert d.FITNESS_DEFINITION.quote == _LEGEND[2]
    assert d.FITNESS_DEFINITION.provenance.sha256 == d.TABLE_SHA256
    assert d.RELEASED_ROWS == 4176
    assert [c.name for c in d.SC_HIS.dropouts] == ["L-histidine"]


# --------------------------------------------------------------------------- #
# The pinned release (skips without the mirrors)
# --------------------------------------------------------------------------- #
def _mirror_file(tree: str, rel: str) -> Path | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    path = Path(data_root) / tree / d.CITATION_KEY / rel
    return path if path.exists() else None


def test_every_paper_quote_is_verbatim_in_the_pinned_ocr() -> None:
    path = _mirror_file("torchcell-library", "paper.md")
    if path is None:
        pytest.skip("torchcell-library mirror not mounted")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PAPER_SHA
    text = path.read_text(encoding="utf-8")
    quotes = {
        v.quote
        for v in (
            d.HOST_STRAIN,
            d.DELETION_CASSETTE,
            d.PLASMID,
            d.REPLICON_STATEMENT,
            d.MEDIUM,
            d.NACL_MOLAR,
            d.TEMPERATURE_C,
            d.DURATION_HOURS,
            d.DURATION_GENERATIONS,
            d.N_SAMPLES,
        )
    }
    assert len(quotes) == 5
    assert [q for q in sorted(quotes) if q not in text] == []


def test_released_table_has_4176_rows_and_every_row_passes_the_audit() -> None:
    """The count behind ``RELEASED_ROWS``, from the pinned file, with its checksums."""
    path = _mirror_file("torchcell-raw", "si/si2.xlsx")
    if path is None:
        pytest.skip("torchcell-raw mirror not mounted")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == d.TABLE_SHA256
    frame = d.read_table(path)
    d.audit_rows(frame)
    assert len(frame) == d.RELEASED_ROWS == 4176
    assert frame["seq"].nunique() == 4176
    assert int(frame["id"].isna().sum()) == 1
    assert frame["num_vars"].value_counts().sort_index().to_dict() == {
        0: 1,
        1: 14,
        2: 87,
        3: 293,
        4: 645,
        5: 966,
        6: 1012,
        7: 723,
        8: 332,
        9: 92,
        10: 11,
    }
    assert int((frame["fitness"] < 0).sum()) == 4111
    assert int((frame["fitness"] > 0).sum()) == 64
    assert frame["fitness"].sum() == pytest.approx(-898.8077608024637, abs=1e-9)
    assert frame["SE"].sum() == pytest.approx(142.01473198216343, abs=1e-9)
    assert frame.iloc[[0, 1, 2, 100, 4175]]["id"].tolist()[1:] == _VARIANTS[1:]
    assert [
        (float(f), float(s))
        for f, s in frame.iloc[[0, 1, 2, 100, 4175]][["fitness", "SE"]].to_numpy()
    ] == _RELEASED_VALUES


def test_real_build_stores_all_4176_released_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Released 4,176 rows, stored 4,176 records, no difference; named records exact."""
    if _mirror_file("torchcell-raw", "si/si2.xlsx") is None:
        pytest.skip("torchcell-raw mirror not mounted")
    dataset = d.TrnaFitnessDomingo2018Dataset(root=str(tmp_path / "build"))
    assert len(dataset) == 4176
    assert [dataset[i]["experiment"] for i in (0, 1, 2, 100, 4175)] == [
        _experiment(variant, fitness, se).model_dump()
        for variant, (fitness, se) in zip(_VARIANTS, _RELEASED_VALUES, strict=True)
    ]
    assert (
        dataset[4175]["reference"]
        == _REFERENCE.model_copy(
            update={"phenotype_reference": _phenotype(0.0, 0.0005389458224234058)}
        ).model_dump()
    )
    variants = [
        next(
            p["variant"]
            for p in dataset[i]["experiment"]["genotype"]["perturbations"]
            if p["perturbation_type"] == "gene_addition"
        )
        for i in range(4176)
    ]
    assert len(set(variants)) == 4176
    assert variants.count(None) == 1
    log = json.loads(
        (Path(dataset.preprocess_dir) / "dropped_records.json").read_text()
    )
    assert (log["source_records"], log["kept_records"], log["dropped_records"]) == (
        4176,
        4176,
        0,
    )
