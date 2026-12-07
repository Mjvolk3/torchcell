# tests/torchcell/datasets/scerevisiae/test_brogaard2012.py
# [[tests.torchcell.datasets.scerevisiae.test_brogaard2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_brogaard2012.py
"""Brogaard 2012 loader: the schema leaf, the pure builders, a slice build, the mirror.

The pure half runs anywhere. The slice build writes the first five released rows of
each table (copied here verbatim) into a temporary raw mirror and builds a real store
from them, so ``download()`` and ``process()`` run without the mirror. The
``data``-marked half reads the two released tables out of the raw mirror and asserts
the row counts and named rows the module docstring states, so a re-released table
fails here instead of silently changing the store.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import os.path as osp
from pathlib import Path

import pytest
from pydantic import ValidationError

from torchcell.data import ManifestPinMismatchError, Organism
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    CoordinateConvention,
    CultureGrowthPhase,
    NucleosomeCall,
    NucleosomeMapKind,
    NucleosomePositionExperiment,
    NucleosomePositionExperimentReference,
    NucleosomePositionPhenotype,
    ReleasedGenomeBuild,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ReleasedLocus,
    _check_released_loci,
)
from torchcell.datasets.scerevisiae import brogaard2012 as b
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason


def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_REAL_DATA_ROOT = _data_root()
_RAW = osp.join(_REAL_DATA_ROOT, b.RAW_DIR_REL)
_LIBRARY = osp.join(_REAL_DATA_ROOT, "torchcell-library")
_HAS_RAW = all(osp.isfile(osp.join(_RAW, m.relpath)) for m in b.RELEASED_MAPS)

#: The first five rows of Supplementary Table 2 (si/si5.txt), bytes as released.
UNIQUE_HEAD = (
    "chrI           72      1.06       0.599\n"
    "chrI          371      4.26       1.331\n"
    "chrI          633      2.10       2.442\n"
    "chrI          859      1.62       1.276\n"
    "chrI         1032      7.62       4.563\n"
)
#: The first five rows of Supplementary Table 3 (si/si4.txt), bytes as released.
REDUNDANT_HEAD = (
    "chrI           72      1.06       0.599\n"
    "chrI           83      0.96       0.505\n"
    "chrI          370      1.79       0.559\n"
    "chrI          371      4.26       1.331\n"
    "chrI          389      1.46       0.451\n"
)


def _call(
    chromosome: str = "chrI",
    position: int = 72,
    ncp_score: float = 1.06,
    ncp_score_noise_ratio: float = 0.599,
) -> NucleosomeCall:
    return NucleosomeCall(
        chromosome=chromosome,
        start=position,
        ncp_score=ncp_score,
        ncp_score_noise_ratio=ncp_score_noise_ratio,
    )


# --------------------------------------------------------------------------- #
# The schema leaf
# --------------------------------------------------------------------------- #
def test_a_call_keeps_the_released_columns_verbatim() -> None:
    call = _call()
    assert isinstance(call, ReleasedLocus)
    assert call.model_dump() == {
        "chromosome": "chrI",
        "start": 72,
        "end": None,
        "strand": None,
        "ncp_score": 1.06,
        "ncp_score_noise_ratio": 0.599,
    }


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chromosome": ""}, "verbatim chromosome name"),
        ({"chromosome": " chrI"}, "verbatim chromosome name"),
        ({"start": -1}, "non-negative start"),
        ({"end": 73}, "point locus"),
        ({"strand": "+"}, "point locus"),
        ({"ncp_score": math.nan}, "ncp_score must be finite"),
        ({"ncp_score_noise_ratio": -0.1}, "ncp_score_noise_ratio must be finite"),
    ],
)
def test_a_call_refuses_a_blank_name_a_negative_position_and_a_bad_score(
    kwargs: dict[str, str | int | float], message: str
) -> None:
    fields: dict[str, str | int | float] = {
        "chromosome": "chrI",
        "start": 72,
        "ncp_score": 1.06,
        "ncp_score_noise_ratio": 0.599,
    }
    with pytest.raises(ValidationError, match=message):
        NucleosomeCall.model_validate({**fields, **kwargs})


def test_a_map_phenotype_round_trips_and_summarizes_itself() -> None:
    phenotype = b.map_phenotype(b.UNIQUE_MAP, [_call(), _call(position=371)])
    assert (phenotype.graph_level, phenotype.label_name) == ("global", "nucleosomes")
    assert phenotype.label_statistic_name is None
    assert phenotype.n_samples == 6
    assert "growth_phase" not in NucleosomePositionPhenotype.model_fields
    assert phenotype.genome_build == b.released_genome_build()
    assert phenotype.genome_build.name == "UCSC SAC2"
    assert phenotype.call_ref == b.UNIQUE_MAP.call_ref()
    assert str(phenotype.call_ref) == (
        "tc://raw/brogaardMapNucleosomePositions2012/si/si5.txt"
    )
    assert repr(phenotype) == (
        "NucleosomePositionPhenotype(map_kind='unique', genome_build='UCSC SAC2', "
        "nucleosomes=2)"
    )
    again = NucleosomePositionPhenotype.model_validate_json(phenotype.model_dump_json())
    assert again == phenotype


def test_the_released_build_gaps_the_convention_the_release_does_not_state() -> None:
    build = b.released_genome_build()
    assert build.name == "UCSC SAC2"
    assert build.coordinate_convention is None
    assert [(gap.field, gap.reason) for gap in build.provenance_gaps] == [
        ("coordinate_convention", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert ReleasedGenomeBuild.model_validate_json(build.model_dump_json()) == build
    with pytest.raises(ValidationError, match="carries no ProvenanceGap"):
        ReleasedGenomeBuild(name="UCSC SAC2", coordinate_convention=None)
    for name in ("", " sacCer3"):
        with pytest.raises(ValidationError, match="verbatim build name"):
            ReleasedGenomeBuild(
                name=name,
                coordinate_convention=CoordinateConvention.zero_based_half_open,
            )


def test_a_released_locus_holds_a_point_or_an_ordered_interval() -> None:
    point = ReleasedLocus(chromosome="chrI", start=72)
    assert (point.end, point.strand) == (None, None)
    interval = ReleasedLocus(chromosome="chrXII", start=10, end=25, strand="-")
    assert interval.model_dump() == {
        "chromosome": "chrXII",
        "start": 10,
        "end": 25,
        "strand": "-",
    }
    assert ReleasedLocus(chromosome="chrI", start=5, end=5).end == 5
    with pytest.raises(ValidationError, match="start <= end, got 9..3"):
        ReleasedLocus(chromosome="chrI", start=9, end=3)
    with pytest.raises(ValidationError, match="ReleasedLocus needs a verbatim"):
        ReleasedLocus(chromosome="chrI ", start=1)
    with pytest.raises(ValidationError, match="non-negative start, got -4"):
        ReleasedLocus(chromosome="chrI", start=-4)


def test_loci_are_checked_against_the_stated_convention_only() -> None:
    def build(convention: CoordinateConvention | None) -> ReleasedGenomeBuild:
        if convention is None:
            return b.released_genome_build()
        return ReleasedGenomeBuild(name="sacCer3", coordinate_convention=convention)

    zero = ReleasedLocus(chromosome="chrI", start=0, end=147)
    empty = ReleasedLocus(chromosome="chrI", start=5, end=5)
    half_open = CoordinateConvention.zero_based_half_open
    closed = CoordinateConvention.one_based_closed
    assert [member.value for member in CoordinateConvention] == [
        "zero_based_half_open",
        "one_based_closed",
    ]
    _check_released_loci(build(half_open), [zero])
    _check_released_loci(build(closed), [empty])
    _check_released_loci(build(None), [zero, empty])
    with pytest.raises(ValueError, match="chrI:0 is not a one_based_closed"):
        _check_released_loci(build(closed), [zero])
    with pytest.raises(
        ValueError, match=r"chrI:5\.\.5 is an empty zero_based_half_open"
    ):
        _check_released_loci(build(half_open), [empty])


def test_a_phenotype_without_calls_needs_the_typed_gap() -> None:
    with pytest.raises(ValidationError, match="carries no ProvenanceGap"):
        NucleosomePositionPhenotype(
            map_kind=NucleosomeMapKind.unique,
            genome_build=b.released_genome_build(),
            nucleosomes=None,
        )
    with pytest.raises(ValidationError, match="carries no ProvenanceGap"):
        NucleosomePositionPhenotype(
            map_kind=NucleosomeMapKind.unique,
            genome_build=b.released_genome_build(),
            nucleosomes=[],
        )
    with pytest.raises(ValidationError, match="not a one_based_closed coordinate"):
        NucleosomePositionPhenotype(
            map_kind=NucleosomeMapKind.unique,
            genome_build=ReleasedGenomeBuild(
                name="sacCer3",
                coordinate_convention=CoordinateConvention.one_based_closed,
            ),
            nucleosomes=[_call(position=0)],
            call_ref=b.UNIQUE_MAP.call_ref(),
        )
    with pytest.raises(ValidationError, match="n_samples must be at least 1"):
        NucleosomePositionPhenotype(
            map_kind=NucleosomeMapKind.unique,
            genome_build=b.released_genome_build(),
            nucleosomes=[_call()],
            call_ref=b.UNIQUE_MAP.call_ref(),
            n_samples=0,
        )
    with pytest.raises(ValidationError, match="call_ref names the released table"):
        NucleosomePositionPhenotype(
            map_kind=NucleosomeMapKind.unique,
            genome_build=b.released_genome_build(),
            nucleosomes=[_call()],
        )
    with pytest.raises(ValidationError, match="call_ref names the released table"):
        NucleosomePositionPhenotype(
            map_kind=NucleosomeMapKind.unique,
            genome_build=b.released_genome_build(),
            nucleosomes=None,
            call_ref=b.UNIQUE_MAP.call_ref(),
            provenance_gaps=[b.REFERENCE_MAP_GAP],
        )


def test_the_reference_phenotype_is_a_typed_gap_on_the_calls() -> None:
    reference = b.reference_phenotype(NucleosomeMapKind.redundant)
    assert reference.nucleosomes is None
    assert reference.map_kind is NucleosomeMapKind.redundant
    assert [(gap.field, gap.reason) for gap in reference.provenance_gaps] == [
        ("nucleosomes", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert repr(reference) == (
        "NucleosomePositionPhenotype(map_kind='redundant', genome_build='UCSC SAC2', "
        "nucleosomes=None)"
    )


def test_the_experiment_pair_is_registered_under_its_type_name() -> None:
    assert EXPERIMENT_TYPE_MAP["nucleosome_position"] is NucleosomePositionExperiment
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["nucleosome_position"]
        is NucleosomePositionExperimentReference
    )


# --------------------------------------------------------------------------- #
# Pure builders
# --------------------------------------------------------------------------- #
def test_the_pins_name_four_tables_and_831075_released_rows() -> None:
    assert [
        (m.deposit.value, m.map_kind.value, m.relpath, m.n_rows, m.n_bytes)
        for m in b.RELEASED_MAPS
    ] == [
        ("pmc_author_manuscript", "unique", "si/si5.txt", 67543, 2701720),
        ("pmc_author_manuscript", "redundant", "si/si4.txt", 351264, 14050560),
        ("nature_version_of_record", "unique", "si/si7.txt", 67548, 2701920),
        ("nature_version_of_record", "redundant", "si/si8.txt", 344720, 13788800),
    ]
    assert [m.original_filename for m in b.RELEASED_MAPS] == [
        "NIHMS370046-supplement-5.txt",
        "NIHMS370046-supplement-4.txt",
        "41586_2012_BFnature11142_MOESM263_ESM.txt",
        "41586_2012_BFnature11142_MOESM264_ESM.txt",
    ]
    assert b.N_RELEASED_ROWS == 831075
    assert b.N_RECORDS == 4
    assert b.NucleosomePositionBrogaard2012Dataset.organism is Organism.scerevisiae


def test_parse_call_reads_the_four_released_columns() -> None:
    assert b.parse_call("chrXVI     942643      1.15       0.697\n", 67543) == _call(
        "chrXVI", 942643, 1.15, 0.697
    )


def test_parse_call_refuses_a_short_row_a_blank_row_and_a_non_integer_position() -> (
    None
):
    with pytest.raises(b.ReleaseShapeError, match="line 3 has 3 fields, expected 4"):
        b.parse_call("chrI 72 1.06\n", 3)
    with pytest.raises(b.ReleaseShapeError, match="line 9 has 0 fields"):
        b.parse_call("\n", 9)
    with pytest.raises(b.ReleaseShapeError, match="non-integer position '7.2'"):
        b.parse_call("chrI 7.2 1.06 0.599\n", 1)


def test_read_map_keeps_file_order_and_pins_the_row_count(tmp_path: Path) -> None:
    path = tmp_path / "si5.txt"
    path.write_text(UNIQUE_HEAD)
    calls = b.read_map(path, 5)
    assert [call.start for call in calls] == [72, 371, 633, 859, 1032]
    assert calls[4] == _call("chrI", 1032, 7.62, 4.563)
    with pytest.raises(b.ReleaseShapeError, match="holds 5 rows, the loader pins 6"):
        b.read_map(path, 6)


def test_the_medium_is_liquid_ypd_with_the_paper_sentence_attached() -> None:
    media = b.brogaard_media()
    assert (media.state, media.base_medium, media.is_synthetic) == (
        "liquid",
        "YPD",
        False,
    )
    assert [c.compound.name for c in media.components] == [
        "yeast extract",
        "peptone",
        "D-glucose",
    ]
    assert media.provenance[-1] is b.SOURCED_VALUES["culture"]


def test_the_environment_gaps_the_temperature_and_the_oxygen_regime() -> None:
    environment = b.brogaard_environment()
    assert environment.temperature is None
    assert environment.aerobicity is None
    assert environment.perturbations == []
    assert [(gap.field, gap.reason) for gap in environment.provenance_gaps] == [
        ("temperature", ProvenanceGapReason.not_reported_by_primary),
        ("aerobicity", ProvenanceGapReason.not_reported_by_primary),
    ]


def test_the_background_is_haploid_mata_by4741_sourced_to_the_strain_sentence() -> None:
    background = b.brogaard_background()
    assert (background.name, background.ploidy, background.mating_type) == (
        "BY4741",
        "haploid",
        "a",
    )
    assert [allele.allele_name for allele in background.alleles] == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]
    assert background.provenance_gaps == []
    genome = b.reference_genome()
    assert (genome.strain, genome.ploidy) == ("BY4741", "haploid")
    assert genome.assembly_accession == "GCA_000146045.2"


def test_the_genotype_is_the_two_h4_genes_under_their_released_symbols() -> None:
    genotype = b.brogaard_genotype()
    assert all(
        isinstance(p, ReleasedIdentifierPerturbation) for p in genotype.perturbations
    )
    stated = {
        p.systematic_gene_name: (
            p.perturbed_gene_name,
            p.released_kind,
            p.cassette,
            p.strain_id,
            p.identifier_kind,
        )
        for p in genotype.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    }
    assert stated == {
        "HHF1": ("H4S47C", ReleasedKind.sequence_allele, None, "BY4741", "gene symbol"),
        "HHF2": ("HHF2", ReleasedKind.deletion, "ura3", "BY4741", "gene symbol"),
    }
    gene_set = b.NucleosomePositionBrogaard2012Dataset.compute_gene_set()
    assert sorted(gene_set) == ["HHF1", "HHF2"]


def test_the_publication_is_the_nature_paper() -> None:
    pub = b.publication()
    assert (pub.doi, pub.doi_url) == (
        "10.1038/nature11142",
        "https://doi.org/10.1038/nature11142",
    )


def test_every_sourced_value_names_the_citation_key_and_a_pinned_ocr_file() -> None:
    pins = {
        b.PAPER_MD: b.PAPER_MD_SHA256,
        b.SI_MD: b.SI_MD_SHA256,
        b.SI_VOR_MD: b.SI_VOR_MD_SHA256,
    }
    assert len(b.SOURCED_VALUES) == 16
    assert b.SOURCED_VALUES["version_of_record_counts"].provenance.source_uri == (
        "si/si6.md"
    )
    for name, sv in b.SOURCED_VALUES.items():
        assert sv.provenance.citation_key == b.CITATION_KEY, name
        assert sv.provenance.source_uri is not None, name
        assert sv.provenance.sha256 == pins[sv.provenance.source_uri], name
        assert sv.quote and sv.quote == sv.quote.strip(), name
    assert b.SOURCED_VALUES["n_mapping_experiments"].value == 6
    assert b.SOURCED_VALUES["growth_phase"].value == "exponential"
    assert b.brogaard_environment().growth_phase is CultureGrowthPhase.exponential
    assert b.SOURCED_VALUES["genome_build"].value == "UCSC SAC2"
    assert b.SOURCED_VALUES["unique_max_overlap_bp"].value == 40
    assert b.SOURCED_VALUES["geo"].value == "GSE36063"


def test_shared_calls_counts_rows_printed_alike_in_both_maps(tmp_path: Path) -> None:
    unique = tmp_path / "u.txt"
    redundant = tmp_path / "r.txt"
    unique.write_text(UNIQUE_HEAD)
    redundant.write_text(REDUNDANT_HEAD)
    assert b.shared_calls(b.read_map(unique, 5), b.read_map(redundant, 5)) == 2
    assert b.shared_calls([_call(ncp_score=9.0)], [_call()]) == 0


def test_a_map_ledger_counts_per_chromosome_and_refuses_a_missing_row() -> None:
    calls = [_call(), _call("chrII", 10, 0.21, 0.404), _call("chrII", 20, 37.6, 37.3)]
    released = b.UNIQUE_MAP.model_copy(update={"n_rows": 3})
    entry = b.map_ledger(released, 0, calls)
    assert entry.chromosomes == {"chrI": 1, "chrII": 2}
    assert (entry.min_ncp_score, entry.max_ncp_score) == (0.21, 37.6)
    assert (entry.min_ncp_score_noise_ratio, entry.max_ncp_score_noise_ratio) == (
        0.404,
        37.3,
    )
    with pytest.raises(ValidationError, match="3 released rows but 2 stored calls"):
        b.map_ledger(released, 0, calls[:2])
    with pytest.raises(ValidationError, match="per-chromosome counts do not sum"):
        b.MapLedger.model_validate({**entry.model_dump(), "chromosomes": {"chrI": 1}})


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"released_rows": 4}, "released_rows is not the sum"),
        ({"stored_calls": 4}, "stored_calls is not the sum"),
        ({"stored_records": 2}, "one record per released table"),
        ({"withheld_rows": 1}, "withheld_rows is released minus stored"),
    ],
)
def test_the_release_ledger_refuses_totals_that_do_not_add_up(
    update: dict[str, int], message: str
) -> None:
    released = b.UNIQUE_MAP.model_copy(update={"n_rows": 3})
    entry = b.map_ledger(released, 0, [_call(), _call(position=2), _call(position=3)])
    fields = {
        "citation_key": b.CITATION_KEY,
        "maps": [entry],
        "released_rows": 3,
        "stored_calls": 3,
        "stored_records": 1,
        "withheld_rows": 0,
        "unique_calls_also_in_redundant": {},
        "rows_in_both_deposits": {},
    }
    assert b.ReleaseLedger.model_validate(fields).withheld_rows == 0
    with pytest.raises(ValidationError, match=message):
        b.ReleaseLedger.model_validate({**fields, **update})


def test_manifest_sha256_refuses_a_file_the_manifest_does_not_record() -> None:
    manifest = Manifest(
        citation_key=b.CITATION_KEY, doi=b.PAPER_DOI, title=b.PAPER_TITLE, files=[]
    )
    with pytest.raises(KeyError, match="si/si5.txt is not in the raw-mirror manifest"):
        b.manifest_sha256(manifest, "si/si5.txt")


# --------------------------------------------------------------------------- #
# A slice build: download() and process() over five released rows per table
# --------------------------------------------------------------------------- #
def _stage_slice(
    data_root: Path, monkeypatch: pytest.MonkeyPatch, *, manifest_digest: str | None
) -> tuple[b.ReleasedMap, ...]:
    """Write the four five-row tables and their manifest under ``data_root``.

    The version of record's slices differ from the author manuscript's in one row
    each, so the ledger's cross-deposit counts are 4 of 5.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = b.raw_mirror_dir(str(data_root))
    maps: list[b.ReleasedMap] = []
    records: list[ArtifactRecord] = []
    for released, text in (
        (b.UNIQUE_MAP, UNIQUE_HEAD),
        (b.REDUNDANT_MAP, REDUNDANT_HEAD),
        (b.VOR_UNIQUE_MAP, UNIQUE_HEAD.replace("7.62", "7.63")),
        (b.VOR_REDUNDANT_MAP, REDUNDANT_HEAD.replace("389", "390")),
    ):
        dest = mirror / released.relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        maps.append(released.model_copy(update={"sha256": digest, "n_rows": 5}))
        records.append(
            ArtifactRecord(
                path=released.relpath,
                role="si_data",
                bytes=len(text),
                sha256=manifest_digest or digest,
                source="test slice",
            )
        )
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=b.CITATION_KEY,
            doi=b.PAPER_DOI,
            title=b.PAPER_TITLE,
            files=records,
        ).model_dump_json()
    )
    staged = tuple(maps)
    monkeypatch.setattr(b, "RELEASED_MAPS", staged)
    return staged


def test_a_slice_build_stores_one_record_per_table_with_every_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    staged = _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    root = tmp_path / "data/torchcell/nucleosome_position_brogaard2012"
    dataset = b.NucleosomePositionBrogaard2012Dataset(root=str(root))
    assert dataset.raw_file_names == ["si5.txt", "si4.txt", "si7.txt", "si8.txt"]
    assert dataset.experiment_class is NucleosomePositionExperiment
    assert dataset.reference_class is NucleosomePositionExperimentReference
    assert len(dataset) == 4
    phenotypes = [
        NucleosomePositionExperiment.model_validate(dataset[i]["experiment"]).phenotype
        for i in range(4)
    ]
    assert [(p.map_kind.value, p.call_ref and p.call_ref.path) for p in phenotypes] == [
        ("unique", "si/si5.txt"),
        ("redundant", "si/si4.txt"),
        ("unique", "si/si7.txt"),
        ("redundant", "si/si8.txt"),
    ]
    assert [p.call_ref and p.call_ref.sha256 for p in phenotypes] == [
        m.sha256 for m in staged
    ]
    assert phenotypes[2].nucleosomes is not None
    assert phenotypes[2].nucleosomes[4] == _call("chrI", 1032, 7.63, 4.563)
    assert phenotypes[3].nucleosomes is not None
    assert [call.start for call in phenotypes[3].nucleosomes] == [72, 83, 370, 371, 390]

    unique = NucleosomePositionExperiment.model_validate(dataset[0]["experiment"])
    redundant = NucleosomePositionExperiment.model_validate(dataset[1]["experiment"])
    assert unique.phenotype.map_kind is NucleosomeMapKind.unique
    assert redundant.phenotype.map_kind is NucleosomeMapKind.redundant
    assert unique.phenotype.nucleosomes == [
        _call("chrI", 72, 1.06, 0.599),
        _call("chrI", 371, 4.26, 1.331),
        _call("chrI", 633, 2.10, 2.442),
        _call("chrI", 859, 1.62, 1.276),
        _call("chrI", 1032, 7.62, 4.563),
    ]
    assert redundant.phenotype.nucleosomes is not None
    assert [call.start for call in redundant.phenotype.nucleosomes] == [
        72,
        83,
        370,
        371,
        389,
    ]
    assert redundant.phenotype.nucleosomes[1] == _call("chrI", 83, 0.96, 0.505)
    for experiment in (unique, redundant):
        assert experiment.experiment_type == "nucleosome_position"
        assert experiment.dataset_name == "NucleosomePositionBrogaard2012Dataset"
        assert experiment.genotype.systematic_gene_names == ["HHF1", "HHF2"]
        assert experiment.environment.media.base_medium == "YPD"
        assert experiment.environment.temperature is None
        assert experiment.phenotype.n_samples == 6

    reference = NucleosomePositionExperimentReference.model_validate(
        dataset[1]["reference"]
    )
    assert reference.phenotype_reference.nucleosomes is None
    assert reference.phenotype_reference.map_kind is NucleosomeMapKind.redundant
    assert reference.genome_reference.strain == "BY4741"
    assert dataset[0]["publication"]["doi"] == "10.1038/nature11142"

    ledger = b.ReleaseLedger.model_validate(
        json.loads(Path(dataset.preprocess_dir, "release_ledger.json").read_text())
    )
    assert (ledger.released_rows, ledger.stored_calls, ledger.stored_records) == (
        20,
        20,
        4,
    )
    assert ledger.withheld_rows == 0
    assert ledger.unique_calls_also_in_redundant == {
        b.Deposit.pmc_author_manuscript: 2,
        b.Deposit.nature_version_of_record: 2,
    }
    assert ledger.rows_in_both_deposits == {
        NucleosomeMapKind.unique: 4,
        NucleosomeMapKind.redundant: 4,
    }
    assert [entry.sha256 for entry in ledger.maps] == [m.sha256 for m in staged]
    assert Path(dataset.preprocess_dir, "data.csv").read_text().splitlines() == [
        "record_index,map_kind,deposit,supplementary_table,released_rows,stored_calls",
        "0,unique,pmc_author_manuscript,Supplementary Table 2,5,5",
        "1,redundant,pmc_author_manuscript,Supplementary Table 3,5,5",
        "2,unique,nature_version_of_record,Supplementary Table 2,5,5",
        "3,redundant,nature_version_of_record,Supplementary Table 3,5,5",
    ]

    assert dataset.preprocess_raw(None) is None  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        dataset.create_experiment()

    dataset.close_lmdb()
    b.main()
    printed = capsys.readouterr().out
    assert "len = 4" in printed
    assert "nucleosomes=5)" in printed


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _stage_slice(tmp_path, monkeypatch, manifest_digest="0" * 64)
    dataset = b.NucleosomePositionBrogaard2012Dataset.__new__(
        b.NucleosomePositionBrogaard2012Dataset
    )
    dataset.root = str(tmp_path / "build")
    with pytest.raises(ManifestPinMismatchError) as err:
        dataset.download()
    assert str(err.value) == (
        f"raw-mirror manifest records sha256 {'0' * 64} for si/si5.txt, but the "
        f"loader pins {staged[0].sha256}"
    )


# --------------------------------------------------------------------------- #
# The released tables in the raw mirror
# --------------------------------------------------------------------------- #
_NEEDS_RAW = pytest.mark.skipif(
    not _HAS_RAW, reason="Brogaard 2012 raw mirror not on disk"
)


@pytest.mark.data
@_NEEDS_RAW
def test_the_mirror_manifest_records_the_four_pinned_tables() -> None:
    manifest = b.load_manifest(_REAL_DATA_ROOT)
    assert manifest.citation_key == b.CITATION_KEY
    for released in b.RELEASED_MAPS:
        assert b.manifest_sha256(manifest, released.relpath) == released.sha256
        data = Path(_RAW, released.relpath).read_bytes()
        assert hashlib.sha256(data).hexdigest() == released.sha256
        assert len(data) == released.n_bytes
    sources = {f.path: f.retrieval and f.retrieval.method.value for f in manifest.files}
    assert [sources[m.relpath] for m in b.RELEASED_MAPS] == [
        "pmc_cloud",
        "pmc_cloud",
        "springer_esm",
        "springer_esm",
    ]


@pytest.mark.data
@_NEEDS_RAW
def test_the_unique_map_is_67543_rows_with_the_named_rows_in_place() -> None:
    calls = b.read_map(Path(_RAW, b.UNIQUE_MAP.relpath), b.UNIQUE_MAP.n_rows)
    assert len(calls) == 67543
    assert calls[0] == _call("chrI", 72, 1.06, 0.599)
    assert calls[1000] == _call("chrI", 177205, 1.18, 0.504)
    assert calls[-1] == _call("chrXVI", 942643, 1.15, 0.697)
    entry = b.map_ledger(b.UNIQUE_MAP, 0, calls)
    assert len(entry.chromosomes) == 16
    assert (entry.chromosomes["chrI"], entry.chromosomes["chrIV"]) == (1293, 8654)
    assert (entry.min_ncp_score, entry.max_ncp_score) == (0.21, 37.6)
    assert (entry.min_ncp_score_noise_ratio, entry.max_ncp_score_noise_ratio) == (
        0.404,
        37.3,
    )
    assert len({(c.chromosome, c.start) for c in calls}) == 67543


@pytest.mark.data
@_NEEDS_RAW
def test_the_redundant_map_is_351264_rows_and_prints_every_unique_row() -> None:
    redundant = b.read_map(Path(_RAW, b.REDUNDANT_MAP.relpath), b.REDUNDANT_MAP.n_rows)
    assert len(redundant) == 351264
    assert redundant[0] == _call("chrI", 72, 1.06, 0.599)
    assert redundant[200000] == _call("chrXI", 342691, 2.91, 1.426)
    assert redundant[-1] == _call("chrXVI", 942678, 1.02, 0.564)
    entry = b.map_ledger(b.REDUNDANT_MAP, 1, redundant)
    assert (entry.chromosomes["chrI"], entry.chromosomes["chrIV"]) == (7163, 44727)
    assert entry.min_ncp_score_noise_ratio == 0.4
    assert len({(c.chromosome, c.start) for c in redundant}) == 351264
    unique = b.read_map(Path(_RAW, b.UNIQUE_MAP.relpath), b.UNIQUE_MAP.n_rows)
    assert b.shared_calls(unique, redundant) == 67543


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, b.CITATION_KEY)),
    reason="Brogaard 2012 library mirror not on disk",
)
def test_every_quote_reads_back_from_the_sha256_pinned_ocr() -> None:
    from torchcell.verification.sourced import audit_sourced_value

    for name, sv in b.SOURCED_VALUES.items():
        audit = audit_sourced_value(sv, Path(_LIBRARY))
        assert audit.passed, f"{name}: {audit.message}"


@pytest.mark.data
@_NEEDS_RAW
def test_the_version_of_record_tables_differ_from_the_author_manuscript() -> None:
    """Both deposits are stored; the counts that make them two releases are pinned."""
    tables = {
        m.relpath: b.read_map(Path(_RAW, m.relpath), m.n_rows) for m in b.RELEASED_MAPS
    }
    unique, redundant = tables["si/si7.txt"], tables["si/si8.txt"]
    assert (len(unique), len(redundant)) == (67548, 344720)
    assert unique[0] == _call("chrI", 72, 1.06, 0.599)
    assert unique[1000] == _call("chrI", 177205, 1.18, 0.504)
    assert unique[-1] == _call("chrXVI", 942643, 1.15, 0.697)
    assert redundant[200000] == _call("chrXI", 429695, 0.47, 0.420)
    assert redundant[-1] == _call("chrXVI", 942678, 1.02, 0.564)
    u_entry = b.map_ledger(b.VOR_UNIQUE_MAP, 2, unique)
    r_entry = b.map_ledger(b.VOR_REDUNDANT_MAP, 3, redundant)
    assert (u_entry.chromosomes["chrI"], u_entry.chromosomes["chrIV"]) == (1293, 8632)
    assert (r_entry.chromosomes["chrI"], r_entry.chromosomes["chrIV"]) == (6994, 43532)
    assert (u_entry.chromosomes["chrX"], r_entry.chromosomes["chrX"]) == (4231, 21993)
    assert (
        u_entry.min_ncp_score_noise_ratio == r_entry.min_ncp_score_noise_ratio == 0.41
    )
    assert b.shared_calls(unique, redundant) == 67548
    assert b.shared_calls(tables["si/si5.txt"], unique) == 64041
    assert b.shared_calls(tables["si/si4.txt"], redundant) == 326454
    printed = {
        (c.chromosome, c.start, c.ncp_score, c.ncp_score_noise_ratio)
        for c in tables["si/si4.txt"]
    }
    only_vor = [
        c
        for c in redundant
        if (c.chromosome, c.start, c.ncp_score, c.ncp_score_noise_ratio) not in printed
    ]
    assert len(only_vor) == 18266
    assert {c.chromosome for c in only_vor} == {"chrX"}
