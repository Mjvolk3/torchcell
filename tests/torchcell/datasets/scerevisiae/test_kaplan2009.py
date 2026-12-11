# tests/torchcell/datasets/scerevisiae/test_kaplan2009.py
# [[tests.torchcell.datasets.scerevisiae.test_kaplan2009]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_kaplan2009.py
"""Kaplan 2009 loader: the two MNase leaves, the pure builders, slice builds, the mirror.

The pure half runs anywhere. The slice builds write a few released rows of a track
and of a replicate table (copied here verbatim) into a temporary raw mirror and build
both stores from them, so ``download()`` and ``process()`` run without the mirror.
The ``data``-marked half reads the 19 released tables out of the raw mirror and
asserts the row counts and named rows the module states.
"""

from __future__ import annotations

import gzip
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
    ArtifactRef,
    ChromatinPreparation,
    ConcentrationUnit,
    CoordinateConvention,
    CultureGrowthPhase,
    MappedFragmentBlock,
    MatingType,
    MnaseMappedFragmentExperiment,
    MnaseMappedFragmentExperimentReference,
    MnaseMappedFragmentPhenotype,
    MnaseNucleosomeOccupancyExperiment,
    MnaseNucleosomeOccupancyExperimentReference,
    MnaseNucleosomeOccupancyPhenotype,
    OccupancyRun,
    ReleasedGenomeBuild,
    ReleasedLocus,
)
from torchcell.datasets.scerevisiae import kaplan2009 as k
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason


def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_REAL_DATA_ROOT = _data_root()
_RAW = osp.join(_REAL_DATA_ROOT, k.RAW_DIR_REL)
_LIBRARY = osp.join(_REAL_DATA_ROOT, "torchcell-library")
_ALL_TABLES = (*k.RELEASED_REPLICATES, *k.RELEASED_TRACKS)
_HAS_RAW = all(osp.isfile(osp.join(_RAW, t.relpath)) for t in _ALL_TABLES)

#: Six rows of GSM351491_InVitro_normalized.tab.gz, as released: the first three,
#: two further on (so the slice has a break inside chromosome 1), and the last.
TRACK_SLICE = (
    "Chromosome\tPosition\tNormalized_Nucleosome_Occupancy\n"
    "1\t2904\t0.504\n"
    "1\t2905\t0.482\n"
    "1\t2906\t0.462\n"
    "1\t2918\t0.0825\n"
    "1\t2919\t0.071\n"
    "9\t436923\t-1.818\n"
)
#: Four rows of GSM351491_InVitro_MS_R1.tab.gz, as released; the second prints the
#: higher coordinate first.
FRAGMENT_SLICE = (
    "Chromosome\tStart\tEnd\tAmount\n"
    "1\t2925\t3071\t1\n"
    "1\t3084\t2938\t1\n"
    "1\t3198\t3344\t4\n"
    "9\t436773\t436919\t1\n"
)

_REF = ArtifactRef(tier="raw", key=k.CITATION_KEY, path="geo/x.tab.gz", sha256="a" * 64)
_GAPPED_BUILD = k.released_genome_build()
_ONE_BASED = ReleasedGenomeBuild(
    name="May 2006 build", coordinate_convention=CoordinateConvention.one_based_closed
)


def _gap(field: str) -> ProvenanceGap:
    return ProvenanceGap(
        field=field, reason=ProvenanceGapReason.not_reported_by_primary, note="test"
    )


def _run(start: int = 2904, values: tuple[float, ...] = (0.504, 0.482)) -> OccupancyRun:
    return OccupancyRun(
        chromosome="1", start=start, end=start + len(values) - 1, values=list(values)
    )


def _block(chromosome: str = "1") -> MappedFragmentBlock:
    return MappedFragmentBlock(
        chromosome=chromosome, starts=[2925, 3084], ends=[3071, 2938], amounts=[1, 4]
    )


# --------------------------------------------------------------------------- #
# The schema leaves
# --------------------------------------------------------------------------- #
def test_a_run_holds_one_value_per_consecutive_position() -> None:
    run = _run()
    assert isinstance(run, ReleasedLocus)
    assert (run.chromosome, run.start, run.end, run.values) == (
        "1",
        2904,
        2905,
        [0.504, 0.482],
    )
    assert OccupancyRun.model_validate(run.model_dump()) == run
    assert "values" not in repr(run)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"end": None}, "end is set and strand stays None"),
        ({"strand": "+"}, "end is set and strand stays None"),
        ({"values": [0.504]}, "spans 2 positions but carries 1 values"),
        ({"values": [0.504, math.nan]}, "carries a non-finite value"),
        ({"chromosome": " "}, "needs a verbatim chromosome name"),
    ],
)
def test_a_run_refuses_a_shape_it_cannot_expand(
    update: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        OccupancyRun.model_validate({**_run().model_dump(), **update})


def _track(**update: object) -> MnaseNucleosomeOccupancyPhenotype:
    fields: dict[str, object] = {
        "genome_build": _GAPPED_BUILD,
        "chromatin_preparations": [ChromatinPreparation.native],
        "occupancy": [_run(), _run(start=2918, values=(0.0825,))],
        "track_ref": _REF,
        "n_samples": 6,
        **update,
    }
    return MnaseNucleosomeOccupancyPhenotype.model_validate(fields)


def test_a_track_phenotype_round_trips_and_summarizes_itself() -> None:
    phenotype = _track()
    assert phenotype.n_positions == 3
    assert (phenotype.graph_level, phenotype.label_name) == ("global", "occupancy")
    assert phenotype["n_samples"] == 6
    again = MnaseNucleosomeOccupancyPhenotype.model_validate(phenotype.model_dump())
    assert again == phenotype
    assert repr(phenotype) == (
        "MnaseNucleosomeOccupancyPhenotype(genome_build='May 2006 build', runs=2, "
        "positions=3)"
    )


def test_a_track_without_rows_needs_the_typed_gap_and_no_file() -> None:
    with pytest.raises(ValidationError, match="occupancy"):
        _track(occupancy=None, track_ref=None)
    with pytest.raises(ValidationError, match="set exactly when occupancy is set"):
        _track(occupancy=None, provenance_gaps=[_gap("occupancy")])
    with pytest.raises(ValidationError, match="set exactly when occupancy is set"):
        _track(track_ref=None)
    gapped = _track(occupancy=None, track_ref=None, provenance_gaps=[_gap("occupancy")])
    assert gapped.n_positions is None
    assert "runs=None, positions=None" in repr(gapped)


def test_a_track_names_distinct_preparations_and_a_positive_count() -> None:
    with pytest.raises(ValidationError, match="names at least one preparation"):
        _track(chromatin_preparations=[])
    with pytest.raises(ValidationError, match="names at least one preparation"):
        _track(chromatin_preparations=["native", "native"])
    with pytest.raises(ValidationError, match="n_samples must be at least 1, got 0"):
        _track(n_samples=0)
    with pytest.raises(ValidationError, match="1:0 is not a one_based_closed"):
        _track(genome_build=_ONE_BASED, occupancy=[_run(start=0)])
    both = _track(chromatin_preparations=["native", "formaldehyde_crosslinked"])
    assert both.chromatin_preparations == [
        ChromatinPreparation.native,
        ChromatinPreparation.formaldehyde_crosslinked,
    ]


def test_a_block_keeps_the_released_columns_verbatim() -> None:
    block = _block()
    assert (block.starts, block.ends, block.amounts) == (
        [2925, 3084],
        [3071, 2938],
        [1, 4],
    )
    assert MappedFragmentBlock.model_validate(block.model_dump()) == block
    assert repr(block) == "MappedFragmentBlock(chromosome='1')"


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"chromosome": ""}, "needs a verbatim chromosome name"),
        ({"ends": [3071]}, "three equal, non-empty columns, got 2, 1, 2"),
        ({"starts": [], "ends": [], "amounts": []}, "non-empty columns, got 0, 0, 0"),
        ({"starts": [-1, 3084]}, "carries a negative coordinate"),
        ({"amounts": [1, 0]}, "carries an amount below 1"),
    ],
)
def test_a_block_refuses_ragged_empty_or_impossible_columns(
    update: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        MappedFragmentBlock.model_validate({**_block().model_dump(), **update})


def _fragments(**update: object) -> MnaseMappedFragmentPhenotype:
    fields: dict[str, object] = {
        "genome_build": _GAPPED_BUILD,
        "chromatin_preparation": ChromatinPreparation.reconstituted,
        "replicate_id": "InVitro_MS_R1",
        "fragments": [_block("1"), _block("9")],
        "fragment_ref": _REF,
        **update,
    }
    return MnaseMappedFragmentPhenotype.model_validate(fields)


def test_a_fragment_phenotype_round_trips_and_summarizes_itself() -> None:
    phenotype = _fragments()
    assert phenotype.n_rows == 4
    assert (phenotype.graph_level, phenotype.label_name) == ("global", "fragments")
    again = MnaseMappedFragmentPhenotype.model_validate(phenotype.model_dump())
    assert again == phenotype
    assert repr(phenotype) == (
        "MnaseMappedFragmentPhenotype(replicate_id='InVitro_MS_R1', "
        "chromatin_preparation='reconstituted', rows=4)"
    )


def test_a_fragment_phenotype_needs_rows_or_the_gap_and_one_block_per_name() -> None:
    with pytest.raises(ValidationError, match="fragments"):
        _fragments(fragments=None, fragment_ref=None)
    with pytest.raises(ValidationError, match="set exactly when fragments is set"):
        _fragments(fragment_ref=None)
    with pytest.raises(ValidationError, match="one block per chromosome"):
        _fragments(fragments=[_block("1"), _block("1")])
    gapped = _fragments(
        fragments=None, fragment_ref=None, provenance_gaps=[_gap("fragments")]
    )
    assert gapped.n_rows is None


def test_both_experiment_pairs_are_registered_under_their_type_names() -> None:
    assert EXPERIMENT_TYPE_MAP["mnase_nucleosome_occupancy"] is (
        MnaseNucleosomeOccupancyExperiment
    )
    assert EXPERIMENT_REFERENCE_TYPE_MAP["mnase_nucleosome_occupancy"] is (
        MnaseNucleosomeOccupancyExperimentReference
    )
    assert EXPERIMENT_TYPE_MAP["mnase_mapped_fragment"] is MnaseMappedFragmentExperiment
    assert EXPERIMENT_REFERENCE_TYPE_MAP["mnase_mapped_fragment"] is (
        MnaseMappedFragmentExperimentReference
    )


# --------------------------------------------------------------------------- #
# Pins and pure builders
# --------------------------------------------------------------------------- #
def test_the_pins_name_19_tables_and_76149789_released_rows() -> None:
    assert len(k.RELEASED_REPLICATES) == 15
    assert len(k.RELEASED_TRACKS) == 4
    assert k.N_FRAGMENT_ROWS == 32_950_627
    assert k.N_TRACK_ROWS == 43_199_162
    assert k.N_RELEASED_ROWS == 76_149_789
    assert [t.n_rows for t in k.RELEASED_TRACKS] == [
        10_774_972,
        10_812_065,
        10_802_647,
        10_809_478,
    ]
    assert [t.filename for t in k.RELEASED_TRACKS] == [
        "GSM351491_InVitro_normalized.tab.gz",
        "GSM351492_YPD_normalized.tab.gz",
        "GSM351493_YPGal_normalized.tab.gz",
        "GSM351494_YPEtOH_normalized.tab.gz",
    ]
    assert all(t.preparation is None for t in k.RELEASED_TRACKS)
    per_condition = {
        c: [t.label for t in k.RELEASED_REPLICATES if t.condition is c]
        for c in k.Condition
    }
    assert per_condition == {
        k.Condition.in_vitro: ["InVitro_MS_R1", "InVitro_R2"],
        k.Condition.ypd: [
            "YPD_CL_R2",
            "YPD_CL_R3",
            "YPD_NOCL_R1",
            "YPD_NOCL_R2",
            "YPD_NOCL_R3",
            "YPD_NOCL_R4",
        ],
        k.Condition.ypgal: ["YPGal_CL_R1", "YPGal_NOCL_R1", "YPGal_NOCL_R2"],
        k.Condition.ypetoh: [
            "YPEtOH_CL_R1",
            "YPEtOH_CL_R2",
            "YPEtOH_NOCL_R1",
            "YPEtOH_NOCL_R2",
        ],
    }
    assert {c: len(v) for c, v in per_condition.items()} == k.N_REPLICATES
    for table in k.RELEASED_REPLICATES:
        expected = (
            ChromatinPreparation.reconstituted
            if table.condition is k.Condition.in_vitro
            else ChromatinPreparation.native
            if "_NOCL_" in table.label
            else ChromatinPreparation.formaldehyde_crosslinked
        )
        assert table.preparation is expected
    first = k.RELEASED_REPLICATES[0]
    assert first.relpath == "geo/GSM351491_InVitro_MS_R1.tab.gz"
    ref = first.artifact_ref()
    assert (ref.tier, ref.key, ref.path, ref.sha256, ref.bytes) == (
        "raw",
        k.CITATION_KEY,
        first.relpath,
        "b32729744beb38d088f710614cc3fa7ad026db0117acacdb4390a834a656baec",
        13_818_760,
    )
    assert len({t.sha256 for t in _ALL_TABLES}) == 19


def _gz(path: Path, text: str) -> Path:
    path.write_bytes(gzip.compress(text.encode(), mtime=0))
    return path


def test_read_track_breaks_runs_at_a_skipped_position_and_a_new_chromosome(
    tmp_path: Path,
) -> None:
    runs = k.read_track(_gz(tmp_path / "t.tab.gz", TRACK_SLICE), 6)
    assert [(r.chromosome, r.start, r.end, r.values) for r in runs] == [
        ("1", 2904, 2906, [0.504, 0.482, 0.462]),
        ("1", 2918, 2919, [0.0825, 0.071]),
        ("9", 436923, 436923, [-1.818]),
    ]
    assert k.run_counts(runs) == {"1": 5, "9": 1}


def test_read_fragments_keeps_both_coordinates_as_printed(tmp_path: Path) -> None:
    blocks = k.read_fragments(_gz(tmp_path / "f.tab.gz", FRAGMENT_SLICE), 4)
    assert [(b.chromosome, b.starts, b.ends, b.amounts) for b in blocks] == [
        ("1", [2925, 3084, 3198], [3071, 2938, 3344], [1, 1, 4]),
        ("9", [436773], [436919], [1]),
    ]
    assert k.block_counts(blocks) == {"1": 3, "9": 1}


def test_a_table_with_another_header_or_row_count_is_refused(tmp_path: Path) -> None:
    path = _gz(tmp_path / "t.tab.gz", TRACK_SLICE)
    with pytest.raises(k.ReleaseShapeError, match="holds 6 rows, the loader pins 7"):
        k.read_track(path, 7)
    renamed = _gz(tmp_path / "r.tab.gz", TRACK_SLICE.replace("Position", "Pos"))
    with pytest.raises(ValueError, match="Position"):
        k.read_track(renamed, 6)
    swapped = _gz(
        tmp_path / "s.tab.gz", FRAGMENT_SLICE.replace("Start\tEnd", "End\tStart")
    )
    with pytest.raises(k.ReleaseShapeError, match="expected \\['Chromosome', 'Start'"):
        k.read_fragments(swapped, 4)
    blank = _gz(tmp_path / "b.tab.gz", FRAGMENT_SLICE.replace("3198", ""))
    with pytest.raises(ValueError):
        k.read_fragments(blank, 4)


def test_the_media_are_ypd_two_yp_carbon_sources_and_a_gap_in_vitro() -> None:
    ypd = k.kaplan_media(k.Condition.ypd)
    assert (ypd.base_medium, ypd.state, ypd.is_synthetic) == ("YPD", "liquid", False)
    assert ypd.provenance[-1].quote == "grown to an OD600 of 0.8 in YPD medium"
    gal = k.kaplan_media(k.Condition.ypgal)
    etoh = k.kaplan_media(k.Condition.ypetoh)
    assert (gal.name, etoh.name) == (
        "YP + 2% galactose, liquid",
        "YP + 2.8% ethanol, liquid",
    )
    for medium, percent in ((gal, 2.0), (etoh, 2.8)):
        assert (medium.base_medium, medium.state) == ("YP", "liquid")
        carbon = medium.components[-1]
        assert carbon.role.value == "carbon_source"
        assert carbon.concentration is not None
        assert carbon.concentration.value == percent
        assert carbon.concentration.unit is ConcentrationUnit.percent
        assert all(c.compound.name != "D-glucose" for c in medium.components)
    in_vitro = k.kaplan_media(k.Condition.in_vitro)
    assert (in_vitro.name, in_vitro.state, in_vitro.is_synthetic) == (None, None, None)
    assert sorted(g.field for g in in_vitro.provenance_gaps) == [
        "is_synthetic",
        "name",
        "state",
    ]


def test_the_environments_gap_temperature_and_oxygen_and_phase_only_ypd() -> None:
    for condition in k.Condition:
        environment = k.kaplan_environment(condition)
        assert environment.temperature is None
        assert environment.aerobicity is None
        assert [g.field for g in environment.provenance_gaps] == [
            "temperature",
            "aerobicity",
        ]
        in_vitro = condition is k.Condition.in_vitro
        assert {g.reason for g in environment.provenance_gaps} == {
            ProvenanceGapReason.not_reported_by_primary
            if in_vitro
            else ProvenanceGapReason.deferred_pending_source_review
        }
        assert [g.resolve_with for g in environment.provenance_gaps] == (
            [None, None] if in_vitro else [k.SEGAL_2006, k.SEGAL_2006]
        )
        assert environment.growth_phase == (
            CultureGrowthPhase.exponential if condition is k.Condition.ypd else None
        )
    assert k.SEGAL_2006.source_uri == "https://doi.org/10.1038/nature04979"


def test_the_strains_are_by4741_in_vivo_and_ylc8_in_vitro() -> None:
    in_vitro = k.reference_genome(k.Condition.in_vitro)
    assert (in_vitro.strain, in_vitro.ploidy) == ("YLC8", "haploid")
    background = in_vitro.background
    assert background.genotype_statement == "MAT(a) ura3(∆) leu2(∆) his3(∆) met15(∆)"
    assert background.alleles == []
    assert getattr(background, "mating_type", None) is MatingType.a
    assert background.provenance is not None
    assert [sv.quote for sv in background.provenance] == [
        k.YLC8_QUOTE,
        k.YLC8_GEO_QUOTE,
    ]
    for condition, uri in (
        (k.Condition.ypd, k.GSM_YPD),
        (k.Condition.ypgal, k.GSM_YPGAL),
        (k.Condition.ypetoh, k.GSM_YPETOH),
    ):
        genome = k.reference_genome(condition)
        assert genome.strain == "BY4741"
        assert genome.background.provenance is not None
        assert genome.background.provenance[0].provenance.source_uri == uri
        assert genome.assembly_set == in_vitro.assembly_set
    assert k.kaplan_genotype().perturbations == []
    assert len(k._Kaplan2009Dataset.compute_gene_set()) == 0


def test_a_track_averages_every_preparation_of_its_condition() -> None:
    assert k.track_preparations(k.Condition.in_vitro) == [
        ChromatinPreparation.reconstituted
    ]
    for condition in (k.Condition.ypd, k.Condition.ypgal, k.Condition.ypetoh):
        assert k.track_preparations(condition) == [
            ChromatinPreparation.native,
            ChromatinPreparation.formaldehyde_crosslinked,
        ]
    track = k.RELEASED_TRACKS[1]
    phenotype = k.track_phenotype(track, [_run()])
    assert phenotype.n_samples == 6
    assert phenotype.track_ref == track.artifact_ref()
    assert phenotype.genome_build.name == "May 2006 build"
    assert phenotype.genome_build.coordinate_convention is None
    reference = k.reference_track_phenotype(k.Condition.ypd)
    assert reference.occupancy is None
    assert reference.provenance_gaps == [k.REFERENCE_TRACK_GAP]
    with pytest.raises(ValueError, match="is not a replicate table"):
        k.fragment_phenotype(track, [_block()])
    replicate = k.RELEASED_REPLICATES[2]
    fragments = k.fragment_phenotype(replicate, [_block()])
    assert fragments.replicate_id == "YPD_CL_R2"
    assert fragments.chromatin_preparation is (
        ChromatinPreparation.formaldehyde_crosslinked
    )
    gapped = k.reference_fragment_phenotype(replicate)
    assert (gapped.fragments, gapped.replicate_id) == (None, None)


def test_the_publication_is_the_nature_paper() -> None:
    pub = k.publication()
    assert pub.doi == "10.1038/nature07667"
    assert pub.doi_url == "https://doi.org/10.1038/nature07667"


def test_every_sourced_value_names_the_citation_key_and_a_pinned_file() -> None:
    assert len(k.SOURCED_VALUES) == 22
    for name, sv in k.SOURCED_VALUES.items():
        assert sv.provenance.citation_key == k.CITATION_KEY, name
        assert sv.provenance.sha256 == k._SOURCE_SHA256[sv.provenance.source_uri], name
        assert sv.quote, name
    assert k.SOURCED_VALUES["genome_build"].value == "May 2006 build"
    assert k.SOURCED_VALUES["in_vitro_replicates"].value == 2
    assert k.SOURCED_VALUES["tracks"].value == 4


def test_the_ledgers_refuse_counts_that_do_not_add_up(tmp_path: Path) -> None:
    table = k.RELEASED_TRACKS[0].model_copy(update={"n_rows": 6})
    entry = k.table_ledger(table, 0, {"1": 5, "9": 1})
    assert (entry.released_rows, entry.stored_rows) == (6, 6)
    with pytest.raises(ValidationError, match="6 released rows but 5 stored rows"):
        k.table_ledger(table, 0, {"1": 5})
    with pytest.raises(ValidationError, match="per-chromosome counts do not sum"):
        k.TableLedger.model_validate({**entry.model_dump(), "chromosomes": {"1": 5}})
    ledger = k.write_ledger(str(tmp_path), [entry])
    assert ledger.withheld_rows == 0
    good = ledger.model_dump()
    for update, message in (
        ({"released_rows": 7}, "released_rows is not the sum"),
        ({"stored_rows": 7}, "stored_rows is not the sum"),
        ({"stored_records": 2}, "one record per released table"),
        ({"withheld_rows": 1}, "withheld_rows is released minus stored"),
    ):
        with pytest.raises(ValidationError, match=message):
            k.ReleaseLedger.model_validate({**good, **update})


def test_manifest_sha256_refuses_a_file_the_manifest_does_not_record() -> None:
    manifest = Manifest(
        citation_key=k.CITATION_KEY, doi=k.PAPER_DOI, title=k.PAPER_TITLE, files=[]
    )
    with pytest.raises(KeyError, match="geo/x is not in the raw-mirror manifest"):
        k.manifest_sha256(manifest, "geo/x")


# --------------------------------------------------------------------------- #
# Slice builds: download() and process() over a few released rows per table
# --------------------------------------------------------------------------- #
def _stage_slice(
    data_root: Path, monkeypatch: pytest.MonkeyPatch, *, manifest_digest: str | None
) -> None:
    """Write 19 sliced tables and their manifest under ``data_root``."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = k.raw_mirror_dir(str(data_root))
    (mirror / "geo").mkdir(parents=True)
    records: list[ArtifactRecord] = []
    staged: dict[str, list[k.ReleasedTable]] = {"replicates": [], "tracks": []}
    for kind, tables, text, n_rows in (
        ("replicates", k.RELEASED_REPLICATES, FRAGMENT_SLICE, 4),
        ("tracks", k.RELEASED_TRACKS, TRACK_SLICE, 6),
    ):
        for table in tables:
            data = _gz(mirror / table.relpath, text).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            staged[kind].append(
                table.model_copy(
                    update={"sha256": digest, "n_rows": n_rows, "n_bytes": len(data)}
                )
            )
            records.append(
                ArtifactRecord(
                    path=table.relpath,
                    role="raw_data",
                    bytes=len(data),
                    sha256=manifest_digest or digest,
                    source="test slice",
                )
            )
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=k.CITATION_KEY,
            doi=k.PAPER_DOI,
            title=k.PAPER_TITLE,
            files=records,
        ).model_dump_json()
    )
    monkeypatch.setattr(k, "RELEASED_REPLICATES", tuple(staged["replicates"]))
    monkeypatch.setattr(k, "RELEASED_TRACKS", tuple(staged["tracks"]))


def test_a_slice_build_stores_one_record_per_table_with_every_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    tracks = k.MnaseNucleosomeOccupancyKaplan2009Dataset(
        root=str(tmp_path / "data/torchcell/mnase_nucleosome_occupancy_kaplan2009")
    )
    assert tracks.organism is Organism.scerevisiae
    assert tracks.experiment_class is MnaseNucleosomeOccupancyExperiment
    assert tracks.reference_class is MnaseNucleosomeOccupancyExperimentReference
    assert tracks.raw_file_names == [t.filename for t in k.RELEASED_TRACKS]
    assert len(tracks) == 4
    strains = []
    for index, table in enumerate(k.RELEASED_TRACKS):
        experiment = MnaseNucleosomeOccupancyExperiment.model_validate(
            tracks[index]["experiment"]
        )
        reference = MnaseNucleosomeOccupancyExperimentReference.model_validate(
            tracks[index]["reference"]
        )
        phenotype = experiment.phenotype
        assert experiment.experiment_type == "mnase_nucleosome_occupancy"
        assert experiment.dataset_name == "MnaseNucleosomeOccupancyKaplan2009Dataset"
        assert experiment.genotype.perturbations == []
        assert phenotype.track_ref == table.artifact_ref()
        assert phenotype.n_samples == k.N_REPLICATES[table.condition]
        assert phenotype.n_positions == 6
        assert phenotype.occupancy is not None
        assert [(r.start, r.end, r.values) for r in phenotype.occupancy] == [
            (2904, 2906, [0.504, 0.482, 0.462]),
            (2918, 2919, [0.0825, 0.071]),
            (436923, 436923, [-1.818]),
        ]
        assert reference.phenotype_reference.occupancy is None
        strains.append(reference.genome_reference.strain)
        assert tracks[index]["publication"]["doi"] == "10.1038/nature07667"
    assert strains == ["YLC8", "BY4741", "BY4741", "BY4741"]
    first = MnaseNucleosomeOccupancyExperiment.model_validate(tracks[0]["experiment"])
    assert first.environment.media.name is None
    assert first.phenotype.chromatin_preparations == [
        ChromatinPreparation.reconstituted
    ]
    ledger = k.ReleaseLedger.model_validate(
        json.loads(Path(tracks.preprocess_dir, "release_ledger.json").read_text())
    )
    assert (ledger.released_rows, ledger.stored_rows, ledger.stored_records) == (
        24,
        24,
        4,
    )
    assert Path(tracks.preprocess_dir, "data.csv").read_text().splitlines()[:2] == [
        "record_index,filename,condition,released_rows,stored_rows",
        "0,GSM351491_InVitro_normalized.tab.gz,in_vitro,6,6",
    ]
    assert tracks.preprocess_raw(None) is None  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        tracks.create_experiment()
    tracks.close_lmdb()

    replicates = k.MnaseMappedFragmentKaplan2009Dataset(
        root=str(tmp_path / "data/torchcell/mnase_mapped_fragment_kaplan2009")
    )
    assert replicates.organism is Organism.scerevisiae
    assert replicates.experiment_class is MnaseMappedFragmentExperiment
    assert replicates.reference_class is MnaseMappedFragmentExperimentReference
    assert replicates.raw_file_names == [t.filename for t in k.RELEASED_REPLICATES]
    assert len(replicates) == 15
    labels = []
    for index, table in enumerate(k.RELEASED_REPLICATES):
        replicate = MnaseMappedFragmentExperiment.model_validate(
            replicates[index]["experiment"]
        )
        assert replicate.experiment_type == "mnase_mapped_fragment"
        assert replicate.phenotype.fragment_ref == table.artifact_ref()
        assert replicate.phenotype.chromatin_preparation is table.preparation
        assert replicate.phenotype.n_rows == 4
        assert replicate.phenotype.fragments is not None
        assert replicate.phenotype.fragments[0].ends == [3071, 2938, 3344]
        assert replicate.phenotype.fragments[1].chromosome == "9"
        labels.append(replicate.phenotype.replicate_id)
    assert labels == [t.label for t in k.RELEASED_REPLICATES]
    ypd = MnaseMappedFragmentExperiment.model_validate(replicates[2]["experiment"])
    assert ypd.environment.media.base_medium == "YPD"
    assert ypd.environment.growth_phase is CultureGrowthPhase.exponential
    ypd_reference = MnaseMappedFragmentExperimentReference.model_validate(
        replicates[2]["reference"]
    )
    assert ypd_reference.phenotype_reference.fragments is None
    assert ypd_reference.genome_reference.strain == "BY4741"
    fragment_ledger = k.ReleaseLedger.model_validate(
        json.loads(Path(replicates.preprocess_dir, "release_ledger.json").read_text())
    )
    assert (fragment_ledger.released_rows, fragment_ledger.stored_rows) == (60, 60)
    assert fragment_ledger.stored_records == 15
    assert fragment_ledger.tables[0].chromosomes == {"1": 3, "9": 1}
    replicates.close_lmdb()

    k.main()
    printed = capsys.readouterr().out
    assert "tracks len = 4" in printed
    assert "replicates len = 15" in printed
    assert "runs=3, positions=6)" in printed
    assert "replicate_id='YPEtOH_NOCL_R2'" in printed


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage_slice(tmp_path, monkeypatch, manifest_digest="0" * 64)
    for cls, table in (
        (k.MnaseNucleosomeOccupancyKaplan2009Dataset, k.RELEASED_TRACKS[0]),
        (k.MnaseMappedFragmentKaplan2009Dataset, k.RELEASED_REPLICATES[0]),
    ):
        dataset = cls.__new__(cls)
        dataset.root = str(tmp_path / "build" / cls.__name__)
        with pytest.raises(ManifestPinMismatchError) as err:
            dataset.download()
        assert str(err.value) == (
            f"raw-mirror manifest records sha256 {'0' * 64} for {table.relpath}, "
            f"but the loader pins {table.sha256}"
        )


# --------------------------------------------------------------------------- #
# The released tables in the raw mirror
# --------------------------------------------------------------------------- #
_NEEDS_RAW = pytest.mark.skipif(
    not _HAS_RAW, reason="Kaplan 2009 raw mirror not on disk"
)


@pytest.mark.data
@_NEEDS_RAW
def test_the_mirror_manifest_records_the_19_pinned_tables() -> None:
    manifest = k.load_manifest(_REAL_DATA_ROOT)
    assert manifest.citation_key == k.CITATION_KEY
    for table in _ALL_TABLES:
        assert k.manifest_sha256(manifest, table.relpath) == table.sha256
        data = Path(_RAW, table.relpath).read_bytes()
        assert hashlib.sha256(data).hexdigest() == table.sha256
        assert len(data) == table.n_bytes


@pytest.mark.data
@_NEEDS_RAW
def test_the_four_tracks_hold_43199162_rows_with_the_named_rows_in_place() -> None:
    n_runs = []
    edges = []
    for table in k.RELEASED_TRACKS:
        runs = k.read_track(Path(_RAW, table.relpath), table.n_rows)
        assert sum(k.run_counts(runs).values()) == table.n_rows
        assert len(k.run_counts(runs)) == 16
        n_runs.append(len(runs))
        edges.append(
            (
                runs[0].chromosome,
                runs[0].start,
                runs[0].values[0],
                runs[-1].chromosome,
                runs[-1].end,
                runs[-1].values[-1],
            )
        )
    assert n_runs == [823, 772, 783, 780]
    assert edges == [
        ("1", 2904, 0.504, "9", 436923, -1.818),
        ("1", 2918, -0.433, "9", 439964, -5.398),
        ("1", 2918, -0.917, "9", 439952, -4.214),
        ("1", 2917, -2.346, "9", 439966, -5.273),
    ]


@pytest.mark.data
@_NEEDS_RAW
def test_the_15_replicates_hold_32950627_rows_all_146_apart() -> None:
    amount_sums = []
    for table in k.RELEASED_REPLICATES:
        blocks = k.read_fragments(Path(_RAW, table.relpath), table.n_rows)
        assert [b.chromosome for b in blocks] == sorted(str(i) for i in range(1, 17))
        assert sum(k.block_counts(blocks).values()) == table.n_rows
        assert {
            abs(end - start)
            for block in blocks
            for start, end in zip(block.starts, block.ends, strict=True)
        } == {146}
        amount_sums.append(sum(sum(block.amounts) for block in blocks))
        k.fragment_phenotype(table, blocks)
    assert amount_sums[:3] == [4_762_619, 4_550_764, 3_555_823]
    first = k.read_fragments(
        Path(_RAW, k.RELEASED_REPLICATES[0].relpath), k.RELEASED_REPLICATES[0].n_rows
    )
    assert (first[0].starts[:2], first[0].ends[:2], first[0].amounts[:2]) == (
        [2925, 3084],
        [3071, 2938],
        [1, 1],
    )
    assert (first[-1].starts[-1], first[-1].ends[-1]) == (436773, 436919)


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, k.CITATION_KEY)),
    reason="Kaplan 2009 library mirror not on disk",
)
def test_every_quote_reads_back_from_the_sha256_pinned_text() -> None:
    from torchcell.verification.sourced import audit_sourced_value

    for name, sv in k.SOURCED_VALUES.items():
        audit = audit_sourced_value(sv, Path(_LIBRARY))
        assert audit.passed, f"{name}: {audit.message}"
