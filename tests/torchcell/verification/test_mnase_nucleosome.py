# tests/torchcell/verification/test_mnase_nucleosome.py
# [[tests.torchcell.verification.test_mnase_nucleosome]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_mnase_nucleosome.py
"""The MNase-seq nucleosome verifier's levels, each on the table it is about.

A record is a whole released table, so the levels that matter compare the stored rows
with the release: every row present, in order, column for column, plus the paper's
own statements read back from the values (a track centered on zero, a replicate table
of one fragment span). Each level is run on hand-built records so a failure names the
rule; the end-to-end runs are over slice stores built by the Kaplan 2009 loader,
through the runner entry the build calls.
"""

from __future__ import annotations

import gzip
import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from torchcell.datasets.scerevisiae import kaplan2009 as k
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification import mnase_nucleosome as mv
from torchcell.verification import runners
from torchcell.verification.report import Level, Provenance

TRACK = "geo/track.tab.gz"
REPLICATE = "geo/replicate.tab.gz"
#: A track of six rows in three runs: chromosome 1 breaks after position 12.
TRACK_ROWS: list[tuple[str, int, float]] = [
    ("1", 10, 0.5),
    ("1", 11, -0.25),
    ("1", 12, 0.0),
    ("1", 20, -1.0),
    ("2", 5, 0.25),
    ("2", 6, 0.5),
]
#: A replicate table of four rows on two chromosomes, both coordinate orders.
FRAGMENT_ROWS: list[tuple[str, int, int, int]] = [
    ("1", 100, 246, 1),
    ("1", 400, 254, 3),
    ("2", 7, 153, 2),
    ("2", 900, 754, 1),
]
PROVENANCE = Provenance(
    source_uri="test", citation_key=k.CITATION_KEY, sha256="0" * 64, method="test"
)


def _runs() -> list[dict[str, Any]]:
    return [
        {"chromosome": "1", "start": 10, "end": 12, "values": [0.5, -0.25, 0.0]},
        {"chromosome": "1", "start": 20, "end": 20, "values": [-1.0]},
        {"chromosome": "2", "start": 5, "end": 6, "values": [0.25, 0.5]},
    ]


def _blocks() -> list[dict[str, Any]]:
    return [
        {
            "chromosome": "1",
            "starts": [100, 400],
            "ends": [246, 254],
            "amounts": [1, 3],
        },
        {"chromosome": "2", "starts": [7, 900], "ends": [153, 754], "amounts": [2, 1]},
    ]


def _record(leaf: mv.Leaf, **phenotype: Any) -> dict[str, Any]:
    """One record shaped like a stored one, with the phenotype fields overridden."""
    base: dict[str, Any] = {
        "genome_build": {"name": "May 2006 build", "coordinate_convention": None},
        "provenance_gaps": [],
    }
    if leaf == mv.OCCUPANCY:
        base.update(
            occupancy=_runs(),
            track_ref={"tier": "raw", "path": TRACK},
            chromatin_preparations=["native"],
            n_samples=6,
        )
    else:
        base.update(
            fragments=_blocks(),
            fragment_ref={"tier": "raw", "path": REPLICATE},
            chromatin_preparation="native",
            replicate_id="YPD_NOCL_R1",
        )
    reference = phenotype.pop("reference", None)
    base.update(phenotype)
    field = mv.PAYLOAD_FIELD[leaf]
    return {
        "experiment": {"phenotype": base},
        "reference": {
            "phenotype_reference": reference
            or {
                field: None,
                "provenance_gaps": [{"field": field, "reason": "not_applicable"}],
            }
        },
    }


def _released_track(rows: list[tuple[str, int, float]] = TRACK_ROWS) -> mv.Rows:
    return mv.Rows(
        np.array([row[0] for row in rows], dtype=str),
        (
            np.array([row[1] for row in rows], dtype="int64"),
            np.array([row[2] for row in rows], dtype="float64"),
        ),
    )


def _released_fragments(
    rows: list[tuple[str, int, int, int]] = FRAGMENT_ROWS,
) -> mv.Rows:
    return mv.Rows(
        np.array([row[0] for row in rows], dtype=str),
        tuple(np.array([row[i] for row in rows], dtype="int64") for i in (1, 2, 3)),
    )


def _lookup(**tables: mv.Rows) -> mv.ReleasedLookup:
    by_path = {TRACK: tables.get("track"), REPLICATE: tables.get("replicate")}
    return lambda table: by_path.get(table)


def _track_summary(record: dict[str, Any] | None = None, **tables: Any) -> Any:
    tables.setdefault("track", _released_track())
    return mv.summarize_record(
        record or _record(mv.OCCUPANCY), mv.OCCUPANCY, _lookup(**tables)
    )


def _fragment_summary(record: dict[str, Any] | None = None, **tables: Any) -> Any:
    tables.setdefault("replicate", _released_fragments())
    return mv.summarize_record(
        record or _record(mv.FRAGMENTS), mv.FRAGMENTS, _lookup(**tables)
    )


def _gz(path: Path, text: str) -> Path:
    """Write ``text`` gzip-compressed with a fixed header, so the bytes are stable."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as handle:
        handle.write(text.encode("ascii"))
    path.write_bytes(buffer.getvalue())
    return path


TRACK_TEXT = "Chromosome\tPosition\tNormalized_Nucleosome_Occupancy\n" + "".join(
    f"{c}\t{p}\t{v}\n" for c, p, v in TRACK_ROWS
)
FRAGMENT_TEXT = "Chromosome\tStart\tEnd\tAmount\n" + "".join(
    f"{c}\t{s}\t{e}\t{a}\n" for c, s, e, a in FRAGMENT_ROWS
)


# --------------------------------------------------------------------------- #
# The verifier's own reader, and the expansion of a record back to rows
# --------------------------------------------------------------------------- #
def test_read_released_rows_keeps_file_order_and_types(tmp_path: Path) -> None:
    track = mv.read_released_rows(_gz(tmp_path / "t.tab.gz", TRACK_TEXT), mv.OCCUPANCY)
    assert track.n_rows == 6
    assert track.chromosomes.tolist() == ["1", "1", "1", "1", "2", "2"]
    assert track.columns[0].tolist() == [10, 11, 12, 20, 5, 6]
    assert track.columns[1].tolist() == [0.5, -0.25, 0.0, -1.0, 0.25, 0.5]
    assert [column.dtype.name for column in track.columns] == ["int64", "float64"]
    fragments = mv.read_released_rows(
        _gz(tmp_path / "f.tab.gz", FRAGMENT_TEXT), mv.FRAGMENTS
    )
    assert fragments.chromosomes.tolist() == ["1", "1", "2", "2"]
    assert [column.tolist() for column in fragments.columns] == [
        [100, 400, 7, 900],
        [246, 254, 153, 754],
        [1, 3, 2, 1],
    ]
    assert {column.dtype.name for column in fragments.columns} == {"int64"}


def test_read_released_rows_refuses_another_header_and_a_short_row(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="has header"):
        mv.read_released_rows(_gz(tmp_path / "t.tab.gz", TRACK_TEXT), mv.FRAGMENTS)
    short = _gz(tmp_path / "s.tab.gz", FRAGMENT_TEXT + "1\t5\t151\n")
    with pytest.raises(ValueError, match="a row of 3 cells"):
        mv.read_released_rows(short, mv.FRAGMENTS)


def test_stored_rows_expand_runs_and_blocks_to_the_released_rows() -> None:
    track = mv.stored_rows(_record(mv.OCCUPANCY), mv.OCCUPANCY)
    assert (
        list(
            zip(
                track.chromosomes.tolist(),
                track.columns[0].tolist(),
                track.columns[1].tolist(),
                strict=True,
            )
        )
        == TRACK_ROWS
    )
    fragments = mv.stored_rows(_record(mv.FRAGMENTS), mv.FRAGMENTS)
    assert (
        list(
            zip(
                fragments.chromosomes.tolist(),
                *(column.tolist() for column in fragments.columns),
                strict=True,
            )
        )
        == FRAGMENT_ROWS
    )
    # A gapped payload expands to no rows, with the columns of its leaf.
    empty = mv.stored_rows(_record(mv.FRAGMENTS, fragments=None), mv.FRAGMENTS)
    assert (empty.n_rows, len(empty.columns)) == (0, 3)
    assert (
        len(mv.stored_rows(_record(mv.OCCUPANCY, occupancy=None), "occupancy").columns)
        == 2
    )


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
def test_a_track_summary_counts_rows_runs_and_the_mean() -> None:
    summary = _track_summary()
    assert (summary.table, summary.n_rows, summary.n_blocks) == (TRACK, 6, 3)
    assert (summary.n_chromosomes, summary.released_n_rows) == (2, 6)
    assert summary.mean == pytest.approx(0.0)
    assert (summary.n_mismatched, summary.mismatches, summary.unset) == (0, [], [])
    assert summary.reference_problem is None
    assert (
        summary.n_bad_values,
        summary.n_split_chromosomes,
        summary.n_not_ascending,
        summary.n_abutting_runs,
    ) == (0, 0, 0, 0)


def test_a_fragment_summary_counts_rows_blocks_and_the_spans() -> None:
    summary = _fragment_summary()
    assert (summary.table, summary.n_rows, summary.n_blocks) == (REPLICATE, 4, 2)
    assert summary.spans == [146]
    assert (summary.n_bad_values, summary.n_mismatched, summary.mean) == (0, 0, None)


# --------------------------------------------------------------------------- #
# L1
# --------------------------------------------------------------------------- #
def test_one_record_per_released_table_names_a_table_stored_twice() -> None:
    one = _track_summary()
    assert mv.l1_one_record_per_released_table([one]).passed
    twice = mv.l1_one_record_per_released_table([one, one])
    assert not twice.passed
    assert twice.details["repeated"] == [TRACK]
    unnamed = mv.l1_one_record_per_released_table(
        [_track_summary(_record(mv.OCCUPANCY, track_ref=None))]
    )
    assert not unnamed.passed
    assert unnamed.details["unnamed"] == 1


def test_row_count_is_per_table_against_the_released_row_counts() -> None:
    summaries = [_track_summary(), _fragment_summary()]
    result = mv.l1_row_count(summaries, {TRACK: 6, REPLICATE: 4})
    assert result.passed
    assert result.details["n_rows"] == 10
    short = mv.l1_row_count(summaries, {TRACK: 7, REPLICATE: 4})
    assert not short.passed
    # A released table with no record is a difference too.
    missing = mv.l1_row_count(summaries[:1], {TRACK: 6, REPLICATE: 4})
    assert not missing.passed
    assert missing.details["observed"] == {TRACK: 6}


# --------------------------------------------------------------------------- #
# L2
# --------------------------------------------------------------------------- #
def test_value_fidelity_counts_a_non_finite_value_and_a_zero_count() -> None:
    assert mv.l2_value_fidelity([_track_summary(), _fragment_summary()]).passed
    runs = _runs()
    runs[1]["values"] = [float("inf")]
    blocks = _blocks()
    blocks[0]["amounts"] = [0, 3]
    blocks[1]["starts"] = [-1, 900]
    result = mv.l2_value_fidelity(
        [
            _track_summary(_record(mv.OCCUPANCY, occupancy=runs)),
            _fragment_summary(_record(mv.FRAGMENTS, fragments=blocks)),
        ]
    )
    assert not result.passed
    assert result.details["n_bad_by_table"] == {TRACK: 1, REPLICATE: 2}


def test_released_rows_passes_only_on_the_release_row_for_row() -> None:
    result = mv.l2_released_rows([_track_summary(), _fragment_summary()])
    assert result.passed
    assert result.details["n_compared"] == 10
    assert result.details["n_mismatched"] == 0


def test_released_rows_names_a_changed_value_a_swap_and_a_dropped_row() -> None:
    runs = _runs()
    runs[0]["values"] = [0.5, -0.25, 0.001]
    changed = mv.l2_released_rows(
        [_track_summary(_record(mv.OCCUPANCY, occupancy=runs))]
    )
    assert not changed.passed
    assert changed.details["problems"] == [
        {
            "table": TRACK,
            "index": 2,
            "stored": ["1", 12, 0.001],
            "released": ["1", 12, 0.0],
        }
    ]
    # Start and end exchanged on one row is a reordering of what was released.
    blocks = _blocks()
    blocks[0]["starts"], blocks[0]["ends"] = [100, 254], [246, 400]
    swapped = mv.l2_released_rows(
        [_fragment_summary(_record(mv.FRAGMENTS, fragments=blocks))]
    )
    assert swapped.details["n_mismatched"] == 1
    assert swapped.details["problems"][0]["stored"] == ["1", 254, 400, 3]
    assert swapped.details["problems"][0]["released"] == ["1", 400, 254, 3]
    # A dropped last row leaves the shared rows equal and the lengths different.
    dropped = mv.l2_released_rows(
        [_track_summary(_record(mv.OCCUPANCY, occupancy=_runs()[:2]))]
    )
    assert not dropped.passed
    assert dropped.details["n_mismatched"] == 0
    assert dropped.details["problems"] == [
        {"table": TRACK, "why": "4 stored rows, 6 released rows"}
    ]


def test_released_rows_refuses_a_table_the_release_does_not_have() -> None:
    summary = _track_summary(
        _record(mv.OCCUPANCY, track_ref={"tier": "raw", "path": "geo/other.tab.gz"})
    )
    assert summary.released_n_rows is None
    result = mv.l2_released_rows([summary])
    assert not result.passed
    assert result.details["problems"] == [
        {
            "table": "geo/other.tab.gz",
            "why": "the store has this table and the release does not",
        }
    ]


# --------------------------------------------------------------------------- #
# L3
# --------------------------------------------------------------------------- #
def test_table_is_described_names_the_unset_fields() -> None:
    assert mv.l3_table_is_described([_track_summary(), _fragment_summary()]).passed
    result = mv.l3_table_is_described(
        [
            _track_summary(
                _record(mv.OCCUPANCY, n_samples=None, chromatin_preparations=[])
            ),
            _fragment_summary(
                _record(mv.FRAGMENTS, replicate_id=None, genome_build={"name": ""})
            ),
        ]
    )
    assert not result.passed
    assert result.details["missing"] == [
        {"table": TRACK, "unset": ["chromatin_preparations", "n_samples"]},
        {"table": REPLICATE, "unset": ["genome_build", "replicate_id"]},
    ]


def test_reference_is_gapped_refuses_rows_and_a_silent_none() -> None:
    assert mv.l3_reference_is_gapped([_track_summary(), _fragment_summary()]).passed
    with_rows = _record(
        mv.OCCUPANCY, reference={"occupancy": _runs(), "provenance_gaps": []}
    )
    silent = _record(mv.FRAGMENTS, reference={"fragments": None, "provenance_gaps": []})
    result = mv.l3_reference_is_gapped(
        [_track_summary(with_rows), _fragment_summary(silent)]
    )
    assert not result.passed
    assert result.details["problems"] == [
        {"table": TRACK, "why": "reference has rows"},
        {"table": REPLICATE, "why": "no typed gap"},
    ]


def test_runs_are_maximal_and_ascending_names_each_layout_break() -> None:
    ok = mv.l3_runs_are_maximal_and_ascending([_track_summary()])
    assert ok.passed
    assert ok.details["n_runs"] == {TRACK: 3}
    # Two runs that abut are one released stretch split in two.
    abutting = [
        {"chromosome": "1", "start": 10, "end": 11, "values": [0.5, -0.25]},
        {"chromosome": "1", "start": 12, "end": 12, "values": [0.0]},
    ]
    # Chromosome 1 entered twice, and a position that goes back.
    split = [
        {"chromosome": "1", "start": 10, "end": 10, "values": [0.5]},
        {"chromosome": "2", "start": 5, "end": 5, "values": [0.25]},
        {"chromosome": "1", "start": 30, "end": 30, "values": [0.0]},
        {"chromosome": "1", "start": 20, "end": 20, "values": [0.0]},
    ]
    result = mv.l3_runs_are_maximal_and_ascending(
        [
            _track_summary(_record(mv.OCCUPANCY, occupancy=abutting)),
            _track_summary(_record(mv.OCCUPANCY, occupancy=split)),
        ]
    )
    assert not result.passed
    assert result.details["problems"] == [
        {
            "table": TRACK,
            "n_split_chromosomes": 0,
            "n_not_ascending": 0,
            "n_abutting_runs": 1,
        },
        {
            "table": TRACK,
            "n_split_chromosomes": 1,
            "n_not_ascending": 1,
            "n_abutting_runs": 0,
        },
    ]


# --------------------------------------------------------------------------- #
# L4
# --------------------------------------------------------------------------- #
def test_track_is_centered_on_zero_reports_each_mean_against_the_bound() -> None:
    assert mv.l4_track_is_centered_on_zero([_track_summary()], 0.01).passed
    runs = _runs()
    runs[1]["values"] = [-0.7]
    shifted = _track_summary(_record(mv.OCCUPANCY, occupancy=runs))
    result = mv.l4_track_is_centered_on_zero([shifted], 0.01)
    # (0.5 - 0.25 + 0 - 0.7 + 0.25 + 0.5) / 6 = 0.05
    assert not result.passed
    assert result.details["mean_by_table"][TRACK] == pytest.approx(0.05)
    assert mv.l4_track_is_centered_on_zero([shifted], 0.05 + 1e-9).passed
    # No track, or a gapped one, is not a centered track.
    assert not mv.l4_track_is_centered_on_zero([], 0.01).passed
    gapped = _track_summary(_record(mv.OCCUPANCY, occupancy=None))
    assert gapped.mean is None
    assert not mv.l4_track_is_centered_on_zero([gapped], 0.01).passed


def test_fragment_span_is_constant_names_another_span_and_the_stated_range() -> None:
    ok = mv.l4_fragment_span_is_constant([_fragment_summary()], 146, (140, 170))
    assert ok.passed
    assert ok.details["spans_by_table"] == {REPLICATE: [146]}
    blocks = _blocks()
    blocks[1]["ends"] = [153, 750]
    other = mv.l4_fragment_span_is_constant(
        [_fragment_summary(_record(mv.FRAGMENTS, fragments=blocks))], 146, (140, 170)
    )
    assert not other.passed
    assert other.details["spans_by_table"] == {REPLICATE: [146, 150]}
    # The pinned span must itself lie in the range the release states.
    assert not mv.l4_fragment_span_is_constant(
        [_fragment_summary()], 146, (150, 170)
    ).passed
    assert not mv.l4_fragment_span_is_constant([], 146, (140, 170)).passed


# --------------------------------------------------------------------------- #
# The whole gate on hand-built records
# --------------------------------------------------------------------------- #
def test_the_gate_needs_the_bounds_of_its_leaf() -> None:
    common: dict[str, Any] = {
        "dataset_name": "x",
        "provenance": PROVENANCE,
        "expected_count": 0,
        "expected_rows": {},
        "released": _lookup(),
    }
    with pytest.raises(ValueError, match="max_abs_track_mean"):
        mv.verify_mnase_nucleosome_records([], leaf=mv.OCCUPANCY, **common)
    with pytest.raises(ValueError, match="expected_span_bp"):
        mv.verify_mnase_nucleosome_records([], leaf=mv.FRAGMENTS, **common)


# --------------------------------------------------------------------------- #
# End to end: slice stores built by the loader, verified through the runner entry
# --------------------------------------------------------------------------- #
OCCUPANCY_SPEC = "mnase_nucleosome_occupancy_kaplan2009"
FRAGMENT_SPEC = "mnase_mapped_fragment_kaplan2009"


def _build_slices(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Stage the 19 slice tables in a mirror under ``data_root``, build both stores."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = k.raw_mirror_dir(str(data_root))
    (mirror / "geo").mkdir(parents=True)
    files: list[ArtifactRecord] = []
    staged: dict[str, list[k.ReleasedTable]] = {"replicates": [], "tracks": []}
    for kind, tables, text, n_rows in (
        ("replicates", k.RELEASED_REPLICATES, FRAGMENT_TEXT, 4),
        ("tracks", k.RELEASED_TRACKS, TRACK_TEXT, 6),
    ):
        for table in tables:
            data = _gz(mirror / table.relpath, text).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            staged[kind].append(
                table.model_copy(
                    update={"sha256": digest, "n_rows": n_rows, "n_bytes": len(data)}
                )
            )
            files.append(
                ArtifactRecord(
                    path=table.relpath,
                    role="raw_data",
                    bytes=len(data),
                    sha256=digest,
                    source="test slice",
                )
            )
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=k.CITATION_KEY,
            doi=k.PAPER_DOI,
            title=k.PAPER_TITLE,
            files=files,
        ).model_dump_json()
    )
    monkeypatch.setattr(k, "RELEASED_REPLICATES", tuple(staged["replicates"]))
    monkeypatch.setattr(k, "RELEASED_TRACKS", tuple(staged["tracks"]))
    tracks = data_root / "data/torchcell" / OCCUPANCY_SPEC
    replicates = data_root / "data/torchcell" / FRAGMENT_SPEC
    k.MnaseNucleosomeOccupancyKaplan2009Dataset(root=str(tracks))
    k.MnaseMappedFragmentKaplan2009Dataset(root=str(replicates))
    return str(tracks), str(replicates)


def _slice_specs(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> None:
    for name, tables, n_rows in (
        (OCCUPANCY_SPEC, k.RELEASED_TRACKS, 6),
        (FRAGMENT_SPEC, k.RELEASED_REPLICATES, 4),
    ):
        spec = dict(runners.MNASE_NUCLEOSOME_DATASETS[name])
        spec.update(
            expected_rows={table.relpath: n_rows for table in tables}, **overrides
        )
        monkeypatch.setitem(runners.MNASE_NUCLEOSOME_DATASETS, name, spec)


def test_the_slice_stores_pass_every_level_through_verify_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracks, replicates = _build_slices(tmp_path, monkeypatch)
    _slice_specs(monkeypatch)
    report = k.verify_build(tracks, data_root=str(tmp_path))
    assert report.dataset_name == "MnaseNucleosomeOccupancyKaplan2009Dataset"
    # No library mirror under tmp_path, so the quote audits are not run here.
    assert [(result.level, result.name) for result in report.results] == [
        (Level.L0, "structural"),
        (Level.L1, "count"),
        (Level.L1, "one_record_per_released_table"),
        (Level.L1, "row_count"),
        (Level.L1, "provenance_gaps"),
        (Level.L2, "value_fidelity"),
        (Level.L2, "released_rows"),
        (Level.L3, "table_is_described"),
        (Level.L3, "reference_is_gapped"),
        (Level.L3, "runs_are_maximal_and_ascending"),
        (Level.L4, "track_is_centered_on_zero"),
    ]
    assert [result.name for result in report.results if not result.passed] == []
    assert report.passed
    by_name = {result.name: result for result in report.results}
    assert by_name["structural"].details["n_records"] == 4
    assert by_name["released_rows"].details["n_compared"] == 24
    assert by_name["runs_are_maximal_and_ascending"].details["n_runs"] == {
        table.relpath: 3 for table in k.RELEASED_TRACKS
    }

    report = k.verify_build(replicates, data_root=str(tmp_path))
    assert report.dataset_name == "MnaseMappedFragmentKaplan2009Dataset"
    assert [(result.level, result.name) for result in report.results] == [
        (Level.L0, "structural"),
        (Level.L1, "count"),
        (Level.L1, "one_record_per_released_table"),
        (Level.L1, "row_count"),
        (Level.L1, "provenance_gaps"),
        (Level.L2, "value_fidelity"),
        (Level.L2, "released_rows"),
        (Level.L3, "table_is_described"),
        (Level.L3, "reference_is_gapped"),
        (Level.L4, "fragment_span_is_constant"),
    ]
    assert [result.name for result in report.results if not result.passed] == []
    assert report.passed
    by_name = {result.name: result for result in report.results}
    assert by_name["structural"].details["n_records"] == 15
    assert by_name["released_rows"].details["n_compared"] == 60
    assert by_name["row_count"].details["n_rows"] == 60


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a Kaplan 2009 store"):
        k.verify_build(str(tmp_path / "data/torchcell/other"), data_root=str(tmp_path))


def test_run_mnase_nucleosome_writes_the_reports_and_fails_on_a_wrong_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tracks, replicates = _build_slices(tmp_path, monkeypatch)
    _slice_specs(monkeypatch)
    assert runners.run_mnase_nucleosome(str(tmp_path)) is True
    for root in (tracks, replicates):
        assert Path(root, "preprocess", "verification_report.json").is_file()
    assert capsys.readouterr().out.count("wrote") == 2
    _slice_specs(monkeypatch, expected_count=2)
    assert runners.run_mnase_nucleosome(str(tmp_path)) is False


def test_the_registry_pins_the_released_row_counts_of_the_loader() -> None:
    """The family's oracles are the loader's pinned tables, table for table."""
    tracks = runners.MNASE_NUCLEOSOME_DATASETS[OCCUPANCY_SPEC]
    replicates = runners.MNASE_NUCLEOSOME_DATASETS[FRAGMENT_SPEC]
    assert tracks["expected_rows"] == {t.relpath: t.n_rows for t in k.RELEASED_TRACKS}
    assert replicates["expected_rows"] == {
        t.relpath: t.n_rows for t in k.RELEASED_REPLICATES
    }
    assert (tracks["expected_count"], replicates["expected_count"]) == (4, 15)
    assert sum(tracks["expected_rows"].values()) == 43199162
    assert sum(replicates["expected_rows"].values()) == 32950627
    assert tracks["provenance"].sha256 == k.RELEASED_TRACKS[0].sha256
    assert replicates["provenance"].sha256 == k.RELEASED_REPLICATES[0].sha256
    assert (tracks["leaf"], replicates["leaf"]) == (mv.OCCUPANCY, mv.FRAGMENTS)


def test_the_quote_audits_run_when_the_library_is_present() -> None:
    import os

    from dotenv import load_dotenv

    load_dotenv()
    library = Path(os.environ.get("DATA_ROOT", "")) / "torchcell-library"
    if not (library / k.CITATION_KEY).is_dir():
        pytest.skip("the library mirror is not on this machine")
    report = mv.verify_mnase_nucleosome_records(
        [_record(mv.OCCUPANCY)],
        leaf=mv.OCCUPANCY,
        dataset_name="x",
        provenance=PROVENANCE,
        expected_count=1,
        expected_rows={TRACK: 6},
        released=_lookup(track=_released_track()),
        max_abs_track_mean=0.01,
        sourced_values=list(k.SOURCED_VALUES.values()),
        library_root=library,
    )
    audits = [r for r in report.results if r.name == "provenance_audit"]
    assert len(audits) == len(k.SOURCED_VALUES)
    assert all(result.passed for result in audits)
