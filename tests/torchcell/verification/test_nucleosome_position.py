# tests/torchcell/verification/test_nucleosome_position.py
# [[tests.torchcell.verification.test_nucleosome_position]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_nucleosome_position.py
"""The nucleosome-position verifier's levels, each on the map it is about.

A record is a whole released map, so the levels that matter are about the call list
against the release: every row present, in order, column for column, and the paper's
own statements about the two maps read back from the calls. Each level is run on
hand-built records so a failure names the rule; the end-to-end run is over a slice
store built by the Brogaard 2012 loader, through the runner entry the build calls.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from torchcell.datasets.scerevisiae import brogaard2012 as b
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification import nucleosome_position as npv
from torchcell.verification import runners
from torchcell.verification.report import Level, Provenance

UNIQUE_ROWS: list[npv.ReleasedRow] = [
    ("chrI", 72, 1.06, 0.599),
    ("chrI", 371, 4.26, 1.331),
    ("chrII", 100, 2.10, 2.442),
]
REDUNDANT_ROWS: list[npv.ReleasedRow] = [
    ("chrI", 72, 1.06, 0.599),
    ("chrI", 83, 0.96, 0.505),
    ("chrI", 371, 4.26, 1.331),
    ("chrII", 100, 2.10, 2.442),
    ("chrII", 101, 0.50, 0.400),
]
PROVENANCE = Provenance(
    source_uri="test", citation_key=b.CITATION_KEY, sha256="0" * 64, method="test"
)


def _calls(rows: list[npv.ReleasedRow]) -> list[dict[str, Any]]:
    return [
        {
            "chromosome": chromosome,
            "start": position,
            "end": None,
            "strand": None,
            "ncp_score": score,
            "ncp_score_noise_ratio": ratio,
        }
        for chromosome, position, score, ratio in rows
    ]


#: The released table of each kind in the unit-test records (the PMC deposit's).
TABLE = {"unique": "si/si5.txt", "redundant": "si/si4.txt"}
U, R = TABLE["unique"], TABLE["redundant"]


def _record(kind: str, rows: list[npv.ReleasedRow], **phenotype: Any) -> dict[str, Any]:
    """One record shaped like a stored one, with the phenotype fields overridden."""
    base: dict[str, Any] = {
        "map_kind": kind,
        "genome_build": {"name": "UCSC SAC2", "coordinate_convention": None},
        "nucleosomes": _calls(rows),
        "call_ref": {"tier": "raw", "path": TABLE[kind]},
        "n_samples": 6,
        "provenance_gaps": [],
    }
    environment: dict[str, Any] = {"growth_phase": "exponential"}
    environment.update(phenotype.pop("environment", {}))
    base.update(phenotype)
    return {
        "experiment": {"phenotype": base, "environment": environment},
        "reference": {
            "phenotype_reference": {
                "map_kind": kind,
                "nucleosomes": None,
                "provenance_gaps": [
                    {"field": "nucleosomes", "reason": "not_applicable"}
                ],
            }
        },
    }


def _records() -> list[dict[str, Any]]:
    return [_record("unique", UNIQUE_ROWS), _record("redundant", REDUNDANT_ROWS)]


def test_read_released_rows_keeps_file_order_and_types(tmp_path: Path) -> None:
    table = tmp_path / "si5.txt"
    table.write_text("chrI\t72\t1.06\t0.599\nchrI 371  4.26 1.331\n")
    assert npv.read_released_rows(table) == UNIQUE_ROWS[:2]


def test_one_record_per_released_table_names_a_table_stored_twice() -> None:
    held = npv.l1_one_record_per_released_table(_records())
    assert held.passed and held.message == "2 records over 2 released tables"
    # A second deposit of the same map kind is its own table, and passes.
    other = _record("unique", UNIQUE_ROWS, call_ref={"path": "si/si7.txt"})
    assert npv.l1_one_record_per_released_table([*_records(), other]).passed
    twice = npv.l1_one_record_per_released_table([*_records(), _record("unique", [])])
    assert not twice.passed
    assert twice.details == {"tables": {U: 2, R: 1}, "repeated": [U], "unnamed": 0}
    unnamed = npv.l1_one_record_per_released_table(
        [_record("unique", UNIQUE_ROWS, call_ref=None)]
    )
    assert not unnamed.passed and unnamed.details["unnamed"] == 1


def test_call_count_is_per_map_against_the_released_row_counts() -> None:
    held = npv.l1_call_count(_records(), {U: 3, R: 5})
    assert held.passed and held.details["n_calls"] == 8
    short = npv.l1_call_count(_records(), {U: 4, R: 5})
    assert not short.passed
    assert short.message == (
        "stored {'si/si5.txt': 3, 'si/si4.txt': 5}, "
        "released {'si/si5.txt': 4, 'si/si4.txt': 5}"
    )


def test_released_calls_passes_only_on_the_release_row_for_row() -> None:
    released = {U: UNIQUE_ROWS, R: REDUNDANT_ROWS}
    held = npv.l2_released_calls(_records(), released)
    assert held.passed
    assert held.details == {"n_compared": 8, "n_mismatched": 0, "problems": []}


def test_released_calls_names_a_changed_score_a_swap_and_a_dropped_row() -> None:
    released = {U: UNIQUE_ROWS, R: REDUNDANT_ROWS}
    changed = [("chrI", 72, 1.07, 0.599), *UNIQUE_ROWS[1:]]
    result = npv.l2_released_calls(
        [_record("unique", changed), _record("redundant", REDUNDANT_ROWS)], released
    )
    assert not result.passed
    assert result.details["problems"] == [
        {
            "table": U,
            "index": 0,
            "stored": ["chrI", 72, 1.07, 0.599],
            "released": ["chrI", 72, 1.06, 0.599],
        }
    ]
    swapped = [UNIQUE_ROWS[1], UNIQUE_ROWS[0], UNIQUE_ROWS[2]]
    result = npv.l2_released_calls(
        [_record("unique", swapped), _record("redundant", REDUNDANT_ROWS)], released
    )
    assert result.details["n_mismatched"] == 2
    dropped = npv.l2_released_calls(
        [_record("unique", UNIQUE_ROWS[:2]), _record("redundant", REDUNDANT_ROWS)],
        released,
    )
    assert not dropped.passed
    assert dropped.details["problems"] == [
        {"table": U, "why": "2 stored calls, 3 released rows"}
    ]


def test_released_calls_refuses_a_map_on_one_side_only() -> None:
    result = npv.l2_released_calls(
        [_record("unique", UNIQUE_ROWS)], {R: REDUNDANT_ROWS, U: UNIQUE_ROWS}
    )
    assert result.details["problems"] == [
        {"table": R, "why": "the release has this table and the store does not"}
    ]
    result = npv.l2_released_calls(_records(), {U: UNIQUE_ROWS})
    assert result.details["problems"] == [
        {"table": R, "why": "the store has this table and the release does not"}
    ]


def test_map_is_described_names_the_unset_fields() -> None:
    assert npv.l3_map_is_described(_records()).passed
    result = npv.l3_map_is_described(
        [
            _record(
                "unique",
                UNIQUE_ROWS,
                n_samples=None,
                genome_build=None,
                environment={"growth_phase": None},
            )
        ]
    )
    assert not result.passed
    assert result.details == {
        "genome_builds": {"": 1},
        "missing": [
            {
                "table": U,
                "unset": ["n_samples", "genome_build", "environment.growth_phase"],
            }
        ],
    }


def test_reference_map_is_gapped_refuses_calls_and_a_silent_none() -> None:
    assert npv.l3_reference_map_is_gapped(_records()).passed
    with_calls = _record("unique", UNIQUE_ROWS)
    with_calls["reference"]["phenotype_reference"]["nucleosomes"] = _calls(UNIQUE_ROWS)
    silent = _record("redundant", REDUNDANT_ROWS)
    silent["reference"]["phenotype_reference"]["provenance_gaps"] = []
    result = npv.l3_reference_map_is_gapped([with_calls, silent])
    assert not result.passed
    assert result.details["problems"] == [
        {"map_kind": "unique", "why": "reference has calls"},
        {"map_kind": "redundant", "why": "no typed gap"},
    ]


def test_calls_ascend_within_chromosome_names_a_split_block_and_a_descent() -> None:
    held = npv.l3_calls_ascend_within_chromosome(_records())
    assert held.passed
    assert held.details["n_chromosomes"] == {U: 2, R: 2}
    split = [UNIQUE_ROWS[0], UNIQUE_ROWS[2], UNIQUE_ROWS[1]]
    result = npv.l3_calls_ascend_within_chromosome([_record("unique", split)])
    assert result.details["problems"] == [
        {"table": U, "why": "a chromosome is not contiguous"}
    ]
    descending = [UNIQUE_ROWS[1], UNIQUE_ROWS[0]]
    result = npv.l3_calls_ascend_within_chromosome([_record("unique", descending)])
    assert result.details["problems"] == [{"table": U, "why": "1 calls do not ascend"}]


def test_unique_map_neighbor_spacing_reports_the_closest_pair() -> None:
    held = npv.l4_unique_map_neighbor_spacing(_records(), 107)
    assert held.passed and held.level is Level.L4
    assert held.details == {
        "closest_bp": 299,
        "closest_bp_by_table": {U: 299},
        "min_spacing_bp": 107,
        "n_neighbor_pairs": 1,
        "n_below_bound": 0,
    }
    tight = npv.l4_unique_map_neighbor_spacing(_records(), 300)
    assert not tight.passed and tight.details["n_below_bound"] == 1
    # A store with no unique map has no spacing to state, which is a failure.
    assert not npv.l4_unique_map_neighbor_spacing([_records()[1]], 107).passed


def test_redundant_map_ratio_threshold_reports_the_smallest_ratio() -> None:
    held = npv.l4_redundant_map_ratio_threshold(_records(), 0.40)
    assert held.passed
    assert held.details == {
        "smallest_ratio": 0.4,
        "smallest_ratio_by_table": {R: 0.4},
        "min_ratio": 0.4,
        "n_calls": 5,
        "n_below_threshold": 0,
    }
    below = npv.l4_redundant_map_ratio_threshold(_records(), 0.51)
    assert not below.passed and below.details["n_below_threshold"] == 2
    assert not npv.l4_redundant_map_ratio_threshold([_records()[0]], 0.40).passed


def test_unique_map_is_in_redundant_map_counts_rows_printed_alike() -> None:
    held = npv.l4_unique_map_is_in_redundant_map(_records(), {U: (R, 3)})
    assert held.passed
    assert held.details == {
        "observed": {U: {"redundant_table": R, "n_shared": 3, "n_unique": 3}},
        "expected_shared": {U: {"redundant_table": R, "n_shared": 3}},
    }
    assert held.message == (
        "3 of 3 calls of si/si5.txt are printed alike in si/si4.txt (expected 3)"
    )
    rescored = [("chrI", 72, 9.99, 0.599), *UNIQUE_ROWS[1:]]
    result = npv.l4_unique_map_is_in_redundant_map(
        [_record("unique", rescored), _records()[1]], {U: (R, 3)}
    )
    assert not result.passed
    assert result.details["observed"][U]["n_shared"] == 2
    # No pairing to check is a failure, not a vacuous pass.
    assert not npv.l4_unique_map_is_in_redundant_map(_records(), {}).passed


# --------------------------------------------------------------------------- #
# End to end: a slice store built by the loader, verified through the runner entry
# --------------------------------------------------------------------------- #
UNIQUE_TEXT = "chrI\t72\t1.06\t0.599\nchrI\t371\t4.26\t1.331\nchrII\t100\t2.10\t2.442\n"
REDUNDANT_TEXT = (
    "chrI\t72\t1.06\t0.599\nchrI\t83\t0.96\t0.505\nchrI\t371\t4.26\t1.331\n"
    "chrII\t100\t2.10\t2.442\nchrII\t101\t0.50\t0.400\n"
)
SPEC_NAME = "nucleosome_position_brogaard2012"


def _build_slice(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Stage the four slice tables in a mirror under ``data_root`` and build the store.

    The version of record's slices repeat the author manuscript's, so each pair of a
    unique and a redundant table shares all three unique rows.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = b.raw_mirror_dir(str(data_root))
    staged: list[b.ReleasedMap] = []
    files: list[ArtifactRecord] = []
    for released, text in (
        (b.UNIQUE_MAP, UNIQUE_TEXT),
        (b.REDUNDANT_MAP, REDUNDANT_TEXT),
        (b.VOR_UNIQUE_MAP, UNIQUE_TEXT),
        (b.VOR_REDUNDANT_MAP, REDUNDANT_TEXT),
    ):
        dest = mirror / released.relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        staged.append(
            released.model_copy(
                update={"sha256": digest, "n_rows": len(text.splitlines())}
            )
        )
        files.append(
            ArtifactRecord(
                path=released.relpath,
                role="si_data",
                bytes=len(text),
                sha256=digest,
                source="test slice",
            )
        )
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=b.CITATION_KEY,
            doi=b.PAPER_DOI,
            title=b.PAPER_TITLE,
            files=files,
        ).model_dump_json()
    )
    monkeypatch.setattr(b, "RELEASED_MAPS", tuple(staged))
    root = data_root / "data/torchcell" / SPEC_NAME
    b.NucleosomePositionBrogaard2012Dataset(root=str(root))
    return str(root)


def _slice_spec(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> None:
    spec = dict(runners.NUCLEOSOME_POSITION_DATASETS[SPEC_NAME])
    spec.update(
        expected_calls={U: 3, R: 5, "si/si7.txt": 3, "si/si8.txt": 5},
        expected_shared={U: (R, 3), "si/si7.txt": ("si/si8.txt", 3)},
        **overrides,
    )
    monkeypatch.setitem(runners.NUCLEOSOME_POSITION_DATASETS, SPEC_NAME, spec)


def test_a_slice_store_passes_every_level_through_verify_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_slice(tmp_path, monkeypatch)
    _slice_spec(monkeypatch)
    report = b.verify_build(root, data_root=str(tmp_path))
    assert report.dataset_name == "NucleosomePositionBrogaard2012Dataset"
    # No library mirror under tmp_path, so the quote audits are not run here.
    assert [(result.level, result.name) for result in report.results] == [
        (Level.L0, "structural"),
        (Level.L1, "count"),
        (Level.L1, "one_record_per_released_table"),
        (Level.L1, "call_count"),
        (Level.L1, "provenance_gaps"),
        (Level.L2, "value_fidelity"),
        (Level.L2, "released_calls"),
        (Level.L3, "map_is_described"),
        (Level.L3, "reference_map_is_gapped"),
        (Level.L3, "calls_ascend_within_chromosome"),
        (Level.L4, "unique_map_neighbor_spacing"),
        (Level.L4, "redundant_map_ratio_threshold"),
        (Level.L4, "unique_map_is_in_redundant_map"),
    ]
    assert [result.name for result in report.results if not result.passed] == []
    assert report.passed
    by_name = {result.name: result for result in report.results}
    assert by_name["value_fidelity"].details["n_values"] == 32
    assert by_name["released_calls"].details["n_compared"] == 16
    assert by_name["one_record_per_released_table"].details["tables"] == {
        U: 1,
        R: 1,
        "si/si7.txt": 1,
        "si/si8.txt": 1,
    }


def test_run_nucleosome_position_writes_the_report_and_fails_on_a_wrong_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _build_slice(tmp_path, monkeypatch)
    _slice_spec(monkeypatch)
    assert runners.run_nucleosome_position(str(tmp_path)) is True
    assert Path(root, "preprocess", "verification_report.json").is_file()
    assert "wrote" in capsys.readouterr().out
    _slice_spec(monkeypatch, expected_count=2)
    assert runners.run_nucleosome_position(str(tmp_path)) is False


def test_the_quote_audits_run_when_the_library_is_present() -> None:
    import os

    from dotenv import load_dotenv

    load_dotenv()
    library = Path(os.environ.get("DATA_ROOT", ""), "torchcell-library")
    if not (library / b.CITATION_KEY / b.SI_MD).is_file():
        pytest.skip("library mirror not available")
    report = npv.verify_nucleosome_position_records(
        _records(),
        dataset_name="slice",
        provenance=PROVENANCE,
        expected_count=2,
        expected_calls={U: 3, R: 5},
        released={U: UNIQUE_ROWS, R: REDUNDANT_ROWS},
        unique_min_spacing_bp=107,
        redundant_min_ratio=0.40,
        expected_shared={U: (R, 3)},
        sourced_values=list(b.SOURCED_VALUES.values()),
        library_root=library,
    )
    audits = [result for result in report.results if result.name == "provenance_audit"]
    assert len(audits) == len(b.SOURCED_VALUES)
    assert all(result.passed for result in audits)
