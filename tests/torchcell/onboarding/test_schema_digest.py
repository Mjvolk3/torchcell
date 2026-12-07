# tests/torchcell/onboarding/test_schema_digest.py
# [[tests.torchcell.onboarding.test_schema_digest]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_schema_digest.py
"""The open pull requests' schema-change digest, read through a fake ``gh``."""

import json

import pytest

from torchcell.onboarding.schema_digest import (
    OpenRecord,
    digest,
    open_schema_records,
    open_schema_texts,
)

PRS = [
    {"number": 1309, "headRefName": "feat/scerevisiae-crook2016"},
    {"number": 1307, "headRefName": "feat/scerevisiae-mukherjee2021"},
    {"number": 1400, "headRefName": "feat/mineru-backfill"},
    {"number": 1388, "headRefName": "feat/scerevisiae-newman2006"},
]
FILES = {
    "1309": "torchcell/datasets/scerevisiae/crook2016.py\n"
    "database/schema_changes/2026-12-05-rnai-knockdown.json\n",
    "1307": "database/schema_changes/2026-12-04-od-measurements.json\n"
    "database/schema_changes/grandfathered.json\n",
    "1388": "torchcell/datasets/scerevisiae/newman2006.py\n",
}
RECORDS = {
    "database/schema_changes/2026-12-05-rnai-knockdown.json": {
        "slug": "rnai-knockdown",
        "pr": 1309,
        "author_kind": "agent",
        "symbols": [
            {
                "symbol": "ReleasedKind",
                "status": "modified",
                "kinds": ["enum_member_added"],
                "fingerprint_before": "a",
                "fingerprint_after": "b",
                "impact": "stale",
                "reasons": ["added member/const 'rnai_knockdown'"],
            }
        ],
    },
    "database/schema_changes/2026-12-04-od-measurements.json": {
        "slug": "od-measurements",
        "pr": 1307,
        "symbols": [
            {
                "symbol": "MeasurementType",
                "status": "modified",
                "kinds": ["enum_member_added"],
                "reasons": [
                    "added member/const 'od600'",
                    "added member/const 'od600_lag'",
                ],
            },
            {
                "symbol": "GrowthCurvePhenotype",
                "status": "added",
                "kinds": ["additive_leaf"],
                "reasons": ["new symbol"],
            },
        ],
    },
}


class FakeGh:
    """Answers the three ``gh`` calls the digest makes, and records them."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str]) -> str:
        """The canned output of one ``gh`` call."""
        self.calls.append(args)
        if args[:2] == ["pr", "list"]:
            return json.dumps(PRS)
        if args[:2] == ["pr", "diff"]:
            return FILES[args[2]]
        if args[0] == "api":
            path, ref = args[-1].split("/contents/")[1].split("?ref=")
            assert ref.startswith("feat/scerevisiae-")
            return json.dumps(RECORDS[path])
        raise AssertionError(f"unexpected gh call {args}")


def test_records_of_open_dataset_prs_are_read_in_pr_order() -> None:
    gh = FakeGh()
    records = open_schema_records(gh)
    assert [(r.pr, r.slug) for r in records] == [
        (1307, "od-measurements"),
        (1309, "rnai-knockdown"),
    ]
    # the non-dataset branch is never diffed; grandfathered.json is not a record
    assert [c[2] for c in gh.calls if c[:2] == ["pr", "diff"]] == [
        "1307",
        "1309",
        "1388",
    ]
    api = [c for c in gh.calls if c[0] == "api"]
    assert [c[-1] for c in api] == [
        "repos/{owner}/{repo}/contents/database/schema_changes/"
        "2026-12-04-od-measurements.json?ref=feat/scerevisiae-mukherjee2021",
        "repos/{owner}/{repo}/contents/database/schema_changes/"
        "2026-12-05-rnai-knockdown.json?ref=feat/scerevisiae-crook2016",
    ]
    assert api[0][1:3] == ["-H", "Accept: application/vnd.github.raw+json"]


def test_digest_is_one_line_per_symbol_and_leaves_out_the_own_branch() -> None:
    records = open_schema_records(FakeGh())
    assert digest(records, exclude_branch="feat/scerevisiae-xiao2014") == (
        "- MeasurementType +od600, +od600_lag (enum_member_added): #1307\n"
        "- GrowthCurvePhenotype (additive_leaf): #1307\n"
        "- ReleasedKind +rnai_knockdown (enum_member_added): #1309"
    )
    assert digest(records, exclude_branch="feat/scerevisiae-crook2016") == (
        "- MeasurementType +od600, +od600_lag (enum_member_added): #1307\n"
        "- GrowthCurvePhenotype (additive_leaf): #1307"
    )
    assert digest([], exclude_branch="feat/scerevisiae-xiao2014") == ""


def test_a_record_missing_a_field_the_digest_needs_is_refused() -> None:
    with pytest.raises(ValueError, match="symbols"):
        OpenRecord.model_validate({"pr": 1, "branch": "b", "slug": "s"})


def test_schema_texts_are_read_for_open_dataset_prs_that_change_schema() -> None:
    files = {
        "1309": "torchcell/datamodels/schema.py\ntorchcell/datasets/x.py\n",
        "1307": "database/schema_changes/2026-12-04-od-measurements.json\n",
        "1388": "torchcell/datamodels/schema.py\n",
    }
    calls: list[list[str]] = []

    def gh(args: list[str]) -> str:
        calls.append(args)
        if args[:2] == ["pr", "list"]:
            return json.dumps(PRS)
        if args[:2] == ["pr", "diff"]:
            return files[args[2]]
        return f"# schema at {args[-1].split('?ref=')[1]}\n"

    found = open_schema_texts(gh)
    # in pull request order; a record alone (#1307) and a non-dataset branch are not read
    assert [(o.pr, o.branch, o.text) for o in found] == [
        (
            1309,
            "feat/scerevisiae-crook2016",
            "# schema at feat/scerevisiae-crook2016\n",
        ),
        (
            1388,
            "feat/scerevisiae-newman2006",
            "# schema at feat/scerevisiae-newman2006\n",
        ),
    ]
    api = [c for c in calls if c[0] == "api"]
    assert [c[-1] for c in api] == [
        "repos/{owner}/{repo}/contents/torchcell/datamodels/schema.py"
        "?ref=feat/scerevisiae-crook2016",
        "repos/{owner}/{repo}/contents/torchcell/datamodels/schema.py"
        "?ref=feat/scerevisiae-newman2006",
    ]
