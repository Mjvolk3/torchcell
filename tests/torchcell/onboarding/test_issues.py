# tests/torchcell/onboarding/test_issues.py
# [[tests.torchcell.onboarding.test_issues]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_issues.py
"""Tracking issues: the status a run maps to, and what is sent to GitHub."""

import json
from pathlib import Path

import pytest

from torchcell.literature.capture_si import SiOutcome
from torchcell.onboarding.issues import ensure_labels, label, status_of, sync_issue
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    StageOutcome,
    StageStatus,
    StatusTag,
    SupplementRecord,
    load_run,
)


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


def run_at(stage: StageName | None) -> CandidateRun:
    """A run whose stages before ``stage`` have passed."""
    run = CandidateRun(
        candidate=Candidate(slug="bao2018", row_name="Bao 2018 (CHAnGE)", doi="d"),
        worktree="/w",
    )
    for name in StageName:
        if name is stage:
            break
        run.stages[name].status = StageStatus.passed
    return run


def blocked_at_gate() -> CandidateRun:
    run = run_at(StageName.gate)
    run.stages[StageName.gate].status = StageStatus.blocked
    run.stages[StageName.gate].cost_usd = 0.31
    run.stages[StageName.gate].outcome = StageOutcome(
        status="blocked",
        summary="SI is not in the mirror.",
        blockers=["Supplementary Tables 1-6 are behind nature.com (403)."],
        blocker_tags=[StatusTag.needs_manual_download],
    )
    return run


class Gh:
    """Records every gh call and answers the ones that return data."""

    def __init__(self, existing: list[dict[str, object]]):
        """Start with the issues GitHub already holds."""
        self.existing = existing
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str]) -> str:
        """Answer one call."""
        self.calls.append(args)
        if args[:2] == ["issue", "list"]:
            return json.dumps(self.existing)
        if args[:2] == ["issue", "create"]:
            return "https://github.com/o/r/issues/77\n"
        return ""


def test_a_blocked_stage_reports_its_tags_and_what_it_needs() -> None:
    status = status_of(blocked_at_gate())
    assert status.tags == [StatusTag.needs_manual_download]
    assert status.body.splitlines()[:3] == [
        "**Status:** needs-manual-download",
        "**Stage:** gate (blocked)",
        "**Pipeline cost so far:** $0.31",
    ]
    assert "- Supplementary Tables 1-6 are behind nature.com (403)." in status.body


def test_a_blocked_stage_without_tags_is_an_owner_decision() -> None:
    run = blocked_at_gate()
    outcome = run.stages[StageName.gate].outcome
    assert outcome is not None
    outcome.blocker_tags = []
    assert status_of(run).tags == [StatusTag.needs_owner_decision]


def test_ci_states_decide_between_failing_ready_and_in_progress() -> None:
    run = run_at(StageName.ci)
    run.stages[StageName.pr].check_message = "PR #1300"
    assert status_of(run, ["SUCCESS", "FAILURE"]).tags == [StatusTag.ci_failing]
    assert status_of(run, ["SUCCESS", "SKIPPED"]).tags == [StatusTag.ready_for_review]
    assert status_of(run, ["SUCCESS", "PENDING"]).tags == [StatusTag.in_progress]
    assert "**Pull request:** #1300" in status_of(run, ["SUCCESS"]).body


def test_fewer_stored_than_released_adds_the_held_out_tag() -> None:
    run = run_at(StageName.ci)
    run.stages[StageName.build].outcome = StageOutcome(
        status="done", summary="built", records_released=3549, records_stored=3181
    )
    status = status_of(run, ["SUCCESS"])
    assert status.tags == [StatusTag.ready_for_review, StatusTag.records_held_out]
    assert "**Records:** released 3549, stored 3181" in status.body


def test_a_manual_supplement_tags_the_issue_while_the_gate_goes_on() -> None:
    run = run_at(StageName.gate)
    url = "https://onlinelibrary.wiley.com/doi/full/10.1002/yea.3927"
    run.supplements = SupplementRecord(
        outcome=SiOutcome.MANUAL,
        mirror_dir="/lib/brettner2024",
        captured_at="2026-12-04T00:00:00+00:00",
        manual_url=url,
    )
    status = status_of(run)
    assert status.tags == [StatusTag.in_progress, StatusTag.needs_manual_download]
    assert (
        f"**Supplementary files:** NOT fetched by script: a person downloads it "
        f"from {url} into `/lib/brettner2024/si/` (needs-manual-download)."
    ) in status.body.splitlines()
    # a gate that blocks on the same file does not list the tag twice
    blocked = blocked_at_gate()
    blocked.supplements = run.supplements
    assert status_of(blocked).tags == [StatusTag.needs_manual_download]
    run.supplements = run.supplements.model_copy(update={"outcome": SiOutcome.PRESENT})
    assert status_of(run).tags == [StatusTag.in_progress]


def test_first_sync_creates_the_issue_and_a_repeat_sends_nothing() -> None:
    run = blocked_at_gate()
    status = status_of(run)
    gh = Gh(existing=[])
    assert sync_issue(run, status, gh) == "created #77"
    create = gh.calls[1]
    assert create[:4] == ["issue", "create", "--title", "Onboarding: Bao 2018 (CHAnGE)"]
    assert create[-1] == "onboarding,onboarding:needs-manual-download"
    assert gh.calls[2] == ["issue", "comment", "77", "--body", status.body]
    assert load_run("bao2018").issue == 77
    assert sync_issue(run, status, gh) == "unchanged"
    assert len(gh.calls) == 3


def test_a_changed_status_swaps_labels_on_the_existing_issue() -> None:
    run = blocked_at_gate()
    gh = Gh(existing=[{"number": 12, "title": "Onboarding: Bao 2018 (CHAnGE)"}])
    run.issue_status = "an older status"
    assert sync_issue(run, status_of(run), gh) == "updated #12"
    edit = gh.calls[1]
    assert edit[:3] == ["issue", "edit", "12"]
    assert edit[4] == "onboarding,onboarding:needs-manual-download"
    removed = edit[6].split(",")
    assert label(StatusTag.needs_manual_download) not in removed
    assert label(StatusTag.ci_failing) in removed and len(removed) == len(StatusTag) - 1


def test_a_gate_blocked_on_several_gates_lists_each_once_in_one_comment() -> None:
    run = blocked_at_gate()
    outcome = run.stages[StageName.gate].outcome
    assert outcome is not None
    run.stages[StageName.gate].outcome = outcome.with_blockers(
        [
            "G2 fail: assembly_set: the row names 0 host(s) (none)",
            "G3 unmeasured: the manifests in ('library',) list nothing under si/",
        ],
        [StatusTag.needs_owner_decision, StatusTag.needs_manual_download],
    )
    status = status_of(run)
    assert status.tags == [
        StatusTag.needs_owner_decision,
        StatusTag.needs_manual_download,
    ]
    lines = status.body.splitlines()
    start = lines.index("**What it needs:**")
    assert lines[start + 1 : start + 4] == [
        "- G2 fail: assembly_set: the row names 0 host(s) (none)",
        "- G3 unmeasured: the manifests in ('library',) list nothing under si/",
        "- Supplementary Tables 1-6 are behind nature.com (403).",
    ]


def test_a_needs_reocr_block_gets_its_own_label_and_lists_the_lost_value() -> None:
    run = blocked_at_gate()
    outcome = run.stages[StageName.gate].outcome
    assert outcome is not None
    outcome.blocker_tags = [StatusTag.needs_reocr]
    outcome.blockers = ["si/si1.pdf page 5 prints nine CSM rows si/si1.md lost"]
    status = status_of(run)
    assert status.tags == [StatusTag.needs_reocr]
    assert label(StatusTag.needs_reocr) == "onboarding:needs-reocr"
    assert status.body.splitlines()[0] == "**Status:** needs-reocr"
    assert "- si/si1.pdf page 5 prints nine CSM rows si/si1.md lost" in status.body


def test_ensure_labels_creates_the_needs_reocr_label() -> None:
    gh = Gh([])
    ensure_labels(gh)
    created = [call[2] for call in gh.calls]
    assert "onboarding:needs-reocr" in created
    assert created == ["onboarding", *(label(t) for t in StatusTag)]


def test_a_gate_blocked_run_whose_host_stage_ran_says_what_that_stage_left() -> None:
    run = blocked_at_gate()
    host = run.stages[StageName.host]
    host.status = StageStatus.blocked
    host.outcome = StageOutcome(
        status="blocked",
        summary="s",
        blockers=["host W303: FASTA only, no public gene annotation"],
        blocker_tags=[StatusTag.needs_annotation],
    )
    lines = status_of(run).body.splitlines()
    assert lines[-2:] == [
        "**Host resolution (blocked):**",
        "- host W303: FASTA only, no public gene annotation",
    ]
    assert status_of(run).tags == [StatusTag.needs_manual_download]
    host.status = StageStatus.passed
    host.outcome = StageOutcome(status="done", summary="s")
    assert status_of(run).body.splitlines()[-2:] == [
        "**Host resolution (passed):**",
        "- every host the gate named now resolves",
    ]
    assert "**Host resolution" not in status_of(blocked_at_gate()).body
