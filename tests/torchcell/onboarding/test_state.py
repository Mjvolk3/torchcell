# tests/torchcell/onboarding/test_state.py
# [[tests.torchcell.onboarding.test_state]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_state.py
"""State records of the onboarding pipeline: naming, ordering, round trip."""

from pathlib import Path

import pytest

from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    StageOutcome,
    StageStatus,
    all_runs,
    load_run,
    save_run,
    slugify,
)


def make_run(slug: str = "albert2018") -> CandidateRun:
    candidate = Candidate(
        slug=slug, row_name="Albert 2018 (eQTL)", doi="10.7554/eLife.35471"
    )
    return CandidateRun(candidate=candidate, worktree="/wt")


def test_slugify_takes_the_name_before_the_parenthesis() -> None:
    assert slugify("Albert 2018 (eQTL in 1,012 segregants)") == "albert2018"
    assert (
        slugify("Nadal-Ribelles 2019 (sensitive yeast scRNA-seq)")
        == "nadalribelles2019"
    )


def test_branch_is_named_from_organism_and_slug() -> None:
    assert make_run().candidate.branch == "feat/scerevisiae-albert2018"


def test_next_stage_is_the_first_not_passed() -> None:
    run = make_run()
    assert run.next_stage() is StageName.mirror
    run.stages[StageName.mirror].status = StageStatus.passed
    run.stages[StageName.gate].status = StageStatus.blocked
    assert run.next_stage() is StageName.gate
    for record in run.stages.values():
        record.status = StageStatus.passed
    assert run.next_stage() is None


def test_dataset_classes_come_from_the_latest_stage_that_named_any() -> None:
    run = make_run()
    run.stages[StageName.loader].outcome = StageOutcome(
        status="done", summary="s", dataset_classes=["A"]
    )
    run.stages[StageName.build].outcome = StageOutcome(status="done", summary="s")
    assert run.dataset_classes() == ["A"]
    run.stages[StageName.build].outcome = StageOutcome(
        status="done", summary="s", dataset_classes=["A", "B"]
    )
    assert run.dataset_classes() == ["A", "B"]


def test_total_cost_sums_the_stages() -> None:
    run = make_run()
    run.stages[StageName.gate].cost_usd = 1.5
    run.stages[StageName.loader].cost_usd = 2.25
    assert run.total_cost_usd() == 3.75


def test_save_and_load_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = make_run()
    run.citation_key = "albertGenetics2018"
    run.stages[StageName.gate].session_id = "abc"
    path = save_run(run)
    assert path == tmp_path / "torchcell-onboarding" / "albert2018" / "state.json"
    assert load_run("albert2018") == run
    save_run(make_run("bloom2019"))
    assert [r.candidate.slug for r in all_runs()] == ["albert2018", "bloom2019"]


def test_slug_rejects_characters_a_branch_name_should_not_carry() -> None:
    with pytest.raises(ValueError):
        Candidate(slug="Albert 2018", row_name="r", doi="d")


def test_a_record_written_before_a_stage_existed_gains_it_as_pending() -> None:
    old = make_run().model_dump(mode="json")
    del old["stages"]["review"]
    run = CandidateRun.model_validate(old)
    assert list(run.stages) == list(StageName)
    assert run.stages[StageName.review].status is StageStatus.pending


def test_a_missing_stage_counts_as_passed_when_a_later_stage_already_passed() -> None:
    done = make_run()
    for record in done.stages.values():
        record.status = StageStatus.passed
    old = done.model_dump(mode="json")
    del old["stages"]["register"]
    run = CandidateRun.model_validate(old)
    assert run.stages[StageName.register].status is StageStatus.passed
    assert run.next_stage() is None
