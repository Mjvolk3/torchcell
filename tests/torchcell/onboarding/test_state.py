# tests/torchcell/onboarding/test_state.py
# [[tests.torchcell.onboarding.test_state]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_state.py
"""State records of the onboarding pipeline: naming, ordering, round trip."""

from pathlib import Path

import pytest

from torchcell.literature.capture_si import SiOutcome
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    ReocrRecord,
    ReocrRequest,
    StageName,
    StageOutcome,
    StageStatus,
    StatusTag,
    SupplementRecord,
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


def supplement(outcome: SiOutcome, **fields: object) -> SupplementRecord:
    return SupplementRecord.model_validate(
        {
            "outcome": outcome,
            "mirror_dir": "/lib/k",
            "captured_at": "2026-12-04T00:00:00+00:00",
            **fields,
        }
    )


def test_the_supplement_note_says_what_the_gate_has_and_what_a_person_fetches() -> None:
    run = make_run()
    assert run.supplements_note() == "not captured yet."
    run.supplements = supplement(
        SiOutcome.CAPTURED, files=["si/si1.pdf", "si/si2.xlsx"]
    )
    assert run.supplements_note() == (
        "captured into `/lib/k/si/`: si/si1.pdf, si/si2.xlsx."
    )
    partial = supplement(
        SiOutcome.PARTIAL,
        files=["si/si1.pdf"],
        unretrieved=["mmc3 (no file under a probed extension)"],
        manual_url="https://www.sciencedirect.com/science/article/pii/S1",
    )
    assert partial.needs_manual()
    assert partial.note() == (
        "captured into `/lib/k/si/`: si/si1.pdf. NOT fetched by script (mmc3 (no "
        "file under a probed extension)): a person downloads it from "
        "https://www.sciencedirect.com/science/article/pii/S1 into `/lib/k/si/` "
        "(needs-manual-download)."
    )
    assert supplement(SiOutcome.PRESENT).note() == "already in `/lib/k/si/`."
    assert supplement(SiOutcome.FAILED, error="BlockedError: HTTP 429").note() == (
        "capture ended failed: BlockedError: HTTP 429."
    )
    assert not supplement(SiOutcome.NONE_LISTED, detail="d").needs_manual()


def test_a_record_written_before_supplements_existed_loads_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    path = save_run(make_run())
    data = path.read_text().replace('  "supplements": null,\n', "")
    assert '"supplements"' not in data
    path.write_text(data)
    assert load_run("albert2018").supplements is None
    run = make_run()
    run.supplements = supplement(SiOutcome.MANUAL, ocr_jobs=[8401], ocr_logs=["l"])
    save_run(run)
    assert load_run("albert2018").supplements == run.supplements


def test_store_size_estimates_merge_with_a_later_stage_winning() -> None:
    run = make_run()
    assert run.store_size_gb() == {}
    run.stages[StageName.loader].outcome = StageOutcome(
        status="done", summary="s", store_size_gb={"A": 3.0, "B": 250.0}
    )
    run.stages[StageName.build].outcome = StageOutcome(
        status="blocked", summary="s", store_size_gb={"B": 214.0}
    )
    assert run.store_size_gb() == {"A": 3.0, "B": 214.0}


def test_with_blockers_puts_code_lines_first_and_blocks_a_done_outcome() -> None:
    done = StageOutcome(
        status="done",
        summary="s",
        blockers=["G2 fail: no host", "the SI is behind a login"],
        blocker_tags=[StatusTag.needs_manual_download],
    )
    merged = done.with_blockers(
        ["G2 fail: no host", "G3 unmeasured: nothing inventoried"],
        [StatusTag.needs_owner_decision, StatusTag.needs_manual_download],
    )
    assert merged.status == "blocked"
    assert merged.blockers == [
        "G2 fail: no host",
        "G3 unmeasured: nothing inventoried",
        "the SI is behind a login",
    ]
    assert merged.blocker_tags == [
        StatusTag.needs_owner_decision,
        StatusTag.needs_manual_download,
    ]
    assert done.status == "done"


def test_a_reocr_record_names_its_versioned_markdown_and_round_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    path = save_run(make_run())
    data = path.read_text().replace('  "reocr": [],\n', "")
    assert '"reocr"' not in data
    path.write_text(data)
    assert load_run("albert2018").reocr == []  # a record from before re-OCR loads
    request = ReocrRequest(file="si/si1.pdf", page=5, lost_value="140 mg/l L-valine")
    record = ReocrRecord(
        request=request,
        stage=StageName.review,
        method="ocr",
        dpi=300,
        tier="standard",
        variant="mineru-4.2.3-standard-ocr-dpi300",
        submitted_at="t",
    )
    assert (
        record.expected_markdown() == "ocr/mineru-4.2.3-standard-ocr-dpi300/si/si1.md"
    )
    assert (record.surfaced, record.markdown, record.error) == (False, None, None)
    run = make_run()
    run.reocr = [record]
    save_run(run)
    assert load_run("albert2018").reocr == [record]


def test_a_reocr_request_names_a_page_from_one() -> None:
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        ReocrRequest(file="paper.pdf", page=0, lost_value="x")
    outcome = StageOutcome(
        status="blocked",
        summary="s",
        blocker_tags=[StatusTag.needs_reocr],
        reocr_requests=[ReocrRequest(file="paper.pdf", page=2, lost_value="x")],
    )
    blocked = outcome.with_blockers(["b"], [])
    assert blocked.reocr_requests == outcome.reocr_requests
    assert StatusTag("needs-reocr") is StatusTag.needs_reocr


def test_the_host_stage_sits_between_the_gate_and_the_raw_stage() -> None:
    names = list(StageName)
    assert names[names.index(StageName.gate) + 1] is StageName.host
    assert names[names.index(StageName.host) + 1] is StageName.raw


def test_a_gate_blocked_record_from_before_the_host_stage_gains_it_pending() -> None:
    """The 55 rows that stopped at the gate: host resolution is still owed to them."""
    blocked = make_run()
    blocked.stages[StageName.mirror].status = StageStatus.passed
    blocked.stages[StageName.gate].status = StageStatus.blocked
    old = blocked.model_dump(mode="json")
    del old["stages"]["host"]
    run = CandidateRun.model_validate(old)
    assert run.stages[StageName.host].status is StageStatus.pending
    assert run.next_stage() is StageName.gate
    past = make_run()
    for name in (StageName.mirror, StageName.gate, StageName.raw):
        past.stages[name].status = StageStatus.passed
    old = past.model_dump(mode="json")
    del old["stages"]["host"]
    assert (
        CandidateRun.model_validate(old).stages[StageName.host].status
        is StageStatus.passed
    )


def test_a_stage_outcome_carries_the_host_sessions_resolutions() -> None:
    outcome = StageOutcome.model_validate(
        {
            "status": "done",
            "summary": "s",
            "host_resolutions": [
                {
                    "written_name": "YPH499",
                    "outcome": "resolved_to_existing_set",
                    "reference": "S288C",
                    "edits": ["ura3-52"],
                    "quotes": [{"citation_key": "k", "file": "paper.md", "quote": "q"}],
                },
                {"written_name": "DBY7286", "outcome": "undetermined"},
            ],
        }
    )
    first, second = outcome.host_resolutions
    assert (first.reference, first.same_strain, first.quotes[0].location) == (
        "S288C",
        False,
        "",
    )
    assert (second.reference, second.edits, second.settling_source) == (None, [], "")
    schema = StageOutcome.model_json_schema()
    assert schema["$defs"]["StrainResolution"]["properties"]["outcome"]["enum"] == [
        "resolved_to_existing_set",
        "resolved_needs_genome",
        "undetermined",
    ]
    assert StageOutcome(status="done", summary="s").host_resolutions == []
