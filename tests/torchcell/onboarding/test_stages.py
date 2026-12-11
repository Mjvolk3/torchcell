# tests/torchcell/onboarding/test_stages.py
# [[tests.torchcell.onboarding.test_stages]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_stages.py
"""Stage definitions: order, prompt filling, and the file-based checks."""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from tests.torchcell.candidates._builders import admissible_verdict, gate
from torchcell.candidates import gates
from torchcell.candidates.verdict import G2Host, G2Record, GateResult
from torchcell.literature.capture_si import SiOutcome
from torchcell.literature.manifest import Manifest, write_manifest
from torchcell.onboarding import host
from torchcell.onboarding import stages as stages_module
from torchcell.onboarding.config import PipelineConfig
from torchcell.onboarding.stages import (
    STAGES,
    CheckResult,
    audit_gate,
    check_build,
    check_ci,
    check_gate,
    check_loader_estimated,
    check_mirror,
    check_raw,
    gate_tag,
    store_size_decision,
    system_prompt,
)
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    HostQuote,
    StageName,
    StageOutcome,
    StageStatus,
    StatusTag,
    StrainResolution,
    SupplementRecord,
)

CONFIG = PipelineConfig()


def make_run(worktree: str = "/wt") -> CandidateRun:
    candidate = Candidate(
        slug="albert2018", row_name="Albert 2018 (eQTL)", doi="10.7554/eLife.35471"
    )
    return CandidateRun(candidate=candidate, worktree=worktree)


def test_stages_cover_every_stage_name_in_order() -> None:
    assert [s.name for s in STAGES] == list(StageName)
    assert [s.kind for s in STAGES] == ["code"] + ["model"] * 10
    assert [s.name for s in STAGES][:4] == ["mirror", "gate", "host", "raw"]
    assert stages_module.stage_named(StageName.host) is STAGES[2]


def provision_blocked(key: str, *names: str, table: str = "yeast") -> str:
    """A verdict whose only open gate is G2: the named hosts have no assembly set."""
    return admissible_verdict(
        citation_key=key,
        table=table,
        gates=(
            gate("G1"),
            GateResult(
                gate="G2",
                outcome="blocked",
                reason="; ".join(f"{n} has no assembly set" for n in names),
                blocked_kind="provision",
            ),
            gate("G3"),
            gate("G4"),
            gate("G5"),
        ),
        g2=G2Record(
            branch="assembly_set",
            outcome="absent_provisionable",
            hosts=tuple(
                G2Host(name=n, assembly_set=None, resolvable=False, readable=False)
                for n in names
            ),
        ),
    ).model_dump_json()


def in_worktree_with_verdict(run: CandidateRun, worktree: Path, text: str) -> None:
    """Point the run at ``worktree`` and commit-less write its verdict there."""
    run.worktree = str(worktree)
    path = worktree / "database" / "candidates" / f"{run.citation_key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_every_model_stage_prompt_fills_without_leftover_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = make_run()
    run.citation_key = "albertGenetics2018"
    in_worktree_with_verdict(
        run, tmp_path / "wt", provision_blocked("albertGenetics2018", "YPH499")
    )
    for stage in STAGES:
        if stage.kind == "code":
            continue
        text = stage.prompt(run, CONFIG)
        assert "Albert 2018 (eQTL)" in text
        assert "feat/scerevisiae-albert2018" in text
        assert f"# Stage: {stage.name}" in text
        assert "{" not in text and "}" not in text
        assert "The data is the data" not in text
        assert "Supplementary files: not captured yet." in text
    raw = stages_module.stage_named(StageName.raw)
    assert str(tmp_path / "torchcell-raw" / "albertGenetics2018") in raw.prompt(
        run, CONFIG
    )


def test_the_raw_prompt_names_the_archive_dryad_and_large_archive_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = make_run()
    run.citation_key = "albertGenetics2018"
    raw = next(s for s in STAGES if s.name == StageName.raw)
    text = raw.prompt(run, CONFIG)
    for needle in (
        "python -m torchcell.literature.wayback fetch <url> --out <dir>",
        "torchcell.literature.retrieve.internet_archive",
        "The archived URL must be\n     the one the paper or its SI names",
        "python -m torchcell.literature.dryad list <dryad doi>",
        "torchcell.literature.retrieve.dryad_zenodo",
        "torchcell.literature.retrieve.tar_member_pin(url, member, container_md5)",
        "Only the member's size counts against the 5 GB limit.",
    ):
        assert needle in text, needle


def test_mirror_check_finds_the_key_by_doi_case_insensitively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = make_run()
    missing = check_mirror(run)
    assert missing.ok is False and "not in the mirror" in missing.message
    key_dir = tmp_path / "torchcell-library" / "albertGenetics2018"
    key_dir.mkdir(parents=True)
    (key_dir / "manifest.json").write_text(json.dumps({"doi": "10.7554/elife.35471"}))
    other = tmp_path / "torchcell-library" / "other2020"
    other.mkdir()
    (other / "manifest.json").write_text(json.dumps({"doi": None}))
    no_ocr = check_mirror(run)
    assert no_ocr.ok is False and "without paper.md" in no_ocr.message
    assert run.citation_key == "albertGenetics2018"
    (key_dir / "paper.md").write_text("text")
    # the paper is in; the supplements have not been captured yet, so it waits
    waiting = check_mirror(run)
    assert (waiting.ok, waiting.waiting) == (False, True)
    assert waiting.message == (
        "mirrored as albertGenetics2018; supplements not captured yet"
    )
    write_manifest(
        key_dir, Manifest(citation_key="albertGenetics2018", doi="10.7554/elife.35471")
    )
    run.supplements = SupplementRecord(
        outcome=SiOutcome.NONE_LISTED,
        mirror_dir=str(key_dir),
        captured_at="2026-12-04T00:00:00+00:00",
        detail="article API lists no additional file or source data",
    )
    done = check_mirror(run)
    assert (done.ok, done.waiting) == (True, False)
    assert done.message == (
        "mirrored as albertGenetics2018; supplements: the publisher lists no "
        "supplementary file (article API lists no additional file or source data)."
    )


def test_raw_check_requires_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = make_run()
    run.citation_key = "k"
    assert check_raw(run).ok is False
    (tmp_path / "torchcell-raw" / "k").mkdir(parents=True)
    (tmp_path / "torchcell-raw" / "k" / "manifest.json").write_text("{}")
    assert check_raw(run).ok is True


def test_build_check_fails_without_a_named_or_existing_report(tmp_path: Path) -> None:
    run = make_run()
    assert check_build(run).message == "the stage named no verification report"
    report = tmp_path / "preprocess" / "verification_report.json"
    run.stages[StageName.build].outcome = StageOutcome(
        status="done", summary="s", artifacts=[str(report), "note.md"]
    )
    result = check_build(run)
    assert result.ok is False and result.message == f"{report} is missing"


def test_system_prompt_is_static_and_holds_rules_and_lessons() -> None:
    text = system_prompt()
    assert "The data is the data" in text
    assert "# Lessons from earlier dataset additions" in text
    assert "WebSearch" in text
    assert "{" not in text and "}" not in text
    assert "albert" not in text.lower()
    assert "# Project brief" not in text
    lean = system_prompt(lean=True)
    assert "# Project brief" in lean
    assert "# Add or revise a dataset" in text and text.count("name: add-dataset") == 0
    assert lean.endswith(text[text.index("# Add or revise a dataset") :])
    assert "MinerU OCR in the mirror" in text
    assert "{" not in lean and "}" not in lean
    assert "Keep tool output small" in text


def fake_gh(states: list[list[dict[str, str]]], log: str = "") -> object:
    """An ``in_worktree`` stand-in: successive ``gh pr checks`` answers, one log."""
    answers = iter(states)

    class Proc:
        def __init__(self, stdout: str) -> None:
            self.stdout, self.stderr, self.returncode = stdout, "", 0

    def run(run: object, cmd: list[str]) -> Proc:
        if cmd[:3] == ["gh", "pr", "checks"]:
            return Proc(json.dumps(next(answers)))
        return Proc(log)

    return run


def test_ci_check_waits_while_pending_then_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    link = "https://github.com/o/r/actions/runs/77/job/1"
    pending = [{"name": "pytest-coverage", "state": "IN_PROGRESS", "link": link}]
    green = [
        {"name": "pytest-coverage", "state": "SUCCESS", "link": link},
        {"name": "docs", "state": "SKIPPED", "link": link},
    ]
    monkeypatch.setattr(stages_module, "in_worktree", fake_gh([[], pending, green]))
    sleeps: list[float] = []
    result = check_ci(make_run(), sleep=sleeps.append)
    assert result.ok is True and result.message == "2 checks pass"
    assert sleeps == [60.0, 60.0]


def test_ci_check_reports_each_failed_check_with_its_log_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    link = "https://github.com/o/r/actions/runs/77/job/1"
    checks = [
        {"name": "ruff", "state": "SUCCESS", "link": link},
        {"name": "pytest-coverage", "state": "FAILURE", "link": link},
    ]
    stamp = "2026-11-30T18:19:11.1218479Z "
    log = "\n".join(
        [
            f"pytest-coverage\tRun tests\t{stamp}collected 9 items",
            f"pytest-coverage\tRun tests\t{stamp}FAILED tests/x.py::test_a - AssertionError",
            f"pytest-coverage\tRun tests\t{stamp}Failure. Coverage is below 80%.",
        ]
    )
    monkeypatch.setattr(stages_module, "in_worktree", fake_gh([checks], log))
    result = check_ci(make_run(), sleep=lambda s: None)
    assert result.ok is False
    assert result.message == (
        "pytest-coverage (FAILURE):\n"
        "FAILED tests/x.py::test_a - AssertionError\n"
        "Failure. Coverage is below 80%."
    )


def test_ci_check_gives_up_after_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    link = "https://github.com/o/r/actions/runs/77/job/1"
    pending = [{"name": "t", "state": "PENDING", "link": link}]
    monkeypatch.setattr(stages_module, "in_worktree", fake_gh([pending] * 5))
    result = check_ci(make_run(), sleep=lambda s: None, timeout_s=120.0)
    assert result.ok is False and result.message == "CI still pending after 120 s"


HEAD_SHA = "a" * 40


def pr_gh(
    body: str | None, dirty: str = "", draft: bool = False, pushed: str = HEAD_SHA
) -> object:
    """An ``in_worktree`` stand-in for the pull request check."""

    class Proc:
        def __init__(self, stdout: str) -> None:
            self.stdout, self.stderr, self.returncode = stdout, "", 0

    def run(run: object, cmd: list[str]) -> Proc:
        if cmd[:2] == ["git", "status"]:
            return Proc(dirty)
        if cmd[:2] == ["git", "rev-parse"]:
            return Proc(HEAD_SHA + "\n")
        found = (
            []
            if body is None
            else [
                {"number": 1400, "body": body, "isDraft": draft, "headRefOid": pushed}
            ]
        )
        return Proc(json.dumps(found))

    return run


def test_pr_check_requires_every_template_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headings = stages_module.pr_headings()
    assert headings == [
        "## Dataset",
        "## Record accounting",
        "## What the data looks like",
        "## Shape in the ontology",
        "## Ontology and schema changes",
        "## Similar datasets",
        "## Difficulties and how they were resolved",
        "## Unusual properties",
        "## Verification",
    ]
    full = "\n\ntext\n\n".join(headings)
    monkeypatch.setattr(stages_module, "in_worktree", pr_gh(full))
    assert stages_module.check_pr(make_run()).message == "PR #1400"
    partial = full.replace("## Similar datasets", "## Related")
    monkeypatch.setattr(stages_module, "in_worktree", pr_gh(partial))
    result = stages_module.check_pr(make_run())
    assert not result.ok
    assert result.message == (
        "PR #1400 body lacks the template sections: ## Similar datasets"
    )
    monkeypatch.setattr(stages_module, "in_worktree", pr_gh(None))
    assert stages_module.check_pr(make_run()).message == "no open pull request"
    monkeypatch.setattr(stages_module, "in_worktree", pr_gh(full, dirty=" M a.py"))
    assert stages_module.check_pr(make_run()).message == "uncommitted changes:\nM a.py"
    monkeypatch.setattr(stages_module, "in_worktree", pr_gh(full, draft=True))
    draft = stages_module.check_pr(make_run())
    assert not draft.ok and draft.message.startswith("PR #1400 is still a draft")


def test_pr_check_requires_the_reworked_branch_to_be_pushed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full = "\n\ntext\n\n".join(stages_module.pr_headings())
    monkeypatch.setattr(stages_module, "in_worktree", pr_gh(full, pushed="b" * 40))
    result = stages_module.check_pr(make_run())
    assert result.ok is False
    assert result.message == (
        "PR #1400 is at bbbbbbbbb but the branch is at aaaaaaaaa: push it "
        "(`git push`; `git push --force-with-lease` only if the branch was rebased)"
    )


def test_the_pr_prompt_updates_an_open_pull_request_instead_of_a_second_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    pr = next(s for s in STAGES if s.name is StageName.pr)
    monkeypatch.setattr(stages_module, "committed_grounding", lambda run: None)
    text = pr.prompt(make_run(), CONFIG, grounding="")
    assert "push with `git push --force-with-lease`, never `--force`" in text
    assert "or the one an earlier pass opened, before an owner ruling" in text
    assert "do not create a second one" in text


class Done:
    """A finished command, as ``in_worktree`` returns it."""

    def __init__(self, stdout: str = "", returncode: int = 0) -> None:
        """Hold the output and exit code a fake command reports."""
        self.stdout, self.stderr, self.returncode = stdout, "", returncode


def record_worktree(tmp_path: Path) -> tuple[CandidateRun, Path]:
    record = tmp_path / "database" / "schema_changes" / "2026-12-04-leaf.json"
    record.parent.mkdir(parents=True)
    record.write_text('{\n  "slug": "leaf",\n  "pr": null,\n  "symbols": []\n}\n')
    return make_run(str(tmp_path)), record


def test_a_new_schema_record_gets_a_draft_pull_request_and_its_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, record = record_worktree(tmp_path)
    calls: list[list[str]] = []

    def fake(run: object, cmd: list[str]) -> Done:
        calls.append(cmd)
        if cmd[:2] == ["git", "diff"]:
            return Done("database/schema_changes/2026-12-04-leaf.json\n")
        if cmd[:3] == ["gh", "pr", "list"]:
            return Done("[]")
        if cmd[:3] == ["gh", "pr", "create"]:
            return Done("https://github.com/Mjvolk3/torchcell/pull/1401\n")
        return Done()

    monkeypatch.setattr(stages_module, "in_worktree", fake)
    said = stages_module.name_schema_record_pr(run)
    assert said == "schema-change record names draft PR #1401"
    assert record.read_text() == (
        '{\n  "slug": "leaf",\n  "pr": 1401,\n  "symbols": []\n}\n'
    )
    assert [c[:3] for c in calls] == [
        ["git", "diff", "--name-only"],
        ["gh", "pr", "list"],
        ["git", "push", "--set-upstream"],
        ["gh", "pr", "create"],
        ["git", "commit", "-m"],
    ]
    create = calls[3]
    assert "--draft" in create
    assert create[create.index("--title") + 1] == "feat(albert2018): Albert 2018 (eQTL)"
    assert calls[4][-2:] == ["--", "database/schema_changes/2026-12-04-leaf.json"]


def test_an_open_pull_request_is_reused_and_a_named_record_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, record = record_worktree(tmp_path)
    calls: list[list[str]] = []

    def fake(run: object, cmd: list[str]) -> Done:
        calls.append(cmd)
        if cmd[:2] == ["git", "diff"]:
            return Done("database/schema_changes/2026-12-04-leaf.json\n")
        if cmd[:3] == ["gh", "pr", "list"]:
            return Done('[{"number": 1355}]')
        return Done()

    monkeypatch.setattr(stages_module, "in_worktree", fake)
    assert stages_module.name_schema_record_pr(run) == (
        "schema-change record names draft PR #1355"
    )
    assert '"pr": 1355' in record.read_text()
    assert not any(c[:3] == ["gh", "pr", "create"] for c in calls)
    calls.clear()
    assert stages_module.name_schema_record_pr(run) == ""
    assert [c[:2] for c in calls] == [["git", "diff"]]


def test_a_refused_draft_pull_request_raises_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, record = record_worktree(tmp_path)

    def fake(run: object, cmd: list[str]) -> Done:
        if cmd[:2] == ["git", "diff"]:
            return Done("database/schema_changes/2026-12-04-leaf.json\n")
        if cmd[:3] == ["gh", "pr", "list"]:
            return Done("[]")
        if cmd[:3] == ["gh", "pr", "create"]:
            failed = Done(returncode=1)
            failed.stderr = "pull request create failed: No commits between"
            return failed
        return Done()

    monkeypatch.setattr(stages_module, "in_worktree", fake)
    with pytest.raises(RuntimeError, match="gh pr create failed: pull request"):
        stages_module.name_schema_record_pr(run)
    assert '"pr": null' in record.read_text()


def test_every_prompt_names_a_scratch_directory_on_the_data_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    gate = next(s for s in STAGES if s.name is StageName.gate)
    text = gate.prompt(make_run(), CONFIG)
    assert f"`{tmp_path}/tmp/torchcell-onboarding/albert2018`" in text
    assert "Write nothing under `/tmp`" in text


def test_pr_prompt_carries_the_template_and_the_card_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    stage = next(s for s in stages_module.STAGES if s.name is StageName.pr)
    prompt = stage.prompt(make_run(), CONFIG)
    assert "scripts/onboarding_data_card.py <Class>" in prompt
    assert "{" not in prompt.split("The body template:")[0]
    assert prompt.rstrip().endswith("tracking issue number.")
    assert all(h in prompt for h in stages_module.pr_headings())


def test_build_check_reads_the_report_with_the_branch_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = tmp_path / "verification_report.json"
    report.write_text("{}")
    run = make_run()
    run.stages[StageName.build].outcome = StageOutcome(
        status="done", summary="s", artifacts=[str(report)]
    )
    calls: list[list[str]] = []

    class Proc:
        def __init__(self, stdout: str, stderr: str = "", code: int = 0) -> None:
            self.stdout, self.stderr, self.returncode = stdout, stderr, code

    answers = iter(
        [
            Proc("store_a PASS\n"),
            Proc("store_a FAIL\n"),
            Proc("", "ValidationError: x", 1),
        ]
    )

    def fake(run: object, cmd: list[str]) -> Proc:
        calls.append(cmd)
        return next(answers)

    monkeypatch.setattr(stages_module, "in_worktree", fake)
    assert check_build(run).message == "store_a: PASS"
    assert calls[0][1:] == ["-c", stages_module.REPORT_VERDICT, str(report)]
    failed = check_build(run)
    assert failed.ok is False and failed.message == "store_a: FAIL"
    broken = check_build(run)
    assert broken.message == f"{report} does not validate:\nValidationError: x"


def refused_at_g2() -> str:
    """Jackson 2023's shape: G2 names no host, the deposit is not inventoried, no class."""
    return admissible_verdict(
        citation_key="k",
        gates=(
            gate("G1"),
            GateResult(
                gate="G2",
                outcome="fail",
                reason="assembly_set: the row names 0 host(s) (none)",
            ),
            GateResult(
                gate="G3",
                outcome="unmeasured",
                reason="the manifests in ('library',) list nothing under si/ or data/",
            ),
            gate("G4"),
            GateResult(
                gate="G5",
                outcome="unmeasured",
                reason="not evaluated: no --phenotype-class",
            ),
        ),
        g2=G2Record(branch="assembly_set", outcome="absent_unnamed", hosts=()),
        g3=None,
        g5=None,
    ).model_dump_json()


def write_verdict(worktree: Path, text: str) -> CandidateRun:
    run = make_run(str(worktree))
    run.citation_key = "k"
    (worktree / "database" / "candidates").mkdir(parents=True)
    (worktree / "database" / "candidates" / "k.json").write_text(text)
    return run


def test_gate_audit_lists_every_outstanding_gate_one_line_each(tmp_path: Path) -> None:
    run = write_verdict(tmp_path, refused_at_g2())
    result = audit_gate(run, CONFIG)
    assert result.ok is False
    assert result.blockers == [
        "G2 fail: assembly_set: the row names 0 host(s) (none)",
        "G3 unmeasured: the manifests in ('library',) list nothing under si/ or data/",
        "G5 unmeasured: not evaluated: no --phenotype-class",
    ]
    assert result.tags == [
        StatusTag.needs_owner_decision,
        StatusTag.needs_upstream_data,
    ]
    assert result.message.splitlines()[0] == "verdict refused"


def test_gate_audit_lets_a_verdict_through_when_only_the_inventory_is_open(
    tmp_path: Path,
) -> None:
    """Jakobson 2025's shape: every gate passes and G3 is unmeasured because the
    public deposit is fetched by the raw stage, which comes next.
    """
    pending = admissible_verdict(
        citation_key="k",
        gates=(
            gate("G1"),
            gate("G2"),
            GateResult(
                gate="G3",
                outcome="unmeasured",
                reason="the manifests in ('library',) list nothing under si/ or data/",
            ),
            gate("G4"),
            gate("G5"),
        ),
        g3=None,
    ).model_dump_json()
    result = audit_gate(write_verdict(tmp_path, pending), CONFIG)
    assert (result.ok, result.blockers, result.tags) == (True, [], [])
    assert result.message == (
        "verdict pending: G3 waits on the raw stage (the manifests in ('library',) "
        "list nothing under si/ or data/)"
    )


def test_gate_audit_adds_nothing_for_an_admissible_verdict_or_no_verdict(
    tmp_path: Path,
) -> None:
    admissible = admissible_verdict(citation_key="k", gap_issue=12).model_dump_json()
    run = write_verdict(tmp_path / "a", admissible)
    assert audit_gate(run, CONFIG).blockers == []
    missing = make_run(str(tmp_path / "b"))
    missing.citation_key = "k"
    result = audit_gate(missing, CONFIG)
    assert (result.ok, result.blockers) == (True, [])
    assert result.message == f"no verdict at {tmp_path}/b/database/candidates/k.json"


@pytest.mark.parametrize(
    ("result", "tag"),
    [
        (GateResult(gate="G1", outcome="fail", reason="r"), "needs-owner-decision"),
        (GateResult(gate="G4", outcome="fail", reason="r"), "duplicate-content"),
        (
            GateResult(gate="G3", outcome="unmeasured", reason="r"),
            "needs-upstream-data",
        ),
        (
            GateResult(gate="G4", outcome="unmeasured", reason="r"),
            "needs-owner-decision",
        ),
        (
            GateResult(gate="G3", outcome="blocked", reason="r", blocked_kind="wall"),
            "needs-manual-download",
        ),
        (
            GateResult(gate="G2", outcome="blocked", reason="r", blocked_kind="ingest"),
            "needs-genome",
        ),
        (
            GateResult(
                gate="G5", outcome="blocked", reason="r", blocked_kind="unfiled_gap"
            ),
            "needs-schema-change",
        ),
    ],
)
def test_gate_tag_names_who_acts(result: GateResult, tag: str) -> None:
    assert gate_tag(result).value == tag


def estimated(sizes: dict[str, float], classes: list[str]) -> CandidateRun:
    run = make_run()
    run.stages[StageName.loader].outcome = StageOutcome(
        status="done", summary="s", dataset_classes=classes, store_size_gb=sizes
    )
    return run


def _registered_run(organism: str = "scerevisiae") -> CandidateRun:
    run = make_run()
    run.candidate = run.candidate.model_copy(update={"organism": organism})
    run.stages[StageName.loader].outcome = StageOutcome(
        status="done", summary="s", dataset_classes=["SegregantRnaseqAlbert2018Dataset"]
    )
    return run


def test_store_size_decision_blocks_each_class_above_the_threshold() -> None:
    run = estimated({"Small": 4.5, "Big": 692.0, "Edge": 100.0}, ["Small", "Big"])
    result = store_size_decision(run, CONFIG)
    assert result.ok is False
    assert result.blockers == [
        "Big: estimated dev store 692 GB, above the 100 GB threshold (max_store_gb); "
        "whether, where and how to build it is an owner decision"
    ]
    assert result.tags == [StatusTag.needs_owner_decision]
    assert (
        result.message == "store size estimates: Small 4.5 GB, Big 692 GB, Edge 100 GB"
    )
    raised = PipelineConfig(max_store_gb=1000.0)
    assert store_size_decision(run, raised).blockers == []
    none = store_size_decision(make_run(), CONFIG)
    assert (none.ok, none.message) == (True, "store size estimates: none yet")


def test_loader_and_build_checks_require_an_estimate_for_every_class() -> None:
    run = estimated({"A": 1.0}, ["A", "B"])
    expected = "no store size estimate (store_size_gb) for: B"
    assert check_loader_estimated(run).message == expected
    assert check_build(run).message == expected


def test_build_prompt_carries_the_threshold_and_the_estimates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    build = next(s for s in STAGES if s.name is StageName.build)
    text = build.prompt(estimated({"A": 2.0}, ["A", "B"]), CONFIG)
    assert "Estimates so far:\n   A 2 GB, B not estimated." in text
    assert "estimated above 100 GB, build\n   nothing" in text


def test_register_prompt_runs_the_registrar_for_every_organism() -> None:
    register = next(s for s in STAGES if s.name is StageName.register)
    text = register.prompt(_registered_run(), CONFIG)
    assert (
        "-m torchcell.onboarding register --slug albert2018 --worktree /wt "
        "--organism scerevisiae --dataset-class SegregantRnaseqAlbert2018Dataset"
    ) in text
    assert f"PYTHONPATH={stages_module.REPO} " in text
    assert "Never edit those files by hand" in text
    assert "tests/torchcell/datasets/scerevisiae/test_raw_pins.py" in text
    bacterial = register.prompt(_registered_run("ecoli"), CONFIG)
    assert "--worktree /wt --organism ecoli --dataset-class" in bacterial
    assert "`torchcell/knowledge_graphs/conf/kg_bacteria.yaml`" in bacterial
    assert "`tests/torchcell/adapters/_bacterial_adapter_cases.py` (anywhere" in (
        bacterial
    )
    assert "test_raw_pins" not in bacterial


def test_register_check_fails_when_the_registry_is_not_the_registrar_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages_module, "name_schema_record_pr", lambda run: "")
    monkeypatch.setattr(
        stages_module,
        "added_files",
        lambda run: ["torchcell/adapters/albert2018_adapter.py"],
    )
    monkeypatch.setattr(
        stages_module, "registry_drift", lambda run: ["torchcell/adapters/__init__.py"]
    )
    for organism in ("scerevisiae", "ecoli", "pputida"):
        result = stages_module.check_register(_registered_run(organism))
        assert result.ok is False
        assert result.message.startswith(
            "these registry files are not the registrar's output: "
            "torchcell/adapters/__init__.py; run `PYTHONPATH="
        )
        assert f"--organism {organism}" in result.message
    gate = stages_module.CheckResult(ok=False, message="registry tests fail")
    monkeypatch.setattr(stages_module, "registry_drift", lambda run: [])
    monkeypatch.setattr(stages_module, "repo_gates", lambda run: gate)
    assert stages_module.check_register(_registered_run("ecoli")) == gate


def _bacterial_run(organism: str = "ecoli") -> CandidateRun:
    candidate = Candidate(
        slug="fakec2099",
        row_name="Fakec 2099 (CRISPRi screen in MG1655)",
        doi="10.1/fake",
        organism=organism,  # type: ignore[arg-type]
    )
    return CandidateRun(candidate=candidate, worktree="/wt", citation_key="fakeKey2099")


@pytest.mark.parametrize("organism", ["ecoli", "pputida"])
def test_bacterial_prompts_carry_no_yeast_assumption(
    organism: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = _bacterial_run(organism)
    in_worktree_with_verdict(
        run, tmp_path / "wt", provision_blocked("fakeKey2099", "DH1", table="bacteria")
    )
    for stage in STAGES:
        if stage.kind == "code":
            continue
        text = stage.prompt(run, CONFIG)
        assert "{" not in text and "}" not in text, stage.name
        assert f"feat/{organism}-fakec2099" in text
        for yeast in ("--table yeast", "Peter 2018", "scerevisiae", "S288c"):
            assert yeast not in text, (stage.name, yeast)
    gate_text = next(s for s in STAGES if s.name is StageName.gate).prompt(run, CONFIG)
    assert '--table bacteria --row "Fakec 2099 (CRISPRi screen in MG1655)"' in gate_text
    assert "There is no isolate panel for bacteria" in gate_text
    assert "no aggregator was looked up" in gate_text
    loader = next(s for s in STAGES if s.name is StageName.loader).prompt(run, CONFIG)
    assert f"torchcell/datasets/{organism}/" in loader
    assert "bacteria have no shared raw-pin test" in loader


def test_the_yeast_gate_prompt_keeps_its_host_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    gate_stage = next(s for s in STAGES if s.name is StageName.gate)
    text = gate_stage.prompt(make_run(), CONFIG)
    assert '--table yeast --row "Albert 2018 (eQTL)" --write' in text
    assert "by exact isolate name against Peter 2018 Table S1" in text
    assert "mirror, the deposits and YeastPhenome before you started" in text
    assert "identifier in the paper.\n   - A natural isolate" in text
    assert "blocks the row and is listed.\n3. Run the gate" in text


def test_a_pinned_prompt_ignores_a_later_edit_on_disk(tmp_path: Path) -> None:
    prompt = tmp_path / "gate.md"
    prompt.write_text("first {slug}")
    assert stages_module.pinned(prompt) == "first {slug}"
    prompt.write_text("second {slug} {field_the_running_code_lacks}")
    assert stages_module.pinned(prompt) == "first {slug}"
    assert (
        stages_module.pin_prompts() == len(list(stages_module.PROMPTS.glob("*.md"))) + 1
    )


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def commit(repo: Path, path: str, text: str, message: str) -> str:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    git(repo, "add", path)
    git(repo, "commit", "-q", "--no-verify", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def gate_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, str]]:
    """A worktree whose ``origin/main`` changed the gate after an earlier commit.

    ``old`` predates the gate fix; ``fix`` is the latest commit touching
    ``torchcell/candidates``; ``notes`` comes after it on main without touching the
    gate; ``rebased`` is a commit off ``fix`` that HEAD does not contain, as a
    verdict's commit is once its branch is rebased. ``validate`` is faked; every git
    call is real.
    """
    repo = tmp_path / "wt"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@t")
    git(repo, "config", "user.name", "t")
    shas = {"old": commit(repo, "torchcell/candidates/gates.py", "v1", "old gate")}
    shas["fix"] = commit(repo, "torchcell/candidates/gates.py", "v2", "host fix")
    shas["notes"] = commit(repo, "notes/n.md", "n", "a note")
    git(repo, "update-ref", "refs/remotes/origin/main", shas["notes"])
    git(repo, "checkout", "-q", "-b", "pre-rebase", shas["fix"])
    shas["rebased"] = commit(repo, "x.txt", "x", "verdict before the rebase")
    git(repo, "checkout", "-q", "-b", "feat/scerevisiae-albert2018", shas["notes"])
    real = stages_module.in_worktree

    def fake(run: CandidateRun, cmd: list[str]) -> object:
        if cmd[1:4] == ["-m", "torchcell.candidates", "validate"]:
            return Done("validated")
        return real(run, cmd)

    monkeypatch.setattr(stages_module, "in_worktree", fake)
    return repo, shas


def gate_run(repo: Path, made_at: str) -> CandidateRun:
    run = make_run(str(repo))
    run.citation_key = "k"
    path = repo / "database" / "candidates" / "k.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        admissible_verdict(citation_key="k", torchcell_commit=made_at).model_dump_json()
    )
    return run


def test_gate_check_refuses_a_verdict_made_before_the_latest_gate_change(
    gate_repo: tuple[Path, dict[str, str]],
) -> None:
    repo, shas = gate_repo
    result = check_gate(gate_run(repo, shas["old"]))
    assert result.ok is False
    assert result.message.startswith(
        f"the verdict was made at {shas['old'][:9]} (2026-10-10), before "
        f"{shas['fix'][:9]} changed the gate: run `python -m torchcell.candidates "
        "gate ... --write` again"
    )
    assert "whether it returns done or blocked" in result.message


def test_gate_check_passes_a_current_verdict_and_one_whose_commit_was_rebased(
    gate_repo: tuple[Path, dict[str, str]],
) -> None:
    repo, shas = gate_repo
    assert check_gate(gate_run(repo, shas["fix"])) == CheckResult(
        ok=True, message="validated"
    )
    # a rebase rewrites the verdict's commit out of HEAD's history; the code that
    # made it still had the fix, so the verdict is current
    outside = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", shas["rebased"], "HEAD"]
    )
    assert outside.returncode == 1
    assert check_gate(gate_run(repo, shas["rebased"])).ok is True


def test_gate_check_asks_for_a_rebase_when_the_worktree_lacks_the_gate_change(
    gate_repo: tuple[Path, dict[str, str]],
) -> None:
    repo, shas = gate_repo
    git(repo, "checkout", "-q", "-b", "stale", shas["old"])
    result = check_gate(gate_run(repo, shas["old"]))
    assert result.message.startswith(
        f"the worktree lacks {shas['fix'][:9]}, the latest change to the gate on "
        "origin/main: rebase the branch onto origin/main, then run"
    )


def test_a_reopened_gate_needs_a_verdict_written_after_the_reopening(
    gate_repo: tuple[Path, dict[str, str]],
) -> None:
    repo, shas = gate_repo
    run = gate_run(repo, shas["fix"])
    path = repo / "database" / "candidates" / "k.json"
    reopened = datetime.fromisoformat("2026-12-07T21:47:02+00:00").timestamp()
    os.utime(path, (reopened - 60, reopened - 60))
    run.stages[StageName.gate].reopened_at = "2026-12-07T21:47:02+00:00"
    result = check_gate(run)
    assert result.message.startswith(
        "the gate stage was reopened at 2026-12-07T21:47:02+00:00 and the verdict "
        "file was not written since: run"
    )
    os.utime(path, (reopened + 60, reopened + 60))
    assert check_gate(run).ok is True


def test_gate_check_without_a_verdict_says_a_blocked_session_writes_one(
    tmp_path: Path,
) -> None:
    run = make_run(str(tmp_path))
    run.citation_key = "k"
    result = check_gate(run)
    assert result.ok is False
    assert result.message.startswith(
        f"no verdict at {tmp_path}/database/candidates/k.json; run"
    )
    assert "whether it returns done or blocked" in result.message
    gate = next(s for s in STAGES if s.name is StageName.gate)
    assert gate.check_blocked is True
    assert [s.name for s in STAGES if s.check_blocked] == [StageName.gate]


def test_loader_prompt_lists_the_open_schema_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    loader = next(s for s in STAGES if s.name is StageName.loader)
    line = "- ReleasedKind +rnai_knockdown (enum_member_added): #1309"
    text = loader.prompt(make_run(), CONFIG, open_schema=line)
    assert f"\n   {line}\n" in text
    assert "`depends on #N`" in text
    assert "\n   none\n" in loader.prompt(make_run(), CONFIG)


def test_pytest_message_leads_with_the_failing_tests() -> None:
    warnings = [f"  PydanticDeprecatedSince20: line {i}" for i in range(40)]
    output = "\n".join(
        [
            "F",
            *warnings,
            "FAILED tests/t.py::test_a - AssertionError: 1 != 2",
            "ERROR tests/u.py - ImportError: no module x",
            "1 failed, 1 error in 0.1s",
        ]
    )
    message = stages_module.pytest_message(output, lines=3)
    assert message.splitlines() == [
        "FAILED tests/t.py::test_a - AssertionError: 1 != 2",
        "ERROR tests/u.py - ImportError: no module x",
        "  PydanticDeprecatedSince20: line 38",
        "  PydanticDeprecatedSince20: line 39",
        "1 failed, 1 error in 0.1s",
    ]
    assert stages_module.pytest_message("3 passed") == "3 passed"


def test_loader_check_runs_the_registry_tests_with_the_loader_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _registered_run()
    calls: list[list[str]] = []
    registry = Done("FAILED tests/torchcell/datasets/test_dataset_organism.py::x", 1)

    def fake(run: CandidateRun, cmd: list[str]) -> Done:
        calls.append(cmd)
        return registry if "-c" in cmd else Done("2 passed")

    monkeypatch.setattr(
        stages_module,
        "added_files",
        lambda run: [
            "torchcell/datasets/scerevisiae/albert2018.py",
            "torchcell/datasets/scerevisiae/__init__.py",
            "tests/torchcell/datasets/scerevisiae/test_albert2018.py",
        ],
    )
    monkeypatch.setattr(stages_module, "name_schema_record_pr", lambda run: "")
    monkeypatch.setattr(stages_module, "in_worktree", fake)
    result = stages_module.check_loader(run)
    assert result == CheckResult(
        ok=False,
        message="registry tests fail:\n"
        "FAILED tests/torchcell/datasets/test_dataset_organism.py::x",
    )
    own, gates = calls
    assert own[1:] == [
        *stages_module.PYTEST,
        "tests/torchcell/datasets/scerevisiae/test_albert2018.py",
    ]
    assert gates[1:4] == [
        "-c",
        stages_module.IMPORT_THEN_PYTEST,
        "torchcell.datasets.scerevisiae.albert2018",
    ]
    assert gates[-2:] == list(stages_module.LOADER_REGISTRY_TESTS)
    registry = Done("3 passed")
    assert stages_module.check_loader(run) == CheckResult(
        ok=True, message="loader and registry tests pass"
    )


def test_the_gate_prompt_ends_with_the_evidence_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.onboarding.evidence import (
        AggregatorCheck,
        EvidenceSweep,
        Lead,
        RowCheck,
        evidence_path,
    )

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    gate = next(s for s in STAGES if s.name is StageName.gate)
    assert gate.prompt(make_run(), CONFIG).endswith(
        "No evidence sweep is recorded for this candidate.\n"
    )
    raw = next(s for s in STAGES if s.name is StageName.raw)
    assert "Evidence sweep" not in raw.prompt(make_run(), CONFIG)
    path = evidence_path("albert2018")
    assert path == tmp_path / "torchcell-onboarding/albert2018/evidence.json"
    path.parent.mkdir(parents=True)
    lead = Lead(id="EV1", kind="table", name="si/si3.xlsx", detail="6,271 rows {x}")
    sweep = EvidenceSweep(
        slug="albert2018",
        row_name="Albert 2018 (eQTL)",
        doi="d",
        citation_key="k",
        swept_at="2026-12-07T00:00:00+00:00",
        mirror_fingerprint="0" * 64,
        files=[],
        accessions=[],
        urls=[],
        aggregator=AggregatorCheck(pmid="1", pmid_source="cache", yp_pin="a" * 40),
        row_check=RowCheck(
            row_author="albert", row_year="2018", key_author="albert",
            key_year="2018", title="T", matches=True,
        ),
        leads=[lead],
        budget_s=150.0,
        network_s=1.0,
        wall_s=1.0,
    )  # fmt: skip
    path.write_text(sweep.model_dump_json())
    text = gate.prompt(make_run(), CONFIG)
    assert text.rstrip().endswith("- EV1 [table] `si/si3.xlsx`: 6,271 rows {x}")
    assert "names every lead it lists by id" in text


# --------------------------------------------------------------------------- #
# The host stage
# --------------------------------------------------------------------------- #
def host_run(worktree: Path, *names: str) -> CandidateRun:
    """A run at the host stage with a provision-blocked verdict in ``worktree``."""
    run = make_run()
    run.citation_key = "k"
    in_worktree_with_verdict(run, worktree, provision_blocked("k", *names))
    return run


def test_gate_audit_leaves_a_host_with_no_assembly_set_to_the_host_stage(
    tmp_path: Path,
) -> None:
    """Schulte 2023's shape: every gate passes but G2, blocked on provision."""
    result = audit_gate(host_run(tmp_path, "YPH499"), CONFIG)
    assert (result.ok, result.blockers, result.tags) == (True, [], [])
    assert result.message == (
        "verdict blocked:provision: G2 goes to the host stage (YPH499 has no "
        "assembly set)"
    )


def test_gate_audit_still_blocks_a_host_question_beside_another_blocker(
    tmp_path: Path,
) -> None:
    """Hamedirad 2018's shape: G2 on provision AND a G5 nobody evaluated."""
    text = admissible_verdict(
        citation_key="k",
        gates=(
            gate("G1"),
            GateResult(
                gate="G2", outcome="blocked", reason="SR8", blocked_kind="provision"
            ),
            gate("G3"),
            gate("G4"),
            GateResult(gate="G5", outcome="unmeasured", reason="no class"),
        ),
        g2=G2Record(
            branch="assembly_set",
            outcome="absent_provisionable",
            hosts=(
                G2Host(name="SR8", assembly_set=None, resolvable=False, readable=False),
            ),
        ),
        g5=None,
    ).model_dump_json()
    run = write_verdict(tmp_path, text)
    result = audit_gate(run, CONFIG)
    assert result.blockers == ["G2 blocked:provision: SR8", "G5 unmeasured: no class"]
    assert stages_module.host_can_follow_blocked_gate(run) is True
    run.stages[StageName.host].status = StageStatus.blocked
    assert stages_module.host_can_follow_blocked_gate(run) is False


def test_the_host_stage_does_not_follow_a_gate_it_cannot_act_on(tmp_path: Path) -> None:
    passing = write_verdict(
        tmp_path / "a", admissible_verdict(citation_key="k").model_dump_json()
    )
    assert stages_module.host_can_follow_blocked_gate(passing) is False
    no_verdict = make_run(str(tmp_path / "b"))
    no_verdict.citation_key = "k"
    assert stages_module.host_can_follow_blocked_gate(no_verdict) is False


def test_the_host_prompt_lists_the_open_names_and_the_organisms_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = host_run(tmp_path / "wt", "YPH499", "W303")
    text = stages_module.stage_named(StageName.host).prompt(run, CONFIG)
    assert "`G2 blocked:provision: YPH499 has no assembly set; W303 has no" in text
    assert "- `YPH499`\n- `W303`\n" in text
    assert "- `S288C`: assembly set `sgd_S288C_R64-4-1_20230830`\n" in text
    assert (
        "- `W303`: assembly set `scerevisiae_W303_ASM216351v1` (its gene annotation "
        "is derived, lifted from S288C, not released)\n"
    ) in text
    assert "- `4CAR1`: no assembly set in the tier, no public genome exists\n" in text
    assert "MG1655" not in text
    assert f"`{tmp_path}/torchcell-library/k`" in text


def with_host_table(worktree: Path) -> None:
    """Make the worktree a branch that holds the host table."""
    table = worktree / "torchcell" / "candidates" / "host_table.py"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("")


def test_the_host_precondition_needs_a_verdict_and_a_branch_with_the_host_table(
    tmp_path: Path,
) -> None:
    """Strope 2015 in the sweep: no committed verdict on its branch (defect 8).

    The stage says exactly that, and the command that writes the verdict.
    """
    key = "strope100genomesStrainsCerevisiae2015"
    bare = CandidateRun(
        candidate=Candidate(
            slug="strope2015",
            row_name="Strope 2015 (100 clinical and natural genomes)",
            doi="10.1101/gr.185538.114",
        ),
        worktree=str(tmp_path / "bare"),
        citation_key=key,
    )
    first = stages_module.host_precondition(bare, CONFIG)
    assert (first.ok, first.tags) == (False, [StatusTag.needs_owner_decision])
    assert first.blockers == [
        f"no committed verdict at database/candidates/{key}.json on "
        "feat/scerevisiae-strope2015: the host stage reads G2 from the verdict and "
        "has no other input. The gate stage writes it; by hand, in the worktree "
        f"{tmp_path}/bare: `python -m torchcell.candidates gate --table yeast --row "
        f'"Strope 2015 (100 clinical and natural genomes)" --citation-key {key} '
        "--write`, then commit that file"
    ]
    keyless = make_run(str(tmp_path / "keyless"))
    assert stages_module.host_precondition(keyless, CONFIG).blockers == [
        "the candidate has no citation key, so no verdict can be read: the mirror "
        "stage sets the key and the gate stage writes the verdict"
    ]
    old = host_run(tmp_path / "old", "YPH499")
    second = stages_module.host_precondition(old, CONFIG)
    assert second.blockers == [
        "the branch has no torchcell/candidates/host_table.py: it was cut before "
        "the host stage; rebase it onto origin/main and retry"
    ]
    assert second.tags == [StatusTag.needs_owner_decision]


def test_the_host_precondition_passes_a_g2_that_is_not_open_without_a_re_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = write_verdict(
        tmp_path, admissible_verdict(citation_key="k").model_dump_json()
    )
    with_host_table(tmp_path)
    monkeypatch.setattr(host, "rehost", lambda *a, **k: pytest.fail("no rehost needed"))
    result = stages_module.host_precondition(run, CONFIG)
    assert (result.ok, result.message, result.blockers) == (
        True,
        "G2 pass: G2 pass",
        [],
    )
    assert stages_module.check_host(run).ok is True


def test_the_host_precondition_re_evaluates_an_open_g2_and_commits_a_changed_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The table learned the name since the verdict: the stage passes with no session."""
    run = host_run(tmp_path, "CEN.PK2-1C")
    with_host_table(tmp_path)
    passing = admissible_verdict(citation_key="k")
    commits: list[tuple[list[str], str]] = []

    def rehost(worktree: Path, key: str) -> object:
        host.verdict_file(worktree, key).write_text(passing.model_dump_json())
        return passing

    monkeypatch.setattr(host, "rehost", rehost)
    monkeypatch.setattr(
        host,
        "commit",
        lambda worktree, paths, subject: commits.append((paths, subject)),
    )
    result = stages_module.host_precondition(run, CONFIG)
    assert (result.ok, result.message, result.blockers) == (
        True,
        "re-evaluated: G2 pass: G2 pass",
        [],
    )
    assert commits == [
        (
            ["database/candidates/k.json"],
            "chore(hosts): G2 re-evaluated against the current host table",
        )
    ]
    check = stages_module.check_host(run)
    assert (check.ok, check.message) == (True, "G2 pass: G2 pass")


def test_the_host_precondition_leaves_a_name_the_table_cannot_place_to_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = host_run(tmp_path, "YPH499")
    with_host_table(tmp_path)
    unchanged = host.read_verdict(tmp_path, "k")
    monkeypatch.setattr(host, "rehost", lambda worktree, key: unchanged)
    monkeypatch.setattr(host, "commit", lambda worktree, paths, subject: None)
    result = stages_module.host_precondition(run, CONFIG)
    assert (result.ok, result.blockers) == (True, [])
    assert result.message == (
        "re-evaluated: G2 blocked:provision: YPH499 has no assembly set"
    )
    check = stages_module.check_host(run)
    assert (check.ok, check.message) == (
        False,
        "G2 blocked:provision: YPH499 has no assembly set",
    )


def test_the_host_precondition_blocks_a_g2_no_reading_session_can_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cubillos 2013's shape: four parents, every one resolved, a mosaic needs two."""
    parents = tuple(
        G2Host(name=n, assembly_set="s", resolvable=True, readable=True, annotated=True)
        for n in ("YPS128", "DBVPG6044", "DBVPG6765", "Y12")
    )
    reason = "haplotype_mosaic: 4 parent(s) named; a mosaic needs exactly two"
    four = admissible_verdict(
        citation_key="k",
        gates=(
            gate("G1"),
            GateResult(gate="G2", outcome="fail", reason=reason),
            gate("G3"),
            gate("G4"),
            gate("G5"),
        ),
        g2=G2Record(branch="haplotype_mosaic", outcome="absent_unnamed", hosts=parents),
    )
    run = host_run(tmp_path, "DBVPG6765", "Y12")
    with_host_table(tmp_path)
    monkeypatch.setattr(host, "rehost", lambda worktree, key: four)
    monkeypatch.setattr(host, "commit", lambda worktree, paths, subject: None)
    result = stages_module.host_precondition(run, CONFIG)
    assert (result.ok, result.blockers, result.tags) == (
        False,
        [f"G2 fail: {reason}"],
        [StatusTag.needs_owner_decision],
    )
    assert host.needs_session(four) is False
    assert host.needs_session(host.read_verdict(tmp_path, "k")) is True


def liti_shaped(key: str = "k") -> str:
    """Liti 2009's G2 in small: YS2 has no public genome, YS4 and BC187 no set."""
    hosts = (
        G2Host(
            name="YS2",
            assembly_set=None,
            resolvable=False,
            readable=False,
            public=False,
        ),
        G2Host(name="YS4", assembly_set=None, resolvable=False, readable=False),
        G2Host(name="BC187", assembly_set=None, resolvable=False, readable=False),
    )
    reason = (
        "assembly_set: YS2 has no public genome (refused: FASTA and GFF required); "
        "YS4 has no assembly set (genomes-tier deposit PR first); BC187 has no "
        "assembly set (genomes-tier deposit PR first)"
    )
    return admissible_verdict(
        citation_key=key,
        gates=(
            gate("G1"),
            GateResult(gate="G2", outcome="fail", reason=reason),
            gate("G3"),
            gate("G4"),
            gate("G5"),
        ),
        g2=G2Record(
            branch="assembly_set", outcome="absent_no_public_genome", hosts=hosts
        ),
    ).model_dump_json()


def test_the_host_stage_works_the_other_hosts_of_a_g2_one_host_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Liti 2009 and Sardi 2018 (defect 7): YS2 refuses G2, the isolates still run.

    The precondition lets the session go, the prompt asks about every host that has
    no set and not about YS2, and the stage follows a gate that ended blocked.
    """
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = write_verdict(tmp_path / "wt", liti_shaped())
    with_host_table(tmp_path / "wt")
    unchanged = host.read_verdict(tmp_path / "wt", "k")
    monkeypatch.setattr(host, "rehost", lambda worktree, key: unchanged)
    monkeypatch.setattr(host, "commit", lambda worktree, paths, subject: None)
    result = stages_module.host_precondition(run, CONFIG)
    assert (result.ok, result.blockers) == (True, [])
    assert result.message.startswith("re-evaluated: G2 fail: assembly_set: YS2 has no")
    assert stages_module.host_can_follow_blocked_gate(run) is True
    text = stages_module.stage_named(StageName.host).prompt(run, CONFIG)
    assert "Names to resolve:\n\n- `YS4`\n- `BC187`\n" in text
    assert "- `YS2`: no assembly set in the tier, no public genome exists\n" in text


def test_audit_host_ends_passed_when_g2_passes_on_names_the_table_places(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Jackson 2023 (defect 2): G2 read pass and the stage ended blocked.

    The session could not read Winston 1995 and called FY4 and FY5 undetermined; the
    host table places both, the gate passes, and so does the stage.
    """
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    sentence = (
        "All yeast strains used in this work are derived from the prototrophic FY4 "
        "(MATa) and FY5 (MAT\u03b1) parental strains (47)."
    )
    paper = tmp_path / "torchcell-library" / "k" / "paper.md"
    paper.parent.mkdir(parents=True)
    paper.write_text(sentence + "\n")
    run = write_verdict(tmp_path / "wt", refused_at_g2())
    host_session(
        run,
        *(
            StrainResolution(
                written_name=name,
                outcome="undetermined",
                quotes=[HostQuote(citation_key="k", file="paper.md", quote=sentence)],
                settling_source="Winston 1995, DOI 10.1002/yea.320110107",
            )
            for name in ("FY4", "FY5")
        ),
    )
    passing = admissible_verdict(citation_key="k")
    asked: list[tuple[str, ...]] = []

    def rehost(worktree: Path, key: str, hosts: tuple[str, ...] = ()) -> object:
        asked.append(hosts)
        host.verdict_file(worktree, key).write_text(passing.model_dump_json())
        return passing

    monkeypatch.setattr(host, "rehost", rehost)
    monkeypatch.setattr(host, "commit", lambda worktree, paths, subject: None)
    result = stages_module.audit_host(run, CONFIG)
    assert (result.ok, result.blockers, result.ask_session) == (True, [], False)
    assert asked == [("FY4", "FY5")]
    assert stages_module.check_host(run).ok is True
    assert result.message.splitlines()[2:] == [
        "FY4: resolved_to_existing_set (S288C; set sgd_S288C_R64-4-1_20230830); "
        "placed by the host table (torchcell/candidates/gates.py)",
        "FY5: resolved_to_existing_set (S288C; set sgd_S288C_R64-4-1_20230830); "
        "placed by the host table (torchcell/candidates/gates.py)",
    ]
    assert not (tmp_path / "wt" / "database" / "host_tokens").exists()


def host_session(run: CandidateRun, *resolutions: StrainResolution) -> None:
    record = run.stages[StageName.host]
    record.session_id = "s9"
    record.outcome = StageOutcome(
        status="done", summary="s", host_resolutions=list(resolutions)
    )


def without_yph499_token() -> tuple[gates.HostToken, ...]:
    """The hand-written host table without YPH499, which has a set of its own since
    2026-12-10: the audit tests below check what the stage does with a session's
    claim for a name the table does not place.
    """
    return tuple(t for t in gates.HAND_HOSTS if t.name != "YPH499")


def test_audit_host_writes_the_rows_and_passes_when_g2_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(gates, "HAND_HOSTS", without_yph499_token())
    paper = tmp_path / "torchcell-library" / "k" / "paper.md"
    paper.parent.mkdir(parents=True)
    paper.write_text("Strain YPH499 (ura3-52) is congenic with S288C.\n")
    run = host_run(tmp_path / "wt", "YPH499")
    host_session(
        run,
        StrainResolution(
            written_name="YPH499",
            outcome="resolved_to_existing_set",
            reference="S288C",
            edits=["ura3-52"],
            quotes=[
                HostQuote(
                    citation_key="k",
                    file="paper.md",
                    quote="Strain YPH499 (ura3-52) is congenic with S288C.",
                )
            ],
        ),
    )
    passing = admissible_verdict(citation_key="k")

    def rehost(worktree: Path, key: str, hosts: tuple[str, ...] = ()) -> object:
        host.verdict_file(worktree, key).write_text(passing.model_dump_json())
        return passing

    monkeypatch.setattr(host, "rehost", rehost)
    monkeypatch.setattr(host, "commit", lambda worktree, paths, subject: None)
    result = stages_module.audit_host(run, CONFIG)
    assert (result.ok, result.blockers, result.tags, result.ask_session) == (
        True,
        [],
        [],
        False,
    )
    assert result.message == (
        "before: G2 blocked:provision: YPH499 has no assembly set\n"
        "after:  G2 pass: G2 pass\n"
        "YPH499: resolved_to_existing_set (S288C plus ura3-52; set "
        "sgd_S288C_R64-4-1_20230830)"
    )
    row = tmp_path / "wt" / "database" / "host_tokens" / "scerevisiae" / "YPH499.json"
    assert json.loads(row.read_text())["resolved_by"] == (
        "onboarding host stage, session s9 (claude-sonnet-5-5)"
    )
    saved = host.HostStageRecord.model_validate_json(
        stages_module.host_record_path("albert2018").read_text()
    )
    assert [a.name for a in saved.aliases()] == ["YPH499"]
    assert stages_module.host_outcomes(["albert2018", "absent"]) == (
        "host resolution: 1 candidates with a record\n"
        "  strain resolved_to_existing_set: 1"
    )


def test_audit_host_sends_an_unverifiable_claim_back_once_and_blocks_on_what_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(gates, "HAND_HOSTS", without_yph499_token())
    (tmp_path / "torchcell-library" / "k").mkdir(parents=True)
    (tmp_path / "torchcell-library" / "k" / "paper.md").write_text("no strain here\n")
    run = host_run(tmp_path / "wt", "YPH499")
    host_session(
        run,
        StrainResolution(
            written_name="YPH499",
            outcome="resolved_to_existing_set",
            reference="S288C",
            quotes=[
                HostQuote(
                    citation_key="k",
                    file="paper.md",
                    quote="YPH499 is congenic with S288C, as stated.",
                )
            ],
            settling_source="Sikorski and Hieter 1989",
        ),
    )
    still = host.read_verdict(tmp_path / "wt", "k")
    monkeypatch.setattr(host, "rehost", lambda worktree, key, hosts=(): still)
    monkeypatch.setattr(host, "commit", lambda worktree, paths, subject: None)
    result = stages_module.audit_host(run, CONFIG)
    assert (result.ok, result.ask_session) == (False, True)
    assert result.blockers == [
        "host YPH499: undetermined (a quote is not in k/paper.md: 'YPH499 is "
        "congenic with S288C, as stated.'; no quote of the resolution is in the "
        "mirror); what would settle it: Sikorski and Hieter 1989",
        "G2 blocked:provision: YPH499 has no assembly set",
    ]
    assert result.tags == [StatusTag.needs_owner_decision, StatusTag.needs_genome]
    assert "  problem: a quote is not in k/paper.md" in result.message
    assert not (tmp_path / "wt" / "database" / "host_tokens").exists()


def test_audit_host_without_an_outcome_adds_nothing(tmp_path: Path) -> None:
    result = stages_module.audit_host(host_run(tmp_path, "YPH499"), CONFIG)
    assert (result.ok, result.message) == (True, "no outcome to read resolutions from")


def test_the_gate_prompt_hands_a_host_with_no_set_to_the_host_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = make_run()
    run.citation_key = "albertGenetics2018"
    text = stages_module.stage_named(StageName.gate).prompt(run, CONFIG)
    assert "is G2 `blocked:provision` (a named host with no assembly set)" in text
    assert "the host stage that follows reads the\n     cited source" in text
