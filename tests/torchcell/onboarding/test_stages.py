# tests/torchcell/onboarding/test_stages.py
# [[tests.torchcell.onboarding.test_stages]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_stages.py
"""Stage definitions: order, prompt filling, and the file-based checks."""

import json
from pathlib import Path

import pytest

from torchcell.onboarding.stages import (
    STAGES,
    check_build,
    check_mirror,
    check_raw,
    system_prompt,
)
from torchcell.onboarding.state import Candidate, CandidateRun, StageName, StageOutcome


def make_run(worktree: str = "/wt") -> CandidateRun:
    candidate = Candidate(
        slug="albert2018", row_name="Albert 2018 (eQTL)", doi="10.7554/eLife.35471"
    )
    return CandidateRun(candidate=candidate, worktree=worktree)


def test_stages_cover_every_stage_name_in_order() -> None:
    assert [s.name for s in STAGES] == list(StageName)
    assert [s.kind for s in STAGES] == ["code"] + ["model"] * 7


def test_every_model_stage_prompt_fills_without_leftover_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    run = make_run()
    run.citation_key = "albertGenetics2018"
    for stage in STAGES:
        if stage.kind == "code":
            continue
        text = stage.prompt(run)
        assert "Albert 2018 (eQTL)" in text
        assert "feat/scerevisiae-albert2018" in text
        assert f"# Stage: {stage.name}" in text
        assert "{" not in text and "}" not in text
        assert "The data is the data" not in text
    assert str(tmp_path / "torchcell-raw" / "albertGenetics2018") in STAGES[2].prompt(
        run
    )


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
    assert check_mirror(run).ok is True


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
    assert lean.startswith(text) and "# Project brief" in lean
    assert "{" not in lean and "}" not in lean
    assert "Keep tool output small" in text
