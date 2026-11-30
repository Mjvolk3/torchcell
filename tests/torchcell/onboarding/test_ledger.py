# tests/torchcell/onboarding/test_ledger.py
# [[tests.torchcell.onboarding.test_ledger]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_ledger.py
"""The event ledger: append and read back, prompt hashing, the report's numbers."""

from pathlib import Path

import pytest

from torchcell.onboarding.ledger import (
    append_event,
    new_event,
    read_events,
    report,
    sha256_text,
)


def test_sha256_text_is_the_hex_digest_of_the_utf8_bytes() -> None:
    assert sha256_text("abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_events_append_and_read_back_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert read_events() == []
    first = new_event("r1", "albert2018", "gate", "session").model_copy(
        update={"cost_usd": 1.5, "pipeline_commit": "abc", "prompt_sha256": "p"}
    )
    second = new_event("r1", "albert2018", "gate", "check").model_copy(
        update={"status": "failed", "message": "line one\nno verdict"}
    )
    append_event(first)
    append_event(second)
    assert read_events() == [first, second]
    assert (tmp_path / "torchcell-onboarding" / "events.jsonl").read_text().count(
        "\n"
    ) == 2


def test_report_totals_sessions_and_computes_the_cache_read_share() -> None:
    def session(stage: str, cost: float, read: int, write: int) -> object:
        return new_event("r", "s", stage, "session").model_copy(
            update={
                "turns": 10,
                "cost_usd": cost,
                "cache_read_tokens": read,
                "cache_write_tokens": write,
                "input_tokens": 0,
            }
        )

    events = [
        session("gate", 1.0, 300, 100),
        session("gate", 2.0, 300, 100),
        new_event("r", "s", "gate", "rate_limited"),
        new_event("r", "s", "gate", "check").model_copy(
            update={"status": "failed", "message": "x\nno verdict"}
        ),
        new_event("r", "s", "gate", "stage_end").model_copy(
            update={"status": "passed"}
        ),
    ]
    lines = report(events).splitlines()  # type: ignore[arg-type]
    assert lines[1].split() == ["gate", "2", "20", "3.00", "0.75", "1"]
    assert "gate passed: 1" in lines
    assert "1x gate: no verdict" in lines
