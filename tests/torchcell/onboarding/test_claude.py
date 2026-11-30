# tests/torchcell/onboarding/test_claude.py
# [[tests.torchcell.onboarding.test_claude]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_claude.py
"""The headless runner: one credential reaches the child, results parse exactly."""

import json

import pytest

from torchcell.onboarding.claude import build_command, child_env, parse_result

ENVIRON = {
    "PATH": "/bin",
    "ANTHROPIC_API_KEY": "key",
    "CLAUDE_CODE_OAUTH_TOKEN": "token",
    "CLAUDE_CODE_SESSION_ID": "parent",
    "ANTHROPIC_BASE_URL": "x",
}


def test_api_key_credential_passes_only_the_key() -> None:
    assert child_env("api_key", ENVIRON) == {"PATH": "/bin", "ANTHROPIC_API_KEY": "key"}


def test_subscription_credential_removes_the_key() -> None:
    assert child_env("subscription", ENVIRON) == {
        "PATH": "/bin",
        "CLAUDE_CODE_OAUTH_TOKEN": "token",
    }


def test_missing_credential_is_an_error() -> None:
    with pytest.raises(KeyError):
        child_env("subscription", {"PATH": "/bin", "ANTHROPIC_API_KEY": "key"})


def test_command_carries_schema_limits_and_never_bare() -> None:
    cmd = build_command(schema={"type": "object"}, max_turns=7, model="m", resume="sid")
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--json-schema") + 1] == '{"type": "object"}'
    assert cmd[cmd.index("--max-turns") + 1] == "7"
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert cmd[cmd.index("--model") + 1] == "m"
    assert cmd[cmd.index("--resume") + 1] == "sid"
    assert "--bare" not in cmd


def test_command_omits_model_and_resume_when_unset() -> None:
    cmd = build_command(schema={}, max_turns=1, model=None, resume=None)
    assert "--model" not in cmd and "--resume" not in cmd


def test_parse_reads_the_structured_output() -> None:
    stdout = json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "session_id": "s1",
            "num_turns": 4,
            "total_cost_usd": 0.5,
            "result": "text",
            "structured_output": {"status": "done", "summary": "x"},
        }
    )
    result = parse_result(0, stdout)
    assert result.session_id == "s1"
    assert result.num_turns == 4
    assert result.cost_usd == 0.5
    assert result.structured == {"status": "done", "summary": "x"}


def test_parse_takes_the_result_object_from_a_list_and_reports_absent_output() -> None:
    stdout = json.dumps(
        [
            {"type": "system"},
            {"type": "result", "subtype": "error_max_turns", "is_error": True},
            {"type": "task_notification"},
        ]
    )
    result = parse_result(1, stdout)
    assert result.subtype == "error_max_turns"
    assert result.is_error is True
    assert result.structured is None
    assert result.returncode == 1
