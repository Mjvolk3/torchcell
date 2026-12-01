# tests/torchcell/onboarding/test_claude.py
# [[tests.torchcell.onboarding.test_claude]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_claude.py
"""The headless runner: one credential reaches the child, results parse exactly."""

import json

import pytest

from torchcell.onboarding.claude import (
    ClaudeResult,
    build_command,
    child_env,
    parse_result,
    subscription_accounts,
    usage_lines,
)

ENVIRON = {
    "PATH": "/bin",
    "ANTHROPIC_API_KEY": "key",
    "CLAUDE_CODE_OAUTH_TOKEN": "token",
    "CLAUDE_CODE_SESSION_ID": "parent",
    "ANTHROPIC_BASE_URL": "x",
}
RESULT = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "session_id": "s1",
    "num_turns": 4,
    "total_cost_usd": 0.5,
    "duration_ms": 2500,
    "result": "text",
    "structured_output": {"status": "done", "summary": "x"},
    "usage": {"input_tokens": 1, "server_tool_use": {"web_search_requests": 2}},
    "modelUsage": {
        "m1": {
            "inputTokens": 6,
            "outputTokens": 56,
            "cacheReadInputTokens": 30903,
            "cacheCreationInputTokens": 20586,
        },
        "m2": {"inputTokens": 4, "outputTokens": 4, "cacheReadInputTokens": 97},
    },
}


def stream(*events: dict[str, object]) -> str:
    return "\n".join(json.dumps(e) for e in events)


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


def test_command_streams_carries_the_static_system_prompt_and_is_never_bare() -> None:
    cmd = build_command(
        schema={"type": "object"},
        system_prompt="RULES",
        max_turns=7,
        model="m",
        resume="sid",
    )
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--output-format") + 1] == "stream-json"
    assert "--verbose" in cmd
    assert cmd[cmd.index("--json-schema") + 1] == '{"type": "object"}'
    assert cmd[cmd.index("--append-system-prompt") + 1] == "RULES"
    assert cmd[cmd.index("--max-turns") + 1] == "7"
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert cmd[cmd.index("--model") + 1] == "m"
    assert cmd[cmd.index("--resume") + 1] == "sid"
    assert "WebSearch" in cmd and "--bare" not in cmd


def test_command_omits_model_and_resume_when_unset() -> None:
    cmd = build_command(
        schema={}, system_prompt="", max_turns=1, model=None, resume=None
    )
    assert "--model" not in cmd and "--resume" not in cmd


def test_parse_reads_the_last_result_event_with_usage_and_cache_counters() -> None:
    result = parse_result(
        0, stream({"type": "system"}, {"type": "assistant"}, RESULT, {"type": "system"})
    )
    assert result.session_id == "s1"
    assert result.num_turns == 4
    assert result.cost_usd == 0.5
    assert result.duration_s == 2.5
    assert result.structured == {"status": "done", "summary": "x"}
    assert (result.input_tokens, result.output_tokens) == (10, 60)
    assert (result.cache_read_tokens, result.cache_write_tokens) == (31000, 20586)
    assert result.web_searches == 2
    assert result.api_calls == 0
    assert result.rate_limited is False


def test_a_stream_without_a_result_event_is_an_error_carrying_the_session() -> None:
    result = parse_result(137, stream({"type": "system", "session_id": "s9"}))
    assert result.subtype == "no_result_event"
    assert result.is_error is True and result.structured is None
    assert result.session_id == "s9" and result.returncode == 137


@pytest.mark.parametrize(
    ("fields", "limited"),
    [
        ({"api_error_status": 429, "is_error": True}, True),
        ({"api_error_status": 529, "is_error": True}, True),
        ({"is_error": True, "result": "Claude usage limit reached"}, True),
        ({"is_error": True, "result": "max turns"}, False),
        ({"is_error": False, "result": "the rate limit of the assay"}, False),
    ],
)
def test_rate_limit_detection(fields: dict[str, object], limited: bool) -> None:
    event = {"type": "result", "subtype": "error", **fields}
    assert parse_result(1, stream(event)).rate_limited is limited


def test_a_run_with_structured_output_is_never_rate_limited() -> None:
    assert (
        parse_result(0, stream({**RESULT, "api_error_status": 429})).rate_limited
        is False
    )


def test_a_session_that_returns_twice_sums_turns_and_duration_but_not_cost() -> None:
    first = {**RESULT, "num_turns": 91, "total_cost_usd": 22.87, "duration_ms": 60000}
    last = {**RESULT, "num_turns": 3, "total_cost_usd": 26.79, "duration_ms": 1000}
    calls: list[dict[str, object]] = [{"type": "assistant", "message": {}}] * 5
    result = parse_result(
        0, stream(*calls, first, {"type": "assistant", "message": {}}, last)
    )
    assert result.num_turns == 94
    assert result.duration_s == 61.0
    assert result.cost_usd == 26.79
    assert result.api_calls == 6
    assert result.web_searches == 4


def test_lean_adds_bare_right_after_print_mode() -> None:
    lean = build_command(
        schema={}, system_prompt="", max_turns=1, model=None, resume=None, lean=True
    )
    assert lean[:3] == ["claude", "-p", "--bare"]


ACCOUNTS = {
    "PATH": "/bin",
    "ANTHROPIC_API_KEY": "key",
    "CLAUDE_CODE_OAUTH_TOKEN": "default",
    "CLAUDE_CODE_OAUTH_TOKEN_MJVOLK": "second",
}


def test_account_token_reaches_the_child_under_the_standard_name() -> None:
    assert child_env("subscription", ACCOUNTS, "mjvolk") == {
        "PATH": "/bin",
        "CLAUDE_CODE_OAUTH_TOKEN": "second",
    }


def test_saved_accounts_are_listed_without_the_default() -> None:
    assert subscription_accounts(ACCOUNTS) == ["MJVOLK"]


def test_usage_windows_parse_from_the_rate_limit_event() -> None:
    info = {
        "status": "allowed",
        "resetsAt": 1796644800,
        "rateLimitType": "seven_day",
        "unifiedWindows": {
            "seven_day": {
                "utilization": 0.25,
                "resetsAt": 1796644800,
                "status": "allowed",
            }
        },
    }
    stream = "\n".join(
        json.dumps(e)
        for e in (
            {"type": "rate_limit_event", "rate_limit_info": info},
            {"type": "result", "subtype": "success", "result": "ok"},
        )
    )
    result = parse_result(0, stream)
    assert result.rate_limit_info == info
    assert usage_lines("MJVOLK", result) == [
        "MJVOLK             seven_day  used  25.0%  allowed  "
        "resets 2026-12-07T12:00+00:00"
    ]


def test_a_session_without_a_usage_event_says_so() -> None:
    result = ClaudeResult(
        returncode=1,
        subtype="error",
        is_error=True,
        session_id=None,
        num_turns=0,
        cost_usd=0.0,
        result_text="Invalid token",
        structured=None,
    )
    assert usage_lines(None, result) == [
        "(default)          no usage reported: Invalid token"
    ]
