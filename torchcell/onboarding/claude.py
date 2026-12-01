# torchcell/onboarding/claude.py
# [[torchcell.onboarding.claude]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/claude.py
# Test file: tests/torchcell/onboarding/test_claude.py
"""Run one headless Claude Code session and read back its typed result.

Each model stage of the pipeline is one ``claude -p`` process whose working
directory is the candidate's worktree. The stage prompt goes in on stdin; the
static rules go in as an appended system prompt, identical for every candidate,
so they sit in the cached prefix and are read from cache by every later session.
The run streams every event (``--output-format stream-json``) and the whole
stream is written to a ``.jsonl`` trajectory file; the last ``result`` event
carries the answer validated against the stage's JSON schema, the token usage
and the cache counters.

Credentials: ``api_key`` passes ``ANTHROPIC_API_KEY`` through; ``subscription``
passes ``CLAUDE_CODE_OAUTH_TOKEN`` (from ``claude setup-token``) and removes the API
key, because in ``-p`` mode an API key always wins when both are present
(https://code.claude.com/docs/en/authentication). ``--bare`` (lean stages)
ignores the subscription token, so it needs the API key.

Several subscription accounts can sit side by side in ``.env``, each token
saved as ``CLAUDE_CODE_OAUTH_TOKEN_<ACCOUNT>`` (``CLAUDE_CODE_OAUTH_TOKEN_MJVOLK``).
The config's ``account`` picks one, and the child receives it under the
standard name. A subscription session reports its plan's usage windows in a
``rate_limit_event``; ``poll_usage`` reads them with a one-turn session.
"""

import json
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from torchcell.onboarding.config import Credential

CREDENTIAL_VAR: dict[Credential, str] = {
    "api_key": "ANTHROPIC_API_KEY",
    "subscription": "CLAUDE_CODE_OAUTH_TOKEN",
}
ACCOUNT_TOKEN = re.compile(r"^CLAUDE_CODE_OAUTH_TOKEN_([A-Z0-9_]+)$")
USAGE_POLL_MODEL = "claude-haiku-5-5"
ALLOWED_TOOLS = (
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "Bash",
    "WebFetch",
    "WebSearch",
    "Skill",
)
# Text an API or usage limit leaves in a failed run's result. The 429 and 529
# status codes are the reliable signal; the phrases cover a limit reported as text.
RATE_LIMIT_STATUS = (429, 529)
RATE_LIMIT_PHRASES = ("rate limit", "rate_limit", "usage limit", "overloaded")


class ClaudeResult(BaseModel):
    """The fields of a headless run's final ``result`` event that the pipeline uses."""

    returncode: int
    subtype: str
    is_error: bool
    session_id: str | None
    num_turns: int
    cost_usd: float
    api_calls: int = 0
    result_text: str
    structured: dict[str, Any] | None
    api_error_status: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    web_searches: int = 0
    duration_s: float = 0.0
    rate_limit_info: dict[str, Any] | None = None

    @property
    def rate_limited(self) -> bool:
        """Whether the run ended on a rate or usage limit and is worth relaunching."""
        if self.structured is not None:
            return False
        if self.api_error_status in RATE_LIMIT_STATUS:
            return True
        text = self.result_text.lower()
        return self.is_error and any(p in text for p in RATE_LIMIT_PHRASES)


def source_var(credential: Credential, account: str | None) -> str:
    """The variable the credential is saved under: account name last when given."""
    wanted = CREDENTIAL_VAR[credential]
    return f"{wanted}_{account.upper()}" if account else wanted


def child_env(
    credential: Credential, environ: dict[str, str], account: str | None = None
) -> dict[str, str]:
    """The environment for the child process, carrying exactly one credential.

    Variables this session set for itself (``CLAUDE*``, ``ANTHROPIC*``), which
    covers every account's saved credential, are dropped so a pipeline launched
    from inside Claude Code starts a clean session; the chosen credential goes
    in under its standard name.
    """
    wanted = CREDENTIAL_VAR[credential]
    env = {
        k: v for k, v in environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))
    }
    env[wanted] = environ[source_var(credential, account)]
    return env


def subscription_accounts(environ: dict[str, str]) -> list[str]:
    """Account names with a saved ``CLAUDE_CODE_OAUTH_TOKEN_<ACCOUNT>``, sorted."""
    return sorted(m.group(1) for k in environ if (m := ACCOUNT_TOKEN.match(k)))


def build_command(
    *,
    schema: dict[str, Any],
    system_prompt: str,
    max_turns: int,
    model: str | None,
    resume: str | None,
    lean: bool = False,
) -> list[str]:
    """The ``claude -p`` argument list for one stage session.

    ``lean`` adds ``--bare``: the session skips CLAUDE.md, memory, skills and most
    tool definitions, which cuts the fixed prompt from about 64k tokens to about
    4k (measured 2026-11-30). It leaves only Bash, Edit and Read, so it suits
    coding stages and not ones that need web search, and it needs an API key.
    """
    cmd = [
        "claude",
        "-p",
        *(["--bare"] if lean else []),
        "--output-format",
        "stream-json",
        "--verbose",
        "--json-schema",
        json.dumps(schema),
        "--append-system-prompt",
        system_prompt,
        "--max-turns",
        str(max_turns),
        "--permission-mode",
        "dontAsk",
        "--allowedTools",
        *ALLOWED_TOOLS,
    ]
    if model:
        cmd += ["--model", model]
    if resume:
        cmd += ["--resume", resume]
    return cmd


def parse_result(returncode: int, stdout: str) -> ClaudeResult:
    """Read the last ``result`` event of a streamed run.

    A stream with no ``result`` event (the process died first) parses to an error
    result whose text is the tail of what was printed.
    """
    events = []
    # Newlines only: a message can hold other Unicode line separators.
    for line in stdout.split("\n"):
        if line.startswith("{"):
            events.append(json.loads(line))
    results = [e for e in events if e.get("type") == "result"]
    if not results:
        return ClaudeResult(
            returncode=returncode,
            subtype="no_result_event",
            is_error=True,
            session_id=next(
                (e["session_id"] for e in events if e.get("session_id")), None
            ),
            num_turns=0,
            cost_usd=0.0,
            result_text=stdout[-600:],
            structured=None,
        )
    payload = results[-1]
    # A session that returns more than once emits one result event per segment.
    # Cost and modelUsage are cumulative; turns, duration and web searches are
    # per segment and are summed here. modelUsage carries the token totals.
    models = (payload.get("modelUsage") or {}).values()

    def tokens(key: str) -> int:
        return int(sum(m.get(key, 0) for m in models))

    return ClaudeResult(
        returncode=returncode,
        subtype=str(payload.get("subtype", "")),
        is_error=bool(payload.get("is_error", False)),
        session_id=payload.get("session_id"),
        num_turns=sum(int(r.get("num_turns", 0)) for r in results),
        api_calls=sum(
            1 for e in events if e.get("type") == "assistant" and "message" in e
        ),
        cost_usd=float(payload.get("total_cost_usd", 0.0)),
        result_text=str(payload.get("result", "")),
        structured=payload.get("structured_output"),
        api_error_status=payload.get("api_error_status"),
        input_tokens=tokens("inputTokens"),
        output_tokens=tokens("outputTokens"),
        cache_read_tokens=tokens("cacheReadInputTokens"),
        cache_write_tokens=tokens("cacheCreationInputTokens"),
        web_searches=sum(
            int(
                ((r.get("usage") or {}).get("server_tool_use") or {}).get(
                    "web_search_requests", 0
                )
            )
            for r in results
        ),
        duration_s=sum(float(r.get("duration_ms", 0)) for r in results) / 1000.0,
        rate_limit_info=next(
            (
                e["rate_limit_info"]
                for e in reversed(events)
                if e.get("type") == "rate_limit_event"
            ),
            None,
        ),
    )


def run_claude(
    prompt: str,
    *,
    cwd: Path,
    schema: dict[str, Any],
    system_prompt: str,
    max_turns: int,
    transcript: Path,
    credential: Credential,
    model: str | None = None,
    resume: str | None = None,
    lean: bool = False,
    account: str | None = None,
) -> ClaudeResult:
    """Run one session in ``cwd``, stream its trajectory to disk, return the result.

    ``transcript`` receives the event stream as it is produced, so a running
    session can be watched with ``tail -f``; the prompt and stderr go beside it.
    """
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.with_suffix(".prompt.md").write_text(prompt)
    with (
        transcript.open("w") as out,
        transcript.with_suffix(".stderr.txt").open("w") as err,
    ):
        proc = subprocess.run(
            build_command(
                schema=schema,
                system_prompt=system_prompt,
                max_turns=max_turns,
                model=model,
                resume=resume,
                lean=lean,
            ),
            input=prompt,
            cwd=cwd,
            env=child_env(credential, dict(os.environ), account),
            stdout=out,
            stderr=err,
            text=True,
        )
    return parse_result(proc.returncode, transcript.read_text())


def poll_usage(account: str | None, cwd: Path) -> ClaudeResult:
    """One one-turn session on a subscription account, to read its usage windows.

    The plan's windows come back in ``rate_limit_info``. The poll itself spends
    a few thousand tokens of the allowance; ``cwd`` should be an empty directory
    so no project instructions are loaded.
    """
    proc = subprocess.run(
        [
            "claude",
            "-p",
            "--model",
            USAGE_POLL_MODEL,
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            "1",
        ],
        input="Reply with the single word: ok",
        cwd=cwd,
        env=child_env("subscription", dict(os.environ), account),
        capture_output=True,
        text=True,
    )
    return parse_result(proc.returncode, proc.stdout)


def poll_account(account: str) -> dict[str, Any]:
    """The usage one saved account reports; an account that reports none is an error.

    A token that does not authenticate ends here, so a rotation never treats a
    broken account as an empty one.
    """
    with tempfile.TemporaryDirectory() as empty:
        result = poll_usage(account, Path(empty))
    if result.rate_limit_info is None:
        raise RuntimeError(
            f"account {account} reported no usage: {result.result_text[:200]}"
        )
    return result.rate_limit_info


def usage_lines(account: str | None, result: ClaudeResult) -> list[str]:
    """Printable usage of one account: one line per reported window."""
    name = account or "(default)"
    info = result.rate_limit_info
    if info is None:
        return [f"{name:<18} no usage reported: {result.result_text[:120]}"]
    windows = info.get("unifiedWindows") or {info["rateLimitType"]: info}
    return [
        f"{name:<18} {window:<10} used {w.get('utilization', float('nan')):6.1%}  "
        f"{w['status']:<8} resets "
        f"{datetime.fromtimestamp(w['resetsAt'], UTC).isoformat(timespec='minutes')}"
        for window, w in windows.items()
    ]
