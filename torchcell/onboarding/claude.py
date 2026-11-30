# torchcell/onboarding/claude.py
# [[torchcell.onboarding.claude]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/claude.py
# Test file: tests/torchcell/onboarding/test_claude.py
"""Run one headless Claude Code session and read back its typed result.

Each model stage of the pipeline is one ``claude -p`` process whose working
directory is the candidate's worktree. The prompt goes in on stdin, the final
answer comes back as JSON validated against the stage's schema, and the raw JSON
is written to a transcript file for debugging.

Credentials: ``api_key`` passes ``ANTHROPIC_API_KEY`` through; ``subscription``
passes ``CLAUDE_CODE_OAUTH_TOKEN`` (from ``claude setup-token``) and removes the API
key, because in ``-p`` mode an API key always wins when both are present
(https://code.claude.com/docs/en/authentication). ``--bare`` is never used: it
skips CLAUDE.md and ignores the subscription token.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

Credential = Literal["api_key", "subscription"]
CREDENTIAL_VAR: dict[Credential, str] = {
    "api_key": "ANTHROPIC_API_KEY",
    "subscription": "CLAUDE_CODE_OAUTH_TOKEN",
}
ALLOWED_TOOLS = (
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "Bash",
    "WebFetch",
    "WebSearch",
)


class ClaudeResult(BaseModel):
    """The fields of a headless run's final JSON object that the pipeline uses."""

    returncode: int
    subtype: str
    is_error: bool
    session_id: str | None
    num_turns: int
    cost_usd: float
    result_text: str
    structured: dict[str, Any] | None


def child_env(credential: Credential, environ: dict[str, str]) -> dict[str, str]:
    """The environment for the child process, carrying exactly one credential.

    Variables this session set for itself (``CLAUDE*``, ``ANTHROPIC*``) are dropped
    so a pipeline launched from inside Claude Code starts a clean session.
    """
    wanted = CREDENTIAL_VAR[credential]
    env = {
        k: v for k, v in environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))
    }
    env[wanted] = environ[wanted]
    return env


def build_command(
    *, schema: dict[str, Any], max_turns: int, model: str | None, resume: str | None
) -> list[str]:
    """The ``claude -p`` argument list for one stage session."""
    cmd = [
        "claude",
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(schema),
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
    """Read the final JSON object of a ``--output-format json`` run."""
    payload = json.loads(stdout)
    # A run that streamed several objects ends with the one typed "result".
    if isinstance(payload, list):
        payload = next(p for p in reversed(payload) if p.get("type") == "result")
    return ClaudeResult(
        returncode=returncode,
        subtype=str(payload.get("subtype", "")),
        is_error=bool(payload.get("is_error", False)),
        session_id=payload.get("session_id"),
        num_turns=int(payload.get("num_turns", 0)),
        cost_usd=float(payload.get("total_cost_usd", 0.0)),
        result_text=str(payload.get("result", "")),
        structured=payload.get("structured_output"),
    )


def run_claude(
    prompt: str,
    *,
    cwd: Path,
    schema: dict[str, Any],
    max_turns: int,
    transcript: Path,
    credential: Credential,
    model: str | None = None,
    resume: str | None = None,
) -> ClaudeResult:
    """Run one session in ``cwd``, write its transcript, return the parsed result."""
    proc = subprocess.run(
        build_command(schema=schema, max_turns=max_turns, model=model, resume=resume),
        input=prompt,
        cwd=cwd,
        env=child_env(credential, dict(os.environ)),
        capture_output=True,
        text=True,
    )
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(
        json.dumps(
            {
                "prompt": prompt,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            },
            indent=1,
        )
    )
    return parse_result(proc.returncode, proc.stdout)
