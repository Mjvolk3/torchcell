# torchcell/onboarding/db.py
# [[torchcell.onboarding.db]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/db.py
# Test file: tests/torchcell/onboarding/test_db.py
"""One SQLite database of every onboarding run, for studying the pipeline.

The files under ``$DATA_ROOT/torchcell-onboarding/`` stay the source of truth
(state records, the event ledger, one trajectory file per session). ``sync``
rebuilds this database from them, so it can be deleted and remade at any time,
and the same tables can later be loaded into a shared server when several
machines add datasets.

Tables: ``candidates`` (one row per dataset), ``stages`` (one per dataset and
stage, with the outcome and record counts), ``events`` (the ledger: every
session with its model, account, tokens, cost, pipeline commit and prompt
hash), ``trajectory`` (every event of every session's stream, in order, with
the message text and tool name pulled out), ``prompts`` (the prompt each
session was given), ``papers`` (the OCR tool, version and parameters behind each
paper's text) and ``meta``.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, get_args

from torchcell.onboarding.run_ledger import Event, read_events
from torchcell.onboarding.stages import mirror_root
from torchcell.onboarding.state import CandidateRun, all_runs, now, state_root

DB_FILENAME = "onboarding.sqlite"
OCR_PROVENANCE = "paper_ocr_provenance.json"
SQL_TYPES: dict[Any, str] = {int: "INTEGER", float: "REAL", bool: "INTEGER"}

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE candidates (
  slug TEXT PRIMARY KEY, row_name TEXT, doi TEXT, organism TEXT, branch TEXT,
  citation_key TEXT, worktree TEXT, issue INTEGER, next_stage TEXT,
  records_released INTEGER, records_stored INTEGER, cost_usd REAL);
CREATE TABLE stages (
  slug TEXT, stage TEXT, status TEXT, attempts INTEGER, session_id TEXT,
  started_at TEXT, ended_at TEXT, turns INTEGER, cost_usd REAL,
  rate_limit_waits INTEGER, outcome_status TEXT, summary TEXT, blockers TEXT,
  blocker_tags TEXT, records_released INTEGER, records_stored INTEGER,
  check_message TEXT, PRIMARY KEY (slug, stage));
CREATE TABLE trajectory (
  transcript TEXT, seq INTEGER, slug TEXT, stage TEXT, session_id TEXT,
  type TEXT, subtype TEXT, role TEXT, tool TEXT, text TEXT, raw TEXT,
  PRIMARY KEY (transcript, seq));
CREATE TABLE prompts (transcript TEXT PRIMARY KEY, slug TEXT, stage TEXT, prompt TEXT);
CREATE TABLE papers (
  citation_key TEXT PRIMARY KEY, ocr_tool TEXT, ocr_version TEXT, ocr_params TEXT);
CREATE INDEX trajectory_session ON trajectory (session_id);
CREATE INDEX trajectory_tool ON trajectory (tool);
"""


def db_path() -> Path:
    """Where the database lives, beside the files it is built from."""
    return state_root() / DB_FILENAME


def sql_type(annotation: Any) -> str:
    """The column type of a ledger field; ``float | None`` is still REAL."""
    kinds = [a for a in (get_args(annotation) or (annotation,)) if a is not type(None)]
    return SQL_TYPES.get(kinds[0], "TEXT") if len(kinds) == 1 else "TEXT"


def events_ddl() -> str:
    """The ``events`` table, one column per ledger field so none can be missed."""
    columns = ", ".join(
        f"{name} {sql_type(field.annotation)}"
        for name, field in Event.model_fields.items()
    )
    return f"CREATE TABLE events (id INTEGER PRIMARY KEY, {columns})"


def message_parts(event: dict[str, Any]) -> tuple[str, str, str]:
    """Role, tool name and text of one stream event; empty where it has none."""
    message = event.get("message")
    if not isinstance(message, dict):
        return (
            "",
            "",
            str(event.get("result", "")) if event.get("type") == "result" else "",
        )
    content = message.get("content")
    blocks = content if isinstance(content, list) else []
    tools = [b["name"] for b in blocks if b.get("type") == "tool_use"]
    texts = [
        b.get("text") or json.dumps(b.get("input") or b.get("content") or "")
        for b in blocks
        if b.get("type") in ("text", "tool_use", "tool_result")
    ]
    text = content if isinstance(content, str) else "\n".join(texts)
    return str(message.get("role", "")), ",".join(tools), text


def stream_events(transcript: Path) -> list[tuple[dict[str, Any], str]]:
    """Every event of one session file, each with its own JSON text.

    A ``.jsonl`` file is the event stream, one event per line. The first
    pipeline runs wrote a ``.json`` file instead: one document holding the
    final result, or a list of events.
    """
    text = transcript.read_text()
    if transcript.suffix == ".json":
        document = json.loads(text)
        events = document if isinstance(document, list) else [document]
        return [(e, json.dumps(e)) for e in events]
    # Split on newlines only: a message can hold other Unicode line separators.
    return [(json.loads(line), line) for line in text.split("\n") if line[:1] == "{"]


def trajectory_rows(transcript: Path, slug: str, stage: str) -> list[tuple[Any, ...]]:
    """One row per event of a session's stream, in order."""
    rows = []
    for seq, (event, raw) in enumerate(stream_events(transcript)):
        role, tool, text = message_parts(event)
        rows.append(
            (
                str(transcript), seq, slug, stage, event.get("session_id", ""),
                event.get("type", ""), event.get("subtype", "") or "", role, tool,
                text, raw,
            )
        )  # fmt: skip
    return rows


def candidate_row(run: CandidateRun) -> tuple[Any, ...]:
    """One ``candidates`` row."""
    c = run.candidate
    released, stored = run.record_counts()
    return (
        c.slug, c.row_name, c.doi, c.organism, c.branch, run.citation_key,
        run.worktree, run.issue, run.next_stage(), released, stored,
        run.total_cost_usd(),
    )  # fmt: skip


def stage_rows(run: CandidateRun) -> list[tuple[Any, ...]]:
    """One ``stages`` row per stage of one candidate."""
    rows = []
    for name, r in run.stages.items():
        o = r.outcome
        rows.append(
            (
                run.candidate.slug, name, r.status, r.attempts, r.session_id,
                r.started_at, r.ended_at, r.turns, r.cost_usd, r.rate_limit_waits,
                o.status if o else None, o.summary if o else None,
                json.dumps(o.blockers) if o else None,
                json.dumps(o.blocker_tags) if o else None,
                o.records_released if o else None, o.records_stored if o else None,
                r.check_message,
            )
        )  # fmt: skip
    return rows


def paper_row(citation_key: str) -> tuple[Any, ...] | None:
    """The OCR provenance of one paper's text, when the mirror records it."""
    path = mirror_root() / citation_key / OCR_PROVENANCE
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    return (
        citation_key, record.get("tool"), record.get("version"),
        json.dumps(record.get("params")),
    )  # fmt: skip


def placeholders(row: tuple[Any, ...]) -> str:
    """``?, ?, ...`` for one row."""
    return ", ".join("?" * len(row))


def sync(path: Path | None = None) -> dict[str, int]:
    """Rebuild the database from the files; return the row count of each table."""
    path = path or db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    building = path.with_suffix(".building")
    building.unlink(missing_ok=True)
    runs = all_runs()
    events = read_events()
    with sqlite3.connect(building) as db:
        db.executescript(SCHEMA)
        db.execute(events_ddl())
        db.execute("INSERT INTO meta VALUES ('synced_at', ?)", (now(),))
        db.execute("INSERT INTO meta VALUES ('state_root', ?)", (str(state_root()),))
        for run in runs:
            row = candidate_row(run)
            db.execute(f"INSERT INTO candidates VALUES ({placeholders(row)})", row)
            for stage_row in stage_rows(run):
                db.execute(
                    f"INSERT INTO stages VALUES ({placeholders(stage_row)})", stage_row
                )
            paper = paper_row(run.citation_key) if run.citation_key else None
            if paper:
                db.execute("INSERT OR REPLACE INTO papers VALUES (?, ?, ?, ?)", paper)
            for name, record in run.stages.items():
                for transcript in dict.fromkeys(record.transcripts):
                    file = Path(transcript)
                    if not file.exists():
                        continue
                    rows = trajectory_rows(file, run.candidate.slug, name)
                    db.executemany(
                        "INSERT INTO trajectory VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows
                    )
                    prompt = file.with_suffix(".prompt.md")
                    db.execute(
                        "INSERT INTO prompts VALUES (?, ?, ?, ?)",
                        (
                            transcript,
                            run.candidate.slug,
                            name,
                            prompt.read_text() if prompt.exists() else None,
                        ),
                    )
        fields = list(Event.model_fields)
        db.executemany(
            f"INSERT INTO events ({', '.join(fields)}) VALUES "
            f"({', '.join('?' * len(fields))})",
            [tuple(getattr(e, f) for f in fields) for e in events],
        )
        counts = {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in (
                "candidates",
                "stages",
                "events",
                "trajectory",
                "prompts",
                "papers",
            )
        }
    building.replace(path)
    return counts
