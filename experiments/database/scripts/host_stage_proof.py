# experiments/database/scripts/host_stage_proof.py
# [[experiments.database.scripts.host_stage_proof]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/host_stage_proof.py
"""Run the onboarding host stage on gate-blocked rows, without touching their branches.

The host stage (``torchcell.onboarding.stages``, ``host``) writes rows and a verdict
into a candidate's worktree and commits them on its branch. To prove the stage end to
end before it lands, this script runs the REAL stage (the real orchestrator, the real
session runner, the real genome lookup) for a few currently gate-blocked rows, each in
a throwaway detached worktree of THIS checkout that holds a copy of the row's committed
verdict. Nothing is written to a candidate's own branch, state record or ledger:

- the verdict is read with ``git show <candidate branch>:database/candidates/<key>.json``;
- the pipeline's state root is swapped for ``torchcell-onboarding-host-proof`` under
  ``$DATA_ROOT``, so the run records, the transcripts and the ledger of the proof sit
  beside the real ones and never in them;
- a genome deposit is refused: a lookup that would fetch a new set into the shared
  tier stops the proof for that row instead (the deposit path is covered by the
  hermetic tests and by a read-back of a set the tier already holds).

For rows named with ``--in-tier STRAIN``, the genome sub-step is also run by name
against the real tier and public sources: it must land on a set the tier already holds
and verify it sha256 by sha256 (``in_tier``), with its source row written to a scratch
directory.

Output: ``experiments/database/results/host_stage_proof.json``, one entry per row with
the pipeline commit it ran at, G2 before and after, each host's resolution, the stage's
status, its sessions and its cost as the ledger recorded them. An invocation replaces
the entries of the rows it names and keeps the others.

Usage (from the repository root, with the checkout importable)::

    python experiments/database/scripts/host_stage_proof.py \
        --slug lian2017 --slug jackson2023 --slug skelly2013 \
        --slug cubillos2013 --in-tier DBVPG6765 --in-tier Y12 --account MJVOLK

``--free-pass OUT.json`` runs only what the stage does before any session (its
precondition: G2 re-evaluated by code against the current host table) and writes one
entry per row to ``OUT.json``; no session is spent and the proof file is not touched.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from torchcell.onboarding import host, orchestrator, stages, state
from torchcell.onboarding.config import PipelineConfig
from torchcell.onboarding.run_ledger import read_events
from torchcell.onboarding.state import CandidateRun, StageName, load_run, save_run
from torchcell.sequence.genome import provision
from torchcell.sequence.genome.lookup import ORGANISMS

REPO = Path(__file__).resolve().parents[3]
PROOF_STATE = "torchcell-onboarding-host-proof"
RESULTS = REPO / "experiments" / "database" / "results" / "host_stage_proof.json"


def git(cwd: Path, *args: str) -> str:
    """Run git and return its stdout; a failing call raises."""
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout


def refuse_deposit(*args: Any, **kwargs: Any) -> Any:
    """Stand in for ``provision.provision`` during the proof."""
    raise RuntimeError("proof run: a new deposit into the shared tier is not made here")


def proof_run(real: CandidateRun, root: Path) -> CandidateRun:
    """A copy of the candidate's run in a detached worktree holding its verdict."""
    key = str(real.citation_key)
    blob = f"{real.candidate.branch}:{host.VERDICTS_RELPATH}/{key}.json"
    head = git(REPO, "rev-parse", "--short=9", "HEAD").strip()
    worktree = root / "worktrees" / f"{real.candidate.slug}-{head}"
    if not worktree.exists():
        git(REPO, "worktree", "add", "--detach", str(worktree), "HEAD")
    committed = subprocess.run(
        ["git", "cat-file", "-e", blob], cwd=REPO, capture_output=True
    )
    if committed.returncode == 0:
        path = host.verdict_file(worktree, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(git(REPO, "show", blob))
        host.commit(
            worktree,
            [f"{host.VERDICTS_RELPATH}/{key}.json"],
            f"chore(proof): {real.candidate.slug} verdict as its branch holds it",
        )
    # A branch with no committed verdict (Strope 2015) gets none here either: the
    # stage's own precondition then says so, which is what the proof records.
    run = CandidateRun(
        candidate=real.candidate, worktree=str(worktree), citation_key=key
    )
    for name in (StageName.mirror, StageName.gate):
        run.stages[name] = real.stages[name].model_copy(update={"cost_usd": 0.0})
    save_run(run)
    return run


def stage_entry(slug: str, ctx: orchestrator.Context) -> dict[str, Any]:
    """Run the host stage for one row's proof copy; what happened, as JSON."""
    run = load_run(slug)
    worktree, key = Path(run.worktree), str(run.citation_key)
    before = host.read_verdict(worktree, key)
    status = orchestrator.run_stage(run, stages.stage_named(StageName.host), ctx)
    after = host.read_verdict(worktree, key)
    record = run.stages[StageName.host]
    saved = stages.host_record_path(slug)
    sessions = [e for e in read_events() if e.slug == slug and e.kind == "session"]
    return {
        "slug": slug,
        "pipeline_commit": ctx.commit,
        "row_name": run.candidate.row_name,
        "citation_key": key,
        "gate_stage_status": run.stages[StageName.gate].status,
        "g2_before": host.g2_line(before),
        "g2_after": host.g2_line(after),
        "verdict_before": before.outcome,
        "verdict_after": after.outcome,
        "unresolved_before": [h.name for h in host.unresolved_hosts(before)],
        "unresolved_after": [h.name for h in host.unresolved_hosts(after)],
        "host_stage_status": status,
        "check_message": record.check_message,
        "blockers": record.outcome.blockers if record.outcome else [],
        "sessions": len(sessions),
        "turns": record.turns,
        "cost_usd": round(record.cost_usd, 4),
        "models": sorted({e.model for e in sessions}),
        "record": json.loads(saved.read_text()) if saved.exists() else None,
        "commits": git(worktree, "log", "--format=%s", "HEAD~3..HEAD").splitlines(),
    }


def free_entry(slug: str, ctx: orchestrator.Context) -> dict[str, Any]:
    """The stage's free pass for one row's proof copy: its precondition, no session.

    What code settles before any session is spent (``stages.host_precondition``): G2
    re-evaluated against the current host table, and whether a session would follow.
    A row whose G2 already passes is also re-evaluated here (the stage itself leaves
    it alone), so that a re-evaluation that would regress a passing G2 shows.
    """
    run = load_run(slug)
    worktree, key = Path(run.worktree), str(run.citation_key)
    entry: dict[str, Any] = {
        "slug": slug,
        "pipeline_commit": ctx.commit,
        "row_name": run.candidate.row_name,
        "citation_key": key,
    }
    if not host.verdict_file(worktree, key).is_file():
        result = stages.host_precondition(run, ctx.config)
        return {**entry, "precondition_ok": result.ok, "blockers": result.blockers}
    before = host.read_verdict(worktree, key)
    result = stages.host_precondition(run, ctx.config)
    after = host.read_verdict(worktree, key)
    again = host.rehost(worktree, key)
    return {
        **entry,
        "g2_before": host.g2_line(before),
        "g2_after": host.g2_line(after),
        "g2_after_a_forced_re_evaluation": host.g2_line(again),
        "precondition_ok": result.ok,
        "precondition_message": result.message,
        "blockers": result.blockers,
        "session_would_follow": result.ok and host.needs_session(after),
        "unresolved_after": [h.name for h in host.unresolved_hosts(after)],
        "sessions": 0,
    }


def in_tier_entry(strain: str, organism: str, root: Path) -> dict[str, Any]:
    """The genome sub-step by name for a strain whose set the tier already holds."""
    found = host.genome_step(
        strain,
        ORGANISMS[organism],
        citation_key="host_stage_proof",
        staging_root=root / "staging",
        data_root=os.environ["DATA_ROOT"],
        sources_dir=root / "genome_sources",
        today=date.today().isoformat(),
    )
    return {
        "strain": strain,
        "outcome": found.outcome,
        "assembly_set": found.assembly_set,
        "lookup": found.lookup.summary,
        "queries": len(found.lookup.queries),
        "readback": found.readback.model_dump() if found.readback else None,
        "source_row": found.source_row,
    }


def main() -> None:
    """Run the proof and write its result file."""
    load_dotenv(REPO / ".env")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slug", action="append", default=[])
    parser.add_argument("--in-tier", action="append", default=[])
    parser.add_argument("--organism", default="scerevisiae")
    parser.add_argument("--account", required=True)
    parser.add_argument(
        "--free-pass",
        metavar="OUT_JSON",
        help="run only the stage's precondition (no session, no cost) for each "
        "--slug and write the entries to this file, leaving the proof file alone",
    )
    parser.add_argument(
        "--out",
        default=str(RESULTS),
        help="where the proof entries are written (default: the tracked proof file)",
    )
    args = parser.parse_args()
    real = {slug: load_run(slug) for slug in args.slug}
    # From here on every state read and write is the proof's own.
    # The free pass keeps its own state root, so it never replaces a proof's records.
    state.STATE_DIRNAME = PROOF_STATE + ("-free" if args.free_pass else "")
    provision.provision = refuse_deposit
    root = state.state_root()
    config = PipelineConfig.model_validate(
        {
            "credential": "subscription",
            "account": args.account,
            "limits": {"launch_interval_s": 0, "max_attempts": 2},
        }
    )
    ctx = orchestrator.Context(config, schema_records=lambda: [])
    if args.free_pass:
        free = []
        for slug in args.slug:
            proof_run(real[slug], root)
            free.append(free_entry(slug, ctx))
            print(json.dumps(free[-1], indent=1), flush=True)
        Path(args.free_pass).write_text(json.dumps(free, indent=2) + "\n")
        print(args.free_pass)
        return
    entries = []
    for slug in args.slug:
        proof_run(real[slug], root)
        entries.append(stage_entry(slug, ctx))
        print(json.dumps({k: entries[-1][k] for k in ("slug", "g2_before", "g2_after",
              "host_stage_status", "cost_usd")}, indent=1), flush=True)  # fmt: skip
    tier = [in_tier_entry(s, args.organism, root) for s in args.in_tier]
    results = Path(args.out)
    previous = json.loads(results.read_text()) if results.exists() else {}
    rows = {e["slug"]: e for e in previous.get("rows", [])}
    for kept in rows.values():
        # An entry written before each row carried its own commit: the commit of the
        # invocation that wrote the file it is read from.
        kept.setdefault("pipeline_commit", previous["pipeline_commit"])
    rows.update({e["slug"]: e for e in entries})
    strains = {e["strain"]: e for e in previous.get("in_tier", [])}
    strains.update({e["strain"]: e for e in tier})
    results.write_text(
        json.dumps(
            {
                "pipeline_dirty": ctx.dirty,
                "run_on": date.today().isoformat(),
                "state_root": str(root),
                "account": args.account,
                "total_cost_usd": round(sum(e["cost_usd"] for e in rows.values()), 4),
                "rows": list(rows.values()),
                "in_tier": list(strains.values()),
            },
            indent=2,
        )
        + "\n"
    )
    print(results)


if __name__ == "__main__":
    main()
