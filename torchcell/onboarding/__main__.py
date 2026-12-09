# torchcell/onboarding/__main__.py
# [[torchcell.onboarding.__main__]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/__main__.py
"""Command line for the dataset onboarding pipeline.

    python -m torchcell.onboarding preflight
    python -m torchcell.onboarding init   --batch batch.json
    python -m torchcell.onboarding run    --slug albert2018 [--until gate]
    python -m torchcell.onboarding batch  --batch batch.json [--hours 12]
    python -m torchcell.onboarding capture-si --batch batch.json
    python -m torchcell.onboarding reocr  --slug boer2010 --file paper.pdf \
        --page 2 --lost-value "..." [--mode ocr] [--dpi 300] [--stage review]
    python -m torchcell.onboarding retry  [--slug s] [--tag needs-genome]
    python -m torchcell.onboarding retry  --slug lee2014 --stage loader \
        --source owner|operator (--instruction "..." | --instruction-file ruling.md)
    python -m torchcell.onboarding status
    python -m torchcell.onboarding report
    python -m torchcell.onboarding register --slug albert2018 [--check]
    python -m torchcell.onboarding register --resolve [--worktree .]
    python -m torchcell.onboarding schema-grounding --worktree <path> [--compare-only]
    python -m torchcell.onboarding host   --slug kaplan2009
    python -m torchcell.onboarding genome --organism scerevisiae --strain W303

A batch file is a JSON list of ``{"row_name", "doi"}`` objects (``slug`` and
``organism`` optional). ``init`` creates one worktree and one state record per row;
``run`` and ``batch`` advance records that exist, resuming where each stopped.
``batch`` keeps its workers busy for ``--hours``, starting a candidate as soon as
its paper reaches the mirror. The mirror stage captures each paper's supplements
and submits a slurm job to OCR its SI PDFs; ``capture-si`` captures them again for
initialized candidates, after a person deposits a file by hand. ``--config`` points
at a JSON ``PipelineConfig``.
``register`` writes a candidate's shared registry files from its dataset classes
(the state record's, or ``--worktree`` with ``--dataset-class``); ``--resolve`` runs
inside a rebase that stopped on a conflict and rewrites each conflicted registry
file whose change is only registry insertions, so the lander does not hand-resolve.
``retry`` reopens each blocked or failed next stage; with ``--stage`` and an
instruction (``--instruction`` or ``--instruction-file``) it reopens THAT stage of one
candidate to carry the instruction out and resets every later stage to pending, so
the branch flows through schema grounding, register, build, review, pr and ci again.
``--source`` is required with an instruction and has no default: ``owner`` for the
dataset owner's ruling, ``operator`` for an instruction from whoever drives the
pipeline (a person or an agent), which is never presented as an owner ruling. The
instruction and its source are written to the ledger, shown to the stage session
under the source's head, and commented on the tracking issue under its own header.
``schema-grounding`` compares what a branch adds to ``schema.py`` with the whole main
schema and the open pull requests' additions and prints the neighbor and difference
tables; without ``--compare-only`` it then runs the grounding review session on the
pinned model and writes the branch's grounding record (uncommitted). It needs no
state record, so it grounds a branch that predates the schema stage.
``host`` runs the host stage alone for one candidate, wherever it stands: the strain
names the host gate (G2) could not place are resolved from quoted sources, and a
reference with no genome in the tier is looked up by name and, when annotated,
deposited. ``batch`` and ``run`` do the same on their own after the gate; the command
is for a candidate whose gate ended blocked before the stage existed, and for running
the stage again after a source reaches the mirror. ``genome`` is the by-name lookup
alone: it prints what public sources hold for a strain and whether that is one
annotated assembly, FASTA only, or nothing, and fetches nothing.
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import tempfile
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from torchcell.literature.ocr import Method
from torchcell.literature.zotero import ZoteroLibrary
from torchcell.onboarding import reocr
from torchcell.onboarding.accounts import AccountPool
from torchcell.onboarding.claude import (
    CREDENTIAL_VAR,
    poll_account,
    poll_usage,
    source_var,
    subscription_accounts,
    usage_lines,
)
from torchcell.onboarding.config import PipelineConfig, load_config
from torchcell.onboarding.db import db_path, sync
from torchcell.onboarding.issues import (
    Gh,
    Status,
    ensure_labels,
    gh,
    post_instruction,
    status_of,
    sync_issue,
)
from torchcell.onboarding.orchestrator import (
    INSTRUCTION_NAMES,
    PIPELINE_CHECKOUT,
    Context,
    WorktreeSpaceError,
    advance_locked,
    ground_worktree,
    init_run,
    main_repo,
    recapture_supplements,
    reopen_with_instruction,
    resolve_host_locked,
    run_batch,
    worktree_head,
)
from torchcell.onboarding.paper_ocr import mineru_version, ocr_pdfs
from torchcell.onboarding.registrar import discover, register, resolve
from torchcell.onboarding.run_ledger import (
    append_event,
    cost_rows,
    cost_summary,
    git_head,
    new_event,
    read_events,
    report,
    write_costs,
)
from torchcell.onboarding.stages import (
    capture_missing,
    ci_checks,
    host_outcomes,
    mirror_root,
)
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    InstructionSource,
    ReocrRequest,
    StageName,
    StageStatus,
    all_runs,
    load_run,
    now,
    run_dir,
    save_run,
    slugify,
)
from torchcell.sequence.genome.lookup import ORGANISMS, load_sites, lookup, source_url
from torchcell.sequence.genome.provision import Get, deposited_set, direct_get


def read_batch(path: Path) -> list[Candidate]:
    """The candidates of a batch file, with a slug derived when none is given."""
    rows = json.loads(path.read_text())
    return [
        Candidate.model_validate({"slug": slugify(r["row_name"]), **r}) for r in rows
    ]


def status_line(run: CandidateRun) -> str:
    """One line per candidate: slug, cost so far, and each stage's status."""
    marks = " ".join(f"{n}={run.stages[n].status}" for n in StageName)
    return f"{run.candidate.slug:<22} ${run.total_cost_usd():7.2f}  {marks}"


def run_status(run: CandidateRun) -> Status:
    """A run's status, reading the pull request's checks when it has reached CI."""
    at_ci = run.next_stage() in (None, StageName.ci)
    return status_of(run, [c["state"] for c in ci_checks(run)] if at_ci else None)


def report_run(run: CandidateRun) -> None:
    """Print a finished candidate's line and bring its tracking issue up to date."""
    print(status_line(run), flush=True)
    print(f"  issue: {sync_issue(run, run_status(run))}", flush=True)


def reopen(run: CandidateRun, stage: StageName) -> None:
    """Set a blocked or failed stage back to pending, with a fresh session.

    The old transcripts stay listed, so the earlier attempt remains in the run
    database; the outcome is kept until the new session replaces it. The time is
    recorded: a reopened gate passes only on a verdict written after it, so the
    new session reruns the gate instead of returning the old verdict.
    """
    record = run.stages[stage]
    record.status = StageStatus.pending
    record.attempts = 0
    record.session_id = None
    record.reopened_at = now()
    save_run(run)


def reocr_command(
    slug: str,
    request: ReocrRequest,
    config: PipelineConfig,
    stage: StageName | None,
    method: Method,
    dpi: int,
) -> str | None:
    """Submit one re-OCR by hand and reopen the stage that waits on it.

    Holds the candidate's lock, as a batch does; returns None when another process
    holds it. The stage (default: the next one) is set pending with a fresh session,
    so the batch waits on the job and then starts it with the new text named.
    """
    lock = run_dir(slug) / "run.lock"
    with lock.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        run = load_run(slug)
        target = stage or run.next_stage()
        if target is None:
            raise SystemExit(f"{slug}: every stage has passed; name --stage")
        record = reocr.submit_reocr(
            run, request, target, config.ocr, method=method, dpi=dpi
        )
        run.reocr.append(record)
        if record.error:
            save_run(run)
            return f"not submitted: {record.error}"
        reopen(run, target)
        return (
            f"re-OCR of {request.file} into ocr/{record.variant} submitted as slurm "
            f"job {record.job} ({record.log}); {target} pending until it ends"
        )


def instruction_command(
    slug: str,
    stage: StageName,
    text: str,
    source: InstructionSource,
    *,
    run_gh: Gh = gh,
    pipeline: tuple[str, bool] | None = None,
) -> str | None:
    """Reopen one stage of one candidate to carry out an instruction from ``source``.

    Holds the candidate's lock, as a batch does; returns None when another process
    holds it. The instruction goes to :func:`reopen_with_instruction`, then to the
    ledger (one ``instruction`` event with the full text and its source) and to the
    tracking issue (one comment headed by the source).
    """
    lock = run_dir(slug) / "run.lock"
    with lock.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        run = load_run(slug)
        reset = reopen_with_instruction(run, stage, text, source=source)
        save_run(run)
        commit, dirty = pipeline or git_head(PIPELINE_CHECKOUT)
        append_event(
            new_event(f"{now()}-{commit[:8]}", slug, stage, "instruction").model_copy(
                update={
                    "status": "reopened",
                    "message": text.strip(),
                    "instruction_source": source,
                    "pipeline_commit": commit,
                    "pipeline_dirty": dirty,
                    "worktree_head": worktree_head(run),
                }
            )
        )
        commented = post_instruction(run, stage, text.strip(), reset, source, run_gh)
        waiting = [
            n
            for n in StageName
            if list(StageName).index(n) < list(StageName).index(stage)
            and run.stages[n].status is not StageStatus.passed
        ]
        return (
            f"{stage} reopened with {INSTRUCTION_NAMES[source]}; reset {len(reset)} later "
            f"stage(s): {', '.join(reset) or 'none'}; ledger event written; issue: "
            f"{commented}"
            + (
                f"; runs after {', '.join(waiting)}, which has not passed"
                if waiting
                else ""
            )
        )


def genome_command(
    organism: str, strain: str, *, get: Get = direct_get, today: str | None = None
) -> str:
    """The by-name genome lookup for one strain, as text; nothing is fetched.

    One line with the outcome, one per candidate assembly, and whether the tier
    already holds the one annotated assembly (recognized by its source, sha256 not
    re-verified here).
    """
    found = lookup(
        strain,
        ORGANISMS[organism],
        looked_up_on=today or date.today().isoformat(),
        get=get,
    )
    lines = [found.summary]
    lines += [
        f"  {c.label}: fasta={c.fasta} gff={c.gff} {c.url}" for c in found.candidates
    ]
    if found.other_strains:
        lines.append(f"  not this strain: {', '.join(found.other_strains)}")
    if found.chosen is not None:
        held = deposited_set(
            source_url=source_url(found.chosen, load_sites()),
            strain=found.chosen.strain,
            data_root=os.environ["DATA_ROOT"],
        )
        lines.append(f"  in the tier: {held or 'no'}")
    return "\n".join(lines)


def register_command(args: argparse.Namespace) -> int:
    """Run ``register``; the exit status says whether anything is left to do.

    ``--resolve`` exits 1 when a conflicted registry file holds more than registry
    insertions. ``--check`` exits 1 when the registrar would change a file.
    """
    if args.resolve:
        done, left = resolve(args.worktree or Path.cwd())
        for path in done:
            print(f"resolved   {path}")
        for path in left:
            print(f"unresolved {path} (changes beyond registry insertions)")
        return 1 if left else 0
    if not args.slug:
        raise SystemExit("register needs --slug (or --resolve)")
    if args.worktree and args.dataset_class:
        root, classes, organism = args.worktree, args.dataset_class, args.organism
    else:
        run = load_run(args.slug)
        root = Path(run.worktree)
        classes, organism = run.dataset_classes(), run.candidate.organism
    registration = discover(root, args.slug, organism, classes)
    changed = register(root, registration, write=not args.check)
    for path in changed:
        print(f"{'would change' if args.check else 'wrote'} {path}")
    return 1 if args.check and changed else 0


def preflight(config: PipelineConfig) -> list[tuple[str, bool, str]]:
    """What must hold before a batch starts, each with its evidence."""
    names: list[str | None] = [a.name for a in config.accounts] or [config.account]
    variables = [source_var(config.credential, name) for name in names]
    data_root = os.environ.get("DATA_ROOT", "")
    gh = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True)
    return [
        *(
            (f"credential {var} is set", bool(os.environ.get(var)), "")
            for var in variables
        ),
        ("claude is on PATH", shutil.which("claude") is not None, ""),
        ("sbatch is on PATH", shutil.which("sbatch") is not None, ""),
        ("DATA_ROOT exists", bool(data_root) and Path(data_root).is_dir(), data_root),
        ("gh is authenticated", gh.returncode == 0, ""),
        ("MinerU environment imports", True, f"version {mineru_version(config.ocr)}"),
    ]


def main() -> None:
    """Parse the command line and run the chosen subcommand."""
    load_dotenv()
    # Credentials are kept once, in the primary checkout's .env; a worktree's
    # own .env is a copy made when the worktree was set up.
    load_dotenv(main_repo(Path.cwd()) / ".env")
    parser = argparse.ArgumentParser(prog="python -m torchcell.onboarding")
    parser.add_argument("--config", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight", help="check the environment a batch needs")
    p_init = sub.add_parser("init", help="create worktrees and state records")
    p_init.add_argument("--batch", type=Path, required=True)
    p_run = sub.add_parser("run", help="advance one candidate")
    p_run.add_argument("--slug", required=True)
    p_run.add_argument("--until", type=StageName, default=None)
    p_batch = sub.add_parser("batch", help="advance every candidate of a batch")
    p_batch.add_argument("--batch", type=Path, required=True)
    p_batch.add_argument("--until", type=StageName, default=None)
    p_batch.add_argument("--hours", type=float, default=12.0)
    p_cap = sub.add_parser("capture", help="mirror and OCR the batch's missing papers")
    p_cap.add_argument("--batch", type=Path, required=True)
    p_si = sub.add_parser(
        "capture-si",
        help="capture the batch papers' supplements again; OCR goes to slurm",
    )
    p_si.add_argument("--batch", type=Path, required=True)
    p_retry = sub.add_parser(
        "retry", help="reopen blocked or failed stages so a batch runs them again"
    )
    p_retry.add_argument("--slug", action="append", default=None)
    p_retry.add_argument("--tag", action="append", default=None)
    p_retry.add_argument(
        "--stage",
        type=StageName,
        default=None,
        help="with an instruction: the stage to reopen for one --slug",
    )
    p_retry.add_argument(
        "--source",
        choices=("owner", "operator"),
        default=None,
        help="who gave the instruction (required with one, no default): owner = "
        "the dataset owner's ruling; operator = whoever drives the pipeline, "
        "never presented as an owner ruling",
    )
    given = p_retry.add_mutually_exclusive_group()
    given.add_argument("--instruction", default=None, help="the instruction's text")
    given.add_argument(
        "--instruction-file",
        type=Path,
        default=None,
        help="a file holding the instruction",
    )
    p_ocr = sub.add_parser("ocr", help="batch MinerU OCR over PDFs")
    p_ocr.add_argument("pdfs", type=Path, nargs="*", help="PDF files or directories")
    p_ocr.add_argument(
        "--missing", action="store_true", help="mirror PDFs with no markdown"
    )
    p_reocr = sub.add_parser(
        "reocr", help="re-OCR one PDF into a new versioned text as a slurm GPU job"
    )
    p_reocr.add_argument("--slug", required=True)
    p_reocr.add_argument(
        "--file", required=True, help="in the mirror key: paper.pdf, si/si1.pdf"
    )
    p_reocr.add_argument("--page", type=int, required=True)
    p_reocr.add_argument(
        "--lost-value", required=True, help="what the page prints and the text lost"
    )
    p_reocr.add_argument(
        "--mode", choices=("auto", "txt", "ocr"), default=reocr.DEFAULT_METHOD
    )
    p_reocr.add_argument("--dpi", type=int, default=reocr.DEFAULT_DPI)
    p_reocr.add_argument(
        "--stage", type=StageName, default=None, help="default: the next stage"
    )
    p_issues = sub.add_parser("issues", help="sync each dataset's tracking issue")
    p_issues.add_argument("--slug", action="append", default=None)
    p_issues.add_argument("--dry-run", action="store_true")
    p_reg = sub.add_parser(
        "register", help="write or merge the shared registry files in code"
    )
    p_reg.add_argument("--slug", default=None)
    p_reg.add_argument("--worktree", type=Path, default=None)
    p_reg.add_argument("--dataset-class", action="append", default=None)
    p_reg.add_argument(
        "--organism", choices=("scerevisiae", "ecoli", "pputida"), default="scerevisiae"
    )
    p_reg.add_argument("--check", action="store_true", help="change nothing")
    p_reg.add_argument(
        "--resolve", action="store_true", help="resolve a stopped rebase's registry"
    )
    p_ground = sub.add_parser(
        "schema-grounding",
        help="ground a branch's schema additions against the whole schema",
    )
    p_ground.add_argument("--worktree", type=Path, required=True)
    p_ground.add_argument(
        "--compare-only",
        action="store_true",
        help="print the neighbor and difference tables; run no model session",
    )
    p_ground.add_argument(
        "--no-open-prs",
        action="store_true",
        help="compare with main only; read no open pull request",
    )
    p_ground.add_argument(
        "--json", type=Path, default=None, help="also write the comparison here"
    )
    p_host = sub.add_parser(
        "host", help="run the host stage alone: resolve strain names and genomes"
    )
    p_host.add_argument("--slug", required=True)
    p_genome = sub.add_parser(
        "genome", help="look a strain's public genome up by name; fetch nothing"
    )
    p_genome.add_argument("--organism", choices=sorted(ORGANISMS), required=True)
    p_genome.add_argument("--strain", required=True)
    sub.add_parser("db", help="rebuild the SQLite database of all runs")
    sub.add_parser("usage", help="poll each saved subscription account's usage")
    sub.add_parser("status", help="one line per candidate")
    sub.add_parser("report", help="ledger totals per stage and recurring failures")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "preflight":
        checks = preflight(config)
        for name, ok, detail in checks:
            print(f"{'ok  ' if ok else 'FAIL'}  {name} {detail}")
        raise SystemExit(0 if all(ok for _, ok, _ in checks) else 1)
    if args.command == "init":
        repo = main_repo(Path.cwd())
        for candidate in read_batch(args.batch):
            if (run_dir(candidate.slug) / "state.json").exists():
                print(f"{candidate.slug}: already initialized")
                continue
            try:
                created = init_run(
                    candidate, repo, min_free_gb=config.min_worktree_free_gb
                )
            except WorktreeSpaceError as error:
                raise SystemExit(f"{candidate.slug}: not initialized; {error}")
            print(status_line(created))
    elif args.command == "run":
        ctx = Context(config)
        run = advance_locked(args.slug, ctx, until=args.until)
        print(status_line(run) if run else f"{args.slug}: held by another process")
    elif args.command == "batch":
        ctx = Context(config)
        # A status tag added since the last sync has no label yet, and editing an
        # issue with a label GitHub does not know fails the report of every run.
        ensure_labels()
        run_batch(
            [c.slug for c in read_batch(args.batch)],
            ctx,
            until=args.until,
            hours=args.hours,
            report=report_run,
        )
    elif args.command == "capture":
        capture_missing(read_batch(args.batch), ZoteroLibrary.from_env())
    elif args.command == "capture-si":
        ctx = Context(config)
        for candidate in read_batch(args.batch):
            if not (run_dir(candidate.slug) / "state.json").exists():
                print(f"{candidate.slug}: not initialized", flush=True)
                continue
            said = recapture_supplements(candidate.slug, ctx)
            print(f"{candidate.slug}: {said or 'held by another process'}", flush=True)
    elif args.command == "retry" and (
        args.stage
        or args.instruction is not None
        or args.instruction_file
        or args.source
    ):
        text = (
            args.instruction_file.read_text()
            if args.instruction_file
            else args.instruction
        )
        if (
            args.stage is None
            or text is None
            or args.source is None
            or len(args.slug or []) != 1
            or args.tag
        ):
            raise SystemExit(
                "an instruction needs exactly one --slug, --stage, --source "
                "(owner or operator) and --instruction or --instruction-file, and "
                "no --tag"
            )
        said = instruction_command(args.slug[0], args.stage, text, args.source)
        print(f"{args.slug[0]}: {said or 'held by another process'}", flush=True)
    elif args.command == "retry":
        for run in all_runs():
            stage = run.next_stage()
            if stage is None or (args.slug and run.candidate.slug not in args.slug):
                continue
            record = run.stages[stage]
            blocking = record.outcome.blocker_tags if record.outcome else []
            if args.tag and not set(args.tag) & {t.value for t in blocking}:
                continue
            if record.status in (StageStatus.blocked, StageStatus.failed):
                reopen(run, stage)
                print(f"{run.candidate.slug}: {stage} reopened")
    elif args.command == "ocr":
        pdfs = [
            p
            for arg in args.pdfs
            for p in (sorted(arg.rglob("*.pdf")) if arg.is_dir() else [arg])
        ]
        if args.missing:
            pdfs += [
                p
                for p in sorted(mirror_root().glob("*/paper.pdf"))
                if not p.with_suffix(".md").exists()
            ]
        print(f"MinerU {mineru_version(config.ocr)}; {len(pdfs)} PDFs", flush=True)
        ocr_pdfs(pdfs, config.ocr)
    elif args.command == "reocr":
        request = ReocrRequest(
            file=args.file, page=args.page, lost_value=args.lost_value
        )
        said = reocr_command(
            args.slug, request, config, args.stage, args.mode, args.dpi
        )
        print(f"{args.slug}: {said or 'held by another process'}", flush=True)
    elif args.command == "issues":
        runs = [r for r in all_runs() if not args.slug or r.candidate.slug in args.slug]
        if not args.dry_run:
            ensure_labels()
        for run in runs:
            status = run_status(run)
            done = "dry run" if args.dry_run else sync_issue(run, status)
            tags = ", ".join(t.value for t in status.tags)
            print(f"{run.candidate.slug:<22} {tags:<45} {done}", flush=True)
    elif args.command == "register":
        raise SystemExit(register_command(args))
    elif args.command == "schema-grounding":
        text, exit_status = ground_worktree(
            args.worktree.resolve(),
            config,
            compare_only=args.compare_only,
            open_prs=not args.no_open_prs,
            comparison_json=args.json,
        )
        print(text, end="")
        raise SystemExit(exit_status)
    elif args.command == "host":
        ctx = Context(config)
        run = resolve_host_locked(args.slug, ctx)
        if run is None:
            print(f"{args.slug}: held by another process")
        else:
            print(status_line(run))
            print(run.stages[StageName.host].check_message)
    elif args.command == "genome":
        print(genome_command(args.organism, args.strain))
    elif args.command == "db":
        for table, count in sync().items():
            print(f"{table:<12} {count}")
        print(db_path())
    elif args.command == "usage":
        if config.accounts:
            for line in AccountPool(config.accounts, poll_account).lines():
                print(line, flush=True)
            return
        accounts: list[str | None] = [*subscription_accounts(dict(os.environ))]
        if os.environ.get(CREDENTIAL_VAR["subscription"]):
            accounts.append(None)
        with tempfile.TemporaryDirectory() as empty:
            for account in accounts:
                for line in usage_lines(account, poll_usage(account, Path(empty))):
                    print(line, flush=True)
    elif args.command == "status":
        for run in all_runs():
            print(status_line(run))
    else:
        events = read_events()
        print(report(events))
        rows = cost_rows(all_runs(), events)
        print()
        print(cost_summary(rows))
        print()
        print(host_outcomes([run.candidate.slug for run in all_runs()]))
        print(f"per-dataset costs: {write_costs(rows)}")


if __name__ == "__main__":
    main()
