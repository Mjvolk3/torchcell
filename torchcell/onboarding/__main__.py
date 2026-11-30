# torchcell/onboarding/__main__.py
# [[torchcell.onboarding.__main__]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/__main__.py
"""Command line for the dataset onboarding pipeline.

    python -m torchcell.onboarding preflight
    python -m torchcell.onboarding init   --batch batch.json
    python -m torchcell.onboarding run    --slug albert2018 [--until gate]
    python -m torchcell.onboarding batch  --batch batch.json [--cycles 12 --cycle-interval-s 3600]
    python -m torchcell.onboarding status
    python -m torchcell.onboarding report

A batch file is a JSON list of ``{"row_name", "doi"}`` objects (``slug`` and
``organism`` optional). ``init`` creates one worktree and one state record per row;
``run`` and ``batch`` advance records that exist, resuming where each stopped.
``batch`` repeats in cycles so candidates waiting on the mirror are picked up when
their paper arrives. ``--config`` points at a JSON ``PipelineConfig``.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from torchcell.literature.zotero import ZoteroLibrary
from torchcell.onboarding.claude import CREDENTIAL_VAR
from torchcell.onboarding.config import PipelineConfig, load_config
from torchcell.onboarding.ledger import read_events, report
from torchcell.onboarding.ocr import mineru_version, ocr_pdfs
from torchcell.onboarding.orchestrator import (
    Context,
    advance,
    init_run,
    main_repo,
    resumable,
)
from torchcell.onboarding.stages import capture_missing, mirror_root
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    all_runs,
    load_run,
    run_dir,
    slugify,
)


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


def preflight(config: PipelineConfig) -> list[tuple[str, bool, str]]:
    """What must hold before a batch starts, each with its evidence."""
    var = CREDENTIAL_VAR[config.credential]
    data_root = os.environ.get("DATA_ROOT", "")
    gh = subprocess.run(["gh", "auth", "status"], capture_output=True, text=True)
    return [
        (f"credential {var} is set", bool(os.environ.get(var)), ""),
        ("claude is on PATH", shutil.which("claude") is not None, ""),
        ("sbatch is on PATH", shutil.which("sbatch") is not None, ""),
        ("DATA_ROOT exists", bool(data_root) and Path(data_root).is_dir(), data_root),
        ("gh is authenticated", gh.returncode == 0, ""),
        ("MinerU environment imports", True, f"version {mineru_version(config.ocr)}"),
    ]


def main() -> None:
    """Parse the command line and run the chosen subcommand."""
    load_dotenv()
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
    p_batch.add_argument("--cycles", type=int, default=1)
    p_batch.add_argument("--cycle-interval-s", type=float, default=3600.0)
    p_cap = sub.add_parser("capture", help="mirror and OCR the batch's missing papers")
    p_cap.add_argument("--batch", type=Path, required=True)
    p_ocr = sub.add_parser("ocr", help="batch MinerU OCR over PDFs")
    p_ocr.add_argument("pdfs", type=Path, nargs="*", help="PDF files or directories")
    p_ocr.add_argument(
        "--missing", action="store_true", help="mirror PDFs with no markdown"
    )
    p_ocr.add_argument(
        "--force", action="store_true", help="redo PDFs that have markdown"
    )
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
            print(status_line(init_run(candidate, repo)))
    elif args.command == "run":
        ctx = Context(config)
        print(status_line(advance(load_run(args.slug), ctx, until=args.until)))
    elif args.command == "batch":
        ctx = Context(config)
        slugs = [c.slug for c in read_batch(args.batch)]
        for cycle in range(args.cycles):
            todo = [s for s in slugs if resumable(load_run(s))]
            print(
                f"cycle {cycle + 1}/{args.cycles}: {len(todo)} to advance", flush=True
            )
            with ThreadPoolExecutor(max_workers=config.limits.concurrency) as pool:
                for run in pool.map(
                    lambda s: advance(load_run(s), ctx, until=args.until), todo
                ):
                    print(status_line(run), flush=True)
            if cycle + 1 < args.cycles:
                time.sleep(args.cycle_interval_s)
    elif args.command == "capture":
        capture_missing(read_batch(args.batch), ZoteroLibrary.from_env())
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
        ocr_pdfs(pdfs, config.ocr, force=args.force)
    elif args.command == "status":
        for run in all_runs():
            print(status_line(run))
    else:
        print(report(read_events()))


if __name__ == "__main__":
    main()
