# torchcell/onboarding/__main__.py
# [[torchcell.onboarding.__main__]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/__main__.py
"""Command line for the dataset onboarding pipeline.

    python -m torchcell.onboarding init   --batch batch.json
    python -m torchcell.onboarding run    --slug albert2018 [--until gate]
    python -m torchcell.onboarding batch  --batch batch.json --concurrency 3 [--until gate]
    python -m torchcell.onboarding status

A batch file is a JSON list of ``{"row_name", "doi"}`` objects (``slug`` and
``organism`` optional). ``init`` creates one worktree and one state record per row;
``run`` and ``batch`` advance records that exist, resuming where each stopped.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from torchcell.onboarding.orchestrator import advance, init_run, main_repo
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
    return f"{run.candidate.slug:<28} ${run.total_cost_usd():7.2f}  {marks}"


def main() -> None:
    """Parse the command line and run the chosen subcommand."""
    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m torchcell.onboarding")
    sub = parser.add_subparsers(dest="command", required=True)
    p_init = sub.add_parser("init", help="create worktrees and state records")
    p_init.add_argument("--batch", type=Path, required=True)
    for name in ("run", "batch"):
        p = sub.add_parser(name, help="advance candidates through the stages")
        p.add_argument("--until", type=StageName, default=None)
        p.add_argument(
            "--credential", choices=["api_key", "subscription"], default="api_key"
        )
        p.add_argument("--model", default=None)
        if name == "run":
            p.add_argument("--slug", required=True)
        else:
            p.add_argument("--batch", type=Path, required=True)
            p.add_argument("--concurrency", type=int, default=2)
    sub.add_parser("status", help="one line per candidate")
    args = parser.parse_args()

    if args.command == "init":
        repo = main_repo(Path.cwd())
        for candidate in read_batch(args.batch):
            if (run_dir(candidate.slug) / "state.json").exists():
                print(f"{candidate.slug}: already initialized")
                continue
            print(status_line(init_run(candidate, repo)))
    elif args.command == "run":
        run = advance(
            load_run(args.slug),
            credential=args.credential,
            until=args.until,
            model=args.model,
        )
        print(status_line(run))
    elif args.command == "batch":
        slugs = [c.slug for c in read_batch(args.batch)]
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for run in pool.map(
                lambda s: advance(
                    load_run(s),
                    credential=args.credential,
                    until=args.until,
                    model=args.model,
                ),
                slugs,
            ):
                print(status_line(run))
    else:
        for run in all_runs():
            print(status_line(run))


if __name__ == "__main__":
    main()
