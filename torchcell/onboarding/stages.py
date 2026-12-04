# torchcell/onboarding/stages.py
# [[torchcell.onboarding.stages]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/stages.py
# Test file: tests/torchcell/onboarding/test_stages.py
"""The stages a candidate passes through, and the check that closes each one.

A stage is either ``code`` (the check alone decides) or ``model`` (a headless
Claude session does the work, then the check decides). The check is always code:
a stage passes because a file exists, a validator exits 0 or a test passes, never
because the model said it finished. Prompts live in ``prompts/<stage>.md`` and are
the place to improve a stage.
"""

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from torchcell.literature.capture import capture_by_doi
from torchcell.literature.zotero import ZoteroLibrary
from torchcell.onboarding.state import Candidate, CandidateRun, StageName
from torchcell.onboarding.supplements import check_supplements, key_dir_for_doi

PROMPTS = Path(__file__).parent / "prompts"
REPO = Path(__file__).parents[2]
PR_TEMPLATE = PROMPTS / "pr_template.md"
LIBRARY_DIRNAME = "torchcell-library"
RAW_DIRNAME = "torchcell-raw"


class CheckResult(BaseModel):
    """Whether a stage's postcondition holds, with the evidence or the reason.

    ``waiting`` marks a code stage that has not failed but waits on work already
    under way (a slurm OCR job): the stage stays pending, not blocked.
    """

    ok: bool
    message: str
    waiting: bool = False


Check = Callable[[CandidateRun], CheckResult]


class Stage(BaseModel):
    """One stage: its kind, its turn limit and the check that closes it."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: StageName
    kind: Literal["code", "model"]
    max_turns: int
    check: Check
    check_first: bool = False

    def prompt(self, run: CandidateRun) -> str:
        """The candidate header, then this stage's instructions, both filled in."""
        c = run.candidate
        fields = {
            "row_name": c.row_name,
            "doi": c.doi,
            "organism": c.organism,
            "slug": c.slug,
            "branch": c.branch,
            "worktree": run.worktree,
            "citation_key": run.citation_key or "",
            "mirror_dir": str(mirror_root() / (run.citation_key or "")),
            "raw_dir": str(raw_root() / (run.citation_key or "")),
            "dataset_classes": ", ".join(run.dataset_classes()),
            "supplements": run.supplements_note(),
            "pipeline_checkout": str(REPO),
        }
        text = (PROMPTS / "candidate.md").read_text() + "\n"
        text += (PROMPTS / f"{self.name}.md").read_text()
        text = text.format(**fields)
        if self.name is StageName.pr:
            text += PR_TEMPLATE.read_text()
        return text


def system_prompt(*, lean: bool = False) -> str:
    """The rules and the lessons, identical for every candidate and every stage.

    Nothing candidate-specific may enter this text: it is the part of every
    session's prompt that is shared, which is what lets it be served from cache.
    A lean session does not load CLAUDE.md, so it also gets the short project
    brief that stands in for it.
    """
    parts = ["rules.md", "lessons.md"] + (["project.md"] if lean else [])
    text = "\n".join((PROMPTS / name).read_text() for name in parts)
    return text + "\n" + skill_text()


def skill_text() -> str:
    """The body of the project's ``add-dataset`` skill, without its frontmatter.

    The skill is where dataset know-how is kept for interactive work; reading it
    here means the pipeline follows the same text, and an edit to the skill
    reaches the next run.
    """
    body = (REPO / ".claude/skills/add-dataset/SKILL.md").read_text()
    return body.split("---", 2)[2].lstrip()


def mirror_root() -> Path:
    """The literature mirror under ``$DATA_ROOT``."""
    return Path(os.environ["DATA_ROOT"]) / LIBRARY_DIRNAME


def raw_root() -> Path:
    """The raw-data mirror under ``$DATA_ROOT``."""
    return Path(os.environ["DATA_ROOT"]) / RAW_DIRNAME


def in_worktree(run: CandidateRun, cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a command in the candidate's worktree with that checkout importable."""
    env = dict(os.environ)
    env["PYTHONPATH"] = run.worktree
    return subprocess.run(
        cmd, cwd=run.worktree, env=env, capture_output=True, text=True
    )


def tail(text: str, lines: int = 25) -> str:
    """The last lines of a command's output, for a check message."""
    return "\n".join(text.strip().splitlines()[-lines:])


def check_mirror(run: CandidateRun) -> CheckResult:
    """The paper and its supplements are in the mirror with their OCR text.

    Records the citation key. The supplement half is
    :func:`~torchcell.onboarding.supplements.check_supplements`: a supplement left
    for a manual download passes, with the note the prompts and the issue carry.
    """
    doi = run.candidate.doi.lower()
    key_dir = key_dir_for_doi(mirror_root(), doi)
    if key_dir is None:
        return CheckResult(
            ok=False,
            message=f"doi {doi} is not in the mirror; capture it with "
            "scripts/lit_sync.py --no-personal --collection database",
        )
    run.citation_key = key_dir.name
    if not (key_dir / "paper.md").exists():
        return CheckResult(
            ok=False, message=f"{run.citation_key} is mirrored without paper.md (OCR)"
        )
    si = check_supplements(run, key_dir)
    return CheckResult(
        ok=si.ok,
        waiting=si.waiting,
        message=f"mirrored as {run.citation_key}; {si.message}",
    )


def mirrored_dois() -> set[str]:
    """Lower-cased DOIs of every mirror key that has its OCR text."""
    found = set()
    for manifest in mirror_root().glob("*/manifest.json"):
        doi = str(json.loads(manifest.read_text()).get("doi") or "").lower()
        if doi and (manifest.parent / "paper.md").exists():
            found.add(doi)
    return found


def capture_missing(
    candidates: list[Candidate], lib: ZoteroLibrary
) -> list[tuple[str, str]]:
    """Capture and OCR each candidate's paper that the mirror lacks.

    The nightly sync takes a fixed number of papers per collection in no useful
    order, so a batch captures its own. Returns ``(slug, outcome)`` per candidate
    it tried; a paper that fails (no PDF attached, OCR error) is reported with
    the error and the rest continue, because one unreadable PDF must not hold
    back the batch.
    """
    have = mirrored_dois()
    outcomes = []
    for c in candidates:
        if c.doi.lower() in have:
            continue
        try:
            path = capture_by_doi(lib, c.doi, do_ocr=True)
            outcomes.append((c.slug, f"captured {path.name}"))
        except Exception as error:  # noqa: BLE001
            outcomes.append((c.slug, f"failed: {type(error).__name__}: {error}"))
        print(f"{outcomes[-1][0]}: {outcomes[-1][1]}", flush=True)
    return outcomes


def check_gate(run: CandidateRun) -> CheckResult:
    """A verdict for the citation key is committed and validates."""
    verdict = (
        Path(run.worktree) / "database" / "candidates" / f"{run.citation_key}.json"
    )
    if not verdict.exists():
        return CheckResult(ok=False, message=f"no verdict at {verdict}")
    proc = in_worktree(
        run, [sys.executable, "-m", "torchcell.candidates", "validate", str(verdict)]
    )
    return CheckResult(
        ok=proc.returncode == 0, message=tail(proc.stdout + proc.stderr) or "validated"
    )


def check_raw(run: CandidateRun) -> CheckResult:
    """The raw mirror holds a manifest for the citation key."""
    manifest = raw_root() / str(run.citation_key) / "manifest.json"
    return CheckResult(
        ok=manifest.exists(),
        message=f"{manifest} {'exists' if manifest.exists() else 'is missing'}",
    )


def added_files(run: CandidateRun) -> list[str]:
    """Files the branch adds relative to ``origin/main``."""
    proc = in_worktree(
        run, ["git", "diff", "--name-only", "--diff-filter=A", "origin/main...HEAD"]
    )
    return proc.stdout.split()


def check_loader(run: CandidateRun) -> CheckResult:
    """A loader and its tests are committed, the classes are named, the tests pass."""
    organism = run.candidate.organism
    added = added_files(run)
    loaders = [f for f in added if f.startswith(f"torchcell/datasets/{organism}/")]
    tests = [f for f in added if f.startswith("tests/") and "/test_" in f]
    if not loaders or not tests:
        return CheckResult(
            ok=False,
            message=f"committed loaders: {loaders}; committed tests: {tests}; both needed",
        )
    if not run.dataset_classes():
        return CheckResult(ok=False, message="the stage named no dataset class")
    proc = in_worktree(run, [sys.executable, "-m", "pytest", "-x", "-q", *tests])
    return CheckResult(ok=proc.returncode == 0, message=tail(proc.stdout + proc.stderr))


# Registry-wide tests a new dataset most often breaks. CI runs the whole suite
# (about 30 minutes); these are the ones that failed on the first pipeline batch
# and take seconds, so they run before a pull request is opened.
REGISTRY_TESTS = (
    "tests/torchcell/datasets/test_dataset_organism.py",
    "tests/torchcell/datamodels/test_schema_change_records.py",
    "tests/torchcell/datasets/test_candidate_verdicts.py",
)
CI_POLL_S = 60.0
CI_TIMEOUT_S = 5400.0
CI_LOG_PATTERN = r"FAILED |ERROR |error:|Coverage|coverage is below|##\[error\]|drift"


def changed_python(run: CandidateRun) -> list[str]:
    """Python files under ``torchcell/`` and ``tests/`` the branch adds or changes.

    The same file set CI's mypy job checks (``.github/workflows/mypy.yaml``).
    """
    proc = in_worktree(
        run,
        [
            "git", "diff", "--name-only", "--diff-filter=d", "origin/main...HEAD", "--",
            "torchcell/**/*.py", "tests/**/*.py", ":(exclude)torchcell/experiments/**",
        ],
    )  # fmt: skip
    return proc.stdout.split()


def repo_gates(run: CandidateRun) -> CheckResult:
    """The CI gates that can be run locally in seconds: registry tests and mypy."""
    tests = in_worktree(
        run, [sys.executable, "-m", "pytest", "-x", "-q", *REGISTRY_TESTS]
    )
    if tests.returncode != 0:
        return CheckResult(
            ok=False,
            message="registry tests fail:\n" + tail(tests.stdout + tests.stderr),
        )
    files = changed_python(run)
    mypy = in_worktree(
        run,
        [
            sys.executable, "-m", "mypy", *files,
            "--config-file=pyproject.toml", "--follow-imports=silent",
        ],
    )  # fmt: skip
    if files and mypy.returncode != 0:
        return CheckResult(
            ok=False,
            message="mypy (CI's diff-scoped command) fails:\n" + tail(mypy.stdout),
        )
    return CheckResult(ok=True, message="registry tests and mypy pass")


def ci_checks(run: CandidateRun) -> list[dict[str, str]]:
    """The pull request's checks as ``name``, ``state`` and ``link`` records."""
    proc = in_worktree(
        run, ["gh", "pr", "checks", run.candidate.branch, "--json", "name,state,link"]
    )
    checks: list[dict[str, str]] = json.loads(proc.stdout or "[]")
    return checks


def failed_log_lines(run: CandidateRun, link: str, limit: int = 30) -> str:
    """The lines of a failed check's log that say what failed."""
    run_id = link.split("/runs/")[1].split("/")[0]
    log = in_worktree(run, ["gh", "run", "view", run_id, "--log-failed"]).stdout
    hits = [
        line.split("\t")[-1][29:]
        for line in log.splitlines()
        if re.search(CI_LOG_PATTERN, line)
    ]
    return "\n".join(hits[-limit:])


def check_ci(
    run: CandidateRun,
    *,
    sleep: Callable[[float], None] = time.sleep,
    timeout_s: float = CI_TIMEOUT_S,
) -> CheckResult:
    """Every check on the pull request has finished and none failed.

    Polls while checks are pending, up to ``timeout_s``. A failure message names
    each failed check and quotes the log lines that say why, which is what the
    stage's session is asked to fix.
    """
    waited = 0.0
    while True:
        checks = ci_checks(run)
        pending = [
            c for c in checks if c["state"] in ("PENDING", "QUEUED", "IN_PROGRESS")
        ]
        if checks and not pending:
            break
        if waited >= timeout_s:
            return CheckResult(
                ok=False, message=f"CI still pending after {waited:.0f} s"
            )
        sleep(CI_POLL_S)
        waited += CI_POLL_S
    failed = [c for c in checks if c["state"] not in ("SUCCESS", "SKIPPED", "NEUTRAL")]
    if not failed:
        return CheckResult(ok=True, message=f"{len(checks)} checks pass")
    parts = [
        f"{c['name']} ({c['state']}):\n{failed_log_lines(run, c['link'])}"
        for c in failed
    ]
    return CheckResult(ok=False, message="\n\n".join(parts))


def check_register(run: CandidateRun) -> CheckResult:
    """An adapter and its test are committed and every test the branch adds passes."""
    added = added_files(run)
    adapters = [f for f in added if f.startswith("torchcell/adapters/")]
    tests = [f for f in added if f.startswith("tests/") and "/test_" in f]
    if not adapters:
        return CheckResult(ok=False, message="no adapter is committed")
    gates = repo_gates(run)
    if not gates.ok:
        return gates
    proc = in_worktree(run, [sys.executable, "-m", "pytest", "-x", "-q", *tests])
    return CheckResult(ok=proc.returncode == 0, message=tail(proc.stdout + proc.stderr))


REPORT_VERDICT = (
    "import sys; from pathlib import Path; "
    "from torchcell.verification.report import VerificationReport as R; "
    "r = R.model_validate_json(Path(sys.argv[1]).read_text()); "
    "print(r.dataset_name, 'PASS' if r.passed else 'FAIL')"
)


def check_build(run: CandidateRun) -> CheckResult:
    """Every verification report the stage names exists and passes.

    The report is read with the candidate branch's own code: a branch can add
    or reclassify a verification rule, and the pipeline checkout's registry
    would then refuse a report that branch wrote correctly.
    """
    outcome = run.stages[StageName.build].outcome
    reports = [
        Path(a)
        for a in (outcome.artifacts if outcome else [])
        if a.endswith("verification_report.json")
    ]
    if not reports:
        return CheckResult(ok=False, message="the stage named no verification report")
    lines = []
    for path in reports:
        if not path.exists():
            return CheckResult(ok=False, message=f"{path} is missing")
        proc = in_worktree(run, [sys.executable, "-c", REPORT_VERDICT, str(path)])
        if proc.returncode != 0:
            return CheckResult(
                ok=False, message=f"{path} does not validate:\n{tail(proc.stderr, 8)}"
            )
        lines.append(proc.stdout.strip().replace(" ", ": ", 1))
        if lines[-1].endswith("FAIL"):
            return CheckResult(ok=False, message="\n".join(lines))
    return CheckResult(ok=True, message="\n".join(lines))


def pr_headings() -> list[str]:
    """The section headings every dataset pull request body must carry."""
    return [
        line for line in PR_TEMPLATE.read_text().splitlines() if line.startswith("## ")
    ]


def check_pr(run: CandidateRun) -> CheckResult:
    """The branch is pushed, clean, and its open pull request follows the template."""
    dirty = in_worktree(run, ["git", "status", "--short"]).stdout.strip()
    if dirty:
        return CheckResult(ok=False, message=f"uncommitted changes:\n{tail(dirty, 10)}")
    proc = in_worktree(
        run,
        [
            "gh", "pr", "list", "--head", run.candidate.branch, "--state", "open",
            "--json", "number,body",
        ],
    )  # fmt: skip
    found: list[dict[str, object]] = json.loads(proc.stdout or "[]")
    if not found:
        return CheckResult(ok=False, message="no open pull request")
    body = str(found[0]["body"])
    missing = [h for h in pr_headings() if h not in body.splitlines()]
    if missing:
        return CheckResult(
            ok=False,
            message=f"PR #{found[0]['number']} body lacks the template sections: "
            + "; ".join(missing),
        )
    return CheckResult(ok=True, message=f"PR #{found[0]['number']}")


STAGES: tuple[Stage, ...] = (
    Stage(name=StageName.mirror, kind="code", max_turns=0, check=check_mirror),
    Stage(name=StageName.gate, kind="model", max_turns=80, check=check_gate),
    Stage(name=StageName.raw, kind="model", max_turns=80, check=check_raw),
    Stage(name=StageName.loader, kind="model", max_turns=300, check=check_loader),
    Stage(name=StageName.register, kind="model", max_turns=200, check=check_register),
    Stage(name=StageName.build, kind="model", max_turns=120, check=check_build),
    Stage(name=StageName.review, kind="model", max_turns=120, check=check_loader),
    Stage(name=StageName.pr, kind="model", max_turns=60, check=check_pr),
    Stage(
        name=StageName.ci, kind="model", max_turns=150, check=check_ci, check_first=True
    ),
)
