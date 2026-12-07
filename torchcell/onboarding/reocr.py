# torchcell/onboarding/reocr.py
# [[torchcell.onboarding.reocr]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/reocr.py
# Test file: tests/torchcell/onboarding/test_reocr.py
"""Re-OCR one mirror PDF into a new versioned text when its OCR lost a value.

A loader pins every quote by the sha256 of ``paper.md`` or ``si/si<N>.md``, so
those files are never rewritten. When a stage finds that the PDF prints a value the
text lost, it returns ``blocked`` with the ``needs-reocr`` tag and one
:class:`~torchcell.onboarding.state.ReocrRequest` per value (file, page, value).
The pipeline, not the session, then submits a slurm job with one GPU that runs
MinerU on that PDF into ``<key>/ocr/<variant>/`` (the variant names the MinerU
version, tier, parse mode and DPI:
:func:`torchcell.literature.ocr_backfill.reocr_variant_name`), recorded in that
variant's ``versioned_ocr.json`` and the key's manifest.

The stage is reopened with a fresh session and stays ``pending`` while the job runs
(:func:`hold`), as the mirror stage does for its SI OCR job. Once the ledger entry
is on disk the session starts again, and its prompt names the new text, its sha256
and the requests it answers (:func:`prompt_note`). A stage is reopened only when
``needs-reocr`` is its only tag; with another blocker it stays blocked and the text
waits for the owner's retry. Each file is re-OCR'd at most once per mode and DPI;
a second request for a file whose text is already written leaves the stage blocked,
since the same run would lose the same value.

``python -m torchcell.onboarding reocr --slug S --file F`` submits the same job by
hand; ``python -m torchcell.onboarding.reocr KEY FILE`` is what the job runs.
"""

import argparse
import os
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from torchcell.literature.ocr import DEFAULT_TIER, Method, Tier
from torchcell.literature.ocr_backfill import read_ledger, reocr_pdf, reocr_variant_name
from torchcell.onboarding import supplements
from torchcell.onboarding.config import OcrConfig
from torchcell.onboarding.paper_ocr import mineru_version
from torchcell.onboarding.stages import CheckResult, mirror_root
from torchcell.onboarding.state import (
    CandidateRun,
    ReocrRecord,
    ReocrRequest,
    StageName,
    StageOutcome,
    StatusTag,
    now,
    run_dir,
)

REPO = Path(__file__).parents[2]
#: One GPU, and the CPU, memory and time the paper OCR steps ran with.
REOCR_RESOURCES = ("--gres=gpu:1", "--cpus-per-task=8", "--mem=48G", "--time=02:00:00")
JOB_PREFIX = "reocr-"
#: The parse mode and DPI a stage's request runs in: page images, not the PDF text
#: layer. Measured 2026-12-07, one run per setting (slurm job 8660, standard tier):
#: ``ocr`` at DPI 200 and at 300 both recovered the ``leu2 $\Delta$ 1`` allele that
#: ``auto`` (resolved ``txt``) wrote as byte 0x08 in Boer 2010's ``paper.md``; only
#: DPI 300 recovered the nine CSM rows of Mulleder 2012's ``si/si1.pdf`` page 5,
#: which DPI 200 left as empty table cells.
DEFAULT_METHOD: Method = "ocr"
DEFAULT_DPI = 300

Version = Callable[[OcrConfig], str]


def key_dir(run: CandidateRun) -> Path:
    """The candidate's mirror key folder."""
    if not run.citation_key:
        raise ValueError(f"{run.candidate.slug} has no citation key yet")
    return mirror_root() / run.citation_key


def submit_reocr(
    run: CandidateRun,
    request: ReocrRequest,
    stage: StageName,
    config: OcrConfig,
    *,
    method: Method = DEFAULT_METHOD,
    dpi: int = DEFAULT_DPI,
    tier: Tier = DEFAULT_TIER,
    version: Version = mineru_version,
) -> ReocrRecord:
    """Submit the slurm job that re-OCRs ``request.file`` and return its record.

    Refuses (``ValueError``) a file that is not a PDF in the key and a variant whose
    markdown is already on disk, before anything is submitted. A refused ``sbatch``
    is returned as the record's ``error``. Slurm picks the GPU, so no
    ``CUDA_VISIBLE_DEVICES`` is passed down.
    """
    folder = key_dir(run)
    if not request.file.endswith(".pdf") or not (folder / request.file).is_file():
        raise ValueError(f"{request.file} is not a PDF in {folder}")
    record = ReocrRecord(
        request=request,
        stage=stage,
        method=method,
        dpi=dpi,
        tier=tier,
        variant=reocr_variant_name(version(config), tier, method, dpi),
        submitted_at=now(),
    )
    if (folder / record.expected_markdown()).exists():
        raise ValueError(f"{folder / record.expected_markdown()} is already written")
    log_dir = run_dir(run.candidate.slug)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["PYTHONPATH"] = str(REPO)
    if config.mineru_python:
        env["TORCHCELL_MINERU_PYTHON"] = config.mineru_python
    wrap = shlex.join(
        [
            sys.executable, "-m", "torchcell.onboarding.reocr",
            folder.name, request.file,
            "--method", method, "--dpi", str(dpi), "--tier", tier,
        ]
    )  # fmt: skip
    proc = supplements.run_command(
        [
            "sbatch", "--parsable", f"--job-name={JOB_PREFIX}{run.candidate.slug}",
            *REOCR_RESOURCES, f"--chdir={REPO}",
            f"--output={log_dir / 'reocr_%j.log'}", f"--wrap={wrap}",
        ],
        env,
    )  # fmt: skip
    if proc.returncode != 0:
        # The caller reports a refusal at once, so no later hold repeats it.
        record.error = f"sbatch failed: {proc.stderr.strip()[:400]}"
        record.surfaced = True
        return record
    record.job = int(proc.stdout.strip().split(";")[0])
    record.log = str(log_dir / f"reocr_{record.job}.log")
    return record


def refresh(run: CandidateRun) -> list[ReocrRecord]:
    """Fill in each open record from its variant ledger; return those that ended.

    A record is open while it has neither markdown nor error. It ends with the
    markdown and its sha256 once the ledger holds an entry for its PDF, and with an
    error once its job has left the queue without one.
    """
    ended: list[ReocrRecord] = []
    for record in run.reocr:
        if record.markdown or record.error:
            continue
        folder = key_dir(run)
        entry = next(
            (
                e
                for e in read_ledger(folder, record.variant).entries
                if e.pdf == record.request.file
            ),
            None,
        )
        if entry is not None:
            record.markdown = entry.markdown
            record.markdown_sha256 = entry.markdown_sha256
        elif record.job is not None and supplements.job_active(record.job):
            continue
        else:
            record.error = (
                f"slurm job {record.job} ended without writing "
                f"{record.expected_markdown()}; log {record.log}"
            )
        ended.append(record)
    return ended


def hold(run: CandidateRun, stage: StageName) -> CheckResult | None:
    """Whether the stage must wait on, or stop for, its re-OCR jobs.

    ``waiting`` while one of the stage's jobs is queued or running; blocked (with
    ``needs-reocr``) by a job that ended without its text, once per such job, so a
    retry the owner starts afterwards runs; None when the session may start.
    """
    refresh(run)
    failed = [r for r in run.reocr if r.stage is stage and r.error and not r.surfaced]
    for r in failed:
        r.surfaced = True
    if failed:
        return CheckResult(
            ok=False,
            message="re-OCR ended without text",
            blockers=[f"re-OCR of {r.request.file}: {r.error}" for r in failed],
            tags=[StatusTag.needs_reocr],
        )
    running = [r for r in run.reocr if r.stage is stage and r.markdown is None]
    running = [r for r in running if r.error is None]
    if running:
        return CheckResult(
            ok=False,
            waiting=True,
            message=", ".join(
                f"re-OCR of {r.request.file} running in slurm job {r.job} ({r.log})"
                for r in running
            ),
        )
    return None


def prompt_note(run: CandidateRun) -> str:
    """The stage prompt's paragraph on every versioned text the pipeline wrote."""
    done = [r for r in run.reocr if r.markdown]
    if not done:
        return ""
    folder = key_dir(run)
    lines = [
        "\n\n## Re-OCR'd text\n",
        "The pipeline re-OCR'd these PDFs because an earlier stage found a value "
        "the OCR text lost. The new text is written beside the old one, which is "
        "unchanged. Quote the value from the new file and pin THAT file: "
        "`Provenance(source_uri=<path relative to the key folder>, "
        "citation_key=..., sha256=<its sha256>, page=<the page>)`. Every quote "
        "already pinned to the old file stays pinned to it.\n",
    ]
    for r in done:
        lines.append(
            f"- `{folder / str(r.markdown)}` (source_uri `{r.markdown}`, sha256 "
            f"`{r.markdown_sha256}`; MinerU variant `{r.variant}`, parse mode "
            f"{r.method}, DPI {r.dpi}; ledger `{folder / 'ocr' / r.variant}/"
            f"versioned_ocr.json`): {r.request.file} page {r.request.page}, "
            f"requested for: {r.request.lost_value}"
        )
    return "\n".join(lines) + "\n"


def request_reocr(
    run: CandidateRun,
    stage: StageName,
    outcome: StageOutcome,
    config: OcrConfig,
    *,
    version: Version = mineru_version,
) -> tuple[bool, str]:
    """Submit the re-OCRs a blocked outcome asks for; return (reopen, what happened).

    A request whose file already has a text in the default mode and DPI, or a job
    still running, is not submitted again. The stage is reopened only when every
    request has a submitted job and ``needs-reocr`` is the outcome's only tag.
    """
    if not outcome.reocr_requests:
        return False, "needs-reocr without a reocr_requests entry; nothing submitted"
    said: list[str] = []
    submitted = True
    for request in outcome.reocr_requests:
        earlier = [
            r
            for r in run.reocr
            if r.request.file == request.file
            and r.method == DEFAULT_METHOD
            and r.dpi == DEFAULT_DPI
            and r.error is None
        ]
        if earlier:
            submitted = False
            said.append(
                f"{request.file} already has a re-OCR into ocr/{earlier[0].variant} "
                f"(slurm job {earlier[0].job}); a second run in the same mode would "
                "lose the same value, so another mode is the owner's call"
            )
            continue
        record = submit_reocr(run, request, stage, config, version=version)
        run.reocr.append(record)
        if record.error:
            submitted = False
            said.append(f"re-OCR of {request.file}: {record.error}")
        else:
            said.append(
                f"re-OCR of {request.file} into ocr/{record.variant} submitted as "
                f"slurm job {record.job}"
            )
    only_reocr = set(outcome.blocker_tags) == {StatusTag.needs_reocr}
    return submitted and only_reocr, "; ".join(said)


def main(argv: list[str] | None = None) -> int:
    """The job's entry point: re-OCR one PDF of one mirror key, print the entry."""
    p = argparse.ArgumentParser(description="Re-OCR one mirror PDF into a variant.")
    p.add_argument("citation_key")
    p.add_argument("file", help="relative to the key folder: paper.pdf, si/si1.pdf")
    p.add_argument("--method", choices=get_args(Method), default=DEFAULT_METHOD)
    p.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    p.add_argument("--tier", choices=get_args(Tier), default=DEFAULT_TIER)
    args = p.parse_args(argv)
    if "SLURM_JOB_ID" not in os.environ:
        raise SystemExit("re-OCR runs only inside a slurm job with one GPU")
    entry = reocr_pdf(
        mirror_root(),
        args.citation_key,
        args.file,
        method=args.method,
        dpi=args.dpi,
        tier=args.tier,
    )
    print(entry.model_dump_json(indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
